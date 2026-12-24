//! Sparse direct solve behind a replaceable backend.
//!
//! Two faer backends, both run sequentially so results do not depend on
//! thread scheduling:
//!
//! - `faer-sparse-cholesky` (the default): the nodal matrix is the negative
//!   of a symmetric positive definite one, because every copper island left
//!   in the solve holds a source shunt and the hanging-face corrections
//!   keep the energy non-negative. Its negation is factored as `L L^T` with
//!   an approximate minimum degree ordering, which handles the dense rows a
//!   pad node with thousands of neighbours makes.
//!   When rounding makes a pivot non-positive (a board whose copper holds
//!   slivers joined by tiny shared edges, so the matrix is nearly singular
//!   in places), the same system is factored by LU instead and the solution
//!   records it.
//! - `faer-sparse-lu`: general sparse LU with partial pivoting and COLAMD,
//!   which assumes nothing about the matrix.

use crate::network::System;
use faer::Mat;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::Llt;
use faer::sparse::{SparseColMat, Triplet};

/// Backend ids the `linear_solver.backend` setting selects.
pub const FAER_SPARSE_LU: &str = "faer-sparse-lu";
pub const FAER_SPARSE_CHOLESKY: &str = "faer-sparse-cholesky";

/// A failed solve.
#[derive(Debug, thiserror::Error)]
pub enum SolveError {
    #[error("unknown linear solver backend {0:?}")]
    UnknownBackend(String),
    #[error("cannot build the sparse matrix: {0}")]
    Matrix(String),
    #[error("the sparse factorization failed: {0}")]
    Factor(String),
}

/// A factorized system that solves for any right-hand side.
pub trait Factorization: Send + Sync {
    fn solve(&self, rhs: &[f64]) -> Vec<f64>;
    /// The backend id that factored the system.
    fn method(&self) -> &'static str;
}

/// A sparse direct backend.
pub trait Backend {
    /// Backend id recorded in results.
    fn id(&self) -> &'static str;
    /// Fill-reducing ordering recorded in results.
    fn ordering(&self) -> &'static str;
    fn factor(&self, system: &System) -> Result<Box<dyn Factorization>, SolveError>;
}

/// faer sparse LU.
pub struct FaerLu;

struct FaerFactorization(faer::sparse::linalg::solvers::Lu<usize, f64>);

impl Factorization for FaerFactorization {
    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let b = Mat::from_fn(rhs.len(), 1, |i, _| rhs[i]);
        let x = self.0.solve(&b);
        (0..rhs.len()).map(|i| x[(i, 0)]).collect()
    }

    fn method(&self) -> &'static str {
        FAER_SPARSE_LU
    }
}

fn matrix(system: &System, sign: f64) -> Result<SparseColMat<usize, f64>, SolveError> {
    faer::set_global_parallelism(faer::Par::Seq);
    let triplets: Vec<Triplet<usize, usize, f64>> = system
        .entries
        .iter()
        .map(|&(row, column, value)| Triplet::new(row, column, sign * value))
        .collect();
    SparseColMat::<usize, f64>::try_new_from_triplets(system.size, system.size, &triplets)
        .map_err(|error| SolveError::Matrix(format!("{error:?}")))
}

/// faer sparse Cholesky of the negated system.
pub struct FaerCholesky;

struct CholeskyFactorization(Llt<usize, f64>);

impl Factorization for CholeskyFactorization {
    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        // (-A) x = -b.
        let b = Mat::from_fn(rhs.len(), 1, |i, _| -rhs[i]);
        let x = self.0.solve(&b);
        (0..rhs.len()).map(|i| x[(i, 0)]).collect()
    }

    fn method(&self) -> &'static str {
        FAER_SPARSE_CHOLESKY
    }
}

impl Backend for FaerCholesky {
    fn id(&self) -> &'static str {
        FAER_SPARSE_CHOLESKY
    }

    fn ordering(&self) -> &'static str {
        "faer-amd"
    }

    fn factor(&self, system: &System) -> Result<Box<dyn Factorization>, SolveError> {
        match matrix(system, -1.0)?.sp_cholesky(faer::Side::Lower) {
            Ok(llt) => Ok(Box::new(CholeskyFactorization(llt))),
            // Not positive definite in floating point: LU assumes nothing.
            Err(_) => FaerLu.factor(system),
        }
    }
}

impl Backend for FaerLu {
    fn id(&self) -> &'static str {
        FAER_SPARSE_LU
    }

    fn ordering(&self) -> &'static str {
        "faer-colamd"
    }

    fn factor(&self, system: &System) -> Result<Box<dyn Factorization>, SolveError> {
        let lu = matrix(system, 1.0)?
            .sp_lu()
            .map_err(|error| SolveError::Factor(format!("{error:?}")))?;
        Ok(Box::new(FaerFactorization(lu)))
    }
}

/// The backend for a `linear_solver.backend` id.
pub fn backend(id: &str) -> Result<Box<dyn Backend>, SolveError> {
    match id {
        FAER_SPARSE_LU => Ok(Box::new(FaerLu)),
        FAER_SPARSE_CHOLESKY => Ok(Box::new(FaerCholesky)),
        other => Err(SolveError::UnknownBackend(other.to_owned())),
    }
}
