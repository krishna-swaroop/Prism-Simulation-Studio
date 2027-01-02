//! Symbolic analysis once per pattern, then one numeric factorisation per
//! matrix and its solves.

use std::sync::Arc;

use rslab::{CscMatrix, LdltSolver, LdltSymbolic, OrderingMethod, Settings, SparseRhs, rspool};

use super::pattern::check_len;
use super::{SparseColumns, SparseError, SymMatrix, SymPattern, check};
use crate::Complex64;

impl From<rslab::RslabError> for SparseError {
    fn from(error: rslab::RslabError) -> Self {
        Self::Backend(error.to_string())
    }
}

/// Threads to lend to factorisations.
pub struct Pool(Option<Arc<rspool::Workers>>);

impl Pool {
    /// `threads` of them; none if there is one or the system gives none.
    #[must_use]
    pub fn new(threads: usize) -> Self {
        let made = (threads > 1).then(|| rspool::Workers::new(threads).ok());
        Self(made.flatten().map(Arc::new))
    }

    /// Runs `f` with at most `most` of the threads lent to it.
    pub fn lend<R>(&self, most: usize, f: impl FnOnce() -> R) -> R {
        match &self.0 {
            Some(p) => rspool::install(p.clone(), || rspool::with_threads(most.max(1), f)),
            None => f(),
        }
    }
}

/// Ordering and factor structure of one pattern, shared by every
/// factorisation on it.
pub struct SymbolicAnalysis {
    pattern: Arc<SymPattern>,
    ldlt: LdltSymbolic,
    settings: Settings,
}

impl SymbolicAnalysis {
    /// Analyses `pattern`. The rows `weak`, those whose diagonal is small
    /// beside their other entries, are pivoted together with a neighbour.
    ///
    /// # Errors
    /// [`SparseError::Backend`].
    pub fn new(pattern: Arc<SymPattern>, weak: &[usize]) -> Result<Self, SparseError> {
        Self::build(pattern, weak, OrderingMethod::Amf, true)
    }

    /// Like [`Self::new`] with the cheapest of several orderings by its count of
    /// operations, found on at most `threads` of `pool`. Nested dissection wins
    /// on large patterns and lets the tree's branches run side by side.
    ///
    /// # Errors
    /// [`SparseError::Backend`].
    pub fn on_pool(
        pattern: Arc<SymPattern>,
        weak: &[usize],
        pool: &Pool,
        threads: usize,
    ) -> Result<Self, SparseError> {
        if threads <= 1 {
            return Self::build(pattern, weak, OrderingMethod::Auto, true);
        }
        pool.lend(threads, || {
            Self::build(pattern, weak, OrderingMethod::Auto, false)
        })
    }

    fn build(
        pattern: Arc<SymPattern>,
        weak: &[usize],
        ordering: OrderingMethod,
        serial: bool,
    ) -> Result<Self, SparseError> {
        let mut settings = Settings::default().with_ordering(ordering);
        settings.serial = serial;
        let mut template = CscMatrix {
            n: pattern.n(),
            col_ptr: pattern.col_ptr().to_vec(),
            row_idx: pattern.row_idx().to_vec(),
            values: vec![0.0f64; pattern.nnz_lower()],
        };
        // rslab takes the places, and from the values only which rows to
        // pair: those whose diagonal is below their largest other entry
        let mut is_weak = vec![false; pattern.n()];
        weak.iter().for_each(|&i| is_weak[i] = true);
        for j in 0..pattern.n() {
            for slot in pattern.col_ptr()[j]..pattern.col_ptr()[j + 1] {
                let i = pattern.row_idx()[slot];
                let holds = if i == j {
                    !is_weak[j]
                } else {
                    is_weak[i] != is_weak[j]
                };
                template.values[slot] = f64::from(u8::from(holds));
            }
        }
        let ldlt = LdltSymbolic::analyze(&template, &settings)?;
        settings.serial = true;
        Ok(Self {
            pattern,
            ldlt,
            settings,
        })
    }

    /// Lets a factorisation and its solves use the threads lent to them
    /// ([`Pool`]), including parallel supernode updates and triangular sweeps.
    #[must_use]
    pub fn on_lent_threads(mut self) -> Self {
        self.settings.serial = false;
        self
    }

    /// The analysed pattern.
    #[must_use]
    pub fn pattern(&self) -> &Arc<SymPattern> {
        &self.pattern
    }

    /// Most bytes one matrix's factorisation and a solve of `ncols` columns
    /// hold beside the matrix.
    #[must_use]
    pub fn bytes(&self, ncols: usize) -> u64 {
        let plan = self
            .ldlt
            .memory_plan::<Complex64>(&self.settings, ncols.max(1));
        plan.factor_peak_bytes
            .max(plan.factor_bytes + plan.solve_bytes)
    }
}

/// The factor of one matrix.
pub struct Factorization(LdltSolver<Complex64>);

impl Factorization {
    /// Factors `a` and checks the factor (module docs, "Checks").
    ///
    /// # Errors
    /// [`SparseError::PatternMismatch`], [`SparseError::Singular`],
    /// [`SparseError::NumericallyBroken`] or a backend error.
    pub fn new(symbolic: &SymbolicAnalysis, a: &SymMatrix) -> Result<Self, SparseError> {
        Self::checked(symbolic, a, None)
    }

    /// As [`Self::new`], for a matrix known to have one weak mode that the
    /// answer does not need to all digits: it is singular only where its
    /// reciprocal condition number is less than `least`.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn with_least(
        symbolic: &SymbolicAnalysis,
        a: &SymMatrix,
        least: f64,
    ) -> Result<Self, SparseError> {
        Self::checked(symbolic, a, Some(least))
    }

    fn checked(
        symbolic: &SymbolicAnalysis,
        a: &SymMatrix,
        least: Option<f64>,
    ) -> Result<Self, SparseError> {
        if !Arc::ptr_eq(&symbolic.pattern, a.pattern()) && symbolic.pattern != *a.pattern() {
            return Err(SparseError::PatternMismatch);
        }
        let f = Self(symbolic.ldlt.factor(a.csc(), &symbolic.settings)?);
        check::verify(a, least, |b| f.solve(b, 1))?;
        Ok(f)
    }

    /// Solves `A X = B`; `b` and the result are column-major `n × ncols`.
    ///
    /// # Errors
    /// [`SparseError::Dimension`] or a backend error.
    pub fn solve(&self, b: &[Complex64], ncols: usize) -> Result<Vec<Complex64>, SparseError> {
        check_len(b.len(), self.0.n() * ncols)?;
        Ok(self.0.solve_many(b, ncols)?)
    }

    /// `Bᵀ A⁻¹ B` (`p × p`, symmetric) for sparse `B` (port excitations):
    /// `Wᵀ D⁻¹ W` with `W` the forward elimination of `B`, which visits only
    /// the part of the factor `B`'s nonzeros reach. No solution is formed.
    ///
    /// # Errors
    /// As [`Factorization::solve`].
    pub fn port_matrix(&self, b: &SparseColumns) -> Result<Vec<Complex64>, SparseError> {
        check_len(b.n(), self.0.n())?;
        let columns: Vec<_> = (0..b.ncols())
            .map(|c| {
                let (rows, values) = b.column(c);
                rows.iter().copied().zip(values.iter().copied()).collect()
            })
            .collect();
        Ok(self
            .0
            .port_matrix(&SparseRhs::from_columns(b.n(), &columns)?)?)
    }
}
