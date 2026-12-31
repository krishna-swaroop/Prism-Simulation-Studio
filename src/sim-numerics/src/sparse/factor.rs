//! Symbolic analysis once per pattern, then one numeric factorisation per
//! matrix and its solves.

use std::sync::Arc;

use rslab::{CscMatrix, LdltSolver, LdltSymbolic, OrderingMethod, Settings, rspool};

use super::pattern::check_len;
use super::{SparseColumns, SparseError, SymMatrix, SymPattern, check};
use crate::Complex64;

impl From<rslab::RslabError> for SparseError {
    fn from(error: rslab::RslabError) -> Self {
        Self::Backend(error.to_string())
    }
}

/// A handle to the currently installed rslab worker pool, cloneable across
/// worker threads spawned via `std::thread::scope`.
#[derive(Clone)]
pub struct LentPool(Option<rspool::Lent>);

/// Captures the currently installed rslab worker pool on this thread.
#[must_use]
pub fn current_pool() -> LentPool {
    LentPool(rspool::current())
}

/// Runs `f` with a worker pool of `threads` threads lent to rslab (on the
/// calling thread alone when `threads < 2` or pool startup fails).
pub fn with_pool<R>(threads: usize, f: impl FnOnce() -> R) -> R {
    if threads < 2 {
        return f();
    }
    match rspool::Workers::new(threads) {
        Ok(workers) => rspool::install(Arc::new(workers), f),
        Err(_) => f(),
    }
}

/// Installs `pool` on the current thread and caps its lent threads to `limit`.
pub fn with_lent_threads<R>(pool: &LentPool, limit: usize, f: impl FnOnce() -> R) -> R {
    let limit = limit.max(1);
    match &pool.0 {
        Some(lent) => rspool::install_lent(lent.clone(), || rspool::with_threads(limit, f)),
        None => rspool::with_threads(limit, f),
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
        let mut settings = Settings::default()
            .with_ordering(OrderingMethod::Auto)
            .with_nd_ensemble(true);
        // Amortized across full frequency sweeps: run nested dissection on
        // medium boards too, and disable intra-supernode kernel splitting so
        // tree-parallel factorisations avoid split-update nondeterminism.
        settings.tuning.race.nd_min_n = 2_000;
        settings.tuning.race.nd_min_work = 25_000_000;
        settings.tuning.race.ensemble_min_flops = 500_000_000;
        settings.tuning.kernels.par_gemm = usize::MAX;
        settings.tuning.kernels.par_cdiv = usize::MAX;
        settings.tuning.kernels.fork_min_flops = usize::MAX;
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
        Ok(Self {
            pattern,
            ldlt,
            settings,
        })
    }

    /// The analysed pattern.
    #[must_use]
    pub fn pattern(&self) -> &Arc<SymPattern> {
        &self.pattern
    }

    /// Resident bytes held by this symbolic analysis.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.ldlt
            .memory_plan::<Complex64>(&self.settings, 1)
            .analysis_bytes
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
        if !Arc::ptr_eq(&symbolic.pattern, a.pattern()) && symbolic.pattern != *a.pattern() {
            return Err(SparseError::PatternMismatch);
        }
        let f = Self(symbolic.ldlt.factor(a.csc(), &symbolic.settings)?);
        check::verify(a, |b| f.solve(b, 1))?;
        Ok(f)
    }

    /// Refactors `a` into `self`'s existing workspace and checks the factor
    /// (bit-identical to [`Factorization::new`]).
    ///
    /// # Errors
    /// [`SparseError::PatternMismatch`], [`SparseError::Singular`],
    /// [`SparseError::NumericallyBroken`] or a backend error.
    pub fn refactor(
        &mut self,
        symbolic: &SymbolicAnalysis,
        a: &SymMatrix,
    ) -> Result<(), SparseError> {
        if !Arc::ptr_eq(&symbolic.pattern, a.pattern()) && symbolic.pattern != *a.pattern() {
            return Err(SparseError::PatternMismatch);
        }
        symbolic
            .ldlt
            .refactor(a.csc(), &symbolic.settings, &mut self.0)?;
        check::verify(a, |b| self.solve(b, 1))?;
        Ok(())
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
        Ok(self.0.port_matrix(b.as_rslab())?)
    }
}
