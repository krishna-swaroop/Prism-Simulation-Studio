//! Symbolic analysis once per pattern, then one numeric factorisation per
//! matrix and its solves.

use std::sync::Arc;

use rslab::{
    CscMatrix, GeneralCsc, LdltSolver, LdltSymbolic, LuSolver, OrderingMethod, ScalingStrategy,
    Settings, rspool,
};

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
        // medium boards too, while leaving rslab's parallel supernode kernels
        // enabled so memory-limited large boards utilize inner threads on big fronts.
        settings.tuning.race.nd_min_n = 2_000;
        settings.tuning.race.nd_min_work = 25_000_000;
        settings.tuning.race.ensemble_min_flops = 500_000_000;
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

    /// Estimated peak solver bytes held by one sweep worker beside `SymMatrix`:
    /// `rslab` factor peak, kept worker buffers, single-column verify/probe
    /// scratch, and a bounded open-port refinement buffer, plus 25% allocator
    /// and multi-thread headroom.
    #[must_use]
    pub fn point_solver_bytes(&self, open_ncols: usize) -> u64 {
        let plan1 = self.ldlt.memory_plan::<Complex64>(&self.settings, 1);
        let n = self.pattern.n() as u64;
        let verify_scratch = n * (5 * size_of::<Complex64>() as u64 + 2 * size_of::<f64>() as u64);
        let ref_cols = open_ncols.clamp(1, 16);
        let plan_ref = self.ldlt.memory_plan::<Complex64>(&self.settings, ref_cols);
        let core = plan1
            .factor_peak_bytes
            .max(plan1.factor_bytes + plan1.kept_bytes + plan1.solve_bytes + verify_scratch)
            .max(plan_ref.factor_bytes + plan_ref.solve_bytes);
        core.saturating_mul(5) / 4
    }
}

/// Expands symmetric lower-triangle `a` to a full `GeneralCsc` for rare-case
/// unsymmetric threshold-pivoting fallback when supernode-bounded Bunch–Kaufman
/// trips `NumericallyBroken`.
fn to_general_csc(a: &SymMatrix) -> GeneralCsc<Complex64> {
    let n = a.n();
    let p = a.pattern();
    let (cp, ri, vals) = (p.col_ptr(), p.row_idx(), a.values());
    let mut counts = vec![0usize; n];
    for j in 0..n {
        for &i in &ri[cp[j]..cp[j + 1]] {
            counts[j] += 1;
            if i != j {
                counts[i] += 1;
            }
        }
    }
    let mut col_ptr = Vec::with_capacity(n + 1);
    col_ptr.push(0);
    let mut total = 0usize;
    for &c in &counts {
        total += c;
        col_ptr.push(total);
    }
    let mut next = col_ptr[..n].to_vec();
    let mut row_idx = vec![0usize; total];
    let mut values = vec![Complex64::new(0.0, 0.0); total];
    // Push upper entries (i < j) first so each column ends up sorted by row.
    for j in 0..n {
        for slot in cp[j]..cp[j + 1] {
            let i = ri[slot];
            if i != j {
                let pos = next[i];
                next[i] += 1;
                row_idx[pos] = j;
                values[pos] = vals[slot];
            }
        }
    }
    for j in 0..n {
        for slot in cp[j]..cp[j + 1] {
            let pos = next[j];
            next[j] += 1;
            row_idx[pos] = ri[slot];
            values[pos] = vals[slot];
        }
    }
    GeneralCsc {
        n,
        col_ptr,
        row_idx,
        values,
    }
}

/// Factors `a` with full threshold-pivoting LU as a rare fallback after LDLT
/// trips `NumericallyBroken`, enforcing the exact same `check::verify` gate.
/// Retains default `OnePassInfNorm` scaling so row and column scales stay
/// identical on the expanded symmetric matrix.
fn factor_lu_fallback(a: &SymMatrix, base: &Settings) -> Result<LuSolver<Complex64>, SparseError> {
    let full = to_general_csc(a);
    let opts = base
        .clone()
        .with_pivot_threshold(1.0)
        .with_delayed_pivots(true);
    let lu = LuSolver::factor(&full, &opts)?;
    check::verify(a, |b| Ok(lu.solve_many(b, 1)?))?;
    Ok(lu)
}

enum FactorInner {
    Ldlt(Box<LdltSolver<Complex64>>),
    Lu(Box<LuSolver<Complex64>>),
}

/// The factor of one matrix.
pub struct Factorization(FactorInner);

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
        let f = Self(FactorInner::Ldlt(Box::new(
            symbolic.ldlt.factor(a.csc(), &symbolic.settings)?,
        )));
        match check::verify(a, |b| f.solve(b, 1)) {
            Ok(()) => Ok(f),
            Err(SparseError::NumericallyBroken { .. }) => Self::recover(symbolic, a),
            Err(e) => Err(e),
        }
    }

    /// Rare-case recovery on `NumericallyBroken`: retry `LdltSolver` with
    /// stronger symmetric equilibration (iterated Knight–Ruiz `InfNorm`, then
    /// `Mc64Symmetric`), and finally fall back to unsymmetric threshold-pivoting
    /// LU (`pivot_threshold = 1.0` + `delayed_pivots`), always enforcing the
    /// exact same `check::verify` gate.
    fn recover(symbolic: &SymbolicAnalysis, a: &SymMatrix) -> Result<Self, SparseError> {
        for strategy in [ScalingStrategy::InfNorm, ScalingStrategy::Mc64Symmetric] {
            let opts = symbolic.settings.clone().with_scaling(strategy);
            if let Ok(ldlt) = symbolic.ldlt.factor(a.csc(), &opts) {
                let f = Self(FactorInner::Ldlt(Box::new(ldlt)));
                if check::verify(a, |b| f.solve(b, 1)).is_ok() {
                    return Ok(f);
                }
            }
        }
        Ok(Self(FactorInner::Lu(Box::new(factor_lu_fallback(
            a,
            &symbolic.settings,
        )?))))
    }

    /// Refactors `a` into `self`'s existing workspace and checks the factor
    /// (equal to [`Factorization::new`] up to rounding).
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
        match &mut self.0 {
            FactorInner::Ldlt(ldlt) => {
                symbolic.ldlt.refactor(a.csc(), &symbolic.settings, ldlt)?;
                match check::verify(a, |b| self.solve(b, 1)) {
                    Ok(()) => Ok(()),
                    Err(SparseError::NumericallyBroken { .. }) => {
                        *self = Self::recover(symbolic, a)?;
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            FactorInner::Lu(_) => {
                *self = Self::new(symbolic, a)?;
                Ok(())
            }
        }
    }

    /// Solves `A X = B`; `b` and the result are column-major `n × ncols`.
    ///
    /// # Errors
    /// [`SparseError::Dimension`] or a backend error.
    pub fn solve(&self, b: &[Complex64], ncols: usize) -> Result<Vec<Complex64>, SparseError> {
        match &self.0 {
            FactorInner::Ldlt(ldlt) => {
                check_len(b.len(), ldlt.n() * ncols)?;
                Ok(ldlt.solve_many(b, ncols)?)
            }
            FactorInner::Lu(lu) => {
                check_len(b.len(), lu.n() * ncols)?;
                Ok(lu.solve_many(b, ncols)?)
            }
        }
    }

    /// `Bᵀ A⁻¹ B` (`p × p`, symmetric) for sparse `B` (port excitations):
    /// `Wᵀ D⁻¹ W` with `W` the forward elimination of `B`, which visits only
    /// the part of the factor `B`'s nonzeros reach. No solution is formed.
    ///
    /// # Errors
    /// As [`Factorization::solve`].
    pub fn port_matrix(&self, b: &SparseColumns) -> Result<Vec<Complex64>, SparseError> {
        match &self.0 {
            FactorInner::Ldlt(ldlt) => {
                check_len(b.n(), ldlt.n())?;
                Ok(ldlt.port_matrix(b.as_rslab())?)
            }
            FactorInner::Lu(lu) => {
                check_len(b.n(), lu.n())?;
                let dense = b.to_dense();
                let x = lu.solve_many(&dense, b.ncols())?;
                Ok(b.transpose_times(&x, b.ncols()))
            }
        }
    }
}
