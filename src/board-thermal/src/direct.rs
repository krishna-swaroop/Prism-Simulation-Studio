//! The direct solver of the thermal systems: rslab's symmetric `LDLᵀ`.
//!
//! Systems whose entries are in the same places are ordered and analysed
//! once, by nested dissection: on a board's layered mesh it leaves a third
//! less in the factor than approximate minimum fill.
//!
//! It runs on a pool of threads of its own. The updates inside a block of
//! the factor stay on one thread: split up, their last digits change with
//! the thread count and from run to run. The solves have no such effect.

use crate::error::ThermalError;
use dc_grid::network::System;
use rslab::rspool::{Workers, install};
use rslab::{CscMatrix, LdltSolver, LdltSymbolic, OrderingMethod, RslabError, Settings};
use std::sync::{Arc, LazyLock};

/// `None`: the system gave no threads, and the caller's own does the work.
static POOL: LazyLock<Option<Arc<Workers>>> = LazyLock::new(|| {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    Workers::new(threads).ok().map(Arc::new)
});

fn on_pool<R>(f: impl FnOnce() -> R) -> R {
    match &*POOL {
        Some(pool) => install(pool.clone(), f),
        None => f(),
    }
}

fn failed(error: RslabError) -> ThermalError {
    ThermalError::Factor(error.to_string())
}

/// The lower triangle of `system`, whose entries are sorted by column, then
/// row. A system is written negated: this is the positive definite matrix.
fn matrix(system: &System) -> CscMatrix<f64> {
    let lower = || system.entries.iter().filter(|e| e.0 >= e.1);
    let mut col_ptr = vec![0; system.size + 1];
    for &(_, column, _) in lower() {
        col_ptr[column + 1] += 1;
    }
    for j in 0..system.size {
        col_ptr[j + 1] += col_ptr[j];
    }
    CscMatrix {
        n: system.size,
        col_ptr,
        row_idx: lower().map(|e| e.0).collect(),
        values: lower().map(|e| -e.2).collect(),
    }
}

/// Where a symmetric system's entries are, and what follows from that alone.
pub struct Places {
    ldlt: LdltSymbolic,
    settings: Settings,
}

impl Places {
    /// Analyses where `system` has its entries.
    ///
    /// # Errors
    /// [`ThermalError::Factor`].
    pub fn new(system: &System) -> Result<Self, ThermalError> {
        let mut settings = Settings::default().with_ordering(OrderingMethod::MetisND);
        let kernels = &mut settings.tuning.kernels;
        (kernels.par_gemm, kernels.par_cdiv) = (usize::MAX, usize::MAX);
        kernels.fork_min_flops = usize::MAX;
        let ldlt = on_pool(|| LdltSymbolic::analyze(&matrix(system), &settings));
        Ok(Self {
            ldlt: ldlt.map_err(failed)?,
            settings,
        })
    }

    /// Numbers in one factor.
    #[must_use]
    pub fn values(&self) -> usize {
        self.ldlt.symbolic_factor_nnz()
    }

    /// Factors `system`, whose entries are where the analysed one has them.
    ///
    /// # Errors
    /// [`ThermalError::Factor`].
    pub fn factor(&self, system: &System) -> Result<Factor, ThermalError> {
        let made = on_pool(|| self.ldlt.factor(&matrix(system), &self.settings));
        made.map(Factor).map_err(failed)
    }
}

/// A factored system.
pub struct Factor(LdltSolver<f64>);

impl Factor {
    /// Solves for one or more right-hand sides, one after the other in
    /// `rhs`, negated as [`System`] writes them.
    ///
    /// # Errors
    /// [`ThermalError::Factor`] when `rhs` is not of whole columns.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, ThermalError> {
        let columns = rhs.len() / self.0.n().max(1);
        let mut x = on_pool(|| self.0.solve_many(rhs, columns)).map_err(failed)?;
        x.iter_mut().for_each(|x| *x = -*x);
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::Network;

    /// A plate of `side × side` nodes tied at one corner, a watt in each.
    fn plate(side: usize) -> System {
        let mut net = Network::new(side * side);
        for x in 0..side {
            for y in 0..side {
                let at = x * side + y;
                if x + 1 < side {
                    net.link(at, at + side, 2.0 + (at % 5) as f64);
                }
                if y + 1 < side {
                    net.link(at, at + 1, 1.0 + (at % 3) as f64);
                }
            }
        }
        net.tie(0, 0.5, 20.0);
        net.system(&[], &vec![1.0; side * side])
    }

    #[test]
    fn solves_blocks_and_repeats_to_the_bit() {
        let system = plate(120);
        let solve = || {
            let factor = Places::new(&system).and_then(|p| p.factor(&system));
            let both = [system.rhs.clone(), vec![-2.0; system.size]].concat();
            factor.and_then(|f| f.solve(&both)).unwrap_or_default()
        };
        let x = solve();
        assert_eq!(x.len(), 2 * system.size);
        for (t, rhs) in x
            .chunks(system.size)
            .zip([&system.rhs, &vec![-2.0; system.size]])
        {
            let mut left = rhs.clone();
            for &(row, column, value) in &system.entries {
                left[row] -= value * t[column];
            }
            let worst = left.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(worst < 1e-7, "{worst:e}");
        }
        assert_eq!(solve(), x);
    }
}
