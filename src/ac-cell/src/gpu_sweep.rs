//! Concurrent GPU batch work-stealing loop for [`Circuit`].
//!
//! Runs alongside CPU workers on the same frequency queue, claiming `ub`-sized
//! batches while enough work remains so a slower GPU batch never extends the
//! sweep tail. Any slot failing backward-error or Schur-complement accuracy
//! checks is returned for transparent CPU retry.

use crate::solve::Circuit;
use crate::woodbury::{DiffBasis, SolvePlan};
use sim_numerics::Complex64;
use sim_numerics::sparse::{GpuBatchSolver, SymMatrix};
use std::sync::atomic::{AtomicUsize, Ordering};

/// `(solved_points, failed_to_retry_on_cpu)` returned by [`Circuit::run_gpu_worker`].
pub(crate) type GpuWorkerOut = (Vec<(usize, Vec<Vec<Complex64>>)>, Vec<(usize, f64)>);

/// Atomically claims `ub` contiguous items from `next` when at least `2 * ub`
/// items remain in `total`, leaving the tail for CPU workers so a slower GPU
/// batch never extends total sweep latency.
fn claim_gpu_batch(next: &AtomicUsize, total: usize, ub: usize) -> Option<usize> {
    let mut cur = next.load(Ordering::Relaxed);
    loop {
        if total.saturating_sub(cur) < ub.saturating_mul(2) {
            return None;
        }
        match next.compare_exchange_weak(cur, cur + ub, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(cur),
            Err(observed) => cur = observed,
        }
    }
}

impl Circuit<'_> {
    /// Chooses GPU uniform batch size and RHS chunk size for this circuit.
    fn gpu_batch_shape(&self, n_freqs: usize, b_cols: usize) -> (usize, usize) {
        let n = self.unknowns();
        let max_ub = if n < 300_000 { 8 } else { 4 };
        let chunk = b_cols.clamp(1, 32);
        let est_slot = (self.point_bytes_for(chunk) as usize).max(64 << 20);
        let mem_cap = sim_numerics::sparse::gpu_free_memory_bytes()
            .map_or(max_ub, |free| ((free / 3) as usize / est_slot).max(1));
        (n_freqs.min(max_ub).min(mem_cap).max(1), chunk)
    }

    /// Whether a GPU worker should participate alongside CPU workers for this
    /// circuit and frequency count. Skips small matrices (`n < 100k`), short
    /// adaptive tails (`< 12` points), and high-port-count systems (`> 64`
    /// differential RHS columns) where sparse-reach CPU `port_matrix` beats
    /// dense GPU RHS solves.
    pub(crate) fn gpu_eligible(&self, plan: &SolvePlan, n_freqs: usize) -> bool {
        const GPU_MIN_UNKNOWNS: usize = 250_000;
        const GPU_MIN_FREQS: usize = 12;
        const GPU_MAX_RHS_COLS: usize = 64;
        let Some(diff) = plan.bare_diff.as_ref() else {
            return false;
        };
        sim_numerics::sparse::gpu_available()
            && self.unknowns() >= GPU_MIN_UNKNOWNS
            && n_freqs >= GPU_MIN_FREQS
            && diff.b_diff.ncols() <= GPU_MAX_RHS_COLS
    }

    /// Evaluates every set in `sets` at `f` from a GPU-solved bare differential
    /// matrix `z_tilde`, returning `None` if any set requires CPU fallback.
    fn eval_sets_from_diff(
        &self,
        f: f64,
        sets: &[crate::components::Loads],
        diff: &DiffBasis,
        z_tilde: &[Complex64],
        direct_err: f64,
    ) -> Option<Vec<Vec<Complex64>>> {
        let series_open: Vec<Complex64> =
            sets[0].open().iter().map(|&k| self.series(k, f)).collect();
        let mut out = Vec::with_capacity(sets.len());
        for l in sets {
            let act = self.active_stamped(f, l, &diff.stamped)?;
            out.push(diff.bare_attach(z_tilde, direct_err, &act, &series_open)?);
        }
        Some(out)
    }

    /// Runs a GPU work-stealing loop concurrently with CPU workers, claiming
    /// full `ub`-sized batches from `next` while at least `2 * ub` frequencies
    /// remain so the GPU never extends the sweep tail past CPU workers.
    pub(crate) fn run_gpu_worker(
        &self,
        freqs: &[(usize, f64)],
        next: &AtomicUsize,
        sets: &[crate::components::Loads],
        plan: &SolvePlan,
        tick: &(dyn Fn(f64, bool) -> Result<(), String> + Sync),
    ) -> Result<GpuWorkerOut, String> {
        let Some(diff) = plan.bare_diff.as_ref() else {
            return Ok((Vec::new(), Vec::new()));
        };
        let mut guard = self
            .gpu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = guard.get_or_insert_with(|| {
            let (ub, chunk) = self.gpu_batch_shape(freqs.len(), diff.b_diff.ncols());
            GpuBatchSolver::new(self.on.sym.pattern(), ub, chunk).ok()
        });
        let Some(solver) = slot.as_mut() else {
            return Ok((Vec::new(), Vec::new()));
        };
        let ub = solver.ubatch();
        let mut solved = Vec::new();
        let mut retry = Vec::new();
        while let Some(start) = claim_gpu_batch(next, freqs.len(), ub) {
            let slice = &freqs[start..start + ub];
            let chunk_f: Vec<f64> = slice.iter().map(|&(_, f)| f).collect();
            let batch_res = self.run_gpu_chunk(solver, &chunk_f, sets, diff);
            match batch_res {
                Some(items) => {
                    for (&(orig_idx, f), item) in slice.iter().zip(items) {
                        if let Some(z) = item {
                            tick(f, false)?;
                            tick(f, true)?;
                            solved.push((orig_idx, z));
                        } else {
                            retry.push((orig_idx, f));
                        }
                    }
                }
                None => retry.extend_from_slice(slice),
            }
        }
        Ok((solved, retry))
    }

    fn run_gpu_chunk(
        &self,
        solver: &mut GpuBatchSolver,
        chunk_f: &[f64],
        sets: &[crate::components::Loads],
        diff: &DiffBasis,
    ) -> Option<Vec<Option<Vec<Vec<Complex64>>>>> {
        let mats: Vec<SymMatrix> = chunk_f
            .iter()
            .map(|&f| self.assemble(f))
            .collect::<Result<_, _>>()
            .ok()?;
        let statuses = solver.factor_and_verify(&mats, true).ok()?;
        let ok: Vec<bool> = statuses.iter().map(Result::is_ok).collect();
        let z_tildes = solver.port_matrices(&diff.b_diff, &ok).ok()?;
        let mut out = Vec::with_capacity(chunk_f.len());
        for (s, (&f, z_opt)) in chunk_f.iter().zip(z_tildes).enumerate() {
            let Some(z_tilde) = z_opt else {
                out.push(None);
                continue;
            };
            let direct_err =
                crate::refine::check_direct_diff(&z_tilde, &mats[s], &diff.b_diff, |rhs| {
                    solver.solve_single_slot(s, rhs)
                })
                .ok()
                .flatten();
            let sets_z =
                direct_err.and_then(|err| self.eval_sets_from_diff(f, sets, diff, &z_tilde, err));
            out.push(sets_z);
        }
        Some(out)
    }
}
