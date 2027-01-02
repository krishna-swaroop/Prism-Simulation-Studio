//! Concurrent GPU batch work-stealing loop for [`Circuit`].
//!
//! Runs alongside CPU workers on the same frequency queue, claiming `ub`-sized
//! batches while enough work remains so a slower GPU batch never extends the
//! sweep tail. Before using the GPU, its memory footprint is estimated from
//! `point_solver_bytes`, host/device buffer sizes, `gpu_free_memory_bytes`, and
//! cuDSS's `CUDSS_DATA_MEMORY_ESTIMATES` after analysis, and counted against
//! the engine's memory budget (in full on shared-memory devices). Any slot
//! failing backward-error or Schur-complement accuracy checks is returned for
//! transparent CPU retry.

use crate::solve::Circuit;
use crate::woodbury::{DiffBasis, SolvePlan};
use sim_numerics::Complex64;
use sim_numerics::sparse::{
    GpuBatchSolver, GpuMemoryEstimate, SymMatrix, gpu_device_buffer_bytes, gpu_free_memory_bytes,
    gpu_host_buffer_bytes, gpu_shared_memory,
};
use std::sync::atomic::{AtomicUsize, Ordering};

/// `(solved_points, failed_to_retry_on_cpu)` returned by [`Circuit::run_gpu_worker`].
pub(crate) type GpuWorkerOut = (Vec<(usize, Vec<Vec<Complex64>>)>, Vec<(usize, f64)>);

/// Share of free CUDA device memory (`gpu_free_memory_bytes`) usable by the GPU
/// solver, leaving 25 % headroom for the CUDA driver, context, and allocator.
const GPU_FREE_NUM: u64 = 3;
const GPU_FREE_DEN: u64 = 4;

/// Cached GPU batch solver state on a [`Circuit`].
#[derive(Default)]
pub(crate) enum GpuState {
    #[default]
    Uninit,
    Ready(Box<GpuReady>),
    Declined,
}

/// An initialized GPU batch solver with its post-analysis memory footprint.
pub(crate) struct GpuReady {
    solver: GpuBatchSolver,
    footprint: GpuFootprint,
}

impl GpuState {
    /// Resident bytes charged against the engine's memory budget while this
    /// circuit stays alive.
    #[must_use]
    pub(crate) fn resident_budget_bytes(&self) -> u64 {
        match self {
            Self::Ready(r) => r.footprint.resident_budget,
            Self::Uninit | Self::Declined => 0,
        }
    }
}

/// Memory footprint of one GPU uniform-batch worker (bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GpuFootprint {
    /// Peak bytes charged against the engine's memory budget.
    pub(crate) peak_budget: u64,
    /// Resident bytes charged against the engine's memory budget between rounds.
    pub(crate) resident_budget: u64,
    /// Peak CUDA device bytes (cuDSS peak + caller device buffers).
    pub(crate) peak_device: u64,
}

/// Inputs for sizing and checking a GPU batch worker against memory limits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuPlanInput {
    pub(crate) n: usize,
    pub(crate) nnz: usize,
    pub(crate) n_freqs: usize,
    pub(crate) b_cols: usize,
    pub(crate) point_bytes_cpu: u64,
    pub(crate) point_bytes_chunk: u64,
    pub(crate) avail_budget: u64,
    pub(crate) gpu_free_bytes: Option<u64>,
    pub(crate) shared_memory: bool,
}

fn fmt_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// Pre-initialisation memory estimate before any CUDA allocation or cuDSS
/// analysis runs, using `point_bytes_chunk` (from `point_solver_bytes`) per
/// batch slot plus exact caller device and host staging buffer sizes.
pub(crate) fn pre_init_footprint(
    (n, nnz, ub, chunk): (usize, usize, usize, usize),
    point_bytes_chunk: u64,
    shared_memory: bool,
) -> GpuFootprint {
    let dev_bufs = gpu_device_buffer_bytes(n, nnz, ub, chunk);
    let dev_factors = (ub as u64).saturating_mul(point_bytes_chunk);
    let peak_device = dev_bufs.saturating_add(dev_factors);
    let host_bufs = gpu_host_buffer_bytes(n, nnz, ub, chunk);
    let peak_budget = if shared_memory {
        peak_device.saturating_add(host_bufs)
    } else {
        host_bufs
    };
    GpuFootprint {
        peak_budget,
        resident_budget: peak_budget,
        peak_device,
    }
}

/// Post-analysis memory footprint combining cuDSS's `CUDSS_DATA_MEMORY_ESTIMATES`
/// with caller-owned device buffers and host staging buffers. Falls back to
/// `ub * point_bytes_chunk` for cuDSS device memory if cuDSS returned zero.
pub(crate) fn post_analysis_footprint(
    est: GpuMemoryEstimate,
    (n, nnz, ub, chunk): (usize, usize, usize, usize),
    point_bytes_chunk: u64,
    shared_memory: bool,
) -> GpuFootprint {
    let reported_peak = est.device_peak.max(est.device_permanent);
    let cudss_dev_peak = if reported_peak > 0 {
        reported_peak
    } else {
        (ub as u64).saturating_mul(point_bytes_chunk)
    };
    let cudss_dev_perm = if est.device_permanent > 0 {
        est.device_permanent
    } else {
        cudss_dev_peak
    };
    let peak_device = cudss_dev_peak.saturating_add(est.device_buffers);
    let res_device = cudss_dev_perm.saturating_add(est.device_buffers);
    let host_bufs = gpu_host_buffer_bytes(n, nnz, ub, chunk);
    let peak_host = est.total_host_bytes().saturating_add(host_bufs);
    let res_host = est.host_permanent.saturating_add(host_bufs);
    let peak_budget = if shared_memory {
        peak_device.saturating_add(peak_host)
    } else {
        peak_host
    };
    let resident_budget = if shared_memory {
        res_device.saturating_add(res_host)
    } else {
        res_host
    };
    GpuFootprint {
        peak_budget,
        resident_budget,
        peak_device,
    }
}

fn usable_device_limit(gpu_free_bytes: Option<u64>) -> Option<u64> {
    gpu_free_bytes.map(|free| free.saturating_mul(GPU_FREE_NUM) / GPU_FREE_DEN)
}

/// Checks whether `fp` fits within the budget remaining alongside at least one
/// CPU worker (`gpu_budget_room`) and usable free GPU memory (`device_limit`).
pub(crate) fn fits_limits(
    fp: GpuFootprint,
    gpu_budget_room: u64,
    device_limit: Option<u64>,
) -> Result<(), String> {
    if fp.peak_budget > gpu_budget_room {
        return Err(format!(
            "needs {} against {} available in memory budget",
            fmt_gib(fp.peak_budget),
            fmt_gib(gpu_budget_room)
        ));
    }
    if let Some(lim) = device_limit
        && fp.peak_device > lim
    {
        return Err(format!(
            "needs {} device memory against {} usable free GPU memory",
            fmt_gib(fp.peak_device),
            fmt_gib(lim)
        ));
    }
    Ok(())
}

/// Picks the largest uniform batch size `ub` (down to 1) whose pre-init
/// memory footprint fits both the memory budget and usable free GPU memory.
pub(crate) fn choose_gpu_batch(inp: &GpuPlanInput) -> Result<(usize, usize, GpuFootprint), String> {
    let chunk = inp.b_cols.clamp(1, 32);
    let max_ub = (if inp.n < 300_000 { 8 } else { 4 })
        .min(inp.n_freqs / 2)
        .max(1);
    let gpu_budget_room = inp.avail_budget.saturating_sub(inp.point_bytes_cpu);
    let device_limit = usable_device_limit(inp.gpu_free_bytes);
    let mut last_err = String::new();
    for ub in (1..=max_ub).rev() {
        let fp = pre_init_footprint(
            (inp.n, inp.nnz, ub, chunk),
            inp.point_bytes_chunk,
            inp.shared_memory,
        );
        match fits_limits(fp, gpu_budget_room, device_limit) {
            Ok(()) => return Ok((ub, chunk, fp)),
            Err(why) => last_err = why,
        }
    }
    Err(last_err)
}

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
    /// Whether a GPU worker should participate alongside CPU workers for this
    /// circuit and frequency count. Skips small matrices (`n < 250_000`), short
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

    /// Estimates, initializes (if needed), and verifies the GPU batch solver
    /// against `avail_budget` and free GPU memory before spawning sweep
    /// workers. Returns `Some(peak_budget_bytes)` to subtract from the CPU
    /// sweep budget when the GPU will run, or `None` to run CPU-only (emitting
    /// a warning when the GPU was eligible but did not fit or failed to init).
    pub(crate) fn prepare_gpu(
        &self,
        plan: &SolvePlan,
        n_freqs: usize,
        (avail_budget, point_bytes_cpu): (u64, u64),
        warnings: &mut Vec<String>,
    ) -> Option<u64> {
        if !self.gpu_eligible(plan, n_freqs) {
            return None;
        }
        let diff = plan.bare_diff.as_ref()?;
        let mut guard = self
            .gpu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let gpu_budget_room = avail_budget.saturating_sub(point_bytes_cpu);
        match &*guard {
            GpuState::Declined => return None,
            GpuState::Ready(ready) => {
                if let Err(why) = fits_limits(ready.footprint, gpu_budget_room, None) {
                    *guard = GpuState::Declined;
                    warnings.push(format!("sweep: GPU skipped ({why}); using CPU"));
                    return None;
                }
                return Some(ready.footprint.peak_budget);
            }
            GpuState::Uninit => {}
        }
        self.init_gpu_slot(
            &mut guard,
            (n_freqs, diff.b_diff.ncols()),
            (avail_budget, point_bytes_cpu),
            warnings,
        )
    }

    fn init_gpu_slot(
        &self,
        slot: &mut GpuState,
        (n_freqs, b_cols): (usize, usize),
        (avail_budget, point_bytes_cpu): (u64, u64),
        warnings: &mut Vec<String>,
    ) -> Option<u64> {
        let pat = self.on.sym.pattern();
        let (n, nnz) = (pat.n(), pat.nnz_lower());
        let chunk_guess = b_cols.clamp(1, 32);
        let point_bytes_chunk = self.point_bytes_for(chunk_guess);
        let free_before = gpu_free_memory_bytes();
        let shared = gpu_shared_memory();
        let inp = GpuPlanInput {
            n,
            nnz,
            n_freqs,
            b_cols,
            point_bytes_cpu,
            point_bytes_chunk,
            avail_budget,
            gpu_free_bytes: free_before,
            shared_memory: shared,
        };
        let (ub, chunk, _) = match choose_gpu_batch(&inp) {
            Ok(chosen) => chosen,
            Err(why) => {
                *slot = GpuState::Declined;
                warnings.push(format!("sweep: GPU skipped ({why}); using CPU"));
                return None;
            }
        };
        let solver = match GpuBatchSolver::new(pat, ub, chunk) {
            Ok(s) => s,
            Err(e) => {
                *slot = GpuState::Declined;
                warnings.push(format!("sweep: GPU initialisation failed ({e}); using CPU"));
                return None;
            }
        };
        let fp = post_analysis_footprint(
            solver.memory_estimate(),
            (n, nnz, ub, chunk),
            point_bytes_chunk,
            shared,
        );
        let gpu_budget_room = avail_budget.saturating_sub(point_bytes_cpu);
        if let Err(why) = fits_limits(fp, gpu_budget_room, usable_device_limit(free_before)) {
            drop(solver);
            *slot = GpuState::Declined;
            warnings.push(format!(
                "sweep: GPU skipped after cuDSS analysis ({why}); using CPU"
            ));
            return None;
        }
        *slot = GpuState::Ready(Box::new(GpuReady {
            solver,
            footprint: fp,
        }));
        Some(fp.peak_budget)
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
        let GpuState::Ready(ready) = &mut *guard else {
            return Ok((Vec::new(), Vec::new()));
        };
        let solver = &mut ready.solver;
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

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn sample_input(avail_budget: u64, gpu_free: Option<u64>, shared: bool) -> GpuPlanInput {
        GpuPlanInput {
            n: 300_000,
            nnz: 3_000_000,
            n_freqs: 100,
            b_cols: 32,
            point_bytes_cpu: 512 << 20,
            point_bytes_chunk: 512 << 20,
            avail_budget,
            gpu_free_bytes: gpu_free,
            shared_memory: shared,
        }
    }

    #[test]
    fn shared_memory_counts_full_gpu_footprint_against_budget() {
        let shared = pre_init_footprint((300_000, 3_000_000, 4, 32), 512 << 20, true);
        let discrete = pre_init_footprint((300_000, 3_000_000, 4, 32), 512 << 20, false);
        assert_eq!(
            shared.peak_budget,
            discrete.peak_budget + shared.peak_device
        );
        assert!(shared.peak_budget > 3 * GIB);
    }

    #[test]
    fn shared_memory_rejects_gpu_when_budget_cannot_fit_even_ub1() {
        // 1.5 GiB available, 0.5 GiB reserved for CPU worker -> 1.0 GiB room,
        // while ub=1 on shared memory needs > 1.2 GiB.
        let inp = sample_input(1536 << 20, Some(64 * GIB), true);
        let err = choose_gpu_batch(&inp).unwrap_err();
        assert!(err.contains("memory budget"), "unexpected error: {err}");
    }

    #[test]
    fn shared_memory_shrinks_ub_to_fit_budget() {
        // 3 GiB available (2.5 GiB room for GPU): ub=4 won't fit, ub=1 or 2 will.
        let inp = sample_input(3 * GIB, Some(64 * GIB), true);
        let (ub, chunk, fp) = choose_gpu_batch(&inp).expect("should fit smaller ub");
        assert!(ub < 4, "expected ub < 4, got {ub}");
        assert_eq!(chunk, 32);
        assert!(fp.peak_budget <= inp.avail_budget - inp.point_bytes_cpu);
    }

    #[test]
    fn discrete_gpu_rejects_when_vram_too_small_despite_large_host_budget() {
        let inp = sample_input(64 * GIB, Some(GIB), false);
        let err = choose_gpu_batch(&inp).unwrap_err();
        assert!(err.contains("free GPU memory"), "unexpected error: {err}");
    }

    #[test]
    fn post_analysis_uses_cudss_peak_and_rejects_over_budget() {
        let est = GpuMemoryEstimate {
            device_permanent: 2 * GIB,
            device_peak: 4 * GIB,
            host_permanent: 128 << 20,
            host_peak: 256 << 20,
            device_buffers: 512 << 20,
        };
        let fp = post_analysis_footprint(est, (300_000, 3_000_000, 2, 32), 512 << 20, true);
        assert!(fp.peak_device == 4 * GIB + (512 << 20));
        assert!(fp.peak_budget > fp.peak_device);
        assert!(fp.resident_budget < fp.peak_budget);
        let err = fits_limits(fp, 4 * GIB, Some(32 * GIB)).unwrap_err();
        assert!(err.contains("memory budget"), "unexpected error: {err}");
    }

    #[test]
    fn post_analysis_falls_back_to_point_bytes_when_cudss_reports_zero() {
        let est = GpuMemoryEstimate {
            device_buffers: 256 << 20,
            ..GpuMemoryEstimate::default()
        };
        let fp = post_analysis_footprint(est, (300_000, 3_000_000, 2, 16), 400 << 20, true);
        assert_eq!(fp.peak_device, (2 * 400 + 256) << 20);
    }
}
