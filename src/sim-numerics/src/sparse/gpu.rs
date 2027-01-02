//! Pure-safe GPU uniform-batch sparse complex-symmetric solver interface over
//! `gpu-cuda` (`cuDSS`), enforcing the exact same `check::verify_with_x`
//! backward-error and reciprocal-condition gate as CPU `rslab`.

use super::{SparseColumns, SparseError, SymMatrix, SymPattern, check};
use crate::Complex64;

pub use gpu_cuda::MemoryEstimate as GpuMemoryEstimate;

/// Returns `true` if a CUDA GPU and NVIDIA `cuDSS` runtime library are present.
#[must_use]
pub fn gpu_available() -> bool {
    gpu_cuda::is_available()
}

/// Returns `true` if the active CUDA device shares physical memory with the CPU
/// (`cudaDevAttrIntegrated != 0`, e.g. Jetson unified memory).
#[must_use]
pub fn gpu_shared_memory() -> bool {
    gpu_cuda::is_shared_memory()
}

/// Returns free CUDA device memory in bytes, if available.
#[must_use]
pub fn gpu_free_memory_bytes() -> Option<u64> {
    gpu_cuda::free_device_memory_bytes()
}

/// CUDA device buffer bytes allocated directly by [`GpuBatchSolver::new`].
#[must_use]
pub fn gpu_device_buffer_bytes(n: usize, nnz: usize, ubatch: usize, max_rhs_chunk: usize) -> u64 {
    gpu_cuda::device_buffer_bytes(n, nnz, ubatch, max_rhs_chunk)
}

/// Peak host-RAM staging buffers held by [`GpuBatchSolver`] and its caller
/// while assembling, factoring, verifying, and solving a `ubatch`-wide batch.
#[must_use]
pub fn gpu_host_buffer_bytes(n: usize, nnz: usize, ubatch: usize, max_rhs_chunk: usize) -> u64 {
    let c64 = size_of::<[f64; 2]>() as u64;
    let (n, nnz, ub, chunk) = (n as u64, nnz as u64, ubatch as u64, max_rhs_chunk as u64);
    // Caller batch SymMatrix values (ub * nnz) + flat upload buffer (ub * nnz)
    let values = ub.saturating_mul(nnz).saturating_mul(2);
    // probe + probe_raw (2 * n) + verify_slots raw_xs & x_slot ((ub + 1) * n)
    let verify = ub.saturating_add(3).saturating_mul(n);
    // rhs_buf (n * chunk) + sol_buf (ub * n * chunk)
    let rhs_sol = ub.saturating_add(1).saturating_mul(n).saturating_mul(chunk);
    values
        .saturating_add(verify)
        .saturating_add(rhs_sol)
        .saturating_mul(c64)
}

/// Uniform-batch GPU sparse complex-symmetric solver for one fixed `SymPattern`.
pub struct GpuBatchSolver {
    inner: gpu_cuda::CudssBatchSolver,
    n: usize,
    nnz: usize,
    max_rhs_chunk: usize,
    probe: Vec<Complex64>,
    probe_raw: Vec<[f64; 2]>,
    rhs_buf: Vec<[f64; 2]>,
    sol_buf: Vec<[f64; 2]>,
}

fn to_raw(v: &[Complex64]) -> Vec<[f64; 2]> {
    v.iter().map(|c| [c.re, c.im]).collect()
}

fn from_raw(v: &[[f64; 2]]) -> Vec<Complex64> {
    v.iter().map(|&[re, im]| Complex64::new(re, im)).collect()
}

/// Accumulates `Z[i, c0 + local] = b_iᵀ * x_col` for one batch slot and chunk.
fn accum_port_chunk(
    b: &SparseColumns,
    x_slot: &[[f64; 2]],
    (c0, m): (usize, usize),
    z: &mut [Complex64],
) {
    let (n, p) = (b.n(), b.ncols());
    for i in 0..p {
        let (rows, vals) = b.column(i);
        for local in 0..m {
            let x_col = &x_slot[local * n..(local + 1) * n];
            let mut sum = Complex64::new(0.0, 0.0);
            for (&r, &v) in rows.iter().zip(vals) {
                let xr = Complex64::new(x_col[r][0], x_col[r][1]);
                sum += v * xr;
            }
            z[i * p + (c0 + local)] = sum;
        }
    }
}

/// Symmetrises `p × p` port matrix `z`.
fn symmetrise(z: &mut [Complex64], p: usize) {
    for i in 0..p {
        for j in (i + 1)..p {
            let avg = (z[i * p + j] + z[j * p + i]) * 0.5;
            z[i * p + j] = avg;
            z[j * p + i] = avg;
        }
    }
}

impl GpuBatchSolver {
    /// Creates a GPU uniform-batch solver for `pattern` (`ubatch` matrices at once,
    /// solving RHS chunks of at most `max_rhs_chunk` columns).
    ///
    /// # Errors
    /// Returns [`SparseError::Backend`] if CUDA/cuDSS is unavailable or fails.
    pub fn new(
        pattern: &SymPattern,
        ubatch: usize,
        max_rhs_chunk: usize,
    ) -> Result<Self, SparseError> {
        let n = pattern.n();
        let nnz = pattern.nnz_lower();
        let inner = gpu_cuda::CudssBatchSolver::new(
            n,
            pattern.col_ptr(),
            pattern.row_idx(),
            ubatch,
            max_rhs_chunk,
        )
        .map_err(|e| SparseError::Backend(e.to_string()))?;
        let probe = check::probe_vec(n);
        let probe_raw = to_raw(&probe);
        Ok(Self {
            inner,
            n,
            nnz,
            max_rhs_chunk,
            probe,
            probe_raw,
            rhs_buf: Vec::new(),
            sol_buf: Vec::new(),
        })
    }

    /// Uniform batch size.
    #[must_use]
    pub fn ubatch(&self) -> usize {
        self.inner.ubatch()
    }

    /// Estimated peak device memory required by cuDSS plus device buffers (bytes).
    #[must_use]
    pub fn device_memory_estimate(&self) -> u64 {
        self.inner.device_memory_estimate()
    }

    /// Full cuDSS memory estimate after analysis, plus caller device buffers.
    #[must_use]
    pub fn memory_estimate(&self) -> GpuMemoryEstimate {
        self.inner.memory_estimate()
    }

    /// Factors `mats` (`1..=ubatch`, padding trailing slots with the last matrix)
    /// and verifies every slot with `check::verify_with_x`. Retries once with full
    /// `FACTORIZATION` if `refactor` fails verification on any slot.
    ///
    /// # Errors
    /// Returns [`SparseError::Backend`] on GPU failure; per-slot verification
    /// results are returned in the vector.
    pub fn factor_and_verify(
        &mut self,
        mats: &[SymMatrix],
        refactor: bool,
    ) -> Result<Vec<Result<(), SparseError>>, SparseError> {
        let k = mats.len();
        let ub = self.ubatch();
        if k == 0 || k > ub {
            return Err(SparseError::Backend("invalid GPU batch length".into()));
        }
        let mut flat = Vec::with_capacity(ub * self.nnz);
        for slot in 0..ub {
            let m = &mats[slot.min(k - 1)];
            flat.extend(m.values().iter().map(|c| [c.re, c.im]));
        }
        self.inner
            .factor_batch(&flat, refactor)
            .map_err(|e| SparseError::Backend(e.to_string()))?;
        let mut statuses = self.verify_slots(mats)?;
        if refactor && statuses.iter().any(Result::is_err) {
            self.inner
                .factor_batch(&flat, false)
                .map_err(|e| SparseError::Backend(e.to_string()))?;
            statuses = self.verify_slots(mats)?;
        }
        Ok(statuses)
    }

    fn verify_slots(
        &mut self,
        mats: &[SymMatrix],
    ) -> Result<Vec<Result<(), SparseError>>, SparseError> {
        let k = mats.len();
        let raw_xs = self
            .inner
            .solve_batch_same_rhs(&self.probe_raw, 1)
            .map_err(|e| SparseError::Backend(e.to_string()))?;
        let mut out = Vec::with_capacity(k);
        let probe = &self.probe;
        let inner = &mut self.inner;
        let n = self.n;
        for (slot, m) in mats.iter().enumerate() {
            let x_slot = from_raw(&raw_xs[slot * n..(slot + 1) * n]);
            let res = check::verify_with_x(m, probe, &x_slot, |rhs| {
                let raw = to_raw(rhs);
                let x = inner
                    .solve_single_slot(slot, &raw)
                    .map_err(|e| SparseError::Backend(e.to_string()))?;
                Ok(from_raw(&x))
            });
            out.push(res);
        }
        Ok(out)
    }

    /// Computes `Z = Bᵀ A_slot⁻¹ B` for every `ok[slot] == true` in `0..ok.len()`.
    ///
    /// # Errors
    /// Returns [`SparseError::Backend`] on GPU solve failure.
    pub fn port_matrices(
        &mut self,
        b: &SparseColumns,
        ok: &[bool],
    ) -> Result<Vec<Option<Vec<Complex64>>>, SparseError> {
        let (k, p) = (ok.len(), b.ncols());
        let mut zs: Vec<Option<Vec<Complex64>>> = ok
            .iter()
            .map(|&good| good.then(|| vec![Complex64::new(0.0, 0.0); p * p]))
            .collect();
        if !ok.iter().any(|&g| g) {
            return Ok(zs);
        }
        let ub = self.inner.ubatch();
        let mut c0 = 0;
        while c0 < p {
            let m = (p - c0).min(self.max_rhs_chunk);
            let rhs_len = self.n * m;
            if self.rhs_buf.len() < rhs_len {
                self.rhs_buf.resize(rhs_len, [0.0; 2]);
            }
            let rhs = &mut self.rhs_buf[..rhs_len];
            rhs.fill([0.0; 2]);
            for local in 0..m {
                let (rows, vals) = b.column(c0 + local);
                let base = local * self.n;
                for (&r, &v) in rows.iter().zip(vals) {
                    rhs[base + r] = [v.re, v.im];
                }
            }
            let sol_len = ub * rhs_len;
            if self.sol_buf.len() < sol_len {
                self.sol_buf.resize(sol_len, [0.0; 2]);
            }
            let raw_xs = &mut self.sol_buf[..sol_len];
            self.inner
                .solve_batch_same_rhs_into(rhs, m, raw_xs)
                .map_err(|e| SparseError::Backend(e.to_string()))?;
            let stride = self.n * m;
            for slot in 0..k {
                if let Some(z) = zs[slot].as_mut() {
                    accum_port_chunk(b, &raw_xs[slot * stride..(slot + 1) * stride], (c0, m), z);
                }
            }
            c0 += m;
        }
        for z in zs.iter_mut().flatten() {
            symmetrise(z, p);
        }
        Ok(zs)
    }

    /// Solves one 1-column system `A_slot x = rhs` on batch index `slot`.
    ///
    /// # Errors
    /// Returns [`SparseError::Backend`] on GPU solve failure.
    pub fn solve_single_slot(
        &mut self,
        slot: usize,
        rhs: &[Complex64],
    ) -> Result<Vec<Complex64>, SparseError> {
        let raw = to_raw(rhs);
        let x = self
            .inner
            .solve_single_slot(slot, &raw)
            .map_err(|e| SparseError::Backend(e.to_string()))?;
        Ok(from_raw(&x))
    }
}
