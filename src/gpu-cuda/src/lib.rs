//! Runtime-loaded native CUDA `cuDSS` complex-symmetric sparse direct solver.
//!
//! This crate isolates all `unsafe` FFI for NVIDIA CUDA Runtime and cuDSS behind
//! a safe Rust interface per `docs/design/unsafe-boundary.html` and `sim-adr-0028`.
//! On non-Linux platforms, or when CUDA/cuDSS is unavailable at run time, every
//! entry point cleanly reports unavailability so callers fall back to CPU.

#[cfg(target_os = "linux")]
mod ffi;
#[cfg(target_os = "linux")]
mod solver;

#[cfg(target_os = "linux")]
pub use solver::{CudssBatchSolver, GpuError};

/// Memory footprint reported by NVIDIA `cuDSS` (`CUDSS_DATA_MEMORY_ESTIMATES`)
/// after `CUDSS_PHASE_ANALYSIS`, together with caller-owned CUDA device buffers.
///
/// Per NVIDIA cuDSS documentation for `CUDSS_DATA_MEMORY_ESTIMATES` (`int64_t[16]`):
/// `[0]` permanent device memory, `[1]` peak device memory,
/// `[2]` permanent host memory, `[3]` peak host memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryEstimate {
    /// Permanent device memory reported by cuDSS (`estimates[0]`, bytes).
    pub device_permanent: u64,
    /// Peak device memory reported by cuDSS (`estimates[1]`, bytes).
    pub device_peak: u64,
    /// Permanent host memory reported by cuDSS (`estimates[2]`, bytes).
    pub host_permanent: u64,
    /// Peak host memory reported by cuDSS (`estimates[3]`, bytes).
    pub host_peak: u64,
    /// Caller-owned CUDA device buffers allocated by `CudssBatchSolver` (bytes).
    pub device_buffers: u64,
}

impl MemoryEstimate {
    /// Peak device memory needed by cuDSS plus caller-owned device buffers.
    #[must_use]
    pub fn total_device_bytes(self) -> u64 {
        self.device_peak
            .max(self.device_permanent)
            .saturating_add(self.device_buffers)
    }

    /// Permanent device memory held while the solver stays alive.
    #[must_use]
    pub fn resident_device_bytes(self) -> u64 {
        self.device_permanent.saturating_add(self.device_buffers)
    }

    /// Peak host memory reported by cuDSS.
    #[must_use]
    pub fn total_host_bytes(self) -> u64 {
        self.host_peak.max(self.host_permanent)
    }
}

/// Total CUDA device buffer bytes allocated directly by `CudssBatchSolver::new`
/// (`d_ptr`, `d_col`, `d_val`, `d_rhs`, `d_sol`, `d_rhs1`, `d_sol1`).
#[must_use]
pub fn device_buffer_bytes(n: usize, nnz: usize, ubatch: usize, max_rhs_chunk: usize) -> u64 {
    let i32_sz = size_of::<i32>() as u64;
    let c64_sz = size_of::<[f64; 2]>() as u64;
    let alloc = |b: u64| b.max(16);
    let (n, nnz, ub, chunk) = (n as u64, nnz as u64, ubatch as u64, max_rhs_chunk as u64);
    let d_ptr = alloc(n.saturating_add(1).saturating_mul(i32_sz));
    let d_col = alloc(nnz.saturating_mul(i32_sz));
    let d_val = alloc(ub.saturating_mul(nnz).saturating_mul(c64_sz));
    let d_rhs = alloc(
        ub.saturating_mul(n)
            .saturating_mul(chunk)
            .saturating_mul(c64_sz),
    );
    let d_rhs1 = alloc(n.saturating_mul(c64_sz));
    d_ptr
        .saturating_add(d_col)
        .saturating_add(d_val)
        .saturating_add(d_rhs.saturating_mul(2))
        .saturating_add(d_rhs1.saturating_mul(2))
}

#[cfg(not(target_os = "linux"))]
mod stub {
    /// Error returned by the CUDA cuDSS solver backend.
    #[derive(Clone, Debug)]
    pub struct GpuError(pub String);

    impl std::fmt::Display for GpuError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for GpuError {}

    /// Stub solver on non-Linux hosts where CUDA cuDSS is unavailable.
    pub struct CudssBatchSolver;

    impl CudssBatchSolver {
        /// Always returns an error on non-Linux hosts.
        ///
        /// # Errors
        /// Always returns [`GpuError`].
        pub fn new(
            _n: usize,
            _col_ptr: &[usize],
            _row_idx: &[usize],
            _ubatch: usize,
            _max_rhs_chunk: usize,
        ) -> Result<Self, GpuError> {
            Err(GpuError("CUDA cuDSS is only supported on Linux".into()))
        }

        /// Returns the uniform batch size.
        #[must_use]
        pub fn ubatch(&self) -> usize {
            0
        }

        /// Always returns an error on non-Linux hosts.
        ///
        /// # Errors
        /// Always returns [`GpuError`].
        pub fn factor_batch(
            &mut self,
            _values: &[[f64; 2]],
            _refactor: bool,
        ) -> Result<(), GpuError> {
            Err(GpuError("CUDA cuDSS is only supported on Linux".into()))
        }

        /// Always returns an error on non-Linux hosts.
        ///
        /// # Errors
        /// Always returns [`GpuError`].
        pub fn solve_batch_same_rhs_into(
            &mut self,
            _rhs_cols: &[[f64; 2]],
            _ncols: usize,
            _out: &mut [[f64; 2]],
        ) -> Result<(), GpuError> {
            Err(GpuError("CUDA cuDSS is only supported on Linux".into()))
        }

        /// Always returns an error on non-Linux hosts.
        ///
        /// # Errors
        /// Always returns [`GpuError`].
        pub fn solve_batch_same_rhs(
            &mut self,
            _rhs_cols: &[[f64; 2]],
            _ncols: usize,
        ) -> Result<Vec<[f64; 2]>, GpuError> {
            Err(GpuError("CUDA cuDSS is only supported on Linux".into()))
        }

        /// Always returns an error on non-Linux hosts.
        ///
        /// # Errors
        /// Always returns [`GpuError`].
        pub fn solve_single_slot(
            &mut self,
            _slot: usize,
            _rhs: &[[f64; 2]],
        ) -> Result<Vec<[f64; 2]>, GpuError> {
            Err(GpuError("CUDA cuDSS is only supported on Linux".into()))
        }

        /// Estimated device memory required by the cuDSS analysis (bytes).
        #[must_use]
        pub fn device_memory_estimate(&self) -> u64 {
            0
        }

        /// Full cuDSS memory estimate after analysis, plus device buffers.
        #[must_use]
        pub fn memory_estimate(&self) -> super::MemoryEstimate {
            super::MemoryEstimate::default()
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub use stub::{CudssBatchSolver, GpuError};

/// Returns `true` when CUDA Runtime, at least one CUDA GPU, and NVIDIA cuDSS
/// are loadable at run time (and `PRISM_DISABLE_GPU` is not set).
#[must_use]
pub fn is_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        ffi::api().is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Returns `true` when the active CUDA device is integrated with host memory
/// (`cudaDevAttrIntegrated != 0`, e.g. Jetson unified memory).
#[must_use]
pub fn is_shared_memory() -> bool {
    #[cfg(target_os = "linux")]
    {
        ffi::is_shared_memory()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Returns free device memory in bytes if CUDA is available, else `None`.
#[must_use]
pub fn free_device_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        ffi::free_memory_bytes()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_estimate_totals_use_peak_plus_buffers() {
        let est = MemoryEstimate {
            device_permanent: 100,
            device_peak: 250,
            host_permanent: 40,
            host_peak: 90,
            device_buffers: 50,
        };
        assert_eq!(est.total_device_bytes(), 300);
        assert_eq!(est.resident_device_bytes(), 150);
        assert_eq!(est.total_host_bytes(), 90);
    }

    #[test]
    fn device_buffer_bytes_scales_with_batch_and_chunk() {
        let b1 = device_buffer_bytes(100_000, 1_000_000, 1, 16);
        let b4 = device_buffer_bytes(100_000, 1_000_000, 4, 16);
        assert!(b4 > b1 * 3);
    }
}
