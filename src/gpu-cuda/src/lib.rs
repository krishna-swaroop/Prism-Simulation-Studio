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
