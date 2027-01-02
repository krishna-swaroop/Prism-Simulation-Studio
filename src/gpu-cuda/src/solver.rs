//! Safe RAII wrapper around NVIDIA `cuDSS` uniform-batch complex-symmetric
//! sparse direct solver (`CUDA_C_64F`, `CUDSS_MTYPE_SYMMETRIC`, `CUDSS_MVIEW_UPPER`).

use crate::MemoryEstimate;
use crate::ffi::{
    CUDA_C_64F, CUDA_MEMCPY_D2D, CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D, CUDA_R_32I, CUDSS_BASE_ZERO,
    CUDSS_CONFIG_EMULATION_MANTISSA_BIT_COUNT, CUDSS_CONFIG_PIVOT_TYPE, CUDSS_CONFIG_UBATCH_INDEX,
    CUDSS_CONFIG_UBATCH_SIZE, CUDSS_DATA_MEMORY_ESTIMATES, CUDSS_LAYOUT_COL_MAJOR,
    CUDSS_MTYPE_SYMMETRIC, CUDSS_MVIEW_UPPER, CUDSS_PHASE_ANALYSIS, CUDSS_PHASE_FACTORIZATION,
    CUDSS_PHASE_REFACTORIZATION, CUDSS_PHASE_SOLVE, CUDSS_PIVOT_AUTO, CUDSS_PIVOT_BUNCH_KAUFMAN,
    CudaApi, CudssConfig, CudssData, CudssHandle, CudssMatrix, api,
};
use std::ffi::{c_int, c_void};
use std::ptr;

/// Error returned by the CUDA cuDSS solver backend.
#[derive(Clone, Debug)]
pub struct GpuError(pub String);

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}

/// RAII owning CUDA device allocation.
struct DeviceBuf {
    api: &'static CudaApi,
    ptr: *mut c_void,
    bytes: usize,
}

#[allow(
    unsafe_code,
    reason = "DeviceBuf exclusively owns its CUDA device allocation"
)]
// SAFETY: `DeviceBuf` has unique ownership of its CUDA device pointer and CUDA
// allocations may be accessed or freed from any host thread.
unsafe impl Send for DeviceBuf {}

impl DeviceBuf {
    fn alloc(api: &'static CudaApi, bytes: usize) -> Result<Self, GpuError> {
        let alloc_bytes = bytes.max(16);
        let mut ptr: *mut c_void = ptr::null_mut();
        #[allow(
            unsafe_code,
            reason = "cudaMalloc allocates device memory into stack out-pointer"
        )]
        // SAFETY: `ptr` is a valid stack out-pointer and `alloc_bytes > 0`.
        let rc = unsafe { (api.cuda_malloc)(&mut ptr, alloc_bytes) };
        if rc != 0 || ptr.is_null() {
            return Err(GpuError(format!("cudaMalloc({alloc_bytes}) failed: {rc}")));
        }
        Ok(Self {
            api,
            ptr,
            bytes: alloc_bytes,
        })
    }

    fn copy_from_slice<T>(&mut self, src: &[T]) -> Result<(), GpuError> {
        let nbytes = std::mem::size_of_val(src);
        if nbytes > self.bytes {
            return Err(GpuError("H2D copy exceeds device buffer".into()));
        }
        #[allow(
            unsafe_code,
            reason = "cudaMemcpy H2D with bounds-checked slice and device buffer"
        )]
        // SAFETY: `self.ptr` has at least `nbytes` device bytes and `src` is valid for `nbytes`.
        let rc = unsafe {
            (self.api.cuda_memcpy)(self.ptr, src.as_ptr().cast(), nbytes, CUDA_MEMCPY_H2D)
        };
        if rc != 0 {
            return Err(GpuError(format!("cudaMemcpy H2D failed: {rc}")));
        }
        Ok(())
    }

    fn copy_to_slice<T>(&self, dst: &mut [T]) -> Result<(), GpuError> {
        let nbytes = std::mem::size_of_val(dst);
        if nbytes > self.bytes {
            return Err(GpuError("D2H copy exceeds device buffer".into()));
        }
        #[allow(
            unsafe_code,
            reason = "cudaMemcpy D2H with bounds-checked slice and device buffer"
        )]
        // SAFETY: `self.ptr` has at least `nbytes` device bytes and `dst` is valid writable memory.
        let rc = unsafe {
            (self.api.cuda_memcpy)(dst.as_mut_ptr().cast(), self.ptr, nbytes, CUDA_MEMCPY_D2H)
        };
        if rc != 0 {
            return Err(GpuError(format!("cudaMemcpy D2H failed: {rc}")));
        }
        Ok(())
    }

    fn replicate_first(&mut self, block_bytes: usize, copies: usize) -> Result<(), GpuError> {
        if block_bytes.saturating_mul(copies) > self.bytes {
            return Err(GpuError("D2D replication exceeds device buffer".into()));
        }
        for k in 1..copies {
            #[allow(
                unsafe_code,
                reason = "Non-overlapping D2D copy within bounds-checked device buffer"
            )]
            // SAFETY: `k * block_bytes + block_bytes <= self.bytes` and ranges do not overlap.
            let rc = unsafe {
                let dst = self.ptr.cast::<u8>().add(k * block_bytes).cast::<c_void>();
                (self.api.cuda_memcpy)(dst, self.ptr, block_bytes, CUDA_MEMCPY_D2D)
            };
            if rc != 0 {
                return Err(GpuError(format!("cudaMemcpy D2D failed: {rc}")));
            }
        }
        Ok(())
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            #[allow(
                unsafe_code,
                reason = "Free exclusively owned CUDA device buffer on Drop"
            )]
            // SAFETY: `self.ptr` was allocated by `cudaMalloc` and is freed exactly once.
            let _ = unsafe { (self.api.cuda_free)(self.ptr) };
        }
    }
}

/// Owned cuDSS opaque handle bundle destroyed in strict reverse creation order.
struct CudssHandles {
    api: &'static CudaApi,
    handle: CudssHandle,
    config: CudssConfig,
    data: CudssData,
    mat_a: CudssMatrix,
    mat_b1: CudssMatrix,
    mat_x1: CudssMatrix,
}

#[allow(
    unsafe_code,
    reason = "CudssHandles exclusively owns its cuDSS handles and is not shared concurrently"
)]
// SAFETY: `CudssHandles` exclusively owns all cuDSS handles and is never shared
// concurrently across threads without synchronization.
unsafe impl Send for CudssHandles {}

impl Drop for CudssHandles {
    fn drop(&mut self) {
        #[allow(
            unsafe_code,
            reason = "Destroy cuDSS objects in reverse order of creation"
        )]
        // SAFETY: Every non-null handle was created by the matching cuDSS create call and is freed once.
        unsafe {
            if !self.mat_x1.is_null() {
                let _ = (self.api.cudss_matrix_destroy)(self.mat_x1);
            }
            if !self.mat_b1.is_null() {
                let _ = (self.api.cudss_matrix_destroy)(self.mat_b1);
            }
            if !self.mat_a.is_null() {
                let _ = (self.api.cudss_matrix_destroy)(self.mat_a);
            }
            if !self.data.is_null() {
                let _ = (self.api.cudss_data_destroy)(self.handle, self.data);
            }
            if !self.config.is_null() {
                let _ = (self.api.cudss_config_destroy)(self.config);
            }
            if !self.handle.is_null() {
                let _ = (self.api.cudss_destroy)(self.handle);
            }
        }
    }
}

/// RAII temporary dense matrix descriptor over a caller-owned device buffer.
struct TempDn {
    api: &'static CudaApi,
    mat: CudssMatrix,
}

impl TempDn {
    fn new(
        api: &'static CudaApi,
        n: usize,
        ncols: usize,
        buf: &DeviceBuf,
    ) -> Result<Self, GpuError> {
        let mut mat: CudssMatrix = ptr::null_mut();
        #[allow(
            unsafe_code,
            reason = "Create cuDSS dense descriptor over live device buffer"
        )]
        // SAFETY: `buf.ptr` remains alive for the lifetime of `TempDn`.
        let rc = unsafe {
            (api.cudss_matrix_create_dn)(
                &mut mat,
                n as i64,
                ncols as i64,
                n as i64,
                buf.ptr,
                CUDA_C_64F,
                CUDSS_LAYOUT_COL_MAJOR,
            )
        };
        if rc != 0 || mat.is_null() {
            return Err(GpuError(format!("cudssMatrixCreateDn failed: {rc}")));
        }
        Ok(Self { api, mat })
    }
}

impl Drop for TempDn {
    fn drop(&mut self) {
        if !self.mat.is_null() {
            #[allow(unsafe_code, reason = "Destroy cuDSS dense descriptor on Drop")]
            // SAFETY: `self.mat` was created by `cudssMatrixCreateDn` and is destroyed once.
            let _ = unsafe { (self.api.cudss_matrix_destroy)(self.mat) };
        }
    }
}

/// Reusable GPU uniform-batch sparse complex-symmetric direct solver.
///
/// The input sparsity pattern is lower-triangle CSC (`col_ptr`, `row_idx`),
/// which for complex symmetric `A = Aᵀ` is bit-identical to upper-triangle CSR.
pub struct CudssBatchSolver {
    handles: CudssHandles,
    n: usize,
    nnz: usize,
    ubatch: usize,
    max_rhs_chunk: usize,
    factored: bool,
    mem_estimate: MemoryEstimate,
    // Keep device buffers after `handles` so `handles` drops before buffers!
    _d_ptr: DeviceBuf,
    _d_col: DeviceBuf,
    d_val: DeviceBuf,
    d_rhs: DeviceBuf,
    d_sol: DeviceBuf,
    d_rhs1: DeviceBuf,
    d_sol1: DeviceBuf,
}

fn check_rc(what: &str, rc: c_int) -> Result<(), GpuError> {
    if rc == 0 {
        Ok(())
    } else {
        Err(GpuError(format!("{what} failed with status {rc}")))
    }
}

fn set_config_i32(
    api: &'static CudaApi,
    config: CudssConfig,
    param: c_int,
    val: c_int,
) -> Result<(), GpuError> {
    #[allow(unsafe_code, reason = "cudssConfigSet reads valid stack i32")]
    // SAFETY: `config` is valid and `&val` points to `size_of::<c_int>()` bytes.
    let rc = unsafe {
        (api.cudss_config_set)(config, param, (&raw const val).cast(), size_of::<c_int>())
    };
    check_rc("cudssConfigSet", rc)
}

fn to_i32_vec(slice: &[usize]) -> Result<Vec<i32>, GpuError> {
    slice
        .iter()
        .map(|&v| i32::try_from(v).map_err(|_| GpuError("matrix index exceeds i32::MAX".into())))
        .collect()
}

fn create_handles(
    api: &'static CudaApi,
    (n, nnz, ubatch): (usize, usize, usize),
    (d_ptr, d_col, d_val, d_rhs1, d_sol1): (
        &DeviceBuf,
        &DeviceBuf,
        &DeviceBuf,
        &DeviceBuf,
        &DeviceBuf,
    ),
) -> Result<CudssHandles, GpuError> {
    let mut h = CudssHandles {
        api,
        handle: ptr::null_mut(),
        config: ptr::null_mut(),
        data: ptr::null_mut(),
        mat_a: ptr::null_mut(),
        mat_b1: ptr::null_mut(),
        mat_x1: ptr::null_mut(),
    };
    #[allow(
        unsafe_code,
        reason = "Create cuDSS handle, config, data, and matrix descriptors"
    )]
    // SAFETY: All out-pointers are valid stack addresses; any early failure cleans up via `Drop`.
    unsafe {
        check_rc("cudssCreate", (api.cudss_create)(&mut h.handle))?;
        if let (Some(set_mt), Some(path)) = (api.cudss_set_threading_layer, &api.mtlayer_path) {
            let _ = set_mt(h.handle, path.as_ptr());
        }
        check_rc(
            "cudssConfigCreate",
            (api.cudss_config_create)(&mut h.config),
        )?;
        check_rc(
            "cudssDataCreate",
            (api.cudss_data_create)(h.handle, &mut h.data),
        )?;
        set_config_i32(api, h.config, CUDSS_CONFIG_UBATCH_SIZE, ubatch as c_int)?;
        // On Blackwell consumer/Thor (SM 11+, 1/64 native FP64), opt into
        // cuDSS 1.0's 53-bit IEEE-754 double-precision Tensor-Core emulation
        // (Ozaki scheme); on SM <= 10 (A100/H100/B200), keep native FP64.
        if api.compute_major >= 11 {
            let _ = set_config_i32(api, h.config, CUDSS_CONFIG_PIVOT_TYPE, CUDSS_PIVOT_AUTO);
            let _ = set_config_i32(api, h.config, CUDSS_CONFIG_EMULATION_MANTISSA_BIT_COUNT, 53);
        } else {
            let _ = set_config_i32(
                api,
                h.config,
                CUDSS_CONFIG_PIVOT_TYPE,
                CUDSS_PIVOT_BUNCH_KAUFMAN,
            );
        }
        check_rc(
            "cudssMatrixCreateCsr",
            (api.cudss_matrix_create_csr)(
                &mut h.mat_a,
                n as i64,
                n as i64,
                nnz as i64,
                d_ptr.ptr,
                ptr::null(),
                d_col.ptr,
                d_val.ptr,
                CUDA_R_32I,
                CUDA_R_32I,
                CUDA_C_64F,
                CUDSS_MTYPE_SYMMETRIC,
                CUDSS_MVIEW_UPPER,
                CUDSS_BASE_ZERO,
            ),
        )?;
        check_rc(
            "cudssMatrixCreateDn(b1)",
            (api.cudss_matrix_create_dn)(
                &mut h.mat_b1,
                n as i64,
                1,
                n as i64,
                d_rhs1.ptr,
                CUDA_C_64F,
                CUDSS_LAYOUT_COL_MAJOR,
            ),
        )?;
        check_rc(
            "cudssMatrixCreateDn(x1)",
            (api.cudss_matrix_create_dn)(
                &mut h.mat_x1,
                n as i64,
                1,
                n as i64,
                d_sol1.ptr,
                CUDA_C_64F,
                CUDSS_LAYOUT_COL_MAJOR,
            ),
        )?;
    }
    Ok(h)
}

impl CudssBatchSolver {
    /// Allocates device storage and runs `CUDSS_PHASE_ANALYSIS` once for the
    /// lower-CSC (= upper-CSR) pattern `(n, col_ptr, row_idx)`.
    ///
    /// # Errors
    /// Returns [`GpuError`] if CUDA/cuDSS is unavailable, memory allocation
    /// fails, or symbolic analysis fails.
    pub fn new(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        ubatch: usize,
        max_rhs_chunk: usize,
    ) -> Result<Self, GpuError> {
        let api = api().ok_or_else(|| GpuError("CUDA cuDSS unavailable".into()))?;
        if n == 0 || ubatch == 0 || max_rhs_chunk == 0 {
            return Err(GpuError("invalid zero dimension or batch size".into()));
        }
        let nnz = row_idx.len();
        let ptr_i32 = to_i32_vec(col_ptr)?;
        let col_i32 = to_i32_vec(row_idx)?;
        let c64 = size_of::<[f64; 2]>();

        let mut d_ptr = DeviceBuf::alloc(api, ptr_i32.len() * size_of::<i32>())?;
        let mut d_col = DeviceBuf::alloc(api, nnz * size_of::<i32>())?;
        d_ptr.copy_from_slice(&ptr_i32)?;
        d_col.copy_from_slice(&col_i32)?;
        let d_val = DeviceBuf::alloc(api, ubatch * nnz * c64)?;
        let d_rhs = DeviceBuf::alloc(api, ubatch * n * max_rhs_chunk * c64)?;
        let d_sol = DeviceBuf::alloc(api, ubatch * n * max_rhs_chunk * c64)?;
        let d_rhs1 = DeviceBuf::alloc(api, n * c64)?;
        let d_sol1 = DeviceBuf::alloc(api, n * c64)?;

        let handles = create_handles(
            api,
            (n, nnz, ubatch),
            (&d_ptr, &d_col, &d_val, &d_rhs1, &d_sol1),
        )?;
        let device_buffers = (d_ptr.bytes
            + d_col.bytes
            + d_val.bytes
            + d_rhs.bytes
            + d_sol.bytes
            + d_rhs1.bytes
            + d_sol1.bytes) as u64;
        // Pass `max_rhs_chunk` to analysis so `CUDSS_DATA_MEMORY_ESTIMATES`
        // reflects the maximum nrhs used during solve (per cuDSS docs).
        let b_ana = TempDn::new(api, n, max_rhs_chunk, &d_rhs)?;
        let x_ana = TempDn::new(api, n, max_rhs_chunk, &d_sol)?;
        #[allow(
            unsafe_code,
            reason = "Execute cuDSS symbolic analysis over valid handles and device buffers"
        )]
        // SAFETY: All handles and device buffers are allocated and sized for `ubatch`.
        let rc = unsafe {
            (api.cudss_execute)(
                handles.handle,
                CUDSS_PHASE_ANALYSIS,
                handles.config,
                handles.data,
                handles.mat_a,
                x_ana.mat,
                b_ana.mat,
            )
        };
        check_rc("cudssExecute(ANALYSIS)", rc)?;
        let mem_estimate = query_mem_estimate(api, &handles, device_buffers);
        Ok(Self {
            handles,
            n,
            nnz,
            ubatch,
            max_rhs_chunk,
            factored: false,
            mem_estimate,
            _d_ptr: d_ptr,
            _d_col: d_col,
            d_val,
            d_rhs,
            d_sol,
            d_rhs1,
            d_sol1,
        })
    }

    /// Uniform batch size.
    #[must_use]
    pub fn ubatch(&self) -> usize {
        self.ubatch
    }

    /// Estimated peak device memory required by cuDSS plus caller device buffers (bytes).
    #[must_use]
    pub fn device_memory_estimate(&self) -> u64 {
        self.mem_estimate.total_device_bytes()
    }

    /// Full cuDSS memory estimate after analysis, plus caller device buffers.
    #[must_use]
    pub fn memory_estimate(&self) -> MemoryEstimate {
        self.mem_estimate
    }

    /// Uploads `ubatch * nnz` complex values and runs `FACTORIZATION` (or
    /// `REFACTORIZATION` when `refactor` is true and already factored).
    ///
    /// # Errors
    /// Returns [`GpuError`] on transfer or factorization failure.
    pub fn factor_batch(&mut self, values: &[[f64; 2]], refactor: bool) -> Result<(), GpuError> {
        if values.len() != self.ubatch * self.nnz {
            return Err(GpuError("values length mismatch for ubatch".into()));
        }
        self.d_val.copy_from_slice(values)?;
        set_config_i32(
            self.handles.api,
            self.handles.config,
            CUDSS_CONFIG_UBATCH_INDEX,
            -1,
        )?;
        let phase = if refactor && self.factored {
            CUDSS_PHASE_REFACTORIZATION
        } else {
            CUDSS_PHASE_FACTORIZATION
        };
        let b_tmp = TempDn::new(self.handles.api, self.n, 1, &self.d_rhs)?;
        let x_tmp = TempDn::new(self.handles.api, self.n, 1, &self.d_sol)?;
        #[allow(
            unsafe_code,
            reason = "Execute cuDSS batch factorization over valid handles and uploaded values"
        )]
        // SAFETY: `d_val` holds `ubatch * nnz` complex64 entries; handles are live.
        let rc = unsafe {
            (self.handles.api.cudss_execute)(
                self.handles.handle,
                phase,
                self.handles.config,
                self.handles.data,
                self.handles.mat_a,
                x_tmp.mat,
                b_tmp.mat,
            )
        };
        check_rc("cudssExecute(FACTOR)", rc)?;
        self.sync()?;
        self.factored = true;
        Ok(())
    }

    /// Solves `A_k X_k = B` for all `k in 0..ubatch` with identical column-major
    /// `n × ncols` right-hand side `rhs_cols` (`ncols <= max_rhs_chunk`),
    /// writing contiguous `ubatch * n * ncols` column-major solutions into `out`.
    ///
    /// # Errors
    /// Returns [`GpuError`] on invalid dimensions, transfer, or solve failure.
    pub fn solve_batch_same_rhs_into(
        &mut self,
        rhs_cols: &[[f64; 2]],
        ncols: usize,
        out: &mut [[f64; 2]],
    ) -> Result<(), GpuError> {
        let want_out = self.ubatch * self.n * ncols;
        if !self.factored
            || ncols == 0
            || ncols > self.max_rhs_chunk
            || rhs_cols.len() != self.n * ncols
            || out.len() != want_out
        {
            return Err(GpuError(
                "invalid state or RHS dimensions for batch solve".into(),
            ));
        }
        self.d_rhs.copy_from_slice(rhs_cols)?;
        self.d_rhs
            .replicate_first(std::mem::size_of_val(rhs_cols), self.ubatch)?;
        set_config_i32(
            self.handles.api,
            self.handles.config,
            CUDSS_CONFIG_UBATCH_INDEX,
            -1,
        )?;
        let b_dn = TempDn::new(self.handles.api, self.n, ncols, &self.d_rhs)?;
        let x_dn = TempDn::new(self.handles.api, self.n, ncols, &self.d_sol)?;
        #[allow(
            unsafe_code,
            reason = "Execute cuDSS batch solve over valid factored handles"
        )]
        // SAFETY: `d_rhs` and `d_sol` hold `ubatch * n * ncols` entries; factor is valid.
        let rc = unsafe {
            (self.handles.api.cudss_execute)(
                self.handles.handle,
                CUDSS_PHASE_SOLVE,
                self.handles.config,
                self.handles.data,
                self.handles.mat_a,
                x_dn.mat,
                b_dn.mat,
            )
        };
        check_rc("cudssExecute(SOLVE)", rc)?;
        self.sync()?;
        self.d_sol.copy_to_slice(out)?;
        Ok(())
    }

    /// Solves `A_k X_k = B` for all `k in 0..ubatch` with identical column-major
    /// `n × ncols` right-hand side `rhs_cols` (`ncols <= max_rhs_chunk`),
    /// returning contiguous `ubatch * n * ncols` column-major solutions.
    ///
    /// # Errors
    /// Returns [`GpuError`] on invalid dimensions, transfer, or solve failure.
    pub fn solve_batch_same_rhs(
        &mut self,
        rhs_cols: &[[f64; 2]],
        ncols: usize,
    ) -> Result<Vec<[f64; 2]>, GpuError> {
        let mut out = vec![[0.0f64; 2]; self.ubatch * self.n * ncols];
        self.solve_batch_same_rhs_into(rhs_cols, ncols, &mut out)?;
        Ok(out)
    }

    /// Solves one 1-column system `A_slot x = rhs` for batch index `slot`.
    ///
    /// # Errors
    /// Returns [`GpuError`] on invalid slot/dimension, transfer, or solve failure.
    pub fn solve_single_slot(
        &mut self,
        slot: usize,
        rhs: &[[f64; 2]],
    ) -> Result<Vec<[f64; 2]>, GpuError> {
        if !self.factored || slot >= self.ubatch || rhs.len() != self.n {
            return Err(GpuError("invalid slot or RHS length".into()));
        }
        self.d_rhs1.copy_from_slice(rhs)?;
        set_config_i32(
            self.handles.api,
            self.handles.config,
            CUDSS_CONFIG_UBATCH_INDEX,
            slot as c_int,
        )?;
        #[allow(
            unsafe_code,
            reason = "Execute cuDSS single-slot solve over valid factored handles"
        )]
        // SAFETY: `slot < ubatch`, `d_rhs1`/`d_sol1` hold `n` entries, and handles are valid.
        let rc = unsafe {
            (self.handles.api.cudss_execute)(
                self.handles.handle,
                CUDSS_PHASE_SOLVE,
                self.handles.config,
                self.handles.data,
                self.handles.mat_a,
                self.handles.mat_x1,
                self.handles.mat_b1,
            )
        };
        check_rc("cudssExecute(SOLVE_SLOT)", rc)?;
        self.sync()?;
        let mut out = vec![[0.0f64; 2]; self.n];
        self.d_sol1.copy_to_slice(&mut out)?;
        Ok(out)
    }

    fn sync(&self) -> Result<(), GpuError> {
        #[allow(unsafe_code, reason = "Synchronize CUDA device after cuDSS execution")]
        // SAFETY: CUDA runtime is initialized by cuDSS handle creation.
        let rc = unsafe { (self.handles.api.cuda_device_sync)() };
        check_rc("cudaDeviceSynchronize", rc)
    }
}

fn query_mem_estimate(
    api: &'static CudaApi,
    handles: &CudssHandles,
    device_buffers: u64,
) -> MemoryEstimate {
    let mut mem = [0i64; 16];
    let mut written = 0usize;
    #[allow(
        unsafe_code,
        reason = "Query cuDSS memory estimate array into stack buffer"
    )]
    // SAFETY: `mem` has 16 `i64` elements (`128` bytes), matching `CUDSS_DATA_MEMORY_ESTIMATES`.
    let rc = unsafe {
        (api.cudss_data_get)(
            handles.handle,
            handles.data,
            CUDSS_DATA_MEMORY_ESTIMATES,
            mem.as_mut_ptr().cast(),
            size_of_val(&mem),
            &mut written,
        )
    };
    if rc != 0 {
        return MemoryEstimate {
            device_buffers,
            ..MemoryEstimate::default()
        };
    }
    let nonneg = |v: i64| u64::try_from(v).unwrap_or(0);
    MemoryEstimate {
        device_permanent: nonneg(mem[0]),
        device_peak: nonneg(mem[1]),
        host_permanent: nonneg(mem[2]),
        host_peak: nonneg(mem[3]),
        device_buffers,
    }
}
