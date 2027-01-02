//! Dynamic FFI loader for Linux CUDA Runtime (`libcudart`) and NVIDIA `cuDSS`
//! (`libcudss.so.1`). Zero NVIDIA headers or binaries are linked at compile time.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

pub(crate) const RTLD_LAZY: c_int = 0x0001;
pub(crate) const RTLD_GLOBAL: c_int = 0x0100;

pub(crate) const CUDA_DEV_ATTR_INTEGRATED: c_int = 18;
pub(crate) const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(crate) const CUDA_MEMCPY_H2D: c_int = 1;
pub(crate) const CUDA_MEMCPY_D2H: c_int = 2;
pub(crate) const CUDA_MEMCPY_D2D: c_int = 3;

pub(crate) const CUDA_R_32I: c_int = 10;
pub(crate) const CUDA_C_64F: c_int = 5;

pub(crate) const CUDSS_MTYPE_SYMMETRIC: c_int = 1;
pub(crate) const CUDSS_MVIEW_UPPER: c_int = 2;
pub(crate) const CUDSS_BASE_ZERO: c_int = 0;
pub(crate) const CUDSS_LAYOUT_COL_MAJOR: c_int = 0;

pub(crate) const CUDSS_CONFIG_PIVOT_TYPE: c_int = 7;
pub(crate) const CUDSS_CONFIG_UBATCH_SIZE: c_int = 18;
pub(crate) const CUDSS_CONFIG_UBATCH_INDEX: c_int = 19;
pub(crate) const CUDSS_CONFIG_EMULATION_MANTISSA_BIT_COUNT: c_int = 26;
pub(crate) const CUDSS_PIVOT_AUTO: c_int = 0;
pub(crate) const CUDSS_PIVOT_BUNCH_KAUFMAN: c_int = 6;
pub(crate) const CUDSS_DATA_MEMORY_ESTIMATES: c_int = 13;

pub(crate) const CUDSS_PHASE_ANALYSIS: c_int = 3;
pub(crate) const CUDSS_PHASE_FACTORIZATION: c_int = 4;
pub(crate) const CUDSS_PHASE_REFACTORIZATION: c_int = 8;
pub(crate) const CUDSS_PHASE_SOLVE: c_int = 0x3f0;

pub(crate) type CudssHandle = *mut c_void;
pub(crate) type CudssConfig = *mut c_void;
pub(crate) type CudssData = *mut c_void;
pub(crate) type CudssMatrix = *mut c_void;

#[allow(
    unsafe_code,
    reason = "POSIX dynamic loader symbols for runtime CUDA/cuDSS lookup"
)]
// SAFETY: `dlopen` and `dlsym` are standard POSIX dynamic-loader symbols on Linux.
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

pub(crate) type FnCudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
pub(crate) type FnCudaFree = unsafe extern "C" fn(*mut c_void) -> c_int;
pub(crate) type FnCudaMemcpy =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
pub(crate) type FnCudaDeviceSync = unsafe extern "C" fn() -> c_int;
pub(crate) type FnCudaGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> c_int;
pub(crate) type FnCudaDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
pub(crate) type FnCudaMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;

pub(crate) type FnCudssCreate = unsafe extern "C" fn(*mut CudssHandle) -> c_int;
pub(crate) type FnCudssDestroy = unsafe extern "C" fn(CudssHandle) -> c_int;
pub(crate) type FnCudssSetThreadingLayer =
    unsafe extern "C" fn(CudssHandle, *const c_char) -> c_int;
pub(crate) type FnCudssConfigCreate = unsafe extern "C" fn(*mut CudssConfig) -> c_int;
pub(crate) type FnCudssConfigDestroy = unsafe extern "C" fn(CudssConfig) -> c_int;
pub(crate) type FnCudssConfigSet =
    unsafe extern "C" fn(CudssConfig, c_int, *const c_void, usize) -> c_int;
pub(crate) type FnCudssDataCreate = unsafe extern "C" fn(CudssHandle, *mut CudssData) -> c_int;
pub(crate) type FnCudssDataDestroy = unsafe extern "C" fn(CudssHandle, CudssData) -> c_int;
pub(crate) type FnCudssDataGet =
    unsafe extern "C" fn(CudssHandle, CudssData, c_int, *mut c_void, usize, *mut usize) -> c_int;
pub(crate) type FnCudssMatrixCreateCsr = unsafe extern "C" fn(
    *mut CudssMatrix,
    i64,
    i64,
    i64,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_int;
pub(crate) type FnCudssMatrixCreateDn =
    unsafe extern "C" fn(*mut CudssMatrix, i64, i64, i64, *const c_void, c_int, c_int) -> c_int;
pub(crate) type FnCudssMatrixDestroy = unsafe extern "C" fn(CudssMatrix) -> c_int;
pub(crate) type FnCudssExecute = unsafe extern "C" fn(
    CudssHandle,
    c_int,
    CudssConfig,
    CudssData,
    CudssMatrix,
    CudssMatrix,
    CudssMatrix,
) -> c_int;

/// Dynamically loaded function table for CUDA Runtime and cuDSS.
pub(crate) struct CudaApi {
    pub(crate) cuda_malloc: FnCudaMalloc,
    pub(crate) cuda_free: FnCudaFree,
    pub(crate) cuda_memcpy: FnCudaMemcpy,
    pub(crate) cuda_device_sync: FnCudaDeviceSync,
    pub(crate) cuda_mem_get_info: FnCudaMemGetInfo,
    pub(crate) compute_major: c_int,
    pub(crate) integrated: bool,
    pub(crate) cudss_create: FnCudssCreate,
    pub(crate) cudss_destroy: FnCudssDestroy,
    pub(crate) cudss_set_threading_layer: Option<FnCudssSetThreadingLayer>,
    pub(crate) mtlayer_path: Option<CString>,
    pub(crate) cudss_config_create: FnCudssConfigCreate,
    pub(crate) cudss_config_destroy: FnCudssConfigDestroy,
    pub(crate) cudss_config_set: FnCudssConfigSet,
    pub(crate) cudss_data_create: FnCudssDataCreate,
    pub(crate) cudss_data_destroy: FnCudssDataDestroy,
    pub(crate) cudss_data_get: FnCudssDataGet,
    pub(crate) cudss_matrix_create_csr: FnCudssMatrixCreateCsr,
    pub(crate) cudss_matrix_create_dn: FnCudssMatrixCreateDn,
    pub(crate) cudss_matrix_destroy: FnCudssMatrixDestroy,
    pub(crate) cudss_execute: FnCudssExecute,
}

#[allow(
    unsafe_code,
    reason = "Function pointers loaded from process-lifetime shared libraries are Send+Sync"
)]
// SAFETY: `CudaApi` holds only immutable C function pointers from process-lifetime
// shared libraries and immutable read-only metadata.
unsafe impl Send for CudaApi {}
#[allow(
    unsafe_code,
    reason = "Function pointers loaded from process-lifetime shared libraries are Send+Sync"
)]
// SAFETY: All fields of `CudaApi` are immutable and thread-safe to read concurrently.
unsafe impl Sync for CudaApi {}

static API: OnceLock<Option<CudaApi>> = OnceLock::new();

pub(crate) fn api() -> Option<&'static CudaApi> {
    API.get_or_init(load_api).as_ref()
}

pub(crate) fn is_shared_memory() -> bool {
    api().is_some_and(|a| a.integrated)
}

pub(crate) fn free_memory_bytes() -> Option<u64> {
    let api = api()?;
    let (mut free, mut total) = (0usize, 0usize);
    #[allow(
        unsafe_code,
        reason = "cudaMemGetInfo writes two valid stack usize pointers"
    )]
    // SAFETY: `free` and `total` are valid writable stack pointers.
    let rc = unsafe { (api.cuda_mem_get_info)(&mut free, &mut total) };
    (rc == 0).then_some(free as u64)
}

fn open_first(candidates: &[String]) -> Option<(*mut c_void, String)> {
    for name in candidates {
        let Ok(cstr) = CString::new(name.as_str()) else {
            continue;
        };
        #[allow(unsafe_code, reason = "dlopen with valid NUL-terminated library path")]
        // SAFETY: `cstr` is a valid NUL-terminated string.
        let handle = unsafe { dlopen(cstr.as_ptr(), RTLD_LAZY | RTLD_GLOBAL) };
        if !handle.is_null() {
            return Some((handle, name.clone()));
        }
    }
    None
}

#[allow(
    unsafe_code,
    reason = "dlsym returns an untyped symbol pointer cast to matching C function signature"
)]
// SAFETY: Caller guarantees `handle` is a valid `dlopen` handle and `T` matches the C ABI symbol.
unsafe fn sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
    // SAFETY: caller guarantees `handle` is a valid dlopen handle and `T` matches the C ABI symbol.
    let ptr = unsafe { dlsym(handle, name.as_ptr()) };
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `T` is a C function pointer type of identical size to `*mut c_void` on Linux.
    Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

fn cudss_candidates() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(path) = std::env::var("CUDSS_LIB_PATH")
        && !path.is_empty()
    {
        out.push(path);
    }
    for name in [
        "libcudss.so.1",
        "libcudss.so",
        "/usr/local/cuda/lib64/libcudss.so.1",
        "/usr/lib/aarch64-linux-gnu/libcudss.so.1",
        "/usr/lib/x86_64-linux-gnu/libcudss.so.1",
    ] {
        out.push(name.to_owned());
    }
    out
}

fn find_mtlayer(cudss_loaded: &str) -> Option<CString> {
    let mut candidates = Vec::new();
    let p = PathBuf::from(cudss_loaded);
    if let Some(dir) = p.parent() {
        let beside = dir.join("libcudss_mtlayer_gomp.so.1");
        if beside.exists()
            && let Some(s) = beside.to_str()
        {
            candidates.push(s.to_owned());
        }
    }
    candidates.push("libcudss_mtlayer_gomp.so.1".to_owned());
    for c in candidates {
        let Ok(cs) = CString::new(c.as_str()) else {
            continue;
        };
        #[allow(unsafe_code, reason = "probe optional cuDSS OpenMP threading layer")]
        // SAFETY: `cs` is a valid NUL-terminated string.
        let h = unsafe { dlopen(cs.as_ptr(), RTLD_LAZY | RTLD_GLOBAL) };
        if !h.is_null() {
            return Some(cs);
        }
    }
    None
}

fn load_api() -> Option<CudaApi> {
    if std::env::var_os("PRISM_DISABLE_GPU").is_some() {
        return None;
    }
    let rt_candidates: Vec<String> = [
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so",
        "/usr/local/cuda/lib64/libcudart.so.13",
        "/usr/local/cuda/lib64/libcudart.so.12",
        "/usr/local/cuda/lib64/libcudart.so",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let (rt, _) = open_first(&rt_candidates)?;
    let (ds, ds_name) = open_first(&cudss_candidates())?;

    #[allow(
        unsafe_code,
        reason = "Resolve known CUDA Runtime and cuDSS 1.0 C-ABI symbols"
    )]
    // SAFETY: `rt` and `ds` are valid dlopen handles; signatures match CUDA 12/13 and cuDSS 1.0 headers.
    unsafe {
        let get_count: FnCudaGetDeviceCount = sym(rt, c"cudaGetDeviceCount")?;
        let mut count: c_int = 0;
        if get_count(&mut count) != 0 || count <= 0 {
            return None;
        }
        let mut compute_major: c_int = 0;
        let mut integrated: c_int = 0;
        if let Some(get_attr) = sym::<FnCudaDeviceGetAttribute>(rt, c"cudaDeviceGetAttribute") {
            let _ = get_attr(
                &mut compute_major,
                CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR,
                0,
            );
            let _ = get_attr(&mut integrated, CUDA_DEV_ATTR_INTEGRATED, 0);
        }
        Some(CudaApi {
            cuda_malloc: sym(rt, c"cudaMalloc")?,
            cuda_free: sym(rt, c"cudaFree")?,
            cuda_memcpy: sym(rt, c"cudaMemcpy")?,
            cuda_device_sync: sym(rt, c"cudaDeviceSynchronize")?,
            cuda_mem_get_info: sym(rt, c"cudaMemGetInfo")?,
            compute_major,
            integrated: integrated != 0,
            cudss_create: sym(ds, c"cudssCreate")?,
            cudss_destroy: sym(ds, c"cudssDestroy")?,
            cudss_set_threading_layer: sym(ds, c"cudssSetThreadingLayer"),
            mtlayer_path: find_mtlayer(&ds_name),
            cudss_config_create: sym(ds, c"cudssConfigCreate")?,
            cudss_config_destroy: sym(ds, c"cudssConfigDestroy")?,
            cudss_config_set: sym(ds, c"cudssConfigSet")?,
            cudss_data_create: sym(ds, c"cudssDataCreate")?,
            cudss_data_destroy: sym(ds, c"cudssDataDestroy")?,
            cudss_data_get: sym(ds, c"cudssDataGet")?,
            cudss_matrix_create_csr: sym(ds, c"cudssMatrixCreateCsr")?,
            cudss_matrix_create_dn: sym(ds, c"cudssMatrixCreateDn")?,
            cudss_matrix_destroy: sym(ds, c"cudssMatrixDestroy")?,
            cudss_execute: sym(ds, c"cudssExecute")?,
        })
    }
}
