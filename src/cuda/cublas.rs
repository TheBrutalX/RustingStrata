//! cuBLASLt, loaded at runtime by name.
//!
//! The binary is built against cudarc's CUDA 13 names, but the machine may run a CUDA 12 toolkit (12.9 here is what
//! NVRTC compiles the kernels with). Linking `libcublasLt.so.12` at build time would make such a binary refuse to
//! start, so this module resolves the library and every symbol with `libloading`, the same way `nvrtc.rs` finds NVRTC.
//! The library is process-global and never unloaded; the handle is not tied to a CUDA context (each call uses the
//! caller's current context and stream).

use libloading::Library;
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// `cublasStatus_t`, `cublasComputeType_t`, `cudaDataType_t`, `cublasOperation_t` and the attribute enums are all
/// 32-bit C enums.
const CUBLAS_STATUS_SUCCESS: c_int = 0;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUDA_R_16F: c_int = 2;
const CUDA_R_32F: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUBLAS_OP_N: c_int = 0;
const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
/// `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES`.
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

/// Workspace offered to the heuristics. The sm_70 algorithms that win these shapes ask for at most a few hundred KiB
/// (measured: 139264 B for 17408x32768x5120); 16 MiB leaves every candidate room without a meaningful VRAM cost.
pub const WORKSPACE_BYTES: usize = 16 << 20;

/// `cublasLtMatmulAlgo_t`: eight opaque 64-bit words.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Algo {
    data: [u64; 8],
}

/// `cublasLtMatmulHeuristicResult_t`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Heuristic {
    algo: Algo,
    workspace_size: usize,
    state: c_int,
    waves: f32,
    reserved: [c_int; 4],
}

type Status = c_int;
type Handle = *mut c_void;
type MatmulDesc = *mut c_void;
type MatrixLayout = *mut c_void;
type Preference = *mut c_void;

type Create = unsafe extern "C" fn(*mut Handle) -> Status;
type Destroy = unsafe extern "C" fn(Handle) -> Status;
type DescCreate = unsafe extern "C" fn(*mut MatmulDesc, c_int, c_int) -> Status;
type DescDestroy = unsafe extern "C" fn(MatmulDesc) -> Status;
type DescSetAttr = unsafe extern "C" fn(MatmulDesc, c_int, *const c_void, usize) -> Status;
type LayoutCreate = unsafe extern "C" fn(*mut MatrixLayout, c_int, u64, u64, i64) -> Status;
type LayoutDestroy = unsafe extern "C" fn(MatrixLayout) -> Status;
type PrefCreate = unsafe extern "C" fn(*mut Preference) -> Status;
type PrefDestroy = unsafe extern "C" fn(Preference) -> Status;
type PrefSetAttr = unsafe extern "C" fn(Preference, c_int, *const c_void, usize) -> Status;
#[allow(clippy::type_complexity)]
type GetHeuristic = unsafe extern "C" fn(
    Handle, MatmulDesc, MatrixLayout, MatrixLayout, MatrixLayout, MatrixLayout, Preference, c_int,
    *mut Heuristic, *mut c_int,
) -> Status;
#[allow(clippy::type_complexity)]
type Matmul = unsafe extern "C" fn(
    Handle, MatmulDesc, *const c_void,
    *const c_void, MatrixLayout, *const c_void, MatrixLayout,
    *const c_void, *const c_void, MatrixLayout, *mut c_void, MatrixLayout,
    *const Algo, *mut c_void, usize, *mut c_void,
) -> Status;

struct Lt {
    handle: Handle,
    desc_create: DescCreate,
    desc_destroy: DescDestroy,
    desc_set_attr: DescSetAttr,
    layout_create: LayoutCreate,
    layout_destroy: LayoutDestroy,
    pref_create: PrefCreate,
    pref_destroy: PrefDestroy,
    pref_set_attr: PrefSetAttr,
    get_heuristic: GetHeuristic,
    matmul: Matmul,
    /// Serialises every cublasLt call on the process-wide handle. cuBLASLt handles are not thread safe; the model may
    /// be driven from more than one thread, and the call itself only launches work (the stream orders the kernels).
    call_lock: Mutex<()>,
    /// The candidate that loaded (canonicalised when the path exists), for the startup log.
    path: PathBuf,
    _lib: Library,
}

// The handle and function pointers are raw; `call_lock` makes concurrent use safe, so the loader may be shared.
unsafe impl Send for Lt {}
unsafe impl Sync for Lt {}

/// Candidate library names, in order. `STRATA_CUBLASLT` (a path or a name) replaces the whole list.
pub fn candidates() -> Vec<PathBuf> {
    let forced = std::env::var_os("STRATA_CUBLASLT").map(Into::into);
    names(cfg!(windows), forced, super::nvrtc::toolkit_roots())
}

fn names(windows: bool, forced: Option<PathBuf>, roots: Vec<PathBuf>) -> Vec<PathBuf> {
    if let Some(p) = forced { return vec![p]; }
    // Absolute toolkit paths first: they name the library that actually loads (so the startup log is useful) and keep
    // the cuBLASLt version next to the NVRTC that compiled the kernels. The bare names cover runtime-only installs
    // whose library is only on the loader path.
    let mut v: Vec<PathBuf> = Vec::new();
    if windows {
        // The CUDA 12/13 runtime DLLs carry the major; the build's own name is in cudarc's list below.
        const DLLS: [&str; 3] = ["cublasLt64_13.dll", "cublasLt64_12.dll", "cublasLt64_11.dll"];
        for root in &roots {
            for dir in ["bin", "bin/x64"] { for dll in DLLS { v.push(root.join(dir).join(dll)); } }
        }
        v.extend(DLLS.map(PathBuf::from));
    } else {
        // `libcublasLt.so` is the -dev symlink; runtime-only installs have the versioned name.
        const SOS: [&str; 4] = ["libcublasLt.so", "libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so.11"];
        for root in &roots {
            for dir in ["lib64", "lib", "targets/x86_64-linux/lib", "targets/sbsa-linux/lib"] {
                for so in SOS { v.push(root.join(dir).join(so)); }
            }
        }
        v.extend(SOS.iter().map(PathBuf::from));
    }
    v.extend(cudarc::get_lib_name_candidates("cublasLt").into_iter().map(Into::into));
    v.dedup();
    v
}

fn open(path: &Path) -> Option<Lt> {
    unsafe {
        let lib = Library::new(path).ok()?;
        let mut handle: Handle = std::ptr::null_mut();
        // The handle is context-agnostic; every matmul uses the caller's current context. Creating it before a
        // context exists is therefore harmless. If a toolkit rejects that, the caller falls back to the fused GEMM.
        let create: Create = *lib.get(b"cublasLtCreate\0").ok()?;
        let _destroy: Destroy = *lib.get(b"cublasLtDestroy\0").ok()?;
        if create(&mut handle) != CUBLAS_STATUS_SUCCESS { return None; }
        Some(Lt {
            handle,
            desc_create: *lib.get(b"cublasLtMatmulDescCreate\0").ok()?,
            desc_destroy: *lib.get(b"cublasLtMatmulDescDestroy\0").ok()?,
            desc_set_attr: *lib.get(b"cublasLtMatmulDescSetAttribute\0").ok()?,
            layout_create: *lib.get(b"cublasLtMatrixLayoutCreate\0").ok()?,
            layout_destroy: *lib.get(b"cublasLtMatrixLayoutDestroy\0").ok()?,
            pref_create: *lib.get(b"cublasLtMatmulPreferenceCreate\0").ok()?,
            pref_destroy: *lib.get(b"cublasLtMatmulPreferenceDestroy\0").ok()?,
            pref_set_attr: *lib.get(b"cublasLtMatmulPreferenceSetAttribute\0").ok()?,
            get_heuristic: *lib.get(b"cublasLtMatmulAlgoGetHeuristic\0").ok()?,
            matmul: *lib.get(b"cublasLtMatmul\0").ok()?,
            call_lock: Mutex::new(()),
            path: path.canonicalize().unwrap_or_else(|_| path.to_path_buf()),
            _lib: lib,
        })
    }
}

fn lib() -> Option<&'static Lt> {
    static LIB: OnceLock<Option<Lt>> = OnceLock::new();
    LIB.get_or_init(|| candidates().iter().find_map(|p| open(p))).as_ref()
}

/// Whether a cuBLASLt library loads and exports the symbols used here.
pub fn present() -> bool { lib().is_some() }

/// Human-readable path of the library that actually loaded, for the startup log.
pub fn loaded_name() -> Option<String> {
    lib().map(|l| l.path.display().to_string())
}

fn check(s: Status, what: &str) -> Result<(), String> {
    if s == CUBLAS_STATUS_SUCCESS { Ok(()) } else { Err(format!("{what} returned {s}")) }
}

/// One `D = alpha * op(A) op(B) + beta * C` with A/B f16 and C/D f32.
///
/// The caller's matrices are row-major:
/// - weights `W[out_rows, in_cols]`, x `X[tokens, in_cols]`, y `Y[tokens, out_rows]`.
///
/// Seen as column-major, W is a `[K, M]` matrix, X a `[K, N]` matrix and Y an `[M, N]` matrix, so
/// `Y = W^T X` is `CUBLAS_OP_T` on A and `CUBLAS_OP_N` on B. `ld_c` is `y`'s row stride in floats. `c` and `d` may
/// be the same pointer (used for `act = 0/2`); with `beta = 0` C is not read.
///
/// `alphas` is cached per shape, so repeated layers do not pay the heuristic search again.
#[allow(clippy::too_many_arguments)]
pub fn matmul(
    stream: *mut c_void,
    m: usize, n: usize, k: usize, ld_c: usize,
    a: u64, b: u64, c: u64, d: u64,
    alpha: f32, beta: f32,
    alphas: &mut HashMap<[u64; 4], Algo>,
    workspace: *mut c_void, workspace_bytes: usize,
) -> Result<(), String> {
    let lt = lib().ok_or_else(|| "no cuBLASLt library".to_string())?;
    if m == 0 || n == 0 || k == 0 { return Ok(()); }
    // One handle for the process: cuBLASLt does not promise thread safety, so every call (including the heuristic
    // search and the descriptor lifetime) runs under this lock. cublasLtMatmul returns after the launch, so the lock
    // is not held across GPU work.
    let _call = lt.call_lock.lock().unwrap_or_else(|e| e.into_inner());
    let (m64, n64, k64, ld64) = (m as u64, n as u64, k as u64, ld_c as u64);
    let key = [m64, n64, k64, ld64];
    unsafe {
        let mut op: MatmulDesc = std::ptr::null_mut();
        let mut la: MatrixLayout = std::ptr::null_mut();
        let mut lb: MatrixLayout = std::ptr::null_mut();
        let mut lc: MatrixLayout = std::ptr::null_mut();
        let mut pref: Preference = std::ptr::null_mut();
        let r = (|| -> Result<(), String> {
            check((lt.desc_create)(&mut op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate")?;
            let ta = CUBLAS_OP_T as c_int;
            let tb = CUBLAS_OP_N as c_int;
            check((lt.desc_set_attr)(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta as *const _ as *const c_void, 4), "set TRANSA")?;
            check((lt.desc_set_attr)(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb as *const _ as *const c_void, 4), "set TRANSB")?;
            // A: [K, M] column-major, ld = K. B: [K, N], ld = K. C/D: [M, N], ld = y stride.
            check((lt.layout_create)(&mut la, CUDA_R_16F, k64, m64, k as i64), "cublasLtMatrixLayoutCreate A")?;
            check((lt.layout_create)(&mut lb, CUDA_R_16F, k64, n64, k as i64), "cublasLtMatrixLayoutCreate B")?;
            check((lt.layout_create)(&mut lc, CUDA_R_32F, m64, n64, ld_c as i64), "cublasLtMatrixLayoutCreate C")?;
            let algo = if let Some(a) = alphas.get(&key) {
                *a
            } else {
                check((lt.pref_create)(&mut pref), "cublasLtMatmulPreferenceCreate")?;
                let ws = workspace_bytes;
                check((lt.pref_set_attr)(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws as *const _ as *const c_void,
                                         std::mem::size_of::<usize>()), "set workspace")?;
                let mut results = [Heuristic { algo: Algo::default(), workspace_size: 0, state: -1, waves: 0.0, reserved: [0; 4] }; 8];
                let mut found = 0;
                check((lt.get_heuristic)(lt.handle, op, la, lb, lc, lc, pref, 8, results.as_mut_ptr(), &mut found), "cublasLtMatmulAlgoGetHeuristic")?;
                let pick = results[..found as usize].iter()
                    .find(|h| h.state == CUBLAS_STATUS_SUCCESS && h.workspace_size <= workspace_bytes)
                    .ok_or_else(|| "no cuBLASLt algorithm fits the workspace".to_string())?;
                alphas.insert(key, pick.algo);
                pick.algo
            };
            let (pa, pb, pc, pd) = (a as *const c_void, b as *const c_void, c as *const c_void, d as *mut c_void);
            check(
                (lt.matmul)(lt.handle, op, &alpha as *const _ as *const c_void,
                    pa, la, pb, lb, &beta as *const _ as *const c_void, pc, lc, pd, lc,
                    &algo, workspace, workspace_bytes, stream),
                "cublasLtMatmul",
            )
        })();
        if !pref.is_null() { let _ = (lt.pref_destroy)(pref); }
        if !lc.is_null() { let _ = (lt.layout_destroy)(lc); }
        if !lb.is_null() { let _ = (lt.layout_destroy)(lb); }
        if !la.is_null() { let _ = (lt.layout_destroy)(la); }
        if !op.is_null() { let _ = (lt.desc_destroy)(op); }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_cover_both_cuda_majors() {
        let v = names(false, None, vec![]);
        assert!(v.iter().any(|p| p.to_string_lossy().contains("libcublasLt.so.12")));
        assert!(v.iter().any(|p| p.to_string_lossy() == "libcublasLt.so"));
        let w = names(true, None, vec![]);
        assert!(w.iter().any(|p| p.to_string_lossy().contains("cublasLt64_12.dll")));
    }

    #[test]
    fn forced_name_is_the_only_candidate() {
        let v = names(false, Some("/opt/cuda/lib64/libcublasLt.so".into()), vec![]);
        assert_eq!(v, vec![PathBuf::from("/opt/cuda/lib64/libcublasLt.so")]);
    }
}
