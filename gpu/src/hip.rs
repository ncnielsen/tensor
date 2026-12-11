//! AMD backend (roadmap 3x-b): the part of the CUDA interface this crate uses, implemented on HIP.
//!
//! The types carry the CUDA names (`CudaContext`, `CudaSlice`, …) so that the rest of the crate is
//! the same code for both vendors; only [`crate::device`] chooses. HIP's API mirrors CUDA's one to
//! one: `hipMalloc` for `cuMemAlloc`, `hipModuleLaunchKernel` for `cuLaunchKernel`, hipRTC for NVRTC.
//! The libraries (`libamdhip64`, `libhiprtc`) are loaded at run time, so the crate builds without
//! ROCm; on such a machine [`available`] is false and the GPU tests skip.
//!
//! **Ordering.** All streams of this backend are one HIP stream, so every operation runs in the
//! order it was issued. That is trivially correct; the overlap of transfers and computation that
//! the CUDA backend gets in the out-of-core paths is given up for now (an optimisation for later,
//! once the results are verified on a card). Copies from or to ordinary host memory complete before
//! they return, as host memory may be reused right after.
//!
//! Status: compiled, not yet run on AMD hardware (first test: RX 9070 XT, see `gpu/test_on_amd.sh`).

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

/// The backend's name, for messages and the device table.
pub const BACKEND: &str = "HIP";

/// An error from the HIP runtime or hipRTC.
#[derive(Clone)]
pub struct DriverError(pub String);

impl std::fmt::Debug for DriverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HIP: {}", self.0)
    }
}

type Err = c_int;
type Stream = *mut c_void;

/// The HIP runtime and hipRTC entry points, loaded once.
struct Lib {
    _rt: libloading::Library,
    _rtc: libloading::Library,
    init: unsafe extern "C" fn(c_uint) -> Err,
    get_device_count: unsafe extern "C" fn(*mut c_int) -> Err,
    set_device: unsafe extern "C" fn(c_int) -> Err,
    get_error_string: unsafe extern "C" fn(Err) -> *const c_char,
    stream_create: unsafe extern "C" fn(*mut Stream) -> Err,
    stream_synchronize: unsafe extern "C" fn(Stream) -> Err,
    malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> Err,
    free: unsafe extern "C" fn(*mut c_void) -> Err,
    host_malloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> Err,
    host_free: unsafe extern "C" fn(*mut c_void) -> Err,
    memset_async: unsafe extern "C" fn(*mut c_void, c_int, usize, Stream) -> Err,
    memcpy_htod_async: unsafe extern "C" fn(*mut c_void, *const c_void, usize, Stream) -> Err,
    memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, Stream) -> Err,
    memcpy_dtod_async: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, Stream) -> Err,
    module_load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> Err,
    module_get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> Err,
    #[allow(clippy::type_complexity)]
    module_launch_kernel: unsafe extern "C" fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Stream, *mut *mut c_void, *mut *mut c_void) -> Err,
    rtc_create: unsafe extern "C" fn(*mut *mut c_void, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> Err,
    rtc_compile: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> Err,
    rtc_log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> Err,
    rtc_log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> Err,
    rtc_code_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> Err,
    rtc_code: unsafe extern "C" fn(*mut c_void, *mut c_char) -> Err,
    rtc_destroy: unsafe extern "C" fn(*mut *mut c_void) -> Err,
}

fn open_any(names: &[&str]) -> Result<libloading::Library, DriverError> {
    let mut last = String::new();
    for n in names {
        match unsafe { libloading::Library::new(n) } {
            Ok(l) => return Ok(l),
            Err(e) => last = format!("{n}: {e}"),
        }
    }
    Err(DriverError(format!("cannot load {} ({last})", names[0])))
}

impl Lib {
    fn load() -> Result<Self, DriverError> {
        let rt = open_any(&["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "/opt/rocm/lib/libamdhip64.so"])?;
        let rtc = open_any(&["libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6", "/opt/rocm/lib/libhiprtc.so"])?;
        macro_rules! sym {
            ($lib:expr, $name:literal) => {
                *unsafe { $lib.get(concat!($name, "\0").as_bytes()) }.map_err(|e| DriverError(format!("{}: {e}", $name)))?
            };
        }
        Ok(Self {
            init: sym!(rt, "hipInit"),
            get_device_count: sym!(rt, "hipGetDeviceCount"),
            set_device: sym!(rt, "hipSetDevice"),
            get_error_string: sym!(rt, "hipGetErrorString"),
            stream_create: sym!(rt, "hipStreamCreate"),
            stream_synchronize: sym!(rt, "hipStreamSynchronize"),
            malloc: sym!(rt, "hipMalloc"),
            free: sym!(rt, "hipFree"),
            host_malloc: sym!(rt, "hipHostMalloc"),
            host_free: sym!(rt, "hipHostFree"),
            memset_async: sym!(rt, "hipMemsetAsync"),
            memcpy_htod_async: sym!(rt, "hipMemcpyHtoDAsync"),
            memcpy_dtoh_async: sym!(rt, "hipMemcpyDtoHAsync"),
            memcpy_dtod_async: sym!(rt, "hipMemcpyDtoDAsync"),
            module_load_data: sym!(rt, "hipModuleLoadData"),
            module_get_function: sym!(rt, "hipModuleGetFunction"),
            module_launch_kernel: sym!(rt, "hipModuleLaunchKernel"),
            rtc_create: sym!(rtc, "hiprtcCreateProgram"),
            rtc_compile: sym!(rtc, "hiprtcCompileProgram"),
            rtc_log_size: sym!(rtc, "hiprtcGetProgramLogSize"),
            rtc_log: sym!(rtc, "hiprtcGetProgramLog"),
            rtc_code_size: sym!(rtc, "hiprtcGetCodeSize"),
            rtc_code: sym!(rtc, "hiprtcGetCode"),
            rtc_destroy: sym!(rtc, "hiprtcDestroyProgram"),
            _rt: rt,
            _rtc: rtc,
        })
    }

    fn check(&self, what: &str, code: Err) -> Result<(), DriverError> {
        if code == 0 {
            return Ok(());
        }
        let msg = unsafe {
            let p = (self.get_error_string)(code);
            if p.is_null() { String::new() } else { std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned() }
        };
        Err(DriverError(format!("{what} failed with {code} ({msg})")))
    }
}

fn lib() -> Result<&'static Lib, DriverError> {
    static LIB: OnceLock<Result<Lib, DriverError>> = OnceLock::new();
    LIB.get_or_init(Lib::load).as_ref().map_err(|e| e.clone())
}

/// True if a HIP device can be opened (false without ROCm or device).
pub fn available() -> bool {
    std::panic::catch_unwind(|| CudaContext::new(0).is_ok()).unwrap_or(false)
}

/// A device and the one stream all work of this backend runs on.
pub struct CudaContext {
    lib: &'static Lib,
    stream: Arc<CudaStream>,
}

impl CudaContext {
    pub fn new(ordinal: usize) -> Result<Arc<Self>, DriverError> {
        let lib = lib()?;
        unsafe {
            lib.check("hipInit", (lib.init)(0))?;
            let mut count = 0;
            lib.check("hipGetDeviceCount", (lib.get_device_count)(&mut count))?;
            if (count as usize) <= ordinal {
                return Err(DriverError(format!("no HIP device {ordinal} ({count} found)")));
            }
            lib.check("hipSetDevice", (lib.set_device)(ordinal as c_int))?;
            let mut s: Stream = std::ptr::null_mut();
            lib.check("hipStreamCreate", (lib.stream_create)(&mut s))?;
            Ok(Arc::new(Self { lib, stream: Arc::new(CudaStream { lib, raw: s }) }))
        }
    }

    pub fn default_stream(&self) -> Arc<CudaStream> {
        self.stream.clone()
    }

    /// The same stream (see the module notes on ordering).
    pub fn new_stream(&self) -> Result<Arc<CudaStream>, DriverError> {
        Ok(self.stream.clone())
    }

    /// Page-locked host memory (`hipHostMalloc`).
    ///
    /// # Safety
    /// As in CUDA: the memory is uninitialised until written.
    pub unsafe fn alloc_pinned_with_flags<T: Copy>(&self, len: usize, flags: u32) -> Result<PinnedHostSlice<T>, DriverError> {
        let mut p: *mut c_void = std::ptr::null_mut();
        self.lib.check("hipHostMalloc", unsafe { (self.lib.host_malloc)(&mut p, len * std::mem::size_of::<T>(), flags) })?;
        Ok(PinnedHostSlice { ptr: p as *mut T, len, stream: self.stream.clone() })
    }

    /// Compile HIP/CUDA C source with hipRTC for this device and load the named kernels.
    pub fn compile(&self, src: &str, names: &[&str], options: &[String]) -> Result<Vec<CudaFunction>, DriverError> {
        let lib = self.lib;
        let csrc = CString::new(src).map_err(|e| DriverError(e.to_string()))?;
        let opts: Vec<CString> = options.iter().map(|o| CString::new(o.as_str()).unwrap()).collect();
        let optp: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
        unsafe {
            let mut prog: *mut c_void = std::ptr::null_mut();
            lib.check("hiprtcCreateProgram", (lib.rtc_create)(&mut prog, csrc.as_ptr(), c"kernels.hip".as_ptr(), 0, std::ptr::null(), std::ptr::null()))?;
            let rc = (lib.rtc_compile)(prog, optp.len() as c_int, optp.as_ptr());
            if rc != 0 {
                let mut n = 0usize;
                (lib.rtc_log_size)(prog, &mut n);
                let mut log = vec![0u8; n.max(1)];
                (lib.rtc_log)(prog, log.as_mut_ptr() as *mut c_char);
                (lib.rtc_destroy)(&mut prog);
                return Err(DriverError(format!("hipRTC compile failed ({rc}):\n{}", String::from_utf8_lossy(&log))));
            }
            let mut n = 0usize;
            lib.check("hiprtcGetCodeSize", (lib.rtc_code_size)(prog, &mut n))?;
            let mut code = vec![0u8; n];
            lib.check("hiprtcGetCode", (lib.rtc_code)(prog, code.as_mut_ptr() as *mut c_char))?;
            (lib.rtc_destroy)(&mut prog);
            let mut module: *mut c_void = std::ptr::null_mut();
            lib.check("hipModuleLoadData", (lib.module_load_data)(&mut module, code.as_ptr() as *const c_void))?;
            names
                .iter()
                .map(|n| {
                    let cn = CString::new(*n).unwrap();
                    let mut f: *mut c_void = std::ptr::null_mut();
                    lib.check(n, (lib.module_get_function)(&mut f, module, cn.as_ptr()))?;
                    Ok(CudaFunction { raw: f })
                })
                .collect()
        }
    }
}

/// A kernel (the module stays loaded for the life of the process).
#[derive(Clone)]
pub struct CudaFunction {
    raw: *mut c_void,
}
unsafe impl Send for CudaFunction {}
unsafe impl Sync for CudaFunction {}

pub struct CudaStream {
    lib: &'static Lib,
    raw: Stream,
}
unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

/// A recorded point in a stream; with one stream nothing has to wait for it.
pub struct CudaEvent;

/// Device memory of `len` values.
pub struct CudaSlice<T> {
    ptr: *mut c_void,
    len: usize,
    lib: &'static Lib,
    _t: PhantomData<T>,
}
unsafe impl<T> Send for CudaSlice<T> {}
unsafe impl<T> Sync for CudaSlice<T> {}

impl<T> Drop for CudaSlice<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.lib.free)(self.ptr) };
        }
    }
}

/// A read-only part of device memory.
pub struct CudaView<'a, T> {
    ptr: *mut c_void,
    len: usize,
    _t: PhantomData<&'a T>,
}

/// A writable part of device memory.
pub struct CudaViewMut<'a, T> {
    ptr: *mut c_void,
    len: usize,
    _t: PhantomData<&'a mut T>,
}

fn at<T>(ptr: *mut c_void, r: &Range<usize>, len: usize) -> *mut c_void {
    assert!(r.start <= r.end && r.end <= len, "device range {r:?} out of 0..{len}");
    unsafe { (ptr as *mut u8).add(r.start * std::mem::size_of::<T>()) as *mut c_void }
}

impl<T> CudaSlice<T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn slice(&self, r: Range<usize>) -> CudaView<'_, T> {
        CudaView { ptr: at::<T>(self.ptr, &r, self.len), len: r.end - r.start, _t: PhantomData }
    }
    pub fn slice_mut(&mut self, r: Range<usize>) -> CudaViewMut<'_, T> {
        CudaViewMut { ptr: at::<T>(self.ptr, &r, self.len), len: r.end - r.start, _t: PhantomData }
    }
    pub fn as_view(&self) -> CudaView<'_, T> {
        self.slice(0..self.len)
    }
    pub fn split_at_mut(&mut self, mid: usize) -> (CudaViewMut<'_, T>, CudaViewMut<'_, T>) {
        let (p, n) = (self.ptr, self.len);
        (CudaViewMut { ptr: at::<T>(p, &(0..mid), n), len: mid, _t: PhantomData }, CudaViewMut { ptr: at::<T>(p, &(mid..n), n), len: n - mid, _t: PhantomData })
    }
}

impl<'a, T> CudaView<'a, T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn slice(&self, r: Range<usize>) -> CudaView<'a, T> {
        CudaView { ptr: at::<T>(self.ptr, &r, self.len), len: r.end - r.start, _t: PhantomData }
    }
}

impl<'a, T> CudaViewMut<'a, T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn slice_mut(&mut self, r: Range<usize>) -> CudaViewMut<'_, T> {
        CudaViewMut { ptr: at::<T>(self.ptr, &r, self.len), len: r.end - r.start, _t: PhantomData }
    }
    pub fn slice(&self, r: Range<usize>) -> CudaView<'_, T> {
        CudaView { ptr: at::<T>(self.ptr, &r, self.len), len: r.end - r.start, _t: PhantomData }
    }
    pub fn as_view(&self) -> CudaView<'_, T> {
        CudaView { ptr: self.ptr, len: self.len, _t: PhantomData }
    }
}

/// Anything that names device memory (pointer and length in values).
pub trait DeviceMem<T> {
    fn dptr(&self) -> *mut c_void;
    fn dlen(&self) -> usize;
}
impl<T> DeviceMem<T> for CudaSlice<T> {
    fn dptr(&self) -> *mut c_void {
        self.ptr
    }
    fn dlen(&self) -> usize {
        self.len
    }
}
impl<T> DeviceMem<T> for CudaView<'_, T> {
    fn dptr(&self) -> *mut c_void {
        self.ptr
    }
    fn dlen(&self) -> usize {
        self.len
    }
}
impl<T> DeviceMem<T> for CudaViewMut<'_, T> {
    fn dptr(&self) -> *mut c_void {
        self.ptr
    }
    fn dlen(&self) -> usize {
        self.len
    }
}

/// Page-locked host memory.
pub struct PinnedHostSlice<T> {
    ptr: *mut T,
    len: usize,
    stream: Arc<CudaStream>,
}
unsafe impl<T> Send for PinnedHostSlice<T> {}
unsafe impl<T> Sync for PinnedHostSlice<T> {}

impl<T> PinnedHostSlice<T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The host values, after all issued GPU work (which may write them) has completed.
    pub fn as_slice(&self) -> Result<&[T], DriverError> {
        self.stream.synchronize()?;
        Ok(unsafe { std::slice::from_raw_parts(self.ptr, self.len) })
    }
    pub fn as_mut_slice(&mut self) -> Result<&mut [T], DriverError> {
        self.stream.synchronize()?;
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) })
    }
}

impl<T> Drop for PinnedHostSlice<T> {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        unsafe { (self.stream.lib.host_free)(self.ptr as *mut c_void) };
    }
}

impl CudaStream {
    pub fn synchronize(&self) -> Result<(), DriverError> {
        self.lib.check("hipStreamSynchronize", unsafe { (self.lib.stream_synchronize)(self.raw) })
    }

    pub fn alloc_zeros<T: Copy>(&self, len: usize) -> Result<CudaSlice<T>, DriverError> {
        let bytes = len * std::mem::size_of::<T>();
        let mut p: *mut c_void = std::ptr::null_mut();
        unsafe {
            self.lib.check("hipMalloc", (self.lib.malloc)(&mut p, bytes.max(1)))?;
            self.lib.check("hipMemsetAsync", (self.lib.memset_async)(p, 0, bytes, self.raw))?;
        }
        Ok(CudaSlice { ptr: p, len, lib: self.lib, _t: PhantomData })
    }

    pub fn memset_zeros<T, D: DeviceMem<T> + ?Sized>(&self, dst: &mut D) -> Result<(), DriverError> {
        self.lib.check("hipMemsetAsync", unsafe { (self.lib.memset_async)(dst.dptr(), 0, dst.dlen() * std::mem::size_of::<T>(), self.raw) })
    }

    pub fn clone_htod<T: Copy, S: AsRef<[T]> + ?Sized>(&self, src: &S) -> Result<CudaSlice<T>, DriverError> {
        let src = src.as_ref();
        let mut d = self.alloc_zeros::<T>(src.len())?;
        self.memcpy_htod(src, &mut d)?;
        Ok(d)
    }

    /// Host → device; complete on return (the host memory may be reused at once).
    pub fn memcpy_htod<T: Copy, S: AsRef<[T]> + ?Sized, D: DeviceMem<T> + ?Sized>(&self, src: &S, dst: &mut D) -> Result<(), DriverError> {
        let src = src.as_ref();
        assert!(src.len() <= dst.dlen(), "upload of {} values into {}", src.len(), dst.dlen());
        unsafe {
            self.lib.check("hipMemcpyHtoDAsync", (self.lib.memcpy_htod_async)(dst.dptr(), src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.raw))?;
        }
        self.synchronize()
    }

    /// Device → host; complete on return.
    pub fn memcpy_dtoh<T: Copy, S: DeviceMem<T> + ?Sized, D: AsMut<[T]> + ?Sized>(&self, src: &S, dst: &mut D) -> Result<(), DriverError> {
        let dst = dst.as_mut();
        assert!(dst.len() <= src.dlen(), "download of {} values from {}", dst.len(), src.dlen());
        unsafe {
            self.lib.check("hipMemcpyDtoHAsync", (self.lib.memcpy_dtoh_async)(dst.as_mut_ptr() as *mut c_void, src.dptr(), std::mem::size_of_val(dst), self.raw))?;
        }
        self.synchronize()
    }

    pub fn clone_dtoh<T: Copy + Default, S: DeviceMem<T> + ?Sized>(&self, src: &S) -> Result<Vec<T>, DriverError> {
        let mut v = vec![T::default(); src.dlen()];
        self.memcpy_dtoh(src, &mut v[..])?;
        Ok(v)
    }

    pub fn memcpy_dtod<T, S: DeviceMem<T> + ?Sized, D: DeviceMem<T> + ?Sized>(&self, src: &S, dst: &mut D) -> Result<(), DriverError> {
        assert!(src.dlen() <= dst.dlen(), "device copy of {} values into {}", src.dlen(), dst.dlen());
        self.lib.check("hipMemcpyDtoDAsync", unsafe { (self.lib.memcpy_dtod_async)(dst.dptr(), src.dptr(), src.dlen() * std::mem::size_of::<T>(), self.raw) })
    }

    pub fn record_event(&self, _flags: Option<u32>) -> Result<CudaEvent, DriverError> {
        Ok(CudaEvent)
    }

    pub fn wait(&self, _event: &CudaEvent) -> Result<(), DriverError> {
        Ok(())
    }

    pub fn launch_builder<'a>(&'a self, f: &'a CudaFunction) -> LaunchArgs<'a> {
        LaunchArgs { stream: self, f, args: Vec::new() }
    }
}

/// Grid and block of a launch (as in CUDA).
#[derive(Clone, Copy, Debug)]
pub struct LaunchConfig {
    pub grid_dim: (u32, u32, u32),
    pub block_dim: (u32, u32, u32),
    pub shared_mem_bytes: u32,
}

/// The arguments of one kernel launch, each held as 8 bytes (scalars in the low bytes,
/// little-endian, as the kernel reads them; device memory as its address).
pub struct LaunchArgs<'a> {
    stream: &'a CudaStream,
    f: &'a CudaFunction,
    args: Vec<u64>,
}

/// A value that can be passed to a kernel.
pub trait KernelArg {
    fn bits(&self) -> u64;
}
macro_rules! scalar_arg {
    ($($t:ty),*) => {$(
        impl KernelArg for $t {
            fn bits(&self) -> u64 {
                let mut b = [0u8; 8];
                let v = self.to_le_bytes();
                b[..v.len()].copy_from_slice(&v);
                u64::from_le_bytes(b)
            }
        }
    )*};
}
scalar_arg!(i32, u32, i64, u64, usize, isize, f32, f64);
impl<T> KernelArg for CudaSlice<T> {
    fn bits(&self) -> u64 {
        self.ptr as u64
    }
}
impl<T> KernelArg for CudaView<'_, T> {
    fn bits(&self) -> u64 {
        self.ptr as u64
    }
}
impl<T> KernelArg for CudaViewMut<'_, T> {
    fn bits(&self) -> u64 {
        self.ptr as u64
    }
}

/// `.arg(&x)` and `.arg(&mut x)`, as in CUDA's launch builder.
pub trait PushKernelArg<A> {
    fn arg(&mut self, a: A) -> &mut Self;
}
impl<T: KernelArg + ?Sized> PushKernelArg<&T> for LaunchArgs<'_> {
    fn arg(&mut self, a: &T) -> &mut Self {
        self.args.push(a.bits());
        self
    }
}
impl<T: KernelArg + ?Sized> PushKernelArg<&mut T> for LaunchArgs<'_> {
    fn arg(&mut self, a: &mut T) -> &mut Self {
        self.args.push(a.bits());
        self
    }
}

impl LaunchArgs<'_> {
    /// # Safety
    /// As in CUDA: the arguments must match the kernel's parameters.
    pub unsafe fn launch(&mut self, cfg: LaunchConfig) -> Result<(), DriverError> {
        let mut ptrs: Vec<*mut c_void> = self.args.iter_mut().map(|a| a as *mut u64 as *mut c_void).collect();
        let (g, b) = (cfg.grid_dim, cfg.block_dim);
        let lib = self.stream.lib;
        lib.check("hipModuleLaunchKernel", unsafe {
            (lib.module_launch_kernel)(self.f.raw, g.0, g.1, g.2, b.0, b.1, b.2, cfg.shared_mem_bytes, self.stream.raw, ptrs.as_mut_ptr(), std::ptr::null_mut())
        })
    }
}
