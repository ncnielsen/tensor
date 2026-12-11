//! The GPU programming interface the crate uses, in one place, so that a second vendor can sit
//! behind it (roadmap 3x: AMD through HIP, next to CUDA).
//!
//! The rest of the crate uses only the names exported here. With CUDA (the default) they are the
//! `cudarc` types themselves, so the CUDA path is the same code as before this module existed. A
//! HIP backend provides types with the same names and methods (HIP's API mirrors CUDA's one to one);
//! the kernels are shared: CUDA C without warp intrinsics, shared memory or atomics, which hipRTC
//! compiles as it is.
//!
//! Bit-for-bit agreement with the CPU requires that the compiler does not fuse a·b + c into one
//! rounding: NVRTC `fmad = false` (and `-ffp-contract=off` for hipRTC).

#[cfg(not(feature = "hip"))]
pub use cuda::*;
#[cfg(feature = "hip")]
pub use hip::*;

#[cfg(not(feature = "hip"))]
mod cuda {
    pub use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, DriverError, LaunchConfig, PinnedHostSlice, PushKernelArg};
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
    use std::sync::Arc;

    /// The backend's name, for messages and the device table.
    pub const BACKEND: &str = "CUDA";

    /// True if a device can be opened (false without driver or device).
    pub fn available() -> bool {
        std::panic::catch_unwind(|| CudaContext::new(0).is_ok()).unwrap_or(false)
    }

    /// Compile kernel source for the device of `ctx`, without fused multiply-add, and load the named
    /// functions.
    pub fn compile(ctx: &Arc<CudaContext>, src: &str, names: &[&str]) -> Result<Vec<CudaFunction>, String> {
        let (major, minor) = (
            ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).map_err(|e| format!("{e:?}"))?,
            ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).map_err(|e| format!("{e:?}"))?,
        );
        let arch: &'static str = Box::leak(format!("sm_{major}{minor}").into_boxed_str());
        let opts = CompileOptions { arch: Some(arch), fmad: Some(false), ..Default::default() };
        let ptx = compile_ptx_with_opts(src, opts).map_err(|e| format!("NVRTC: {e:?}"))?;
        let module = ctx.load_module(ptx).map_err(|e| format!("load: {e:?}"))?;
        names.iter().map(|n| module.load_function(n).map_err(|e| format!("{n}: {e:?}"))).collect()
    }
}

#[cfg(feature = "hip")]
mod hip {
    pub use crate::hip::*;
    use std::sync::Arc;

    /// Compile kernel source with hipRTC for the device of `ctx`, without fused multiply-add
    /// (`-ffp-contract=off`, as NVRTC's fmad = false), and load the named functions. The target
    /// is the current device's; `NR_HIP_ARCH` (e.g. gfx1201) sets it explicitly.
    pub fn compile(ctx: &Arc<CudaContext>, src: &str, names: &[&str]) -> Result<Vec<CudaFunction>, String> {
        let mut opts = vec!["-O3".to_string(), "-ffp-contract=off".to_string()];
        if let Ok(arch) = std::env::var("NR_HIP_ARCH") {
            opts.push(format!("--offload-arch={arch}"));
        }
        ctx.compile(src, names, &opts).map_err(|e| format!("{e:?}"))
    }
}
