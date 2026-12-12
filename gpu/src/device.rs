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

    /// Architectures NVRTC versions know, newest first (the fallback for a card newer than NVRTC).
    const KNOWN_ARCHS: [i32; 12] = [120, 100, 90, 89, 87, 86, 80, 75, 70, 61, 60, 52];

    /// Compile kernel source for the device of `ctx`, without fused multiply-add, and load the named
    /// functions.
    pub fn compile(ctx: &Arc<CudaContext>, src: &str, names: &[&str]) -> Result<Vec<CudaFunction>, String> {
        let (major, minor) = (
            ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).map_err(|e| format!("{e:?}"))?,
            ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).map_err(|e| format!("{e:?}"))?,
        );
        // The card's own architecture first. An NVRTC older than the card (e.g. 12.4 on a
        // Blackwell card, sm_120) rejects it: then the newest older architecture it accepts; the
        // driver translates that code for the card at load time (PTX is forward compatible).
        let own = major * 10 + minor;
        let mut archs = vec![own];
        archs.extend(KNOWN_ARCHS.iter().copied().filter(|&a| a < own));
        let mut first_err = None;
        let mut ptx = None;
        for a in archs {
            let arch: &'static str = Box::leak(format!("sm_{a}").into_boxed_str());
            let opts = CompileOptions { arch: Some(arch), fmad: Some(false), ..Default::default() };
            match compile_ptx_with_opts(src, opts) {
                Ok(p) => {
                    if a != own {
                        eprintln!("NVRTC does not know sm_{own}; compiled for {arch}, translated by the driver");
                    }
                    ptx = Some(p);
                    break;
                }
                Err(e) => {
                    let msg = format!("{e:?}");
                    let arch_problem = msg.contains("architecture") || msg.contains("arch");
                    first_err.get_or_insert(msg);
                    if !arch_problem {
                        break;
                    }
                }
            }
        }
        let ptx = ptx.ok_or_else(|| format!("NVRTC: {}", first_err.unwrap_or_default()))?;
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
