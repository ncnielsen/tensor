//! GPU (CUDA) evolution — the port of the grid evolution to the RTX 4090
//! (research plan; `08_documentation/gpu_machine_and_port.md`).
//!
//! Kernels are CUDA C, compiled at run time by NVRTC for the device found;
//! the CUDA driver is loaded at run time, so the crate builds on machines
//! without CUDA, where [`gpu_available`] is false and the GPU tests skip.
//!
//! Layout: structure of arrays, field-major (`field * n³ + point`, point index
//! `(ix·n + iy)·n + iz`), so neighbouring threads read neighbouring memory.
//!
//! Module 1 (this file): infrastructure, checked on the scalar wave equation
//! in first-order form, ∂_t φ = Π, ∂_t Π = ∇²φ, on a periodic grid with the
//! 4th-order Laplacian, 6th-order Kreiss–Oliger dissipation (ε/64h)·Σ_axes
//! (u₊₃ − 6u₊₂ + 15u₊₁ − 20u + 15u₋₁ − 6u₋₂ + u₋₃) — the stencils of the Z4c
//! grid — and classical RK4. [`cpu_wave_rk4`] is the CPU reference.

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::sync::Arc;

/// True if a CUDA device can be opened (false without driver or device).
pub fn gpu_available() -> bool {
    std::panic::catch_unwind(|| CudaContext::new(0).is_ok()).unwrap_or(false)
}

const WAVE_SRC: &str = r#"
__device__ __forceinline__ int wrap(int i, int n) { return i < 0 ? i + n : (i >= n ? i - n : i); }

// r = rhs(u) for u = (phi, Pi), periodic, field-major layout.
extern "C" __global__ void wave_rhs(const double* __restrict__ u, double* __restrict__ r,
                                    int n, double h, double eps_ko) {
    long npts = (long)n * n * n;
    long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npts) return;
    int iz = p % n, iy = (p / n) % n, ix = p / ((long)n * n);
    const double* phi = u;
    const double* pi = u + npts;
    #define IDX(x, y, z) (((long)wrap(x, n) * n + wrap(y, n)) * n + wrap(z, n))
    double lap = 0.0;
    double h2 = h * h;
    // 4th-order second derivatives, axis by axis (same order of terms as the CPU)
    for (int a = 0; a < 3; a++) {
        int dx = a == 0, dy = a == 1, dz = a == 2;
        double um2 = phi[IDX(ix - 2 * dx, iy - 2 * dy, iz - 2 * dz)];
        double um1 = phi[IDX(ix - dx, iy - dy, iz - dz)];
        double u0 = phi[p];
        double up1 = phi[IDX(ix + dx, iy + dy, iz + dz)];
        double up2 = phi[IDX(ix + 2 * dx, iy + 2 * dy, iz + 2 * dz)];
        lap += (-up2 + 16.0 * up1 - 30.0 * u0 + 16.0 * um1 - um2) / (12.0 * h2);
    }
    double rphi = pi[p];
    double rpi = lap;
    if (eps_ko != 0.0) {
        double scale = eps_ko / (64.0 * h);
        for (int f = 0; f < 2; f++) {
            const double* v = u + f * npts;
            double s = 0.0;
            for (int a = 0; a < 3; a++) {
                int dx = a == 0, dy = a == 1, dz = a == 2;
                #define V(k) v[IDX(ix + (k) * dx, iy + (k) * dy, iz + (k) * dz)]
                s += V(3) - 6.0 * V(2) + 15.0 * V(1) - 20.0 * V(0) + 15.0 * V(-1) - 6.0 * V(-2) + V(-3);
                #undef V
            }
            if (f == 0) rphi += scale * s; else rpi += scale * s;
        }
    }
    r[p] = rphi;
    r[p + npts] = rpi;
    #undef IDX
}

// RK4 stage: tmp = y0 + a·k, acc += b·k (len values).
extern "C" __global__ void rk_stage(const double* __restrict__ y0, const double* __restrict__ k,
                                    double* __restrict__ tmp, double* __restrict__ acc,
                                    double a, double b, long len) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    tmp[i] = y0[i] + a * k[i];
    acc[i] += b * k[i];
}
"#;

/// The CUDA context, a stream and a compiled module.
pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
}

impl Gpu {
    /// Open device 0.
    pub fn new() -> Result<Self, String> {
        let ctx = CudaContext::new(0).map_err(|e| format!("CUDA: {e:?}"))?;
        let stream = ctx.default_stream();
        Ok(Self { ctx, stream })
    }

    /// Compile CUDA C source for this device and load the named functions.
    /// `fmad = false` keeps a·b + c as two roundings, as on the CPU.
    pub fn load(&self, src: &str, names: &[&str]) -> Result<Vec<CudaFunction>, String> {
        let (major, minor) = (
            self.ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).map_err(|e| format!("{e:?}"))?,
            self.ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).map_err(|e| format!("{e:?}"))?,
        );
        let arch: &'static str = Box::leak(format!("sm_{major}{minor}").into_boxed_str());
        let opts = CompileOptions { arch: Some(arch), fmad: Some(false), ..Default::default() };
        let ptx = compile_ptx_with_opts(src, opts).map_err(|e| format!("NVRTC: {e:?}"))?;
        let module = self.ctx.load_module(ptx).map_err(|e| format!("load: {e:?}"))?;
        names.iter().map(|n| module.load_function(n).map_err(|e| format!("{n}: {e:?}"))).collect()
    }
}

fn blocks(len: usize) -> LaunchConfig {
    let threads = 256u32;
    LaunchConfig { grid_dim: (len.div_ceil(threads as usize) as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }
}

/// The scalar wave on the GPU (module 1 of the port).
pub struct GpuWave {
    gpu: Gpu,
    rhs: CudaFunction,
    stage: CudaFunction,
    n: usize,
    h: f64,
    y: CudaSlice<f64>,
    tmp: CudaSlice<f64>,
    k: CudaSlice<f64>,
    acc: CudaSlice<f64>,
}

impl GpuWave {
    /// `phi`, `pi`: n³ values each (index (ix·n + iy)·n + iz).
    pub fn new(n: usize, h: f64, phi: &[f64], pi: &[f64]) -> Result<Self, String> {
        let gpu = Gpu::new()?;
        let f = gpu.load(WAVE_SRC, &["wave_rhs", "rk_stage"])?;
        let host: Vec<f64> = phi.iter().chain(pi.iter()).copied().collect();
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let y = gpu.stream.clone_htod(&host).map_err(e)?;
        let len = host.len();
        let tmp = gpu.stream.alloc_zeros::<f64>(len).map_err(e)?;
        let k = gpu.stream.alloc_zeros::<f64>(len).map_err(e)?;
        let acc = gpu.stream.alloc_zeros::<f64>(len).map_err(e)?;
        Ok(Self { rhs: f[0].clone(), stage: f[1].clone(), gpu, n, h, y, tmp, k, acc })
    }

    fn launch_rhs(&mut self, from_tmp: bool, eps_ko: f64) -> Result<(), String> {
        let npts = self.n * self.n * self.n;
        let (n, h) = (self.n as i32, self.h);
        let mut b = self.gpu.stream.launch_builder(&self.rhs);
        b.arg(if from_tmp { &self.tmp } else { &self.y });
        b.arg(&mut self.k);
        b.arg(&n);
        b.arg(&h);
        b.arg(&eps_ko);
        unsafe { b.launch(blocks(npts)) }.map(|_| ()).map_err(|e| format!("{e:?}"))
    }

    fn launch_stage(&mut self, a: f64, b_: f64) -> Result<(), String> {
        let len = 2 * self.n * self.n * self.n;
        let l = len as i64;
        let mut b = self.gpu.stream.launch_builder(&self.stage);
        b.arg(&self.y);
        b.arg(&self.k);
        b.arg(&mut self.tmp);
        b.arg(&mut self.acc);
        b.arg(&a);
        b.arg(&b_);
        b.arg(&l);
        unsafe { b.launch(blocks(len)) }.map(|_| ()).map_err(|e| format!("{e:?}"))
    }

    /// One classical RK4 step.
    pub fn step_rk4(&mut self, dt: f64, eps_ko: f64) -> Result<(), String> {
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        self.gpu.stream.memcpy_dtod(&self.y, &mut self.acc).map_err(e)?;
        // k1 = f(y); tmp = y + dt/2 k1; acc += dt/6 k1
        self.launch_rhs(false, eps_ko)?;
        self.launch_stage(0.5 * dt, dt / 6.0)?;
        self.launch_rhs(true, eps_ko)?;
        self.launch_stage(0.5 * dt, dt / 3.0)?;
        self.launch_rhs(true, eps_ko)?;
        self.launch_stage(dt, dt / 3.0)?;
        self.launch_rhs(true, eps_ko)?;
        self.launch_stage(0.0, dt / 6.0)?;
        std::mem::swap(&mut self.y, &mut self.acc);
        Ok(())
    }

    /// Copy (φ, Π) back to the host.
    pub fn download(&self) -> Result<(Vec<f64>, Vec<f64>), String> {
        let v = self.gpu.stream.clone_dtoh(&self.y).map_err(|e| format!("{e:?}"))?;
        let npts = self.n * self.n * self.n;
        Ok((v[..npts].to_vec(), v[npts..].to_vec()))
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.gpu.stream.synchronize().map_err(|e| format!("{e:?}"))
    }
}

/// CPU reference: the same right-hand side, dissipation and RK4 (same
/// order of operations as the kernels).
pub fn cpu_wave_rk4(n: usize, h: f64, phi: &mut [f64], pi: &mut [f64], dt: f64, eps_ko: f64) {
    let npts = n * n * n;
    let wrap = |i: isize| i.rem_euclid(n as isize) as usize;
    let rhs = |u: &[f64], r: &mut [f64]| {
        let (ph, pv) = u.split_at(npts);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let p = (ix * n + iy) * n + iz;
                    let at = |v: &[f64], a: usize, k: isize| {
                        let (mut x, mut y, mut z) = (ix as isize, iy as isize, iz as isize);
                        match a {
                            0 => x += k,
                            1 => y += k,
                            _ => z += k,
                        }
                        v[(wrap(x) * n + wrap(y)) * n + wrap(z)]
                    };
                    let mut lap = 0.0;
                    for a in 0..3 {
                        lap += (-at(ph, a, 2) + 16.0 * at(ph, a, 1) - 30.0 * ph[p] + 16.0 * at(ph, a, -1) - at(ph, a, -2)) / (12.0 * h * h);
                    }
                    let mut rphi = pv[p];
                    let mut rpi = lap;
                    if eps_ko != 0.0 {
                        let scale = eps_ko / (64.0 * h);
                        for (f, v) in [ph, pv].into_iter().enumerate() {
                            let mut s = 0.0;
                            for a in 0..3 {
                                let w = |k| at(v, a, k);
                                s += w(3) - 6.0 * w(2) + 15.0 * w(1) - 20.0 * w(0) + 15.0 * w(-1) - 6.0 * w(-2) + w(-3);
                            }
                            if f == 0 {
                                rphi += scale * s;
                            } else {
                                rpi += scale * s;
                            }
                        }
                    }
                    r[p] = rphi;
                    r[p + npts] = rpi;
                }
            }
        }
    };
    let y: Vec<f64> = phi.iter().chain(pi.iter()).copied().collect();
    let mut acc = y.clone();
    let mut tmp = vec![0.0; 2 * npts];
    let mut k = vec![0.0; 2 * npts];
    for (src_tmp, a, b) in [(false, 0.5 * dt, dt / 6.0), (true, 0.5 * dt, dt / 3.0), (true, dt, dt / 3.0), (true, 0.0, dt / 6.0)] {
        if src_tmp {
            rhs(&tmp, &mut k);
        } else {
            rhs(&y, &mut k);
        }
        for i in 0..2 * npts {
            tmp[i] = y[i] + a * k[i];
            acc[i] += b * k[i];
        }
    }
    phi.copy_from_slice(&acc[..npts]);
    pi.copy_from_slice(&acc[npts..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth periodic initial state on [0, 1)³.
    fn initial(n: usize) -> (f64, Vec<f64>, Vec<f64>) {
        let h = 1.0 / n as f64;
        let tau = 2.0 * std::f64::consts::PI;
        let mut phi = vec![0.0; n * n * n];
        let mut pi = vec![0.0; n * n * n];
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let (x, y, z) = (ix as f64 * h, iy as f64 * h, iz as f64 * h);
                    let p = (ix * n + iy) * n + iz;
                    phi[p] = (tau * x).sin() * (tau * y).cos() + 0.3 * (2.0 * tau * z).sin() + 0.1 * (tau * (x + y + z)).cos().powi(3);
                    pi[p] = 0.5 * (tau * y).sin() * (tau * z).sin();
                }
            }
        }
        (h, phi, pi)
    }

    /// GP1: the GPU wave evolution equals the CPU reference to round-off.
    #[test]
    fn gpu_wave_matches_cpu() {
        if !gpu_available() {
            println!("GP1 skipped: no CUDA device");
            return;
        }
        let n = 40;
        let (h, phi0, pi0) = initial(n);
        let (dt, steps, eps) = (0.25 * h, 40, 0.1);
        let (mut phi, mut pi) = (phi0.clone(), pi0.clone());
        for _ in 0..steps {
            cpu_wave_rk4(n, h, &mut phi, &mut pi, dt, eps);
        }
        let mut g = GpuWave::new(n, h, &phi0, &pi0).unwrap();
        for _ in 0..steps {
            g.step_rk4(dt, eps).unwrap();
        }
        let (gphi, gpi) = g.download().unwrap();
        let scale = phi.iter().chain(pi.iter()).fold(0.0f64, |m, v| m.max(v.abs()));
        let diff = phi.iter().zip(&gphi).chain(pi.iter().zip(&gpi)).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        println!("GP1 GPU vs CPU wave, n = {n}, {steps} RK4 steps: max |Δ| = {diff:.2e} (scale {scale:.2})");
        assert!(diff < 1e-12 * scale, "GPU and CPU differ by {diff:.2e}");
    }

    /// GP2: GPU throughput on a large grid (reported, not asserted).
    #[test]
    fn gpu_wave_throughput() {
        if !gpu_available() {
            println!("GP2 skipped: no CUDA device");
            return;
        }
        let n = 256;
        let (h, phi0, pi0) = initial(n);
        let mut g = GpuWave::new(n, h, &phi0, &pi0).unwrap();
        g.step_rk4(0.25 * h, 0.1).unwrap();
        g.synchronize().unwrap();
        let steps = 20;
        let t = std::time::Instant::now();
        for _ in 0..steps {
            g.step_rk4(0.25 * h, 0.1).unwrap();
        }
        g.synchronize().unwrap();
        let s = t.elapsed().as_secs_f64() / steps as f64;
        println!("GP2 GPU wave, n = {n} ({} M points): {:.2} ms per RK4 step, {:.2} ns per point per RHS", n * n * n / 1_000_000, 1e3 * s, 1e9 * s / (4.0 * (n * n * n) as f64));
        assert!(s.is_finite());
    }
}
