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

// ---------------------------------------------------------------------------
// Module 2: the Z4c right-hand side
// ---------------------------------------------------------------------------

/// CUDA source of the Z4c right-hand side.
pub const Z4C_SRC: &str = include_str!("z4c.cu");

/// Width of the Sommerfeld band (as in `solver::z4c_grid`).
pub const BAND: usize = 3;

/// Point-major (`p * nf + f`, as in `Z4cGrid::raw`) → field-major (`f * npts + p`).
pub fn to_field_major(data: &[f64], nf: usize) -> Vec<f64> {
    let npts = data.len() / nf;
    let mut out = vec![0.0; data.len()];
    for p in 0..npts {
        for f in 0..nf {
            out[f * npts + p] = data[p * nf + f];
        }
    }
    out
}

/// Field-major → point-major.
pub fn to_point_major(data: &[f64], nf: usize) -> Vec<f64> {
    let npts = data.len() / nf;
    let mut out = vec![0.0; data.len()];
    for p in 0..npts {
        for f in 0..nf {
            out[p * nf + f] = data[f * npts + p];
        }
    }
    out
}

/// Z4c fields on the GPU and the right-hand-side kernel (interior points).
pub struct GpuZ4c {
    gpu: Gpu,
    rhs_fn: CudaFunction,
    n: usize,
    h: f64,
    nf: usize,
    band_fn: CudaFunction,
    /// NewRad weights (r_int/r)^power at band points (None: plain Sommerfeld).
    radpower: Option<f64>,
    w: CudaSlice<f64>,
    axpy_to: CudaFunction,
    axpy_inplace: CudaFunction,
    pub u: CudaSlice<f64>,
    pub r: CudaSlice<f64>,
    /// RK4 work arrays (allocated on the first step).
    stage: Option<CudaSlice<f64>>,
    acc: Option<CudaSlice<f64>>,
    kphys_fn: CudaFunction,
    weyl_fn: CudaFunction,
    sample_fn: CudaFunction,
    /// Physical K_ij (6 fields) and the Weyl fields (12 per point, point-major),
    /// allocated on the first `weyl` call.
    kp: Option<CudaSlice<f64>>,
    weyl: Option<CudaSlice<f64>>,
    /// Registered spheres: stencil bases, weights, output, node count.
    spheres: Vec<(CudaSlice<i32>, CudaSlice<f64>, CudaSlice<f64>, usize)>,
}

impl GpuZ4c {
    /// Upload point-major data with `nf` fields per point (22: vacuum).
    pub fn new(n: usize, h: f64, nf: usize, point_major: &[f64]) -> Result<Self, String> {
        assert_eq!(point_major.len(), n * n * n * nf);
        let gpu = Gpu::new()?;
        let f = gpu.load(Z4C_SRC, &["z4c_rhs_interior", "z4c_rhs_band", "axpy_to", "axpy_inplace", "kphys_kernel", "weyl_kernel", "sample_nodes"])?;
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let u = gpu.stream.clone_htod(&to_field_major(point_major, nf)).map_err(e)?;
        let r = gpu.stream.alloc_zeros::<f64>(point_major.len()).map_err(e)?;
        let w = gpu.stream.alloc_zeros::<f64>(n * n * n).map_err(e)?;
        Ok(Self {
            rhs_fn: f[0].clone(),
            band_fn: f[1].clone(),
            axpy_to: f[2].clone(),
            axpy_inplace: f[3].clone(),
            gpu,
            n,
            h,
            nf,
            radpower: None,
            w,
            u,
            r,
            stage: None,
            acc: None,
            kphys_fn: f[4].clone(),
            weyl_fn: f[5].clone(),
            sample_fn: f[6].clone(),
            kp: None,
            weyl: None,
            spheres: Vec::new(),
        })
    }

    /// NewRad power for the band (None: plain Sommerfeld), as
    /// `Z4cGrid::set_radpower`. The weights (r_int/r)^power are computed here
    /// on the CPU, with the CPU's `powf`, so the band agrees bit for bit.
    pub fn set_radpower(&mut self, power: Option<f64>) -> Result<(), String> {
        self.radpower = power;
        if let Some(pw) = power {
            let (n, h) = (self.n, self.h);
            let c = |i: usize| solver::boundary::coord(i, n, h);
            let clamp = |i: usize| i.clamp(BAND, n - BAND - 1);
            let mut w = vec![0.0; n * n * n];
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        if !solver::boundary::in_band(ix, iy, iz, n, BAND) {
                            continue;
                        }
                        let r = (c(ix).powi(2) + c(iy).powi(2) + c(iz).powi(2)).sqrt();
                        let (x, y, z) = (c(clamp(ix)), c(clamp(iy)), c(clamp(iz)));
                        let r_int = (x * x + y * y + z * z).sqrt();
                        w[(ix * n + iy) * n + iz] = (r_int / r).powf(pw);
                    }
                }
            }
            self.w = self.gpu.stream.clone_htod(&w).map_err(|e| format!("{e:?}"))?;
        }
        Ok(())
    }

    /// The full right-hand side r = rhs(u): interior, then the boundary band.
    pub fn rhs(&mut self, p: &solver::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
        self.rhs_of(false, p, eps_ko)
    }

    /// r = rhs(u), or rhs(stage) if `from_stage`.
    fn rhs_of(&mut self, from_stage: bool, p: &solver::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
        self.rhs_interior_of(from_stage, p, eps_ko)?;
        let (n, band, nf) = (self.n as i32, BAND as i32, self.nf as i32);
        let newrad = self.radpower.is_some() as i32;
        let src = if from_stage { self.stage.as_ref().unwrap() } else { &self.u };
        let mut b = self.gpu.stream.launch_builder(&self.band_fn);
        b.arg(src);
        b.arg(&mut self.r);
        b.arg(&self.w);
        b.arg(&n).arg(&band).arg(&nf).arg(&self.h).arg(&newrad);
        unsafe { b.launch(blocks(self.n * self.n * self.n)) }.map(|_| ()).map_err(|e| format!("{e:?}"))
    }

    /// r = rhs(u) at interior points (band points are left as they are).
    pub fn rhs_interior(&mut self, p: &solver::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
        self.rhs_interior_of(false, p, eps_ko)
    }

    fn rhs_interior_of(&mut self, from_stage: bool, p: &solver::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
        let m = self.n - 2 * BAND;
        let (n, band, nf) = (self.n as i32, BAND as i32, self.nf as i32);
        let flags = [p.evolve_lapse as i32, p.harmonic as i32, p.evolve_shift as i32];
        let src = if from_stage { self.stage.as_ref().unwrap() } else { &self.u };
        let mut b = self.gpu.stream.launch_builder(&self.rhs_fn);
        b.arg(src);
        b.arg(&mut self.r);
        b.arg(&n).arg(&band).arg(&nf).arg(&self.h).arg(&eps_ko);
        b.arg(&p.kappa1).arg(&p.kappa2).arg(&p.eta);
        b.arg(&flags[0]).arg(&flags[1]).arg(&flags[2]);
        let cfg = LaunchConfig { grid_dim: ((m * m * m).div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| format!("{e:?}"))
    }

    /// One classical RK4 step, in the operations and order of
    /// `Z4cGrid::step_rk4`: acc = k₁; stage = y + (dt/2)k₁; acc += 2k₂;
    /// stage = y + (dt/2)k₂; acc += 2k₃; stage = y + dt·k₃; acc += k₄;
    /// y += (dt/6)·acc.
    pub fn step_rk4(&mut self, dt: f64, p: &solver::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
        let len = self.n * self.n * self.n * self.nf;
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        if self.stage.is_none() {
            self.stage = Some(self.gpu.stream.alloc_zeros::<f64>(len).map_err(e)?);
            self.acc = Some(self.gpu.stream.alloc_zeros::<f64>(len).map_err(e)?);
        }
        let l = len as i64;
        let cfg = blocks(len);
        // k1
        self.rhs_of(false, p, eps_ko)?;
        self.gpu.stream.memcpy_dtod(&self.r, self.acc.as_mut().unwrap()).map_err(e)?;
        for (c_stage, c_acc) in [(0.5 * dt, 2.0), (0.5 * dt, 2.0), (dt, 1.0)] {
            // stage = y + c_stage·k (k = r from the previous rhs)
            let mut b = self.gpu.stream.launch_builder(&self.axpy_to);
            b.arg(&self.u).arg(&self.r).arg(self.stage.as_mut().unwrap()).arg(&c_stage).arg(&l);
            unsafe { b.launch(cfg) }.map_err(e)?;
            self.rhs_of(true, p, eps_ko)?;
            let mut b = self.gpu.stream.launch_builder(&self.axpy_inplace);
            b.arg(self.acc.as_mut().unwrap()).arg(&self.r).arg(&c_acc).arg(&l);
            unsafe { b.launch(cfg) }.map_err(e)?;
        }
        let c = dt / 6.0;
        let mut b = self.gpu.stream.launch_builder(&self.axpy_inplace);
        b.arg(&mut self.u).arg(self.acc.as_ref().unwrap()).arg(&c).arg(&l);
        unsafe { b.launch(cfg) }.map(|_| ()).map_err(e)
    }

    /// The evolved fields, point-major (as `Z4cGrid::raw`).
    pub fn download_state(&self, out: &mut [f64]) -> Result<(), String> {
        let v = self.gpu.stream.clone_dtoh(&self.u).map_err(|e| format!("{e:?}"))?;
        let (nf, npts) = (self.nf, self.n * self.n * self.n);
        assert_eq!(out.len(), v.len());
        use rayon::prelude::*;
        out.par_chunks_mut(nf).enumerate().for_each(|(p, row)| {
            for (f, x) in row.iter_mut().enumerate() {
                *x = v[f * npts + p];
            }
        });
        Ok(())
    }

    /// The Weyl fields E_ij, B_ij of the current state on the GPU
    /// (as `Z4cGrid::weyl_fields`: zero within two cells of the interior's edge).
    pub fn weyl(&mut self) -> Result<(), String> {
        let (n, npts) = (self.n, self.n * self.n * self.n);
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        if self.kp.is_none() {
            self.kp = Some(self.gpu.stream.alloc_zeros::<f64>(6 * npts).map_err(e)?);
            self.weyl = Some(self.gpu.stream.alloc_zeros::<f64>(12 * npts).map_err(e)?);
        }
        let ni = n as i32;
        let mut b = self.gpu.stream.launch_builder(&self.kphys_fn);
        b.arg(&self.u).arg(self.kp.as_mut().unwrap()).arg(&ni);
        unsafe { b.launch(blocks(npts)) }.map_err(e)?;
        let (lo, hi) = ((BAND + 2) as i32, (n - BAND - 2) as i32);
        let m = (hi - lo).max(0) as usize;
        let mut b = self.gpu.stream.launch_builder(&self.weyl_fn);
        b.arg(&self.u).arg(self.kp.as_ref().unwrap()).arg(self.weyl.as_mut().unwrap()).arg(&ni).arg(&lo).arg(&hi).arg(&self.h);
        let cfg = LaunchConfig { grid_dim: ((m * m * m).div_ceil(128).max(1) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.map(|_| ()).map_err(e)
    }

    /// The Weyl fields, point-major (12 per point), as `Z4cGrid::weyl_fields`.
    pub fn download_weyl(&self) -> Result<Vec<f64>, String> {
        self.gpu.stream.clone_dtoh(self.weyl.as_ref().ok_or("weyl not computed")?).map_err(|e| format!("{e:?}"))
    }

    /// Register sphere nodes for [`Self::sample_sphere`]; the interpolation
    /// stencils are computed here with `solver::sphere::axis_stencil`.
    pub fn register_sphere(&mut self, nodes: &[[f64; 3]]) -> Result<usize, String> {
        let (n, h) = (self.n, self.h);
        let mut base = Vec::with_capacity(3 * nodes.len());
        let mut wts = Vec::with_capacity(12 * nodes.len());
        for x in nodes {
            for c in x {
                let (b, w) = solver::sphere::axis_stencil(*c, n, h).ok_or("sphere outside the grid")?;
                base.push(b as i32);
                wts.extend_from_slice(&w);
            }
        }
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let b = self.gpu.stream.clone_htod(&base).map_err(e)?;
        let w = self.gpu.stream.clone_htod(&wts).map_err(e)?;
        let out = self.gpu.stream.alloc_zeros::<f64>(12 * nodes.len().max(1)).map_err(e)?;
        self.spheres.push((b, w, out, nodes.len()));
        Ok(self.spheres.len() - 1)
    }

    /// The 12 Weyl components interpolated to the nodes of sphere `id`
    /// (after [`Self::weyl`]), bitwise as `solver::sphere::interpolate`.
    pub fn sample_sphere(&mut self, id: usize) -> Result<Vec<[f64; 12]>, String> {
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let ni = self.n as i32;
        let (b, w, out, nodes) = &mut self.spheres[id];
        let nodes_i = *nodes as i32;
        let mut l = self.gpu.stream.launch_builder(&self.sample_fn);
        l.arg(self.weyl.as_ref().ok_or("weyl not computed")?).arg(&*b).arg(&*w).arg(&mut *out).arg(&ni).arg(&nodes_i);
        unsafe { l.launch(blocks(12 * *nodes)) }.map_err(e)?;
        let v = self.gpu.stream.clone_dtoh(&*out).map_err(e)?;
        Ok((0..*nodes).map(|q| std::array::from_fn(|c| v[12 * q + c])).collect())
    }

    /// The right-hand side, point-major.
    pub fn download_rhs(&self) -> Result<Vec<f64>, String> {
        let v = self.gpu.stream.clone_dtoh(&self.r).map_err(|e| format!("{e:?}"))?;
        Ok(to_point_major(&v, self.nf))
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.gpu.stream.synchronize().map_err(|e| format!("{e:?}"))
    }
}

#[cfg(test)]
mod z4c_tests {
    use super::*;
    use solver::z4c::{Z4C_FIELDS, Z4cParams};
    use solver::z4c_grid::{Z4cBoundary, Z4cGrid};

    /// A curved, non-stationary vacuum-like state with lapse, shift and every
    /// field perturbed (constraints violated on purpose, so every term of
    /// the equations contributes).
    fn test_grid(n: usize, h: f64) -> Z4cGrid {
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
        g.fill_from_adm(|x| {
            let f = (0.7 * x[0]).sin() * (0.4 * x[1]).cos() + 0.3 * (0.5 * x[2]).sin();
            let gam = [1.0 + 0.2 * f, 0.05 * x[0].cos(), 0.03 * f, 1.1 - 0.1 * f, 0.04 * x[1].sin(), 0.9 + 0.15 * f * f];
            let k = [0.1 * f, -0.02, 0.03 * x[2].cos(), 0.05, 0.01 * f, -0.07 * f];
            let alpha = 1.0 - 0.1 * (0.3 * x[1]).cos() * f;
            let beta = [0.05 * (0.6 * x[2]).sin(), -0.03 * f, 0.02 * (0.5 * x[0]).cos() - 0.01];
            (gam, k, alpha, beta)
        });
        let st = Z4C_FIELDS;
        let raw = g.raw_mut();
        for p in 0..n * n * n {
            for f in 0..st {
                raw[p * st + f] += 1e-3 * ((p % 97) as f64 * 0.37 + f as f64 * 1.3).sin();
            }
        }
        g
    }

    fn compare(n: usize, cpu: &[f64], gpu: &[f64]) -> (f64, f64, usize) {
        let st = Z4C_FIELDS;
        let (mut diff, mut scale, mut ndiff) = (0.0f64, 0.0f64, 0);
        for ix in BAND..n - BAND {
            for iy in BAND..n - BAND {
                for iz in BAND..n - BAND {
                    let p = (ix * n + iy) * n + iz;
                    for f in 0..st {
                        let (a, b) = (cpu[p * st + f], gpu[p * st + f]);
                        scale = scale.max(a.abs());
                        diff = diff.max((a - b).abs());
                        if a != b {
                            ndiff += 1;
                        }
                    }
                }
            }
        }
        (diff, scale, ndiff)
    }

    /// GP3: the GPU Z4c right-hand side equals the CPU's at every interior
    /// point, for the production gauge and for harmonic slicing with frozen
    /// shift and κ₂ ≠ 0.
    #[test]
    fn gpu_z4c_rhs_matches_cpu() {
        if !gpu_available() {
            println!("GP3 skipped: no CUDA device");
            return;
        }
        let (n, h) = (25, 0.3);
        let g = test_grid(n, h);
        let mut gz = GpuZ4c::new(n, h, Z4C_FIELDS, g.raw()).unwrap();
        let variants = [
            ("1+log, Gamma-driver", Z4cParams::default(), 0.1),
            ("harmonic, frozen shift", Z4cParams { kappa2: 0.3, harmonic: true, evolve_shift: false, ..Z4cParams::default() }, 0.0),
            ("frozen lapse", Z4cParams { evolve_lapse: false, ..Z4cParams::default() }, 0.2),
        ];
        for (name, p, eps) in variants {
            let cpu = g.rhs(&p, eps);
            gz.rhs_interior(&p, eps).unwrap();
            let gpu = gz.download_rhs().unwrap();
            let (diff, scale, ndiff) = compare(n, &cpu, &gpu);
            println!("GP3 Z4c rhs ({name}), n = {n}: max |Δ| = {diff:.2e} (scale {scale:.2e}), {ndiff} values differ");
            assert!(diff <= 1e-13 * scale, "{name}: GPU and CPU differ by {diff:.2e}");
        }
    }

    /// GP5: Einstein–Maxwell with the boundary band: the full right-hand side
    /// (interior and band, all 28 fields) equals the CPU's at every point,
    /// with the plain Sommerfeld band and with NewRad (power 4).
    #[test]
    fn gpu_einstein_maxwell_band_matches_cpu() {
        if !gpu_available() {
            println!("GP5 skipped: no CUDA device");
            return;
        }
        let (n, h) = (25, 0.3);
        let base = test_grid(n, h);
        let mut g = Z4cGrid::new_with_maxwell(n, h, Z4cBoundary::Sommerfeld);
        let st = Z4C_FIELDS + 6;
        {
            let (src, dst) = (base.raw(), g.raw_mut());
            for p in 0..n * n * n {
                dst[p * st..p * st + Z4C_FIELDS].copy_from_slice(&src[p * Z4C_FIELDS..(p + 1) * Z4C_FIELDS]);
            }
        }
        g.fill_em(|x| {
            let env = (-(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) / 4.0).exp();
            ([0.3 * env * x[1], -0.2 * env * x[0] + 0.05, 0.1 * env], [0.1 * env * x[2], 0.2 * env, -0.25 * env * x[0] * x[1]])
        });
        for radpower in [None, Some(4.0)] {
            g.set_radpower(radpower);
            let mut gz = GpuZ4c::new(n, h, st, g.raw()).unwrap();
            gz.set_radpower(radpower).unwrap();
            let p = Z4cParams::default();
            let cpu = g.rhs(&p, 0.1);
            gz.rhs(&p, 0.1).unwrap();
            let gpu = gz.download_rhs().unwrap();
            let (mut diff, mut scale, mut ndiff) = (0.0f64, 0.0f64, 0);
            for (a, b) in cpu.iter().zip(&gpu) {
                scale = scale.max(a.abs());
                diff = diff.max((a - b).abs());
                if a != b {
                    ndiff += 1;
                }
            }
            let em: f64 = (0..n * n * n).map(|q| cpu[q * st + Z4C_FIELDS..(q + 1) * st].iter().fold(0.0f64, |m, v| m.max(v.abs()))).fold(0.0, f64::max);
            println!("GP5 Einstein–Maxwell + band (radpower {radpower:?}), n = {n}: max |Δ| = {diff:.2e} (scale {scale:.2e}, EM rhs {em:.2e}), {ndiff} of {} values differ", cpu.len());
            assert!(em > 1e-3, "EM terms not exercised");
            assert!(diff <= 1e-13 * scale, "GPU and CPU differ by {diff:.2e}");
        }
    }

    /// GP6: RK4 steps of the Einstein–Maxwell system with the NewRad band
    /// on the GPU equal the CPU's `Z4cGrid::step_rk4`.
    #[test]
    fn gpu_rk4_matches_cpu() {
        if !gpu_available() {
            println!("GP6 skipped: no CUDA device");
            return;
        }
        let (n, h) = (25, 0.3);
        let base = test_grid(n, h);
        let mut g = Z4cGrid::new_with_maxwell(n, h, Z4cBoundary::Sommerfeld);
        let st = Z4C_FIELDS + 6;
        {
            let (src, dst) = (base.raw(), g.raw_mut());
            for p in 0..n * n * n {
                dst[p * st..p * st + Z4C_FIELDS].copy_from_slice(&src[p * Z4C_FIELDS..(p + 1) * Z4C_FIELDS]);
            }
        }
        g.fill_em(|x| {
            let env = (-(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) / 4.0).exp();
            ([0.3 * env * x[1], -0.2 * env * x[0] + 0.05, 0.1 * env], [0.1 * env * x[2], 0.2 * env, -0.25 * env * x[0] * x[1]])
        });
        g.set_radpower(Some(4.0));
        let mut gz = GpuZ4c::new(n, h, st, g.raw()).unwrap();
        gz.set_radpower(Some(4.0)).unwrap();
        let (p, dt, steps) = (Z4cParams::default(), 0.25 * h, 10);
        for _ in 0..steps {
            g.step_rk4(dt, &p, 0.05);
            gz.step_rk4(dt, &p, 0.05).unwrap();
        }
        let mut out = vec![0.0; g.raw().len()];
        gz.download_state(&mut out).unwrap();
        let (mut diff, mut ndiff) = (0.0f64, 0);
        for (a, b) in g.raw().iter().zip(&out) {
            diff = diff.max((a - b).abs());
            if a != b {
                ndiff += 1;
            }
        }
        println!("GP6 RK4, Einstein–Maxwell + NewRad, n = {n}, {steps} steps: max |Δ| = {diff:.2e}, {ndiff} of {} values differ", out.len());
        assert!(diff < 1e-12, "GPU and CPU differ by {diff:.2e}");
    }

    /// GP7: Weyl fields and their interpolation to sphere nodes on the GPU
    /// equal `Z4cGrid::weyl_fields` and `sphere::interpolate`.
    #[test]
    fn gpu_weyl_and_sphere_match_cpu() {
        if !gpu_available() {
            println!("GP7 skipped: no CUDA device");
            return;
        }
        let (n, h) = (25, 0.3);
        let g = test_grid(n, h);
        let mut gz = GpuZ4c::new(n, h, Z4C_FIELDS, g.raw()).unwrap();
        gz.weyl().unwrap();
        let wg = gz.download_weyl().unwrap();
        let wc = g.weyl_fields();
        let nz = wc.iter().filter(|v| **v != 0.0).count();
        let (mut diff, mut ndiff) = (0.0f64, 0);
        for (a, b) in wc.iter().zip(&wg) {
            diff = diff.max((a - b).abs());
            if a != b {
                ndiff += 1;
            }
        }
        let sphere = solver::sphere::SphereQuadrature::new(2.0, 8);
        let nodes: Vec<[f64; 3]> = sphere.nodes.iter().map(|q| q.x).collect();
        let id = gz.register_sphere(&nodes).unwrap();
        let sg = gz.sample_sphere(id).unwrap();
        let mut sdiff = 0usize;
        for (q, v) in nodes.iter().zip(&sg) {
            for c in 0..12 {
                if solver::sphere::interpolate(&wc, n, h, 12, c, *q).unwrap() != v[c] {
                    sdiff += 1;
                }
            }
        }
        println!("GP7 Weyl fields, n = {n}: max |Δ| = {diff:.2e}, {ndiff} of {} values differ ({nz} non-zero); sphere R = 2, {} nodes: {sdiff} interpolated values differ", wc.len(), nodes.len());
        assert!(nz > 1000 && ndiff == 0 && sdiff == 0);
    }

    /// GP4: speed of the Z4c right-hand side on the fine Phase C grid (n = 149).
    #[test]
    fn gpu_z4c_rhs_throughput() {
        if !gpu_available() {
            println!("GP4 skipped: no CUDA device");
            return;
        }
        let (n, h) = (149, 0.1486);
        let g = test_grid(n, h);
        let mut gz = GpuZ4c::new(n, h, Z4C_FIELDS, g.raw()).unwrap();
        let p = Z4cParams::default();
        gz.rhs_interior(&p, 0.1).unwrap();
        gz.synchronize().unwrap();
        let reps = 10;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            gz.rhs_interior(&p, 0.1).unwrap();
        }
        gz.synchronize().unwrap();
        let s = t.elapsed().as_secs_f64() / reps as f64;
        let pts = (n - 2 * BAND).pow(3);
        println!("GP4 GPU Z4c rhs, n = {n} ({:.2} M interior points): {:.1} ms per rhs, {:.1} ns per point", pts as f64 / 1e6, 1e3 * s, 1e9 * s / pts as f64);
    }
}
