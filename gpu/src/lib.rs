//! # numerical-relativity-gpu
//!
//! CUDA backend for `numerical-relativity`: the Z4c (+ matter) and linear evolutions on
//! one GPU, in-core or **out-of-core** (state in pinned host memory, streamed through the
//! card in slabs), every path bit for bit equal to the CPU code.
//!
//! - Evolvers for `numerical_relativity::simulation::Simulation`: [`evolvers`].
//! - Your own matter on the GPU: implement [`GpuMatter`] (CUDA C device functions) and
//!   check it against the Rust implementation with [`verify_matter`].
//!
//! Kernels are compiled at run time by NVRTC, and the CUDA driver is loaded at run time,
//! so the crate builds without CUDA; running needs an NVIDIA driver and the NVRTC library.
//!
//! ## History
//!
//! The port of the grid evolution to the RTX 4090 (research plan;
//! `08_documentation/gpu_machine_and_port.md`).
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

/// Maxwell's matter functions for the GPU kernels: the same operations as the CPU's
/// `numerical_relativity::matter::Maxwell`, so results agree bit for bit.
pub const MAXWELL_CUDA: &str = r#"
__device__ void matter_stress_energy(const MatterPoint* p, Matter* out) {
    double e[3] = {p->f[0], p->f[1], p->f[2]}, b[3] = {p->f[3], p->f[4], p->f[5]};
    em_matter(e, b, p->gamma, *out);
}
__device__ void matter_rhs(const MatterPoint* p, const MatterDerivs* d, double* out) {
    double e[3] = {p->f[0], p->f[1], p->f[2]}, b[3] = {p->f[3], p->f[4], p->f[5]};
    MaxwellDerivs md;
    for (int k = 0; k < 3; k++) {
        for (int c = 0; c < 6; c++) md.dgamma[k][c] = d->dgamma[k][c];
        md.dalpha[k] = d->dalpha[k];
        for (int i = 0; i < 3; i++) {
            md.dbeta[k][i] = d->dbeta[k][i];
            md.de[k][i] = d->df[i][k];
            md.db[k][i] = d->df[3 + i][k];
        }
    }
    maxwell_rhs(e, b, p->gamma, p->ktr, p->alpha, p->beta, md, out, out + 3);
}
__device__ void matter_radiative(int f, double* asym, double* speed) { *asym = 0.0; *speed = 1.0; }
"#;

/// The Z4c kernel source for a matter model with `nm` fields and the given CUDA
/// device functions (`matter_stress_energy`, `matter_rhs`, `matter_radiative`).
pub fn z4c_source(matter_cuda: &str, nm: usize) -> String {
    format!("#define MATTER_NF {nm}\n{Z4C_SRC}\n{matter_cuda}\n")
}

/// The default kernel source: Maxwell matter (6 fields); also serves vacuum runs (nf = 22).
pub fn default_z4c_source() -> String {
    z4c_source(MAXWELL_CUDA, 6)
}

/// A matter model that also runs on the GPU: CUDA C device functions with the fixed
/// signatures of the matter interface in `z4c.cu`:
///
/// ```text
/// __device__ void matter_stress_energy(const MatterPoint* p, Matter* out);
/// __device__ void matter_rhs(const MatterPoint* p, const MatterDerivs* d, double* out);
/// __device__ void matter_radiative(int f, double* asym, double* speed);
/// ```
///
/// `MatterPoint` gives the matter fields (`f`), the physical metric, lapse, shift, trace K
/// and coordinates; `MatterDerivs` gives ∂γ, ∂α, ∂β and ∂ of each matter field (`df[f][k]`).
/// Check the CUDA against the Rust implementation with [`verify_matter`].
pub trait GpuMatter: numerical_relativity::matter::Matter {
    fn cuda_source(&self) -> String;
}

/// Check a matter model's CUDA against its Rust implementation: the full right-hand side
/// of `grid` (Z4c plus this matter, interior and boundary) on the CPU and on the GPU.
/// Returns (largest |difference|, largest |value|); run it in your tests.
pub fn verify_matter(matter: &dyn GpuMatter, grid: &numerical_relativity::z4c_grid::Z4cGrid, params: &numerical_relativity::z4c::Z4cParams, eps_ko: f64) -> Result<(f64, f64), String> {
    let cpu = grid.rhs(params, eps_ko);
    let mut g = GpuZ4c::with_matter(grid.n(), grid.h(), grid.raw(), Storage::Rk4, matter)?;
    g.set_radpower(grid.radpower())?;
    g.rhs(params, eps_ko)?;
    let gpu = g.download_rhs()?;
    let d = cpu.iter().zip(&gpu).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    let s = cpu.iter().fold(0.0f64, |m, a| m.max(a.abs()));
    Ok((d, s))
}

impl GpuMatter for numerical_relativity::matter::Maxwell {
    fn cuda_source(&self) -> String {
        MAXWELL_CUDA.to_string()
    }
}

/// Field counts.
mod solver_fields {
    pub const Z4C: usize = numerical_relativity::z4c::Z4C_FIELDS;
}

/// Width of the Sommerfeld band (as in `numerical_relativity::z4c_grid`).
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
    lsrk_fn: CudaFunction,
    /// Memory layout (see [`Storage`]).
    storage: Storage,
    /// Weyl scratch in RK4 mode: physical K_ij (6 × npts) then the Weyl
    /// fields (12 × npts), allocated on the first `weyl` call.
    scratch: Option<CudaSlice<f64>>,
    /// Low-storage RK work array (max(nf, 18) × npts); also the Weyl scratch.
    du: Option<CudaSlice<f64>>,
    /// Registered spheres: stencil bases, weights, output, node count.
    spheres: Vec<(CudaSlice<i32>, CudaSlice<f64>, CudaSlice<f64>, usize)>,
}

/// How much GPU memory a [`GpuZ4c`] uses besides the state (nf fields).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    /// Classical RK4 (`step_rk4`, bitwise as the CPU): rhs, stage and
    /// accumulator arrays, plus 18 fields of Weyl scratch: 4 nf + 18.
    Rk4,
    /// Low-storage RK (`step_lsrk`): one work array, which also holds the
    /// Weyl scratch between steps: 2 nf (nf ≥ 18).
    LowStorage,
    /// State only, no time stepping (the Z4c image of the linear code); the
    /// Weyl scratch is passed in (`weyl_with`, `sample_sphere_with`).
    StateOnly,
}

/// Carpenter & Kennedy (1994), 5-stage 4th-order 2N-storage RK:
/// du = A_i du + dt f(u); u += B_i du.
pub const LSRK_A: [f64; 5] = [
    0.0,
    -567301805773.0 / 1357537059087.0,
    -2404267990393.0 / 2016746695238.0,
    -3550918686646.0 / 2091501179385.0,
    -1275806237668.0 / 842570457699.0,
];
pub const LSRK_B: [f64; 5] = [
    1432997174477.0 / 9575080441755.0,
    5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0,
    3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0,
];

/// Physical K_ij and the Weyl fields of state `u` into `buf` ([K 6 × npts | Weyl 12 × npts]).
#[allow(clippy::too_many_arguments)]
fn weyl_into(gpu: &Gpu, kphys_fn: &CudaFunction, weyl_fn: &CudaFunction, u: &CudaSlice<f64>, n: usize, h: f64, buf: &mut CudaSlice<f64>) -> Result<(), String> {
    let npts = n * n * n;
    let e = |e: cudarc::driver::DriverError| format!("{e:?}");
    assert!(buf.len() >= 18 * npts, "Weyl scratch needs 18 fields");
    let ni = n as i32;
    let (mut kp, mut rest) = buf.split_at_mut(6 * npts);
    let mut wy = rest.slice_mut(0..12 * npts);
    // the kernel writes the interior only; outside it the fields are zero (as on the CPU)
    gpu.stream.memset_zeros(&mut wy).map_err(e)?;
    let mut b = gpu.stream.launch_builder(kphys_fn);
    b.arg(u).arg(&mut kp).arg(&ni);
    unsafe { b.launch(blocks(npts)) }.map_err(e)?;
    let kpv = kp.as_view();
    let (lo, hi) = ((BAND + 2) as i32, (n - BAND - 2) as i32);
    let m = (hi - lo).max(0) as usize;
    let mut b = gpu.stream.launch_builder(weyl_fn);
    b.arg(u).arg(&kpv).arg(&mut wy).arg(&ni).arg(&lo).arg(&hi).arg(&h);
    let cfg = LaunchConfig { grid_dim: ((m * m * m).div_ceil(128).max(1) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    unsafe { b.launch(cfg) }.map(|_| ()).map_err(e)
}

/// Interpolate the Weyl fields (`weyl`: 12 × npts) to the nodes of one sphere.
fn sample_into(
    gpu: &Gpu,
    sample_fn: &CudaFunction,
    n: usize,
    weyl: &cudarc::driver::CudaView<f64>,
    sphere: &mut (CudaSlice<i32>, CudaSlice<f64>, CudaSlice<f64>, usize),
) -> Result<Vec<[f64; 12]>, String> {
    let e = |e: cudarc::driver::DriverError| format!("{e:?}");
    let ni = n as i32;
    let (b, w, out, nodes) = sphere;
    let nodes_i = *nodes as i32;
    let mut l = gpu.stream.launch_builder(sample_fn);
    l.arg(weyl).arg(&*b).arg(&*w).arg(&mut *out).arg(&ni).arg(&nodes_i);
    unsafe { l.launch(blocks(12 * *nodes)) }.map_err(e)?;
    let v = gpu.stream.clone_dtoh(&*out).map_err(e)?;
    Ok((0..*nodes).map(|q| std::array::from_fn(|c| v[12 * q + c])).collect())
}

impl GpuZ4c {
    /// Upload point-major data with `nf` fields per point (22: vacuum), for RK4.
    pub fn new(n: usize, h: f64, nf: usize, point_major: &[f64]) -> Result<Self, String> {
        Self::with_storage(n, h, nf, point_major, Storage::Rk4)
    }

    /// As [`Self::new`], choosing the memory layout (vacuum, nf = 22, or Maxwell, nf = 28).
    pub fn with_storage(n: usize, h: f64, nf: usize, point_major: &[f64], storage: Storage) -> Result<Self, String> {
        if nf != solver_fields::Z4C && nf != solver_fields::Z4C + 6 {
            return Err(format!("{nf} fields per point: use GpuZ4c::with_matter for matter other than Maxwell"));
        }
        Self::with_source(n, h, nf, point_major, storage, default_z4c_source())
    }

    /// Z4c coupled to a user matter model: its CUDA functions are compiled into the kernels.
    pub fn with_matter(n: usize, h: f64, point_major: &[f64], storage: Storage, matter: &dyn GpuMatter) -> Result<Self, String> {
        let nm = matter.field_names().len();
        Self::with_source(n, h, solver_fields::Z4C + nm, point_major, storage, z4c_source(&matter.cuda_source(), nm))
    }

    fn with_source(n: usize, h: f64, nf: usize, point_major: &[f64], storage: Storage, src: String) -> Result<Self, String> {
        assert_eq!(point_major.len(), n * n * n * nf);
        let npts = n * n * n;
        let gpu = Gpu::new()?;
        let f = gpu.load(&src, &["z4c_rhs_interior", "z4c_rhs_band", "axpy_to", "axpy_inplace", "kphys_kernel", "weyl_kernel", "sample_nodes", "z4c_lsrk_stage"])?;
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let u = gpu.stream.clone_htod(&to_field_major(point_major, nf)).map_err(e)?;
        let r = gpu.stream.alloc_zeros::<f64>(if storage == Storage::Rk4 { point_major.len() } else { 1 }).map_err(e)?;
        let du = match storage {
            Storage::LowStorage => Some(gpu.stream.alloc_zeros::<f64>(nf.max(18) * npts).map_err(e)?),
            _ => None,
        };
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
            lsrk_fn: f[7].clone(),
            storage,
            scratch: None,
            du,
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
            let c = |i: usize| numerical_relativity::boundary::coord(i, n, h);
            let clamp = |i: usize| i.clamp(BAND, n - BAND - 1);
            let mut w = vec![0.0; n * n * n];
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        if !numerical_relativity::boundary::in_band(ix, iy, iz, n, BAND) {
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
    pub fn rhs(&mut self, p: &numerical_relativity::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
        self.rhs_of(false, p, eps_ko)
    }

    /// r = rhs(u), or rhs(stage) if `from_stage`.
    fn rhs_of(&mut self, from_stage: bool, p: &numerical_relativity::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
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
    pub fn rhs_interior(&mut self, p: &numerical_relativity::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
        self.rhs_interior_of(false, p, eps_ko)
    }

    fn rhs_interior_of(&mut self, from_stage: bool, p: &numerical_relativity::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
        let m = self.n - 2 * BAND;
        let (n, band, nf) = (self.n as i32, BAND as i32, self.nf as i32);
        let flags = [p.evolve_lapse as i32, p.harmonic as i32, p.evolve_shift as i32 * if p.harmonic_shift { 2 } else { 1 }];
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
    pub fn step_rk4(&mut self, dt: f64, p: &numerical_relativity::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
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

    /// Replace the evolved fields by point-major data (e.g. from a checkpoint).
    pub fn upload_state(&mut self, point_major: &[f64]) -> Result<(), String> {
        assert_eq!(point_major.len(), self.u.len());
        self.gpu.stream.memcpy_htod(&to_field_major(point_major, self.nf), &mut self.u).map_err(|e| format!("{e:?}"))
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
    /// In low-storage mode they live in the RK work array until the next step.
    pub fn weyl(&mut self) -> Result<(), String> {
        let npts = self.n * self.n * self.n;
        let Self { gpu, kphys_fn, weyl_fn, u, n, h, storage, scratch, du, .. } = self;
        let buf = match storage {
            Storage::Rk4 => {
                if scratch.is_none() {
                    *scratch = Some(gpu.stream.alloc_zeros::<f64>(18 * npts).map_err(|e| format!("{e:?}"))?);
                }
                scratch.as_mut().unwrap()
            }
            Storage::LowStorage => du.as_mut().unwrap(),
            Storage::StateOnly => return Err("StateOnly: use weyl_with".into()),
        };
        weyl_into(gpu, kphys_fn, weyl_fn, u, *n, *h, buf)
    }

    /// The Weyl fields of the current state into an external scratch buffer (≥ 18 × npts).
    pub fn weyl_with(&self, buf: &mut CudaSlice<f64>) -> Result<(), String> {
        weyl_into(&self.gpu, &self.kphys_fn, &self.weyl_fn, &self.u, self.n, self.h, buf)
    }

    fn weyl_buf(&self) -> Result<&CudaSlice<f64>, String> {
        match self.storage {
            Storage::Rk4 => self.scratch.as_ref().ok_or_else(|| "weyl not computed".to_string()),
            Storage::LowStorage => Ok(self.du.as_ref().unwrap()),
            Storage::StateOnly => Err("StateOnly: the Weyl scratch is external".into()),
        }
    }

    /// The Weyl fields, point-major (12 per point), as `Z4cGrid::weyl_fields`.
    pub fn download_weyl(&self) -> Result<Vec<f64>, String> {
        Self::download_weyl_from(self, self.weyl_buf()?)
    }

    /// [`Self::download_weyl`] from an external scratch buffer.
    pub fn download_weyl_from(&self, buf: &CudaSlice<f64>) -> Result<Vec<f64>, String> {
        let npts = self.n * self.n * self.n;
        self.gpu.stream.clone_dtoh(&buf.slice(6 * npts..18 * npts)).map_err(|e| format!("{e:?}"))
    }

    /// Register sphere nodes for [`Self::sample_sphere`]; the interpolation
    /// stencils are computed here with `numerical_relativity::sphere::axis_stencil`.
    pub fn register_sphere(&mut self, nodes: &[[f64; 3]]) -> Result<usize, String> {
        let (n, h) = (self.n, self.h);
        let mut base = Vec::with_capacity(3 * nodes.len());
        let mut wts = Vec::with_capacity(12 * nodes.len());
        for x in nodes {
            for c in x {
                let (b, w) = numerical_relativity::sphere::axis_stencil(*c, n, h).ok_or("sphere outside the grid")?;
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
    /// (after [`Self::weyl`]), bitwise as `numerical_relativity::sphere::interpolate`.
    pub fn sample_sphere(&mut self, id: usize) -> Result<Vec<[f64; 12]>, String> {
        let npts = self.n * self.n * self.n;
        let Self { gpu, sample_fn, n, storage, scratch, du, spheres, .. } = self;
        let buf = match storage {
            Storage::Rk4 => scratch.as_ref().ok_or("weyl not computed")?,
            Storage::LowStorage => du.as_ref().unwrap(),
            Storage::StateOnly => return Err("StateOnly: use sample_sphere_with".into()),
        };
        sample_into(gpu, sample_fn, *n, &buf.slice(6 * npts..18 * npts), &mut spheres[id])
    }

    /// [`Self::sample_sphere`] from an external Weyl scratch buffer.
    pub fn sample_sphere_with(&mut self, id: usize, buf: &CudaSlice<f64>) -> Result<Vec<[f64; 12]>, String> {
        let npts = self.n * self.n * self.n;
        sample_into(&self.gpu, &self.sample_fn, self.n, &buf.slice(6 * npts..18 * npts), &mut self.spheres[id])
    }

    /// One step of the 5-stage 4th-order low-storage RK ([`LSRK_A`], [`LSRK_B`]);
    /// needs [`Storage::LowStorage`]. Overwrites the Weyl scratch.
    pub fn step_lsrk(&mut self, dt: f64, p: &numerical_relativity::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
        if self.storage != Storage::LowStorage {
            return Err("step_lsrk needs Storage::LowStorage".into());
        }
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let npts = self.n * self.n * self.n;
        let (n, band, nf) = (self.n as i32, BAND as i32, self.nf as i32);
        let flags = [p.evolve_lapse as i32, p.harmonic as i32, p.evolve_shift as i32 * if p.harmonic_shift { 2 } else { 1 }];
        let newrad = self.radpower.is_some() as i32;
        let l = (self.nf * npts) as i64;
        for (a, b) in LSRK_A.iter().zip(LSRK_B.iter()) {
            let du = self.du.as_mut().unwrap();
            let mut k = self.gpu.stream.launch_builder(&self.lsrk_fn);
            k.arg(&self.u).arg(&mut *du).arg(&self.w);
            k.arg(&n).arg(&band).arg(&nf).arg(&self.h).arg(&eps_ko);
            k.arg(&p.kappa1).arg(&p.kappa2).arg(&p.eta);
            k.arg(&flags[0]).arg(&flags[1]).arg(&flags[2]).arg(&newrad).arg(a).arg(&dt);
            unsafe { k.launch(LaunchConfig { grid_dim: (npts.div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
            let mut k = self.gpu.stream.launch_builder(&self.axpy_inplace);
            k.arg(&mut self.u).arg(&*du).arg(b).arg(&l);
            unsafe { k.launch(blocks(self.nf * npts)) }.map_err(e)?;
        }
        Ok(())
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

// ---------------------------------------------------------------------------
// Out-of-core evolution: the state lives in host RAM and is streamed through the
// GPU in slabs of x-planes (planned 9 Dec as "option 2", built 10 Dec)
// ---------------------------------------------------------------------------

/// Halo of a slab: the stencils (and KO dissipation) reach 3 planes in x.
pub const SLAB_HALO: usize = 3;

/// The Z4c(+Maxwell) evolution with the state in host memory, for grids larger
/// than the GPU. State u and low-storage work array du are field-major on the
/// host (`f * npts + p`), so a run of x-planes of one field is contiguous. Each
/// low-storage RK stage goes through the grid slab by slab (`slab` planes, plus a
/// halo of 3 on each side): upload the slab's u with halo and its du, compute the
/// stage du = a·du + dt·rhs(u) and the update u + b·du into a separate buffer,
/// download both. A slab's new u is written back to the host only after the next
/// slab has uploaded its halo, so every stencil sees the old u. The kernels are
/// the in-core ones with an x-offset, so a step equals [`GpuZ4c::step_lsrk`] bit for bit.
/// Page-locked host memory (plain, not write-combined: the host also reads it),
/// for fast and asynchronous copies to and from the GPU.
struct Pinned(Option<cudarc::driver::PinnedHostSlice<f64>>);

impl Pinned {
    fn new(gpu: &Gpu, len: usize) -> Result<Self, String> {
        let mut p = unsafe { gpu.ctx.alloc_pinned_with_flags::<f64>(len, 0) }.map_err(|e| format!("pinned host memory: {e:?}"))?;
        {
            use rayon::prelude::*;
            p.as_mut_slice().map_err(|e| format!("{e:?}"))?.par_iter_mut().for_each(|x| *x = 0.0);
        }
        Ok(Self(Some(p)))
    }
    fn empty() -> Self {
        Self(None)
    }
    fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |p| p.len())
    }
    fn as_ref(&self) -> &[f64] {
        self.0.as_ref().map_or(&[], |p| p.as_slice().expect("pinned memory"))
    }
    fn as_mut(&mut self) -> &mut [f64] {
        match self.0.as_mut() {
            Some(p) => p.as_mut_slice().expect("pinned memory"),
            None => &mut [],
        }
    }
}

/// Field-major → point-major into `out`, in parallel.
fn transpose_to_point_major(src: &[f64], nf: usize, out: &mut [f64]) {
    use rayon::prelude::*;
    let npts = src.len() / nf;
    assert_eq!(out.len(), src.len());
    out.par_chunks_mut(nf).enumerate().for_each(|(p, row)| {
        for (f, x) in row.iter_mut().enumerate() {
            *x = src[f * npts + p];
        }
    });
}

pub struct OutOfCoreZ4c {
    gpu: Gpu,
    n: usize,
    h: f64,
    nf: usize,
    slab: usize,
    stage_fn: CudaFunction,
    update_fn: CudaFunction,
    kphys_fn: CudaFunction,
    weyl_fn: CudaFunction,
    radpower: Option<f64>,
    /// NewRad weights over the whole grid (n³ on the GPU).
    w: CudaSlice<f64>,
    /// Host state and work array, field-major.
    u: Pinned,
    du: Pinned,
    /// Host Weyl fields, point-major (12 per point), after [`Self::weyl`].
    weyl: Pinned,
    /// Double-buffered slab inputs (u with halo, du) and outputs (new u).
    ubuf: [CudaSlice<f64>; 2],
    dubuf: [CudaSlice<f64>; 2],
    outbuf: [CudaSlice<f64>; 2],
    kpbuf: CudaSlice<f64>,
    wybuf: CudaSlice<f64>,
    /// Copy streams (uploads, downloads); kernels run on `gpu.stream`.
    up: Arc<CudaStream>,
    down: Arc<CudaStream>,
}

/// Async upload of host planes [lo, hi) of every field (no synchronisation).
fn upload_planes_on(stream: &Arc<CudaStream>, src: &[f64], dst: &mut CudaSlice<f64>, n: usize, nf: usize, lo: usize, hi: usize) -> Result<(), String> {
    let (nn, npts) = (n * n, n * n * n);
    let len = (hi - lo) * nn;
    for f in 0..nf {
        let mut d = dst.slice_mut(f * len..(f + 1) * len);
        stream.memcpy_htod(&src[f * npts + lo * nn..f * npts + hi * nn], &mut d).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

/// Async download into host planes [lo, hi) of every field (no synchronisation).
fn download_planes_on(stream: &Arc<CudaStream>, src: &CudaSlice<f64>, dst: &mut [f64], n: usize, nf: usize, lo: usize, hi: usize) -> Result<(), String> {
    let (nn, npts) = (n * n, n * n * n);
    let len = (hi - lo) * nn;
    for f in 0..nf {
        let s = src.slice(f * len..(f + 1) * len);
        stream.memcpy_dtoh(&s, &mut dst[f * npts + lo * nn..f * npts + hi * nn]).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

impl OutOfCoreZ4c {
    /// From point-major data (as `Z4cGrid::raw`), with slabs of `slab` x-planes
    /// (at least 4, so the faces' NewRad stencils stay within one slab and its halo).
    pub fn new(n: usize, h: f64, nf: usize, point_major: &[f64], slab: usize) -> Result<Self, String> {
        Self::with_source(n, h, nf, point_major, slab, None)
    }

    /// As [`Self::new`] for Z4c coupled to a user matter model.
    pub fn with_matter(n: usize, h: f64, point_major: &[f64], slab: usize, matter: &dyn GpuMatter) -> Result<Self, String> {
        let nm = matter.field_names().len();
        Self::with_source(n, h, solver_fields::Z4C + nm, point_major, slab, Some(z4c_source(&matter.cuda_source(), nm)))
    }

    fn with_source(n: usize, h: f64, nf: usize, point_major: &[f64], slab: usize, matter_src: Option<String>) -> Result<Self, String> {
        assert_eq!(point_major.len(), n * n * n * nf);
        assert!(nf >= 18 && slab >= 4, "nf ≥ 18 and slabs of at least 4 planes");
        let slab = slab.min(n);
        // the last slab may absorb up to 3 extra planes (see `slabs`)
        let smax = (slab + 3).min(n);
        let nn = n * n;
        let gpu = Gpu::new()?;
        let src = match &matter_src {
            Some(s) => s.clone(),
            None => default_z4c_source(),
        };
        let f = gpu.load(&src, &["z4c_lsrk_stage_slab", "lsrk_update_slab", "kphys_slab", "weyl_slab"])?;
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let planes = smax + 2 * SLAB_HALO;
        let ubuf = [gpu.stream.alloc_zeros::<f64>(nf * planes * nn).map_err(e)?, gpu.stream.alloc_zeros::<f64>(nf * planes * nn).map_err(e)?];
        let dubuf = [gpu.stream.alloc_zeros::<f64>(nf * smax * nn).map_err(e)?, gpu.stream.alloc_zeros::<f64>(nf * smax * nn).map_err(e)?];
        let outbuf = [gpu.stream.alloc_zeros::<f64>(nf * smax * nn).map_err(e)?, gpu.stream.alloc_zeros::<f64>(nf * smax * nn).map_err(e)?];
        let kpbuf = gpu.stream.alloc_zeros::<f64>(6 * planes * nn).map_err(e)?;
        let up = gpu.ctx.new_stream().map_err(e)?;
        let down = gpu.ctx.new_stream().map_err(e)?;
        let wybuf = gpu.stream.alloc_zeros::<f64>(12 * smax * nn).map_err(e)?;
        let w = gpu.stream.alloc_zeros::<f64>(n * nn).map_err(e)?;
        let mut u = Pinned::new(&gpu, nf * n * nn)?;
        {
            use rayon::prelude::*;
            let npts = n * nn;
            u.as_mut().par_chunks_mut(npts).enumerate().for_each(|(fi, col)| {
                for (p, x) in col.iter_mut().enumerate() {
                    *x = point_major[p * nf + fi];
                }
            });
        }
        let du = Pinned::new(&gpu, nf * n * nn)?;
        Ok(Self {
            stage_fn: f[0].clone(),
            update_fn: f[1].clone(),
            kphys_fn: f[2].clone(),
            weyl_fn: f[3].clone(),
            gpu,
            n,
            h,
            nf,
            slab,
            radpower: None,
            w,
            du,
            u,
            weyl: Pinned::empty(),
            ubuf,
            dubuf,
            outbuf,
            kpbuf,
            wybuf,
            up,
            down,
        })
    }

    /// GPU bytes needed for slabs of `slab` planes (to choose `slab` from the card's memory).
    pub fn gpu_bytes(n: usize, nf: usize, slab: usize) -> usize {
        let (nn, s) = (n * n, slab + 3);
        8 * (2 * nf * (s + 2 * SLAB_HALO) * nn + 4 * nf * s * nn + 6 * (s + 2 * SLAB_HALO) * nn + 12 * s * nn + n * nn)
    }

    /// NewRad power (None: plain Sommerfeld), weights as [`GpuZ4c::set_radpower`].
    pub fn set_radpower(&mut self, power: Option<f64>) -> Result<(), String> {
        self.radpower = power;
        if let Some(pw) = power {
            let (n, h) = (self.n, self.h);
            let c = |i: usize| numerical_relativity::boundary::coord(i, n, h);
            let clamp = |i: usize| i.clamp(BAND, n - BAND - 1);
            let mut w = vec![0.0; n * n * n];
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        if !numerical_relativity::boundary::in_band(ix, iy, iz, n, BAND) {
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

    /// The slabs [a, b) covering 0..n.
    fn slabs(&self) -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        let mut a = 0;
        while a < self.n {
            let mut b = (a + self.slab).min(self.n);
            // keep the last slab at least 4 planes thick
            if self.n - b < 4 && b < self.n {
                b = self.n;
            }
            v.push((a, b));
            a = b;
        }
        v
    }

    /// Upload the host planes [lo, hi) of every field of `src` into `dst`, packed with field stride (hi − lo)·n².
    fn upload_planes(gpu: &Gpu, src: &[f64], dst: &mut CudaSlice<f64>, n: usize, nf: usize, lo: usize, hi: usize) -> Result<(), String> {
        let (nn, npts) = (n * n, n * n * n);
        let len = (hi - lo) * nn;
        for f in 0..nf {
            let mut d = dst.slice_mut(f * len..(f + 1) * len);
            gpu.stream.memcpy_htod(&src[f * npts + lo * nn..f * npts + hi * nn], &mut d).map_err(|e| format!("{e:?}"))?;
        }
        Ok(())
    }


    /// One step of the low-storage RK ([`LSRK_A`], [`LSRK_B`]), as [`GpuZ4c::step_lsrk`].
    ///
    /// Pipelined on three streams: slab s+1 uploads while slab s computes and
    /// slab s−1 downloads (inputs double-buffered; cudarc orders the GPU buffers
    /// between streams). One ordering is on the host: the new u of slab s goes
    /// back only after slab s+1 has uploaded its halo (an event). Each stage ends
    /// with all streams synchronised, so the next stage reads the finished u, du.
    pub fn step_lsrk(&mut self, dt: f64, p: &numerical_relativity::z4c::Z4cParams, eps_ko: f64) -> Result<(), String> {
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let (n, nf, nn) = (self.n, self.nf, self.n * self.n);
        let (ni, band, nfi) = (n as i32, BAND as i32, nf as i32);
        let flags = [p.evolve_lapse as i32, p.harmonic as i32, p.evolve_shift as i32 * if p.harmonic_shift { 2 } else { 1 }];
        let newrad = self.radpower.is_some() as i32;
        let slabs = self.slabs();
        let (up, down, comp) = (self.up.clone(), self.down.clone(), self.gpu.stream.clone());
        for (a, b) in LSRK_A.iter().zip(LSRK_B.iter()) {
            let mut pending: Option<(usize, usize, usize)> = None;
            for (k, &(sa, sb)) in slabs.iter().enumerate() {
                let kb = k % 2;
                let (lo, hi) = (sa.saturating_sub(SLAB_HALO), (sb + SLAB_HALO).min(n));
                let (ux0, unx, dx0, dnx) = (lo as i32, (hi - lo) as i32, sa as i32, (sb - sa) as i32);
                upload_planes_on(&up, self.u.as_ref(), &mut self.ubuf[kb], n, nf, lo, hi)?;
                if *a != 0.0 {
                    upload_planes_on(&up, self.du.as_ref(), &mut self.dubuf[kb], n, nf, sa, sb)?;
                }
                let uploaded = up.record_event(None).map_err(e)?;
                // the previous slab's new u goes back once this slab holds its old halo
                if let Some((pa, pb, pk)) = pending.take() {
                    down.wait(&uploaded).map_err(e)?;
                    download_planes_on(&down, &self.outbuf[pk], self.u.as_mut(), n, nf, pa, pb)?;
                }
                let npd = (sb - sa) * nn;
                let mut l = comp.launch_builder(&self.stage_fn);
                l.arg(&self.ubuf[kb]).arg(&ux0).arg(&unx).arg(&mut self.dubuf[kb]).arg(&dx0).arg(&dnx).arg(&self.w);
                l.arg(&ni).arg(&band).arg(&nfi).arg(&self.h).arg(&eps_ko);
                l.arg(&p.kappa1).arg(&p.kappa2).arg(&p.eta);
                l.arg(&flags[0]).arg(&flags[1]).arg(&flags[2]).arg(&newrad).arg(a).arg(&dt);
                unsafe { l.launch(LaunchConfig { grid_dim: (npd.div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
                let mut l = comp.launch_builder(&self.update_fn);
                l.arg(&self.ubuf[kb]).arg(&ux0).arg(&unx).arg(&self.dubuf[kb]).arg(&mut self.outbuf[kb]).arg(&dx0).arg(&dnx).arg(&ni).arg(&nfi).arg(b);
                unsafe { l.launch(blocks(npd * nf)) }.map_err(e)?;
                download_planes_on(&down, &self.dubuf[kb], self.du.as_mut(), n, nf, sa, sb)?;
                pending = Some((sa, sb, kb));
            }
            if let Some((pa, pb, pk)) = pending.take() {
                download_planes_on(&down, &self.outbuf[pk], self.u.as_mut(), n, nf, pa, pb)?;
            }
            for st in [&up, &comp, &down] {
                st.synchronize().map_err(e)?;
            }
        }
        Ok(())
    }

    /// The Weyl fields of the current state into [`Self::weyl`] (point-major, 12 per
    /// point, zero within two cells of the interior's edge), as `Z4cGrid::weyl_fields`.
    pub fn weyl(&mut self) -> Result<(), String> {
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let (n, nn) = (self.n, self.n * self.n);
        if self.weyl.len() != 12 * n * nn {
            self.weyl = Pinned::new(&self.gpu, 12 * n * nn)?;
        }
        let ni = n as i32;
        let (lo_i, hi_i) = ((BAND + 2) as i32, (n - BAND - 2) as i32);
        for (sa, sb) in self.slabs() {
            let (lo, hi) = (sa.saturating_sub(SLAB_HALO), (sb + SLAB_HALO).min(n));
            Self::upload_planes(&self.gpu, self.u.as_ref(), &mut self.ubuf[0], n, self.nf, lo, hi)?;
            let (ux0, unx, dx0, dnx) = (lo as i32, (hi - lo) as i32, sa as i32, (sb - sa) as i32);
            let mut l = self.gpu.stream.launch_builder(&self.kphys_fn);
            l.arg(&self.ubuf[0]).arg(&mut self.kpbuf).arg(&ni).arg(&unx);
            unsafe { l.launch(blocks((hi - lo) * nn)) }.map_err(e)?;
            let mut l = self.gpu.stream.launch_builder(&self.weyl_fn);
            l.arg(&self.ubuf[0]).arg(&self.kpbuf).arg(&ux0).arg(&unx).arg(&mut self.wybuf).arg(&dx0).arg(&dnx).arg(&ni).arg(&lo_i).arg(&hi_i).arg(&self.h);
            unsafe { l.launch(LaunchConfig { grid_dim: (((sb - sa) * nn).div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
            let s = self.wybuf.slice(0..12 * (sb - sa) * nn);
            self.gpu.stream.memcpy_dtoh(&s, &mut self.weyl.as_mut()[12 * sa * nn..12 * sb * nn]).map_err(e)?;
        }
        self.gpu.stream.synchronize().map_err(e)
    }

    /// The Weyl fields of the last [`Self::weyl`], point-major (12 per point).
    pub fn weyl_fields(&self) -> &[f64] {
        self.weyl.as_ref()
    }

    /// Replace the evolved fields by point-major data (e.g. from a checkpoint).
    pub fn upload_state(&mut self, point_major: &[f64]) {
        use rayon::prelude::*;
        let (nf, npts) = (self.nf, self.n * self.n * self.n);
        assert_eq!(point_major.len(), nf * npts);
        self.u.as_mut().par_chunks_mut(npts).enumerate().for_each(|(fi, col)| {
            for (p, x) in col.iter_mut().enumerate() {
                *x = point_major[p * nf + fi];
            }
        });
    }

    /// The evolved fields, point-major (as `Z4cGrid::raw`).
    pub fn download_state(&self, out: &mut [f64]) -> Result<(), String> {
        use rayon::prelude::*;
        let (nf, npts) = (self.nf, self.n * self.n * self.n);
        assert_eq!(out.len(), self.u.len());
        let u = self.u.as_ref();
        out.par_chunks_mut(nf).enumerate().for_each(|(p, row)| {
            for (f, x) in row.iter_mut().enumerate() {
                *x = u[f * npts + p];
            }
        });
        Ok(())
    }
}

/// NewRad weights (r_int/r)^power at the band points of an n³ grid, as `Z4cGrid::set_radpower`.
fn newrad_weights(n: usize, h: f64, pw: f64) -> Vec<f64> {
    let c = |i: usize| numerical_relativity::boundary::coord(i, n, h);
    let clamp = |i: usize| i.clamp(BAND, n - BAND - 1);
    let mut w = vec![0.0; n * n * n];
    for ix in 0..n {
        for iy in 0..n {
            for iz in 0..n {
                if !numerical_relativity::boundary::in_band(ix, iy, iz, n, BAND) {
                    continue;
                }
                let r = (c(ix).powi(2) + c(iy).powi(2) + c(iz).powi(2)).sqrt();
                let (x, y, z) = (c(clamp(ix)), c(clamp(iy)), c(clamp(iz)));
                let r_int = (x * x + y * y + z * z).sqrt();
                w[(ix * n + iy) * n + iz] = (r_int / r).powf(pw);
            }
        }
    }
    w
}

/// Halo of the linear code's image pass: Weyl reads the image at ±2, whose Γ̃
/// and K read the linear fields at ±2 more.
pub const LIN_IMAGE_HALO: usize = 4;

/// The linear code (26 fields) out-of-core, as [`OutOfCoreZ4c`]: low-storage RK
/// steps slab by slab, and an image pass that builds the Z4c image (22 fields),
/// its Γ̃ and the Weyl fields slab by slab (halo 4). Bitwise as [`GpuLinear`]
/// in low-storage mode.
pub struct OutOfCoreLinear {
    gpu: Gpu,
    n: usize,
    h: f64,
    slab: usize,
    newrad: bool,
    stage_fn: CudaFunction,
    update_fn: CudaFunction,
    image_fn: CudaFunction,
    gam_fn: CudaFunction,
    kphys_fn: CudaFunction,
    weyl_fn: CudaFunction,
    w: CudaSlice<f64>,
    /// Host state and work array, field-major (26 fields).
    u: Pinned,
    du: Pinned,
    /// Weyl fields of the image, point-major (12 per point), after [`Self::image_and_weyl`].
    weyl: Pinned,
    /// The Z4c image, field-major (22 fields), after `image_and_weyl(true)`.
    image: Pinned,
    ubuf: [CudaSlice<f64>; 2],
    dubuf: [CudaSlice<f64>; 2],
    outbuf: [CudaSlice<f64>; 2],
    zbuf: CudaSlice<f64>,
    up: Arc<CudaStream>,
    down: Arc<CudaStream>,
    kpbuf: CudaSlice<f64>,
    wybuf: CudaSlice<f64>,
}

impl OutOfCoreLinear {
    pub fn new(n: usize, h: f64, point_major: &[f64], slab: usize) -> Result<Self, String> {
        let nf = LIN_NF;
        assert_eq!(point_major.len(), n * n * n * nf);
        assert!(slab >= 4, "slabs of at least 4 planes");
        let slab = slab.min(n);
        let smax = (slab + 3).min(n);
        let nn = n * n;
        let gpu = Gpu::new()?;
        let src = format!("{}\n{LINEAR_SRC}", default_z4c_source());
        let f = gpu.load(&src, &["lin_lsrk_stage_slab", "lsrk_update_slab", "lin_to_z4c_slab", "gamma_tilde_slab", "kphys_slab", "weyl_slab"])?;
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let planes = smax + 2 * LIN_IMAGE_HALO;
        let zf = numerical_relativity::z4c::Z4C_FIELDS;
        let mut u = Pinned::new(&gpu, nf * n * nn)?;
        u.as_mut().copy_from_slice(&to_field_major(point_major, nf));
        let du = Pinned::new(&gpu, nf * n * nn)?;
        Ok(Self {
            ubuf: [gpu.stream.alloc_zeros::<f64>(nf * planes * nn).map_err(e)?, gpu.stream.alloc_zeros::<f64>(nf * planes * nn).map_err(e)?],
            dubuf: [gpu.stream.alloc_zeros::<f64>(nf * smax * nn).map_err(e)?, gpu.stream.alloc_zeros::<f64>(nf * smax * nn).map_err(e)?],
            up: gpu.ctx.new_stream().map_err(e)?,
            down: gpu.ctx.new_stream().map_err(e)?,
            outbuf: [gpu.stream.alloc_zeros::<f64>(nf * smax * nn).map_err(e)?, gpu.stream.alloc_zeros::<f64>(nf * smax * nn).map_err(e)?],
            zbuf: gpu.stream.alloc_zeros::<f64>(zf * planes * nn).map_err(e)?,
            kpbuf: gpu.stream.alloc_zeros::<f64>(6 * planes * nn).map_err(e)?,
            wybuf: gpu.stream.alloc_zeros::<f64>(12 * smax * nn).map_err(e)?,
            w: gpu.stream.alloc_zeros::<f64>(n * nn).map_err(e)?,
            stage_fn: f[0].clone(),
            update_fn: f[1].clone(),
            image_fn: f[2].clone(),
            gam_fn: f[3].clone(),
            kphys_fn: f[4].clone(),
            weyl_fn: f[5].clone(),
            gpu,
            n,
            h,
            slab,
            newrad: false,
            u,
            du,
            weyl: Pinned::empty(),
            image: Pinned::empty(),
        })
    }

    /// GPU bytes needed for slabs of `slab` planes.
    pub fn gpu_bytes(n: usize, slab: usize) -> usize {
        let (nn, s, zf) = (n * n, slab + 3, numerical_relativity::z4c::Z4C_FIELDS);
        let planes = s + 2 * LIN_IMAGE_HALO;
        8 * nn * (2 * LIN_NF * planes + 4 * LIN_NF * s + zf * planes + 6 * planes + 12 * s + n)
    }

    pub fn set_radpower(&mut self, power: Option<f64>) -> Result<(), String> {
        self.newrad = power.is_some();
        if let Some(pw) = power {
            self.w = self.gpu.stream.clone_htod(&newrad_weights(self.n, self.h, pw)).map_err(|e| format!("{e:?}"))?;
        }
        Ok(())
    }

    fn slabs(&self) -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        let mut a = 0;
        while a < self.n {
            let mut b = (a + self.slab).min(self.n);
            if self.n - b < 4 && b < self.n {
                b = self.n;
            }
            v.push((a, b));
            a = b;
        }
        v
    }

    /// One low-storage RK step, as [`GpuLinear::step_lsrk`]; pipelined as
    /// [`OutOfCoreZ4c::step_lsrk`].
    pub fn step_lsrk(&mut self, dt: f64, eps_ko: f64) -> Result<(), String> {
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let (n, nf, nn) = (self.n, LIN_NF, self.n * self.n);
        let (ni, band, nfi) = (n as i32, BAND as i32, nf as i32);
        let newrad = self.newrad as i32;
        let slabs = self.slabs();
        let (up, down, comp) = (self.up.clone(), self.down.clone(), self.gpu.stream.clone());
        for (a, b) in LSRK_A.iter().zip(LSRK_B.iter()) {
            let mut pending: Option<(usize, usize, usize)> = None;
            for (k, &(sa, sb)) in slabs.iter().enumerate() {
                let kb = k % 2;
                let (lo, hi) = (sa.saturating_sub(SLAB_HALO), (sb + SLAB_HALO).min(n));
                let (ux0, unx, dx0, dnx) = (lo as i32, (hi - lo) as i32, sa as i32, (sb - sa) as i32);
                upload_planes_on(&up, self.u.as_ref(), &mut self.ubuf[kb], n, nf, lo, hi)?;
                if *a != 0.0 {
                    upload_planes_on(&up, self.du.as_ref(), &mut self.dubuf[kb], n, nf, sa, sb)?;
                }
                let uploaded = up.record_event(None).map_err(e)?;
                if let Some((pa, pb, pk)) = pending.take() {
                    down.wait(&uploaded).map_err(e)?;
                    download_planes_on(&down, &self.outbuf[pk], self.u.as_mut(), n, nf, pa, pb)?;
                }
                let npd = (sb - sa) * nn;
                let mut l = comp.launch_builder(&self.stage_fn);
                l.arg(&self.ubuf[kb]).arg(&ux0).arg(&unx).arg(&mut self.dubuf[kb]).arg(&dx0).arg(&dnx).arg(&self.w);
                l.arg(&ni).arg(&band).arg(&self.h).arg(&eps_ko).arg(&newrad).arg(a).arg(&dt);
                unsafe { l.launch(blocks(npd)) }.map_err(e)?;
                let mut l = comp.launch_builder(&self.update_fn);
                l.arg(&self.ubuf[kb]).arg(&ux0).arg(&unx).arg(&self.dubuf[kb]).arg(&mut self.outbuf[kb]).arg(&dx0).arg(&dnx).arg(&ni).arg(&nfi).arg(b);
                unsafe { l.launch(blocks(npd * nf)) }.map_err(e)?;
                download_planes_on(&down, &self.dubuf[kb], self.du.as_mut(), n, nf, sa, sb)?;
                pending = Some((sa, sb, kb));
            }
            if let Some((pa, pb, pk)) = pending.take() {
                download_planes_on(&down, &self.outbuf[pk], self.u.as_mut(), n, nf, pa, pb)?;
            }
            for st in [&up, &comp, &down] {
                st.synchronize().map_err(e)?;
            }
        }
        Ok(())
    }

    /// The Z4c image and its Weyl fields, slab by slab: the Weyl fields ([`Self::weyl_fields`]) always,
    /// the image ([`Self::download_image`]) if `with_image`. As `GpuLinear::to_z4c` + `weyl`.
    pub fn image_and_weyl(&mut self, with_image: bool) -> Result<(), String> {
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let (n, nn, zf) = (self.n, self.n * self.n, numerical_relativity::z4c::Z4C_FIELDS);
        if self.weyl.len() != 12 * n * nn {
            self.weyl = Pinned::new(&self.gpu, 12 * n * nn)?;
        }
        if with_image && self.image.len() != zf * n * nn {
            self.image = Pinned::new(&self.gpu, zf * n * nn)?;
        }
        let ni = n as i32;
        let (lo_i, hi_i) = ((BAND + 2) as i32, (n - BAND - 2) as i32);
        for (sa, sb) in self.slabs() {
            let (lo, hi) = (sa.saturating_sub(LIN_IMAGE_HALO), (sb + LIN_IMAGE_HALO).min(n));
            let unx = hi - lo;
            OutOfCoreZ4c::upload_planes(&self.gpu, self.u.as_ref(), &mut self.ubuf[0], n, LIN_NF, lo, hi)?;
            let (x0, nxl) = (lo as i32, unx as i32);
            let mut l = self.gpu.stream.launch_builder(&self.image_fn);
            l.arg(&self.ubuf[0]).arg(&mut self.zbuf).arg(&x0).arg(&nxl).arg(&ni).arg(&self.h);
            unsafe { l.launch(blocks(unx * nn)) }.map_err(e)?;
            // Γ̃ where its ±2 stencil is held
            let (gx0, gx1) = ((lo + 2) as i32, (hi - 2) as i32);
            let mx = (gx1.min(ni - 2) - gx0.max(2)).max(0) as usize;
            let mut l = self.gpu.stream.launch_builder(&self.gam_fn);
            l.arg(&mut self.zbuf).arg(&x0).arg(&nxl).arg(&gx0).arg(&gx1).arg(&ni).arg(&self.h);
            unsafe { l.launch(LaunchConfig { grid_dim: ((mx * (n - 4) * (n - 4)).div_ceil(128).max(1) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
            let mut l = self.gpu.stream.launch_builder(&self.kphys_fn);
            l.arg(&self.zbuf).arg(&mut self.kpbuf).arg(&ni).arg(&nxl);
            unsafe { l.launch(blocks(unx * nn)) }.map_err(e)?;
            let (dx0, dnx) = (sa as i32, (sb - sa) as i32);
            let mut l = self.gpu.stream.launch_builder(&self.weyl_fn);
            l.arg(&self.zbuf).arg(&self.kpbuf).arg(&x0).arg(&nxl).arg(&mut self.wybuf).arg(&dx0).arg(&dnx).arg(&ni).arg(&lo_i).arg(&hi_i).arg(&self.h);
            unsafe { l.launch(LaunchConfig { grid_dim: (((sb - sa) * nn).div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
            let s = self.wybuf.slice(0..12 * (sb - sa) * nn);
            self.gpu.stream.memcpy_dtoh(&s, &mut self.weyl.as_mut()[12 * sa * nn..12 * sb * nn]).map_err(e)?;
            if with_image {
                let npts = n * nn;
                for f in 0..zf {
                    let off = f * unx * nn + (sa - lo) * nn;
                    let s = self.zbuf.slice(off..off + (sb - sa) * nn);
                    self.gpu.stream.memcpy_dtoh(&s, &mut self.image.as_mut()[f * npts + sa * nn..f * npts + sb * nn]).map_err(e)?;
                }
            }
        }
        self.gpu.stream.synchronize().map_err(e)
    }

    /// The Weyl fields of the last [`Self::image_and_weyl`], point-major (12 per point).
    pub fn weyl_fields(&self) -> &[f64] {
        self.weyl.as_ref()
    }

    /// Replace the linear fields by point-major data (e.g. from a checkpoint).
    pub fn upload_state(&mut self, point_major: &[f64]) {
        self.u.as_mut().copy_from_slice(&to_field_major(point_major, LIN_NF));
    }

    /// The linear fields, point-major (as `LinearGrid::raw`).
    pub fn download_state(&self, out: &mut [f64]) -> Result<(), String> {
        transpose_to_point_major(self.u.as_ref(), LIN_NF, out);
        Ok(())
    }

    /// The Z4c image, point-major (as `Z4cGrid::raw`), after `image_and_weyl(true)`.
    pub fn download_image(&self, out: &mut [f64]) -> Result<(), String> {
        transpose_to_point_major(self.image.as_ref(), numerical_relativity::z4c::Z4C_FIELDS, out);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Evolvers for numerical_relativity::simulation::Simulation
// ---------------------------------------------------------------------------

pub mod evolvers {
    //! GPU evolvers for [`Simulation`](numerical_relativity::simulation::Simulation):
    //! Z4c (+ matter) and the linear code, in-core or out-of-core. The state stays on the
    //! GPU (or streams through it); the host view is updated only on sample steps, and the
    //! Weyl fields are sampled on the registered spheres every step, as in the runner.
    use super::*;
    use numerical_relativity::linear::{LinearGrid, OFF_B, OFF_E};
    use numerical_relativity::psi4::{psi4_from_eb, sample_psi4};
    use numerical_relativity::simulation::{Error, Evolver, Integrator, Result};
    use numerical_relativity::sphere::SphereQuadrature;
    use numerical_relativity::z4c::Z4cParams;
    use numerical_relativity::z4c_grid::{Z4cBoundary, Z4cGrid, Z_B, Z_E};

    fn be(e: String) -> Error {
        Error::Backend(e)
    }

    fn psi4_of(sphere: &SphereQuadrature, v: &[[f64; 12]]) -> Vec<[f64; 2]> {
        sphere.nodes.iter().zip(v).map(|(q, c)| psi4_from_eb(&c[0..6].try_into().unwrap(), &c[6..12].try_into().unwrap(), q.x)).collect()
    }

    fn key(s: &SphereQuadrature) -> u64 {
        numerical_relativity::simulation::sphere_key(s)
    }

    fn em_of(g: &Z4cGrid, ix: usize, iy: usize, iz: usize) -> ([f64; 3], [f64; 3]) {
        if !g.has_maxwell() {
            return ([0.0; 3], [0.0; 3]);
        }
        ([0, 1, 2].map(|c| g.get(ix, iy, iz, Z_E + c)), [0, 1, 2].map(|c| g.get(ix, iy, iz, Z_B + c)))
    }

    /// Z4c (+ the host grid's matter) evolved in GPU memory.
    pub struct GpuZ4cEvolver {
        z: GpuZ4c,
        host: Z4cGrid,
        params: Z4cParams,
        integrator: Integrator,
        eps_ko: f64,
        spheres: Vec<(u64, usize)>,
    }

    impl GpuZ4cEvolver {
        /// From the host grid (initial data, matter, NewRad power). Maxwell or vacuum use the
        /// built-in kernels; other matter needs `matter` with its CUDA source.
        pub fn new(host: Z4cGrid, params: Z4cParams, integrator: Integrator, eps_ko: f64, matter: Option<&dyn GpuMatter>) -> Result<Self> {
            let (n, h) = (host.n(), host.h());
            let nf = host.raw().len() / (n * n * n);
            let storage = if integrator == Integrator::LowStorageRk4 { Storage::LowStorage } else { Storage::Rk4 };
            let mut z = match matter {
                Some(m) => GpuZ4c::with_matter(n, h, host.raw(), storage, m),
                None => GpuZ4c::with_storage(n, h, nf, host.raw(), storage),
            }
            .map_err(be)?;
            z.set_radpower(host.radpower()).map_err(be)?;
            Ok(Self { z, host, params, integrator, eps_ko, spheres: Vec::new() })
        }
    }

    impl Evolver for GpuZ4cEvolver {
        fn describe(&self) -> String {
            format!("Z4c on the GPU ({:?})", self.integrator)
        }
        fn host(&self) -> &Z4cGrid {
            &self.host
        }
        fn em(&self, ix: usize, iy: usize, iz: usize) -> ([f64; 3], [f64; 3]) {
            em_of(&self.host, ix, iy, iz)
        }
        fn register_sphere(&mut self, s: &SphereQuadrature) -> Result<()> {
            let nodes: Vec<[f64; 3]> = s.nodes.iter().map(|q| q.x).collect();
            let id = self.z.register_sphere(&nodes).map_err(be)?;
            self.spheres.push((key(s), id));
            Ok(())
        }
        fn before_observe(&mut self, step: usize, sample_step: bool) -> Result<()> {
            if sample_step && step > 0 {
                self.z.download_state(self.host.raw_mut()).map_err(be)?;
            }
            self.z.weyl().map_err(be)
        }
        fn psi4(&mut self, s: &SphereQuadrature) -> Result<Vec<[f64; 2]>> {
            let id = self.spheres.iter().find(|(k, _)| *k == key(s)).ok_or(Error::Config("sphere not registered".into()))?.1;
            let v = self.z.sample_sphere(id).map_err(be)?;
            Ok(psi4_of(s, &v))
        }
        fn step(&mut self, _t: f64, dt: f64) -> Result<()> {
            match self.integrator {
                Integrator::LowStorageRk4 => self.z.step_lsrk(dt, &self.params, self.eps_ko),
                Integrator::Rk4 => self.z.step_rk4(dt, &self.params, self.eps_ko),
            }
            .map_err(be)
        }
        fn checkpoint_data(&mut self) -> Result<Vec<f64>> {
            self.z.download_state(self.host.raw_mut()).map_err(be)?;
            Ok(self.host.raw().to_vec())
        }
        fn restore(&mut self, data: &[f64]) -> Result<()> {
            self.host.raw_mut().copy_from_slice(data);
            self.z.upload_state(data).map_err(be)
        }
    }

    /// Z4c (+ matter) out-of-core: the state in host memory, streamed through the GPU.
    pub struct OutOfCoreZ4cEvolver {
        z: OutOfCoreZ4c,
        host: Z4cGrid,
        params: Z4cParams,
        eps_ko: f64,
    }

    impl OutOfCoreZ4cEvolver {
        /// `slab`: x-planes per slab (0: largest that fits an 18 GB budget). Low-storage RK only.
        pub fn new(host: Z4cGrid, params: Z4cParams, eps_ko: f64, slab: usize, matter: Option<&dyn GpuMatter>) -> Result<Self> {
            let (n, h) = (host.n(), host.h());
            let nf = host.raw().len() / (n * n * n);
            let slab = if slab > 0 { slab } else { (4..=n).take_while(|&s| OutOfCoreZ4c::gpu_bytes(n, nf, s) <= 18_000_000_000).last().unwrap_or(4) };
            let mut z = match matter {
                Some(m) => OutOfCoreZ4c::with_matter(n, h, host.raw(), slab, m),
                None => OutOfCoreZ4c::new(n, h, nf, host.raw(), slab),
            }
            .map_err(be)?;
            z.set_radpower(host.radpower()).map_err(be)?;
            Ok(Self { z, host, params, eps_ko })
        }
    }

    impl Evolver for OutOfCoreZ4cEvolver {
        fn describe(&self) -> String {
            "Z4c out-of-core on the GPU (low-storage RK)".into()
        }
        fn host(&self) -> &Z4cGrid {
            &self.host
        }
        fn em(&self, ix: usize, iy: usize, iz: usize) -> ([f64; 3], [f64; 3]) {
            em_of(&self.host, ix, iy, iz)
        }
        fn register_sphere(&mut self, _s: &SphereQuadrature) -> Result<()> {
            Ok(())
        }
        fn before_observe(&mut self, step: usize, sample_step: bool) -> Result<()> {
            if sample_step && step > 0 {
                self.z.download_state(self.host.raw_mut()).map_err(be)?;
            }
            self.z.weyl().map_err(be)
        }
        fn psi4(&mut self, s: &SphereQuadrature) -> Result<Vec<[f64; 2]>> {
            Ok(sample_psi4(self.z.weyl_fields(), self.host.n(), self.host.h(), s))
        }
        fn step(&mut self, _t: f64, dt: f64) -> Result<()> {
            self.z.step_lsrk(dt, &self.params, self.eps_ko).map_err(be)
        }
        fn checkpoint_data(&mut self) -> Result<Vec<f64>> {
            self.z.download_state(self.host.raw_mut()).map_err(be)?;
            Ok(self.host.raw().to_vec())
        }
        fn restore(&mut self, data: &[f64]) -> Result<()> {
            self.host.raw_mut().copy_from_slice(data);
            self.z.upload_state(data);
            Ok(())
        }
    }

    /// The linear code on the GPU (in-core), observed through its Z4c image.
    pub struct GpuLinearEvolver {
        gl: GpuLinear,
        lin: LinearGrid,
        image: Z4cGrid,
        low_storage: bool,
        eps_ko: f64,
        spheres: Vec<(u64, usize)>,
    }

    impl GpuLinearEvolver {
        pub fn new(lin: LinearGrid, low_storage: bool, eps_ko: f64, radpower: Option<f64>) -> Result<Self> {
            let (n, h) = (lin.n(), lin.h());
            let mut gl = GpuLinear::with_storage(n, h, lin.raw(), low_storage).map_err(be)?;
            gl.set_radpower(radpower).map_err(be)?;
            let image = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            Ok(Self { gl, lin, image, low_storage, eps_ko, spheres: Vec::new() })
        }
    }

    impl Evolver for GpuLinearEvolver {
        fn describe(&self) -> String {
            format!("linear Maxwell + gravity on the GPU ({})", if self.low_storage { "low-storage RK" } else { "RK4" })
        }
        fn host(&self) -> &Z4cGrid {
            &self.image
        }
        fn em(&self, ix: usize, iy: usize, iz: usize) -> ([f64; 3], [f64; 3]) {
            let l = &self.lin;
            ([0, 1, 2].map(|c| l.get(ix, iy, iz, OFF_E + c)), [0, 1, 2].map(|c| l.get(ix, iy, iz, OFF_B + c)))
        }
        fn register_sphere(&mut self, s: &SphereQuadrature) -> Result<()> {
            let nodes: Vec<[f64; 3]> = s.nodes.iter().map(|q| q.x).collect();
            let id = self.gl.z.register_sphere(&nodes).map_err(be)?;
            self.spheres.push((key(s), id));
            Ok(())
        }
        fn before_observe(&mut self, _step: usize, sample_step: bool) -> Result<()> {
            self.gl.to_z4c().map_err(be)?;
            if sample_step {
                self.gl.download_state(self.lin.raw_mut()).map_err(be)?;
                self.gl.z.download_state(self.image.raw_mut()).map_err(be)?;
            }
            self.gl.weyl().map_err(be)
        }
        fn psi4(&mut self, s: &SphereQuadrature) -> Result<Vec<[f64; 2]>> {
            let id = self.spheres.iter().find(|(k, _)| *k == key(s)).ok_or(Error::Config("sphere not registered".into()))?.1;
            let v = self.gl.sample_sphere(id).map_err(be)?;
            Ok(psi4_of(s, &v))
        }
        fn step(&mut self, _t: f64, dt: f64) -> Result<()> {
            if self.low_storage { self.gl.step_lsrk(dt, self.eps_ko) } else { self.gl.step_rk4(dt, self.eps_ko) }.map_err(be)
        }
        fn checkpoint_data(&mut self) -> Result<Vec<f64>> {
            self.gl.download_state(self.lin.raw_mut()).map_err(be)?;
            Ok(self.lin.raw().to_vec())
        }
        fn restore(&mut self, data: &[f64]) -> Result<()> {
            self.lin.raw_mut().copy_from_slice(data);
            self.gl.upload_state(data).map_err(be)
        }
    }

    /// The linear code out-of-core, observed through its Z4c image.
    pub struct OutOfCoreLinearEvolver {
        o: OutOfCoreLinear,
        lin: LinearGrid,
        image: Z4cGrid,
        eps_ko: f64,
    }

    impl OutOfCoreLinearEvolver {
        pub fn new(lin: LinearGrid, eps_ko: f64, radpower: Option<f64>, slab: usize) -> Result<Self> {
            let (n, h) = (lin.n(), lin.h());
            let slab = if slab > 0 { slab } else { (4..=n).take_while(|&s| OutOfCoreLinear::gpu_bytes(n, s) <= 18_000_000_000).last().unwrap_or(4) };
            let mut o = OutOfCoreLinear::new(n, h, lin.raw(), slab).map_err(be)?;
            o.set_radpower(radpower).map_err(be)?;
            let image = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            Ok(Self { o, lin, image, eps_ko })
        }
    }

    impl Evolver for OutOfCoreLinearEvolver {
        fn describe(&self) -> String {
            "linear Maxwell + gravity out-of-core on the GPU (low-storage RK)".into()
        }
        fn host(&self) -> &Z4cGrid {
            &self.image
        }
        fn em(&self, ix: usize, iy: usize, iz: usize) -> ([f64; 3], [f64; 3]) {
            let l = &self.lin;
            ([0, 1, 2].map(|c| l.get(ix, iy, iz, OFF_E + c)), [0, 1, 2].map(|c| l.get(ix, iy, iz, OFF_B + c)))
        }
        fn register_sphere(&mut self, _s: &SphereQuadrature) -> Result<()> {
            Ok(())
        }
        fn before_observe(&mut self, _step: usize, sample_step: bool) -> Result<()> {
            self.o.image_and_weyl(sample_step).map_err(be)?;
            if sample_step {
                self.o.download_state(self.lin.raw_mut()).map_err(be)?;
                self.o.download_image(self.image.raw_mut()).map_err(be)?;
            }
            Ok(())
        }
        fn psi4(&mut self, s: &SphereQuadrature) -> Result<Vec<[f64; 2]>> {
            Ok(sample_psi4(self.o.weyl_fields(), self.image.n(), self.image.h(), s))
        }
        fn step(&mut self, _t: f64, dt: f64) -> Result<()> {
            self.o.step_lsrk(dt, self.eps_ko).map_err(be)
        }
        fn checkpoint_data(&mut self) -> Result<Vec<f64>> {
            self.o.download_state(self.lin.raw_mut()).map_err(be)?;
            Ok(self.lin.raw().to_vec())
        }
        fn restore(&mut self, data: &[f64]) -> Result<()> {
            self.lin.raw_mut().copy_from_slice(data);
            self.o.upload_state(data);
            Ok(())
        }
    }
}

#[cfg(test)]
mod z4c_tests {
    use super::*;
    use numerical_relativity::z4c::{Z4C_FIELDS, Z4cParams};
    use numerical_relativity::z4c_grid::{Z4cBoundary, Z4cGrid};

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
        let sphere = numerical_relativity::sphere::SphereQuadrature::new(2.0, 8);
        let nodes: Vec<[f64; 3]> = sphere.nodes.iter().map(|q| q.x).collect();
        let id = gz.register_sphere(&nodes).unwrap();
        let sg = gz.sample_sphere(id).unwrap();
        let mut sdiff = 0usize;
        for (q, v) in nodes.iter().zip(&sg) {
            for c in 0..12 {
                if numerical_relativity::sphere::interpolate(&wc, n, h, 12, c, *q).unwrap() != v[c] {
                    sdiff += 1;
                }
            }
        }
        println!("GP7 Weyl fields, n = {n}: max |Δ| = {diff:.2e}, {ndiff} of {} values differ ({nz} non-zero); sphere R = 2, {} nodes: {sdiff} interpolated values differ", wc.len(), nodes.len());
        assert!(nz > 1000 && ndiff == 0 && sdiff == 0);
    }

    /// Einstein–Maxwell test state with the NewRad band (as GP6).
    fn em_grid(n: usize, h: f64) -> Z4cGrid {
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
        g
    }

    fn max_diff(a: &[f64], b: &[f64]) -> (f64, f64) {
        let d = a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
        (d, a.iter().fold(0.0f64, |m, x| m.max(x.abs())))
    }

    /// GP9: the low-storage RK on the GPU. (a) It equals a CPU reference of
    /// the same scheme built on `Z4cGrid::rhs` (Einstein–Maxwell, NewRad) to
    /// the round-off of the right-hand side. (b) Its distance to RK4 over a
    /// fixed time falls ≥ 12× per halving of dt (both 4th order). (c) In
    /// low-storage mode the Weyl fields and sphere samples, held in the work
    /// array, equal those of RK4 mode for the same state bit for bit.
    #[test]
    fn gpu_lsrk_matches_reference_and_rk4() {
        if !gpu_available() {
            println!("GP9 skipped: no CUDA device");
            return;
        }
        let (n, h, eps_ko) = (25, 0.3, 0.05);
        let p = Z4cParams::default();
        let g0 = em_grid(n, h);
        let st = Z4C_FIELDS + 6;
        // (a) CPU reference of the 2N scheme
        let (dt, steps) = (0.25 * h, 6);
        let mut g = g0.clone();
        let mut du = vec![0.0; g.raw().len()];
        for _ in 0..steps {
            for (a, b) in LSRK_A.iter().zip(LSRK_B.iter()) {
                let r = g.rhs(&p, eps_ko);
                for (d, k) in du.iter_mut().zip(&r) {
                    *d = if *a == 0.0 { dt * k } else { a * *d + dt * k };
                }
                for (u, d) in g.raw_mut().iter_mut().zip(&du) {
                    *u = *u + b * d;
                }
            }
        }
        let mut gz = GpuZ4c::with_storage(n, h, st, g0.raw(), Storage::LowStorage).unwrap();
        gz.set_radpower(Some(4.0)).unwrap();
        for _ in 0..steps {
            gz.step_lsrk(dt, &p, eps_ko).unwrap();
        }
        let mut out = vec![0.0; g.raw().len()];
        gz.download_state(&mut out).unwrap();
        let (d, s) = max_diff(g.raw(), &out);
        println!("GP9a LSRK GPU vs CPU reference, {steps} steps: max |Δ| = {d:.2e} (scale {s:.2e})");
        assert!(d < 1e-12, "LSRK GPU and CPU reference differ by {d:.2e}");
        // (b) distance to RK4 at t = 1.2 for dt = 0.075, 0.0375, 0.01875 (dt = 0.15 = h/2
        // is not yet asymptotic: ratio 5)
        let t_end = 1.2;
        let mut dist = Vec::new();
        for k in 0..3 {
            let dt = 0.075 / f64::from(1 << k);
            let steps = (t_end / dt).round() as usize;
            let mut a = GpuZ4c::with_storage(n, h, st, g0.raw(), Storage::LowStorage).unwrap();
            let mut b = GpuZ4c::new(n, h, st, g0.raw()).unwrap();
            a.set_radpower(Some(4.0)).unwrap();
            b.set_radpower(Some(4.0)).unwrap();
            for _ in 0..steps {
                a.step_lsrk(dt, &p, eps_ko).unwrap();
                b.step_rk4(dt, &p, eps_ko).unwrap();
            }
            let (mut ua, mut ub) = (vec![0.0; out.len()], vec![0.0; out.len()]);
            a.download_state(&mut ua).unwrap();
            b.download_state(&mut ub).unwrap();
            dist.push(max_diff(&ua, &ub).0);
        }
        println!("GP9b |LSRK − RK4| at t = {t_end}: dt = 0.075, 0.0375, 0.01875 → {:.2e}, {:.2e}, {:.2e} (ratios {:.1}, {:.1})", dist[0], dist[1], dist[2], dist[0] / dist[1], dist[1] / dist[2]);
        assert!(dist[0] / dist[1] > 12.0 && dist[1] / dist[2] > 12.0);
        // (c) Weyl and spheres from the work array
        let sphere = numerical_relativity::sphere::SphereQuadrature::new(2.0, 8);
        let nodes: Vec<[f64; 3]> = sphere.nodes.iter().map(|q| q.x).collect();
        let mut rk = GpuZ4c::new(n, h, st, &out).unwrap();
        rk.weyl().unwrap();
        let id = rk.register_sphere(&nodes).unwrap();
        let (wr, sr) = (rk.download_weyl().unwrap(), rk.sample_sphere(id).unwrap());
        let id = gz.register_sphere(&nodes).unwrap();
        gz.weyl().unwrap();
        let (wl, sl) = (gz.download_weyl().unwrap(), gz.sample_sphere(id).unwrap());
        let nz = wr.iter().filter(|v| **v != 0.0).count();
        println!("GP9c Weyl in the work array: {} of {} values differ ({nz} non-zero); sphere samples equal: {}", wr.iter().zip(&wl).filter(|(a, b)| a != b).count(), wr.len(), sr == sl);
        assert!(nz > 1000 && wr == wl && sr == sl);
        // the next step overwrites the scratch and still works
        gz.step_lsrk(dt, &p, eps_ko).unwrap();
    }

    /// GP10: the out-of-core evolution (state in host RAM, slabs through the GPU)
    /// equals the in-core low-storage RK bit for bit: Einstein–Maxwell, NewRad band,
    /// several steps, slabs of 4, 5, 7 planes and one slab holding the whole grid;
    /// and its Weyl fields equal the in-core ones bit for bit.
    #[test]
    fn gpu_out_of_core_equals_in_core() {
        if !gpu_available() {
            println!("GP10 skipped: no CUDA device");
            return;
        }
        let (n, h, eps_ko) = (25, 0.3, 0.05);
        let p = Z4cParams::default();
        let g0 = em_grid(n, h);
        let st = Z4C_FIELDS + 6;
        let (dt, steps) = (0.25 * h, 4);
        let mut gz = GpuZ4c::with_storage(n, h, st, g0.raw(), Storage::LowStorage).unwrap();
        gz.set_radpower(Some(4.0)).unwrap();
        for _ in 0..steps {
            gz.step_lsrk(dt, &p, eps_ko).unwrap();
        }
        let mut want = vec![0.0; g0.raw().len()];
        gz.download_state(&mut want).unwrap();
        let mut rk = GpuZ4c::new(n, h, st, &want).unwrap();
        rk.weyl().unwrap();
        let wy_want = rk.download_weyl().unwrap();
        for slab in [4, 5, 7, n] {
            let mut oc = OutOfCoreZ4c::new(n, h, st, g0.raw(), slab).unwrap();
            oc.set_radpower(Some(4.0)).unwrap();
            for _ in 0..steps {
                oc.step_lsrk(dt, &p, eps_ko).unwrap();
            }
            let mut got = vec![0.0; want.len()];
            oc.download_state(&mut got).unwrap();
            let ndiff = want.iter().zip(&got).filter(|(a, b)| a != b).count();
            let (d, sc) = max_diff(&want, &got);
            oc.weyl().unwrap();
            let wdiff = wy_want.iter().zip(oc.weyl_fields()).filter(|(a, b)| a != b).count();
            println!("GP10 out-of-core, slab {slab} ({} slabs), {steps} steps: {ndiff} of {} values differ (max |Δ| {d:.1e}, scale {sc:.1e}); Weyl: {wdiff} differ", oc.slabs().len(), want.len());
            assert_eq!(ndiff, 0, "out-of-core state differs (slab {slab})");
            assert_eq!(wdiff, 0, "out-of-core Weyl differs (slab {slab})");
        }
    }

    /// GP12 (run with --ignored): out-of-core throughput against in-core, n = 201,
    /// Einstein–Maxwell (28 fields), for several slab thicknesses.
    #[test]
    #[ignore]
    fn gpu_out_of_core_throughput() {
        if !gpu_available() {
            return;
        }
        let (n, h) = (201, 0.11);
        let st = Z4C_FIELDS + 6;
        let npts = n * n * n;
        // a smooth state: flat metric plus small waves (only speed is measured)
        let mut data = vec![0.0; npts * st];
        for p in 0..npts {
            let row = &mut data[p * st..(p + 1) * st];
            row[0] = 1.0;
            row[1] = 1.0;
            row[4] = 1.0;
            row[6] = 1.0;
            row[18] = 1.0;
            row[22] = 1e-3 * ((p % 97) as f64 / 97.0);
        }
        let p = Z4cParams::default();
        let dt = 0.25 * h;
        let steps = 3;
        let mut gz = GpuZ4c::with_storage(n, h, st, &data, Storage::LowStorage).unwrap();
        gz.step_lsrk(dt, &p, 0.1).unwrap();
        gz.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..steps {
            gz.step_lsrk(dt, &p, 0.1).unwrap();
        }
        gz.synchronize().unwrap();
        let t_in = t.elapsed().as_secs_f64() / steps as f64;
        println!("GP12 in-core LSRK, n = {n} ({:.1} M points, 28 fields): {t_in:.3} s per step", npts as f64 / 1e6);
        drop(gz);
        for slab in [16, 40] {
            let mut oc = OutOfCoreZ4c::new(n, h, st, &data, slab).unwrap();
            let t = std::time::Instant::now();
            for _ in 0..steps {
                oc.step_lsrk(dt, &p, 0.1).unwrap();
            }
            let t_oc = t.elapsed().as_secs_f64() / steps as f64;
            let t = std::time::Instant::now();
            oc.weyl().unwrap();
            let t_w = t.elapsed().as_secs_f64();
            let gb = 8.0 * (st * npts) as f64 * 20.0 / 1e9;
            println!("GP12 out-of-core, slab {slab}: {t_oc:.3} s per step ({:.1}× in-core; ~{gb:.0} GB moved, {:.1} GB/s), Weyl pass {t_w:.3} s", t_oc / t_in, gb / t_oc);
        }
    }

    /// A massless scalar field as a *user* matter model, in Rust and in CUDA
    /// (the same equations as `numerical-relativity/tests/user_matter_scalar_field.rs`).
    struct ScalarField;
    fn sinv(g: &[f64; 6]) -> ([f64; 6], f64) {
        let [xx, xy, xz, yy, yz, zz] = *g;
        let det = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
        ([(yy * zz - yz * yz) / det, (xz * yz - xy * zz) / det, (xy * yz - xz * yy) / det, (xx * zz - xz * xz) / det, (xy * xz - xx * yz) / det, (xx * yy - xy * xy) / det], det)
    }
    fn ssym(i: usize, j: usize) -> usize {
        [[0, 1, 2], [1, 3, 4], [2, 4, 5]][i][j]
    }
    impl numerical_relativity::matter::Matter for ScalarField {
        fn name(&self) -> &str {
            "scalar-field"
        }
        fn field_names(&self) -> &[&'static str] {
            &["phi", "pi", "psi_x", "psi_y", "psi_z"]
        }
        fn stress_energy(&self, p: &numerical_relativity::matter::MatterPoint) -> numerical_relativity::matter::StressEnergy {
            let (gi, _) = sinv(&p.gamma);
            let (pi, psi) = (p.fields[1], [p.fields[2], p.fields[3], p.fields[4]]);
            let mut psi2 = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    psi2 += gi[ssym(i, j)] * psi[i] * psi[j];
                }
            }
            let mut s_ij = [0.0; 6];
            for i in 0..3 {
                for j in i..3 {
                    s_ij[ssym(i, j)] = psi[i] * psi[j] - 0.5 * p.gamma[ssym(i, j)] * (psi2 - pi * pi);
                }
            }
            numerical_relativity::matter::StressEnergy { rho: 0.5 * (pi * pi + psi2), s_i: [-pi * psi[0], -pi * psi[1], -pi * psi[2]], s_ij, s: -0.5 * psi2 + 1.5 * pi * pi }
        }
        fn rhs(&self, p: &numerical_relativity::matter::MatterPoint, d: &numerical_relativity::matter::MatterDerivs, out: &mut [f64]) {
            let (pi, psi) = (p.fields[1], [p.fields[2], p.fields[3], p.fields[4]]);
            let (gi, det) = sinv(&p.gamma);
            let sqrtg = det.sqrt();
            let mut dgi = [[0.0; 6]; 3];
            let mut dsq = [0.0; 3];
            for k in 0..3 {
                for a in 0..3 {
                    for b in a..3 {
                        let mut v = 0.0;
                        for c in 0..3 {
                            for e in 0..3 {
                                v -= gi[ssym(a, c)] * d.dgamma[k][ssym(c, e)] * gi[ssym(e, b)];
                            }
                        }
                        dgi[k][ssym(a, b)] = v;
                    }
                }
                let mut tr = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        tr += gi[ssym(a, b)] * d.dgamma[k][ssym(a, b)];
                    }
                }
                dsq[k] = 0.5 * sqrtg * tr;
            }
            let (dpi, dpsi) = (d.dfields[1], [d.dfields[2], d.dfields[3], d.dfields[4]]);
            out[0] = p.alpha * pi + p.beta[0] * psi[0] + p.beta[1] * psi[1] + p.beta[2] * psi[2];
            for i in 0..3 {
                let mut v = d.dalpha[i] * pi + p.alpha * dpi[i];
                for j in 0..3 {
                    v += d.dbeta[i][j] * psi[j] + p.beta[j] * dpsi[j][i];
                }
                out[2 + i] = v;
            }
            let mut div = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    let g = gi[ssym(i, j)];
                    div += (d.dalpha[i] * sqrtg * g + p.alpha * dsq[i] * g + p.alpha * sqrtg * dgi[i][ssym(i, j)]) * psi[j] + p.alpha * sqrtg * g * dpsi[j][i];
                }
            }
            out[1] = p.beta[0] * dpi[0] + p.beta[1] * dpi[1] + p.beta[2] * dpi[2] + div / sqrtg + p.alpha * p.ktr * pi;
        }
    }
    impl GpuMatter for ScalarField {
        fn cuda_source(&self) -> String {
            r#"
__device__ int ssym(int i, int j) { const int t[3][3] = {{0,1,2},{1,3,4},{2,4,5}}; return t[i][j]; }
__device__ void sinv(const double* g, double* o, double* det) {
    double xx = g[0], xy = g[1], xz = g[2], yy = g[3], yz = g[4], zz = g[5];
    double d = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
    o[0] = (yy * zz - yz * yz) / d; o[1] = (xz * yz - xy * zz) / d; o[2] = (xy * yz - xz * yy) / d;
    o[3] = (xx * zz - xz * xz) / d; o[4] = (xy * xz - xx * yz) / d; o[5] = (xx * yy - xy * xy) / d; *det = d;
}
__device__ void matter_stress_energy(const MatterPoint* p, Matter* out) {
    double gi[6], det; sinv(p->gamma, gi, &det);
    double pi = p->f[1], psi[3] = {p->f[2], p->f[3], p->f[4]};
    double psi2 = 0.0;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) psi2 += gi[ssym(i, j)] * psi[i] * psi[j];
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) out->s_ij[ssym(i, j)] = psi[i] * psi[j] - 0.5 * p->gamma[ssym(i, j)] * (psi2 - pi * pi);
    out->rho = 0.5 * (pi * pi + psi2);
    for (int i = 0; i < 3; i++) out->s_i[i] = -pi * psi[i];
    out->s = -0.5 * psi2 + 1.5 * pi * pi;
}
__device__ void matter_rhs(const MatterPoint* p, const MatterDerivs* d, double* out) {
    double pi = p->f[1], psi[3] = {p->f[2], p->f[3], p->f[4]};
    double gi[6], det; sinv(p->gamma, gi, &det);
    double sqrtg = sqrt(det);
    double dgi[3][6], dsq[3];
    for (int k = 0; k < 3; k++) {
        for (int a = 0; a < 3; a++) for (int b = a; b < 3; b++) {
            double v = 0.0;
            for (int c = 0; c < 3; c++) for (int e = 0; e < 3; e++) v -= gi[ssym(a, c)] * d->dgamma[k][ssym(c, e)] * gi[ssym(e, b)];
            dgi[k][ssym(a, b)] = v;
        }
        double tr = 0.0;
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) tr += gi[ssym(a, b)] * d->dgamma[k][ssym(a, b)];
        dsq[k] = 0.5 * sqrtg * tr;
    }
    const double* dpi = d->df[1];
    out[0] = p->alpha * pi + p->beta[0] * psi[0] + p->beta[1] * psi[1] + p->beta[2] * psi[2];
    for (int i = 0; i < 3; i++) {
        double v = d->dalpha[i] * pi + p->alpha * dpi[i];
        for (int j = 0; j < 3; j++) v += d->dbeta[i][j] * psi[j] + p->beta[j] * d->df[2 + j][i];
        out[2 + i] = v;
    }
    double div = 0.0;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        double g = gi[ssym(i, j)];
        div += (d->dalpha[i] * sqrtg * g + p->alpha * dsq[i] * g + p->alpha * sqrtg * dgi[i][ssym(i, j)]) * psi[j] + p->alpha * sqrtg * g * d->df[2 + j][i];
    }
    out[1] = p->beta[0] * dpi[0] + p->beta[1] * dpi[1] + p->beta[2] * dpi[2] + div / sqrtg + p->alpha * p->ktr * pi;
}
__device__ void matter_radiative(int f, double* asym, double* speed) { *asym = 0.0; *speed = 1.0; }
"#
            .to_string()
        }
    }

    /// GP13: user-defined matter on the GPU. A scalar field written as user code (Rust +
    /// CUDA) on a curved, gauge-dynamic test state: (a) verify_matter shows CPU and GPU
    /// right-hand sides agree to round-off; (b) GPU in-core and out-of-core evolutions
    /// agree bit for bit; (c) the GPU evolution follows the CPU one to round-off.
    #[test]
    fn gpu_user_matter_scalar_field() {
        if !gpu_available() {
            println!("GP13 skipped: no CUDA device");
            return;
        }
        let (n, h, eps_ko) = (25, 0.3, 0.05);
        let p = Z4cParams::default();
        let base = test_grid(n, h);
        let mut g = Z4cGrid::new_with_matter(n, h, Z4cBoundary::Sommerfeld, std::sync::Arc::new(ScalarField));
        let st = Z4C_FIELDS + 5;
        {
            let (src, dst) = (base.raw(), g.raw_mut());
            for q in 0..n * n * n {
                dst[q * st..q * st + Z4C_FIELDS].copy_from_slice(&src[q * Z4C_FIELDS..(q + 1) * Z4C_FIELDS]);
            }
        }
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = g.point(ix, iy, iz);
                    let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                    let env = 0.05 * (-r2 / 2.0).exp();
                    let b = g.index(ix, iy, iz) + Z4C_FIELDS;
                    let row = &mut g.raw_mut()[b..b + 5];
                    row.copy_from_slice(&[env, 0.3 * env * x[1], -x[0] * env, -x[1] * env, -x[2] * env]);
                }
            }
        }
        g.set_radpower(Some(4.0));
        let (d, s) = verify_matter(&ScalarField, &g, &p, eps_ko).unwrap();
        println!("GP13a verify_matter (scalar field, user code): max |CPU − GPU| = {d:.2e} (scale {s:.2e})");
        assert!(d <= 1e-12 * s, "user matter CPU/GPU differ: {d:.2e}");
        let (dt, steps) = (0.25 * h, 4);
        let mut gz = GpuZ4c::with_matter(n, h, g.raw(), Storage::LowStorage, &ScalarField).unwrap();
        gz.set_radpower(Some(4.0)).unwrap();
        for _ in 0..steps {
            gz.step_lsrk(dt, &p, eps_ko).unwrap();
        }
        let mut a = vec![0.0; g.raw().len()];
        gz.download_state(&mut a).unwrap();
        let mut oc = OutOfCoreZ4c::with_matter(n, h, g.raw(), 6, &ScalarField).unwrap();
        oc.set_radpower(Some(4.0)).unwrap();
        for _ in 0..steps {
            oc.step_lsrk(dt, &p, eps_ko).unwrap();
        }
        let mut b = vec![0.0; a.len()];
        oc.download_state(&mut b).unwrap();
        let nd = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        println!("GP13b user matter, GPU in-core vs out-of-core, {steps} LSRK steps: {nd} of {} values differ", a.len());
        assert_eq!(nd, 0);
        // CPU LSRK reference of the same scheme
        let mut c = g.clone();
        let mut du = vec![0.0; c.raw().len()];
        for _ in 0..steps {
            for (aa, bb) in LSRK_A.iter().zip(LSRK_B.iter()) {
                let r = c.rhs(&p, eps_ko);
                for (dv, k) in du.iter_mut().zip(&r) {
                    *dv = if *aa == 0.0 { dt * k } else { aa * *dv + dt * k };
                }
                for (u, dv) in c.raw_mut().iter_mut().zip(&du) {
                    *u = *u + bb * dv;
                }
            }
        }
        let (dd, sc) = max_diff(c.raw(), &a);
        println!("GP13c user matter, GPU vs CPU after {steps} steps: max |Δ| = {dd:.2e} (scale {sc:.2e})");
        assert!(dd < 1e-11 * sc.max(1.0));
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

// ---------------------------------------------------------------------------
// Module 6: the linear code (Phase C/D linear partner)
// ---------------------------------------------------------------------------

/// CUDA source of the linear code (compiled together with [`Z4C_SRC`]).
pub const LINEAR_SRC: &str = include_str!("linear.cu");

/// Fields per point of `numerical_relativity::linear::LinearGrid`.
pub const LIN_NF: usize = 26;

/// The linear code on the GPU: `numerical_relativity::linear::linear_step_rk4` (Sommerfeld
/// or NewRad band, EM source, no current), and the map of its metric to Z4c
/// variables (as `phase_c::run_linear_until`), held in [`Self::z`], whose Weyl
/// and sphere kernels then give Ψ₄. The evolution is bitwise equal to the CPU;
/// the Z4c image differs only through `pow` in χ = det(γ)^(−1/3) (CUDA's and
/// the CPU's libm), at round-off.
pub struct GpuLinear {
    /// The Z4c image of the linear metric (22 fields): Weyl fields and spheres.
    pub z: GpuZ4c,
    rhs_fn: CudaFunction,
    band_fn: CudaFunction,
    to_z4c_fn: CudaFunction,
    gam_fn: CudaFunction,
    lsrk_fn: CudaFunction,
    n: usize,
    h: f64,
    newrad: bool,
    pub u: CudaSlice<f64>,
    r: CudaSlice<f64>,
    stage: Option<CudaSlice<f64>>,
    acc: Option<CudaSlice<f64>>,
    /// Low-storage mode: the RK work array (26 fields), also the Weyl scratch
    /// of [`Self::z`] between steps.
    du: Option<CudaSlice<f64>>,
}

impl GpuLinear {
    /// Upload a point-major `LinearGrid::raw` (26 fields per point).
    /// RK4 mode (`step_rk4`, bitwise as `linear_step_rk4`).
    pub fn new(n: usize, h: f64, point_major: &[f64]) -> Result<Self, String> {
        Self::with_storage(n, h, point_major, false)
    }

    /// `low_storage`: only `step_lsrk`; memory 26 + 26 + 22 + 1 doubles per
    /// point (RK4 mode: 4 × 26 + 22 × 2 + 19).
    pub fn with_storage(n: usize, h: f64, point_major: &[f64], low_storage: bool) -> Result<Self, String> {
        assert_eq!(point_major.len(), n * n * n * LIN_NF);
        let zs = if low_storage { Storage::StateOnly } else { Storage::Rk4 };
        let z = GpuZ4c::with_storage(n, h, numerical_relativity::z4c::Z4C_FIELDS, &vec![0.0; n * n * n * numerical_relativity::z4c::Z4C_FIELDS], zs)?;
        let src = format!("{}\n{LINEAR_SRC}", default_z4c_source());
        let f = z.gpu.load(&src, &["lin_rhs_interior", "lin_rhs_band", "lin_to_z4c", "gamma_tilde_direct", "lin_lsrk_stage"])?;
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let u = z.gpu.stream.clone_htod(&to_field_major(point_major, LIN_NF)).map_err(e)?;
        let r = z.gpu.stream.alloc_zeros::<f64>(if low_storage { 1 } else { point_major.len() }).map_err(e)?;
        let du = if low_storage { Some(z.gpu.stream.alloc_zeros::<f64>(point_major.len()).map_err(e)?) } else { None };
        Ok(Self {
            rhs_fn: f[0].clone(),
            band_fn: f[1].clone(),
            to_z4c_fn: f[2].clone(),
            gam_fn: f[3].clone(),
            lsrk_fn: f[4].clone(),
            z,
            n,
            h,
            newrad: false,
            u,
            r,
            stage: None,
            acc: None,
            du,
        })
    }

    /// NewRad power for the band (None: plain Sommerfeld), as `LinearGrid::set_radpower`.
    pub fn set_radpower(&mut self, power: Option<f64>) -> Result<(), String> {
        self.newrad = power.is_some();
        // same weights (r_int/r)^power at the band points as the Z4c grid
        self.z.set_radpower(power)
    }

    /// r = rhs(u) or rhs(stage): interior, then the band.
    fn rhs_of(&mut self, from_stage: bool, eps_ko: f64) -> Result<(), String> {
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let (n, band) = (self.n as i32, BAND as i32);
        let m = self.n - 2 * BAND;
        let src = if from_stage { self.stage.as_ref().unwrap() } else { &self.u };
        let mut b = self.z.gpu.stream.launch_builder(&self.rhs_fn);
        b.arg(src).arg(&mut self.r).arg(&n).arg(&band).arg(&self.h).arg(&eps_ko);
        let cfg = LaunchConfig { grid_dim: ((m * m * m).div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.map_err(e)?;
        let newrad = self.newrad as i32;
        let mut b = self.z.gpu.stream.launch_builder(&self.band_fn);
        b.arg(src).arg(&mut self.r).arg(&self.z.w).arg(&n).arg(&band).arg(&self.h).arg(&newrad);
        unsafe { b.launch(blocks(self.n * self.n * self.n)) }.map(|_| ()).map_err(e)
    }

    /// The right-hand side of the current state, point-major (for tests).
    pub fn rhs(&mut self, eps_ko: f64) -> Result<Vec<f64>, String> {
        self.rhs_of(false, eps_ko)?;
        let v = self.z.gpu.stream.clone_dtoh(&self.r).map_err(|e| format!("{e:?}"))?;
        Ok(to_point_major(&v, LIN_NF))
    }

    /// One RK4 step in the operations and order of `linear_step_rk4`
    /// (k₁ + 2k₂ + 2k₃ + k₄ accumulated left to right, y += dt/6 · sum).
    pub fn step_rk4(&mut self, dt: f64, eps_ko: f64) -> Result<(), String> {
        if self.du.is_some() {
            return Err("step_rk4 in low-storage mode".into());
        }
        let len = self.n * self.n * self.n * LIN_NF;
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        if self.stage.is_none() {
            self.stage = Some(self.z.gpu.stream.alloc_zeros::<f64>(len).map_err(e)?);
            self.acc = Some(self.z.gpu.stream.alloc_zeros::<f64>(len).map_err(e)?);
        }
        let l = len as i64;
        let cfg = blocks(len);
        self.rhs_of(false, eps_ko)?;
        self.z.gpu.stream.memcpy_dtod(&self.r, self.acc.as_mut().unwrap()).map_err(e)?;
        for (c_stage, c_acc) in [(0.5 * dt, 2.0), (0.5 * dt, 2.0), (dt, 1.0)] {
            let mut b = self.z.gpu.stream.launch_builder(&self.z.axpy_to);
            b.arg(&self.u).arg(&self.r).arg(self.stage.as_mut().unwrap()).arg(&c_stage).arg(&l);
            unsafe { b.launch(cfg) }.map_err(e)?;
            self.rhs_of(true, eps_ko)?;
            let mut b = self.z.gpu.stream.launch_builder(&self.z.axpy_inplace);
            b.arg(self.acc.as_mut().unwrap()).arg(&self.r).arg(&c_acc).arg(&l);
            unsafe { b.launch(cfg) }.map_err(e)?;
        }
        let c = dt / 6.0;
        let mut b = self.z.gpu.stream.launch_builder(&self.z.axpy_inplace);
        b.arg(&mut self.u).arg(self.acc.as_ref().unwrap()).arg(&c).arg(&l);
        unsafe { b.launch(cfg) }.map(|_| ()).map_err(e)
    }

    /// Fill [`Self::z`] with the Z4c image of the current linear state
    /// (γ_ij = δ_ij + h_ij, K_ij = −½(∂_t h_ij − ∂_i h_0j − ∂_j h_0i),
    /// α = 1 − ½h_00, β = 0; then Γ̃^i = −∂_j γ̃^ij).
    pub fn to_z4c(&mut self) -> Result<(), String> {
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let npts = self.n * self.n * self.n;
        let n = self.n as i32;
        let mut b = self.z.gpu.stream.launch_builder(&self.to_z4c_fn);
        b.arg(&self.u).arg(&mut self.z.u).arg(&n).arg(&self.h);
        unsafe { b.launch(blocks(npts)) }.map_err(e)?;
        let m = self.n - 4;
        let mut b = self.z.gpu.stream.launch_builder(&self.gam_fn);
        b.arg(&mut self.z.u).arg(&n).arg(&self.h);
        let cfg = LaunchConfig { grid_dim: ((m * m * m).div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.map(|_| ()).map_err(e)
    }

    /// One step of the low-storage RK ([`LSRK_A`], [`LSRK_B`]); needs low-storage mode.
    /// Overwrites the Weyl scratch.
    pub fn step_lsrk(&mut self, dt: f64, eps_ko: f64) -> Result<(), String> {
        let e = |e: cudarc::driver::DriverError| format!("{e:?}");
        let npts = self.n * self.n * self.n;
        let (n, band, newrad) = (self.n as i32, BAND as i32, self.newrad as i32);
        let l = (LIN_NF * npts) as i64;
        let du = self.du.as_mut().ok_or("step_lsrk needs low-storage mode")?;
        for (a, b) in LSRK_A.iter().zip(LSRK_B.iter()) {
            let mut k = self.z.gpu.stream.launch_builder(&self.lsrk_fn);
            k.arg(&self.u).arg(&mut *du).arg(&self.z.w).arg(&n).arg(&band).arg(&self.h).arg(&eps_ko).arg(&newrad).arg(a).arg(&dt);
            unsafe { k.launch(LaunchConfig { grid_dim: (npts.div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.map_err(e)?;
            let mut k = self.z.gpu.stream.launch_builder(&self.z.axpy_inplace);
            k.arg(&mut self.u).arg(&*du).arg(b).arg(&l);
            unsafe { k.launch(blocks(LIN_NF * npts)) }.map_err(e)?;
        }
        Ok(())
    }

    /// Weyl fields of [`Self::z`] (after `to_z4c`): in its own scratch (RK4
    /// mode) or in the RK work array (low-storage mode).
    pub fn weyl(&mut self) -> Result<(), String> {
        match self.du.as_mut() {
            Some(du) => self.z.weyl_with(du),
            None => self.z.weyl(),
        }
    }

    /// Sphere samples of the Weyl fields from [`Self::weyl`].
    pub fn sample_sphere(&mut self, id: usize) -> Result<Vec<[f64; 12]>, String> {
        match self.du.as_ref() {
            Some(du) => self.z.sample_sphere_with(id, du),
            None => self.z.sample_sphere(id),
        }
    }

    /// Weyl fields, point-major, from [`Self::weyl`].
    pub fn download_weyl(&self) -> Result<Vec<f64>, String> {
        match self.du.as_ref() {
            Some(du) => self.z.download_weyl_from(du),
            None => self.z.download_weyl(),
        }
    }

    /// The linear fields, point-major (as `LinearGrid::raw`).
    /// Replace the linear fields by point-major data (e.g. from a checkpoint).
    pub fn upload_state(&mut self, point_major: &[f64]) -> Result<(), String> {
        self.z.gpu.stream.memcpy_htod(&to_field_major(point_major, LIN_NF), &mut self.u).map_err(|e| format!("{e:?}"))
    }

    pub fn download_state(&self, out: &mut [f64]) -> Result<(), String> {
        let v = self.z.gpu.stream.clone_dtoh(&self.u).map_err(|e| format!("{e:?}"))?;
        assert_eq!(out.len(), v.len());
        let npts = self.n * self.n * self.n;
        use rayon::prelude::*;
        out.par_chunks_mut(LIN_NF).enumerate().for_each(|(p, row)| {
            for (f, x) in row.iter_mut().enumerate() {
                *x = v[f * npts + p];
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod linear_tests {
    use super::*;
    use numerical_relativity::linear::{linear_rhs, linear_step_rk4, GravitySource, LinearBoundary, LinearConfig, LinearGrid, LIN_FIELDS};

    /// Smooth, non-trivial fields everywhere (every term contributes).
    fn test_grid(n: usize, h: f64) -> LinearGrid {
        let mut g = LinearGrid::new(n, h, LinearBoundary::Sommerfeld);
        g.fill(|x| {
            let mut v = [0.0; LIN_FIELDS];
            for (f, o) in v.iter_mut().enumerate() {
                let k = 0.3 + 0.05 * f as f64;
                *o = 0.02 * (k * x[0] + 0.7 * f as f64).sin() * (0.5 * k * x[1]).cos() * (-0.02 * (x[2] - 0.3 * f as f64).powi(2)).exp();
            }
            v
        });
        g
    }

    fn count_diff(a: &[f64], b: &[f64]) -> (usize, f64, f64) {
        let (mut nd, mut d, mut s) = (0, 0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b) {
            s = s.max(x.abs());
            d = d.max((x - y).abs());
            if x != y {
                nd += 1;
            }
        }
        (nd, d, s)
    }

    /// GP8: the linear code on the GPU equals `linear_rhs` (plain and NewRad
    /// band) and `linear_step_rk4` bit for bit; the Z4c image and its Weyl
    /// fields equal the CPU path (`to_adm` of `run_linear_until`, then
    /// `weyl_fields`) to round-off.
    #[test]
    fn gpu_linear_matches_cpu() {
        if !gpu_available() {
            println!("GP8 skipped: no CUDA device");
            return;
        }
        let (n, h, eps_ko) = (27, 0.3, 0.1);
        let cfg = LinearConfig { source: GravitySource::Electromagnetic, current: None, eps_ko };
        for radpower in [None, Some(4.0)] {
            let mut g = test_grid(n, h);
            g.set_radpower(radpower);
            let mut gl = GpuLinear::new(n, h, g.raw()).unwrap();
            gl.set_radpower(radpower).unwrap();
            let (nd, d, s) = count_diff(&linear_rhs(&g, 0.0, &cfg), &gl.rhs(eps_ko).unwrap());
            println!("GP8 rhs ({radpower:?}): {nd} of {} values differ, max |Δ| = {d:.1e} (scale {s:.1e})", g.raw().len());
            assert_eq!(nd, 0);
            for step in 0..3 {
                linear_step_rk4(&mut g, step as f64 * 0.075, 0.075, &cfg);
                gl.step_rk4(0.075, eps_ko).unwrap();
            }
            let mut back = vec![0.0; g.raw().len()];
            gl.download_state(&mut back).unwrap();
            let (nd, d, _) = count_diff(g.raw(), &back);
            println!("GP8 RK4 ({radpower:?}), 3 steps: {nd} values differ, max |Δ| = {d:.1e}");
            assert_eq!(nd, 0);
        }
        // Z4c image and Weyl fields vs the CPU path of run_linear_until
        let g = test_grid(n, h);
        let zc = cpu_z4c_image(&g);
        let mut gl = GpuLinear::new(n, h, g.raw()).unwrap();
        gl.to_z4c().unwrap();
        let mut zg = vec![0.0; zc.raw().len()];
        gl.z.download_state(&mut zg).unwrap();
        let (nd, d, s) = count_diff(zc.raw(), &zg);
        println!("GP8 Z4c image: {nd} of {} values differ, max |Δ| = {d:.1e} (scale {s:.1e})", zg.len());
        assert!(d <= 1e-14 * s);
        gl.z.weyl().unwrap();
        let wg = gl.z.download_weyl().unwrap();
        let wc = zc.weyl_fields();
        let (nd, d, s) = count_diff(&wc, &wg);
        println!("GP8 Weyl: {nd} of {} values differ, max |Δ| = {d:.1e} (scale {s:.1e})", wc.len());
        assert!(s > 0.0 && d <= 1e-10 * s);
    }

    /// GP10: the linear code's low-storage RK on the GPU equals a CPU
    /// reference of the same scheme on `linear_rhs` bit for bit (plain and
    /// NewRad band); in low-storage mode the Z4c image, Weyl fields and sphere
    /// samples equal RK4 mode's bit for bit.
    /// GP11: the out-of-core linear code equals the in-core GPU linear code
    /// (low-storage RK) bit for bit: state after several steps (NewRad band),
    /// the Z4c image and its Weyl fields, for slabs of 4, 5, 7 planes and one slab.
    #[test]
    fn gpu_linear_out_of_core_equals_in_core() {
        if !gpu_available() {
            println!("GP11 skipped: no CUDA device");
            return;
        }
        let (n, h, eps_ko) = (27, 0.3, 0.1);
        let g = test_grid(n, h);
        let (dt, steps) = (0.25 * h, 3);
        let mut gl = GpuLinear::with_storage(n, h, g.raw(), true).unwrap();
        gl.set_radpower(Some(4.0)).unwrap();
        for _ in 0..steps {
            gl.step_lsrk(dt, eps_ko).unwrap();
        }
        let mut want = vec![0.0; g.raw().len()];
        gl.download_state(&mut want).unwrap();
        gl.to_z4c().unwrap();
        let zf = numerical_relativity::z4c::Z4C_FIELDS;
        let mut img_want = vec![0.0; n * n * n * zf];
        gl.z.download_state(&mut img_want).unwrap();
        gl.weyl().unwrap();
        let wy_want = gl.download_weyl().unwrap();
        for slab in [4, 5, 7, n] {
            let mut oc = OutOfCoreLinear::new(n, h, g.raw(), slab).unwrap();
            oc.set_radpower(Some(4.0)).unwrap();
            for _ in 0..steps {
                oc.step_lsrk(dt, eps_ko).unwrap();
            }
            let mut got = vec![0.0; want.len()];
            oc.download_state(&mut got).unwrap();
            oc.image_and_weyl(true).unwrap();
            let mut img = vec![0.0; img_want.len()];
            oc.download_image(&mut img).unwrap();
            let (sd, id, wd) = (
                want.iter().zip(&got).filter(|(a, b)| a != b).count(),
                img_want.iter().zip(&img).filter(|(a, b)| a != b).count(),
                wy_want.iter().zip(oc.weyl_fields()).filter(|(a, b)| a != b).count(),
            );
            let nz = wy_want.iter().filter(|v| **v != 0.0).count();
            println!("GP11 linear out-of-core, slab {slab} ({} slabs), {steps} steps: state {sd} of {} differ, image {id} of {} differ, Weyl {wd} of {} differ ({nz} non-zero)", oc.slabs().len(), want.len(), img.len(), wy_want.len());
            assert!(sd == 0 && id == 0 && wd == 0 && nz > 1000, "slab {slab}");
        }
    }

    #[test]
    fn gpu_linear_lsrk_matches_cpu() {
        if !gpu_available() {
            println!("GP10 skipped: no CUDA device");
            return;
        }
        let (n, h, eps_ko, dt) = (27, 0.3, 0.1, 0.075);
        let cfg = LinearConfig { source: GravitySource::Electromagnetic, current: None, eps_ko };
        for radpower in [None, Some(4.0)] {
            let mut g = test_grid(n, h);
            g.set_radpower(radpower);
            let mut gl = GpuLinear::with_storage(n, h, g.raw(), true).unwrap();
            gl.set_radpower(radpower).unwrap();
            assert!(gl.step_rk4(dt, eps_ko).is_err());
            let mut du = vec![0.0; g.raw().len()];
            for step in 0..3 {
                for (a, b) in LSRK_A.iter().zip(LSRK_B.iter()) {
                    let r = linear_rhs(&g, step as f64 * dt, &cfg);
                    for (d, k) in du.iter_mut().zip(&r) {
                        *d = if *a == 0.0 { dt * k } else { a * *d + dt * k };
                    }
                    for (u, d) in g.raw_mut().iter_mut().zip(&du) {
                        *u = *u + b * d;
                    }
                }
                gl.step_lsrk(dt, eps_ko).unwrap();
            }
            let mut back = vec![0.0; g.raw().len()];
            gl.download_state(&mut back).unwrap();
            let (nd, d, _) = count_diff(g.raw(), &back);
            println!("GP10 LSRK ({radpower:?}), 3 steps: {nd} values differ, max |Δ| = {d:.1e}");
            assert_eq!(nd, 0);
        }
        let g = test_grid(n, h);
        let sphere = numerical_relativity::sphere::SphereQuadrature::new(2.0, 8);
        let nodes: Vec<[f64; 3]> = sphere.nodes.iter().map(|q| q.x).collect();
        let mut res = Vec::new();
        for low in [false, true] {
            let mut gl = GpuLinear::with_storage(n, h, g.raw(), low).unwrap();
            gl.to_z4c().unwrap();
            let mut zs = vec![0.0; n * n * n * numerical_relativity::z4c::Z4C_FIELDS];
            gl.z.download_state(&mut zs).unwrap();
            gl.weyl().unwrap();
            let id = gl.z.register_sphere(&nodes).unwrap();
            res.push((zs, gl.download_weyl().unwrap(), gl.sample_sphere(id).unwrap()));
        }
        let nz = res[0].1.iter().filter(|v| **v != 0.0).count();
        println!("GP10 low-storage vs RK4 mode: Z4c image equal {}, Weyl equal {} ({nz} non-zero), spheres equal {}", res[0].0 == res[1].0, res[0].1 == res[1].1, res[0].2 == res[1].2);
        assert!(nz > 1000 && res[0] == res[1]);
    }

    /// The CPU map of `phase_c::run_linear_until` (copied, as that closure is private).
    fn cpu_z4c_image(lin: &LinearGrid) -> numerical_relativity::z4c_grid::Z4cGrid {
        use numerical_relativity::linear::{sym_index, OFF_H, OFF_P};
        let (n, h) = (lin.n(), lin.h());
        let raw = lin.raw();
        let lower = |p: usize, off: usize| -> [f64; 10] {
            let hb = &raw[p * LIN_FIELDS + off..p * LIN_FIELDS + off + 10];
            let tr = -hb[sym_index(0, 0)] + hb[sym_index(1, 1)] + hb[sym_index(2, 2)] + hb[sym_index(3, 3)];
            let mut out = [0.0; 10];
            for mu in 0..4 {
                for nu in mu..4 {
                    let eta = if mu != nu { 0.0 } else if mu == 0 { -1.0 } else { 1.0 };
                    out[sym_index(mu, nu)] = hb[sym_index(mu, nu)] - 0.5 * eta * tr;
                }
            }
            out
        };
        let npts = n * n * n;
        let hh: Vec<[f64; 10]> = (0..npts).map(|p| lower(p, OFF_H)).collect();
        let hd: Vec<[f64; 10]> = (0..npts).map(|p| lower(p, OFF_P)).collect();
        let idx = |x: [f64; 3]| {
            let i = |c: f64| ((c / h) + 0.5 * (n as f64 - 1.0)).round() as usize;
            (i(x[0]) * n + i(x[1])) * n + i(x[2])
        };
        let d_h0 = |p: usize, i: usize, j: usize| -> f64 {
            let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
            let c = [ix, iy, iz][i];
            let at = |s: isize| {
                let mut q = [ix as isize, iy as isize, iz as isize];
                q[i] += s;
                hh[((q[0] as usize) * n + q[1] as usize) * n + q[2] as usize][sym_index(0, j + 1)]
            };
            if c >= 2 && c + 2 < n {
                (-at(2) + 8.0 * at(1) - 8.0 * at(-1) + at(-2)) / (12.0 * h)
            } else if c >= 1 && c + 1 < n {
                (at(1) - at(-1)) / (2.0 * h)
            } else {
                0.0
            }
        };
        let mut g = numerical_relativity::z4c_grid::Z4cGrid::new(n, h, numerical_relativity::z4c_grid::Z4cBoundary::Sommerfeld);
        g.fill_from_adm(|x| {
            let p = idx(x);
            let mut gam = [0.0; 6];
            let mut k = [0.0; 6];
            for (c, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].into_iter().enumerate() {
                let delta = if i == j { 1.0 } else { 0.0 };
                gam[c] = delta + hh[p][sym_index(i + 1, j + 1)];
                k[c] = -0.5 * (hd[p][sym_index(i + 1, j + 1)] - d_h0(p, i, j) - d_h0(p, j, i));
            }
            let alpha = 1.0 - 0.5 * hh[p][sym_index(0, 0)];
            (gam, k, alpha, [0.0; 3])
        });
        g
    }
}
