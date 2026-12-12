//! The relativistic perfect fluid on the GPU (release 0.4): [`GpuFluid`] on a fixed spacetime
//! (Cowling) and [`GpuFluidZ4c`] coupled to Z4c, equal to `numerical_relativity::fluid3d::Fluid3d`
//! and `FluidZ4c` bit for bit (kernels in `fluid.cu`, written line by line from the Rust).
//!
//! The coupling uses the matter interface of the Z4c kernels unchanged: the fluid's stress-energy
//! (ρ, S_i, S_ij, S) is written into 11 extra fields of the GPU Z4c state before every right-hand
//! side, and a matter model ([`SourceFields`]) hands them to the Z4c equations, as
//! `Z4cGrid::set_source` does on the processor.

use crate::device::{self, CudaFunction, CudaSlice, PushKernelArg};
use crate::{blocks, Gpu, GpuMatter, GpuZ4c, Storage};
use numerical_relativity::fluid3d::{Cons5, Fluid3d, FluidZ4c, Prim5};
use numerical_relativity::matter::{Matter, MatterDerivs, MatterPoint, StressEnergy};
use numerical_relativity::runner::StarStepper;
use numerical_relativity::z4c::{Z4cParams, Z4C_FIELDS, Z_ALPHA, Z_AT, Z_BETA, Z_CHI, Z_GT, Z_KHAT, Z_THETA};
use numerical_relativity::z4c_grid::Z4cGrid;

/// The kernel source.
pub const FLUID_SRC: &str = include_str!("fluid.cu");
/// Metric values per point in the kernels.
const MSZ: usize = 53;
/// Number of stress-energy fields after the Z4c fields: ρ, S_i (3), S_ij (6), S.
pub const SOURCE_FIELDS: usize = 11;

/// The stress-energy of an outside source (the fluid) stored as matter fields: ρ, S_i, S_ij, S.
/// Their own time derivative is zero; they are overwritten before every right-hand side.
pub struct SourceFields;

const SOURCE_NAMES: [&str; SOURCE_FIELDS] = ["rho", "s_x", "s_y", "s_z", "s_xx", "s_xy", "s_xz", "s_yy", "s_yz", "s_zz", "s"];

impl Matter for SourceFields {
    fn name(&self) -> &str {
        "source fields"
    }
    fn field_names(&self) -> &[&'static str] {
        &SOURCE_NAMES
    }
    fn stress_energy(&self, p: &MatterPoint) -> StressEnergy {
        let f = p.fields;
        StressEnergy { rho: f[0], s_i: [f[1], f[2], f[3]], s_ij: [f[4], f[5], f[6], f[7], f[8], f[9]], s: f[10] }
    }
    fn rhs(&self, _p: &MatterPoint, _d: &MatterDerivs, out: &mut [f64]) {
        out.iter_mut().for_each(|v| *v = 0.0);
    }
}

impl GpuMatter for SourceFields {
    fn cuda_source(&self) -> String {
        // 0.0 + value: the processor adds the source to a zero Z4cMatter (sign of zero included)
        r#"
__device__ void matter_stress_energy(const MatterPoint* p, Matter* out) {
    out->rho = 0.0 + p->f[0];
    for (int i = 0; i < 3; i++) out->s_i[i] = 0.0 + p->f[1 + i];
    for (int c = 0; c < 6; c++) out->s_ij[c] = 0.0 + p->f[4 + c];
    out->s = 0.0 + p->f[10];
}
__device__ void matter_rhs(const MatterPoint* p, const MatterDerivs* d, double* out) {
    for (int f = 0; f < 11; f++) out[f] = 0.0;
}
__device__ void matter_radiative(int f, double* asym, double* speed) { *asym = 0.0; *speed = 1.0; }
"#
        .to_string()
    }
}

fn kernel_source() -> String {
    format!(
        "#define F_CHI {Z_CHI}\n#define F_GT {Z_GT}\n#define F_KHAT {Z_KHAT}\n#define F_AT {Z_AT}\n#define F_THETA {Z_THETA}\n#define F_ALPHA {Z_ALPHA}\n#define F_BETA {Z_BETA}\n{FLUID_SRC}"
    )
}

fn err(e: device::DriverError) -> String {
    format!("{e:?}")
}

/// The fluid kernels and buffers shared by both evolvers.
struct FluidCore {
    gpu: Gpu,
    n: usize,
    h: f64,
    gamma: f64,
    rho_atm: f64,
    u: CudaSlice<f64>,
    q: CudaSlice<f64>,
    met: CudaSlice<f64>,
    k: CudaSlice<f64>,
    u0: CudaSlice<f64>,
    u1: CudaSlice<f64>,
    flag: CudaSlice<i32>,
    f_metric: CudaFunction,
    f_to_prim: CudaFunction,
    f_rhs: CudaFunction,
    f_stress: CudaFunction,
    f_update: CudaFunction,
    f_lin: CudaFunction,
}

impl FluidCore {
    fn new(gpu: Gpu, f: &Fluid3d) -> Result<Self, String> {
        let names = ["fluid_metric", "fluid_to_prim", "fluid_rhs", "fluid_stress", "fluid_update_prim", "fluid_lin"];
        let k = gpu.load(&kernel_source(), &names)?;
        let npts = f.n * f.n * f.n;
        let flat = |v: &[[f64; 5]]| v.iter().flatten().copied().collect::<Vec<f64>>();
        let s = &gpu.stream;
        Ok(Self {
            n: f.n,
            h: f.h,
            gamma: f.eos.gamma,
            rho_atm: f.rho_atm,
            u: s.clone_htod(&flat(&f.u)).map_err(err)?,
            q: s.clone_htod(&flat(&f.q)).map_err(err)?,
            met: s.alloc_zeros::<f64>(MSZ * npts).map_err(err)?,
            k: s.alloc_zeros::<f64>(5 * npts).map_err(err)?,
            u0: s.alloc_zeros::<f64>(5 * npts).map_err(err)?,
            u1: s.alloc_zeros::<f64>(5 * npts).map_err(err)?,
            flag: s.alloc_zeros::<i32>(1).map_err(err)?,
            f_metric: k[0].clone(),
            f_to_prim: k[1].clone(),
            f_rhs: k[2].clone(),
            f_stress: k[3].clone(),
            f_update: k[4].clone(),
            f_lin: k[5].clone(),
            gpu,
        })
    }

    fn npts(&self) -> usize {
        self.n * self.n * self.n
    }

    /// met = the metric of the Z4c state `zu` (field-major).
    fn metric(&mut self, zu: &CudaSlice<f64>) -> Result<(), String> {
        let (n, cfg) = (self.n as i32, blocks(self.npts()));
        let mut b = self.gpu.stream.launch_builder(&self.f_metric);
        b.arg(zu).arg(&mut self.met).arg(&n).arg(&self.h);
        unsafe { b.launch(cfg) }.map(|_| ()).map_err(err)
    }

    fn check_flag(&mut self, what: &str) -> Result<(), String> {
        let f = self.gpu.stream.clone_dtoh(&self.flag).map_err(err)?;
        if f[0] != 0 {
            self.gpu.stream.memset_zeros(&mut self.flag).map_err(err)?;
            // the first failing point: its position and conserved variables (densitized), and √γ
            let p = (f[0] - 1) as usize;
            let n = self.n;
            let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
            let c = |i: usize| (i as f64 - (n - 1) as f64 / 2.0) * self.h;
            let u = self.gpu.stream.clone_dtoh(&self.u.slice(5 * p..5 * p + 5)).map_err(err)?;
            let m = self.gpu.stream.clone_dtoh(&self.met.slice(MSZ * p..MSZ * p + MSZ)).map_err(err)?;
            let sg = m[12];
            return Err(format!(
                "{what}: con2prim failed inside the matter, first at ({:.3}, {:.3}, {:.3}): D = {:.4e}, S = ({:.3e}, {:.3e}, {:.3e}), tau = {:.4e} (undensitized by sqrt(gamma) = {sg:.4})",
                c(ix), c(iy), c(iz), u[0] / sg, u[1] / sg, u[2] / sg, u[3] / sg, u[4] / sg
            ));
        }
        Ok(())
    }

    /// q = to_prim(u), then k = rhs (Fluid3d::rhs of the current u).
    fn rhs(&mut self) -> Result<(), String> {
        let (n, cfg) = (self.n as i32, blocks(self.npts()));
        let mut b = self.gpu.stream.launch_builder(&self.f_to_prim);
        b.arg(&self.u).arg(&mut self.q).arg(&self.met).arg(&n).arg(&self.gamma).arg(&self.rho_atm).arg(&mut self.flag);
        unsafe { b.launch(cfg) }.map_err(err)?;
        self.check_flag("fluid right-hand side")?;
        let mut b = self.gpu.stream.launch_builder(&self.f_rhs);
        b.arg(&self.u).arg(&self.q).arg(&self.met).arg(&mut self.k).arg(&n).arg(&self.h).arg(&self.gamma);
        unsafe { b.launch(cfg) }.map(|_| ()).map_err(err)
    }

    /// The stress-energy of q into the source fields of the Z4c state `zu` (fields src..src + 11).
    fn stress_into(&self, zu: &mut CudaSlice<f64>, src: usize) -> Result<(), String> {
        let (n, src) = (self.n as i32, src as i32);
        let mut b = self.gpu.stream.launch_builder(&self.f_stress);
        b.arg(&self.q).arg(&self.met).arg(zu).arg(&n).arg(&src).arg(&self.gamma);
        unsafe { b.launch(blocks(self.npts())) }.map(|_| ()).map_err(err)
    }

    fn update_primitives(&mut self) -> Result<(), String> {
        let (n, cfg) = (self.n as i32, blocks(self.npts()));
        let mut b = self.gpu.stream.launch_builder(&self.f_update);
        b.arg(&mut self.u).arg(&mut self.q).arg(&self.met).arg(&n).arg(&self.gamma).arg(&self.rho_atm).arg(&mut self.flag);
        unsafe { b.launch(cfg) }.map_err(err)?;
        self.check_flag("primitive update")
    }

    /// The fluid state as on the processor: (u, q), point-major.
    fn download(&self) -> Result<(Vec<Cons5>, Vec<Prim5>), String> {
        let u = self.gpu.stream.clone_dtoh(&self.u).map_err(err)?;
        let q = self.gpu.stream.clone_dtoh(&self.q).map_err(err)?;
        let chunk = |v: Vec<f64>| v.chunks_exact(5).map(|c| [c[0], c[1], c[2], c[3], c[4]]).collect::<Vec<_>>();
        Ok((chunk(u), chunk(q)))
    }
}

/// out = a·x + b·y + c·k over `len` values.
#[allow(clippy::too_many_arguments)]
fn lin(gpu: &Gpu, f: &CudaFunction, out: &mut CudaSlice<f64>, x: &CudaSlice<f64>, a: f64, y: &CudaSlice<f64>, b: f64, k: &CudaSlice<f64>, c: f64, len: usize) -> Result<(), String> {
    let l = len as i64;
    let mut kb = gpu.stream.launch_builder(f);
    kb.arg(out).arg(x).arg(&a).arg(y).arg(&b).arg(k).arg(&c).arg(&l);
    unsafe { kb.launch(blocks(len)) }.map(|_| ()).map_err(err)
}

/// The fluid on a fixed spacetime (Cowling), as [`Fluid3d`].
pub struct GpuFluid {
    core: FluidCore,
}

impl GpuFluid {
    /// The fluid `f` on the (fixed) metric of `grid`, the grid `f` was made on.
    pub fn new(f: &Fluid3d, grid: &Z4cGrid) -> Result<Self, String> {
        let gpu = Gpu::new()?;
        let mut core = FluidCore::new(gpu, f)?;
        let zu = core.gpu.stream.clone_htod(&crate::to_field_major(grid.raw(), Z4C_FIELDS)).map_err(err)?;
        core.metric(&zu)?;
        Ok(Self { core })
    }

    /// One TVD RK3 step (Fluid3d::step).
    pub fn step(&mut self, dt: f64) -> Result<(), String> {
        let c = &mut self.core;
        let len = 5 * c.npts();
        c.gpu.stream.memcpy_dtod(&c.u, &mut c.u0).map_err(err)?;
        c.rhs()?;
        lin(&c.gpu, &c.f_lin, &mut c.u, &c.u0, 1.0, &c.u0, 0.0, &c.k, dt, len)?;
        c.gpu.stream.memcpy_dtod(&c.u, &mut c.u1).map_err(err)?;
        c.rhs()?;
        lin(&c.gpu, &c.f_lin, &mut c.u, &c.u0, 0.75, &c.u1, 0.25, &c.k, 0.25 * dt, len)?;
        c.gpu.stream.memcpy_dtod(&c.u, &mut c.u1).map_err(err)?;
        c.rhs()?;
        lin(&c.gpu, &c.f_lin, &mut c.u, &c.u0, 1.0 / 3.0, &c.u1, 2.0 / 3.0, &c.k, 2.0 / 3.0 * dt, len)?;
        c.update_primitives()
    }

    /// (u, q), point-major, as `Fluid3d::u` and `Fluid3d::q`.
    pub fn download(&self) -> Result<(Vec<Cons5>, Vec<Prim5>), String> {
        self.core.download()
    }
}

/// The fluid coupled to Z4c, as [`FluidZ4c`]: one TVD RK3 step of both, the fluid seeing the metric
/// of every stage and Z4c the fluid's stress-energy.
pub struct GpuFluidZ4c {
    core: FluidCore,
    z: GpuZ4c,
    z0: CudaSlice<f64>,
    z1: CudaSlice<f64>,
    params: Z4cParams,
    eps_ko: f64,
}

impl GpuFluidZ4c {
    pub fn new(fz: &FluidZ4c) -> Result<Self, String> {
        let grid = &fz.grid;
        let (n, nf) = (grid.n(), Z4C_FIELDS + SOURCE_FIELDS);
        let npts = n * n * n;
        let mut pm = vec![0.0; nf * npts];
        for (p, row) in grid.raw().chunks_exact(Z4C_FIELDS).enumerate() {
            pm[p * nf..p * nf + Z4C_FIELDS].copy_from_slice(row);
        }
        let mut z = GpuZ4c::with_matter(n, grid.h(), &pm, Storage::Rk4, &SourceFields)?;
        z.set_radpower(grid.radpower())?;
        // one context and one stream for both, so that every kernel runs in order
        let core = FluidCore::new(Gpu { ctx: z.gpu.ctx.clone(), stream: z.gpu.stream.clone() }, &fz.fluid)?;
        let s = &z.gpu.stream;
        let z0 = s.alloc_zeros::<f64>(nf * npts).map_err(err)?;
        let z1 = s.alloc_zeros::<f64>(nf * npts).map_err(err)?;
        Ok(Self { core, z, z0, z1, params: fz.params, eps_ko: fz.eps_ko })
    }

    /// The right-hand sides of both at the current stage (FluidZ4c::rates): the metric of the
    /// Z4c state, the fluid's, its stress-energy into the source fields, then Z4c's (into z.r).
    fn rates(&mut self) -> Result<(), String> {
        self.core.metric(&self.z.u)?;
        self.core.rhs()?;
        self.core.stress_into(&mut self.z.u, Z4C_FIELDS)?;
        self.z.rhs(&self.params, self.eps_ko)
    }

    /// One TVD RK3 step of both (FluidZ4c::step).
    pub fn step(&mut self, dt: f64) -> Result<(), String> {
        let zlen = self.z.nf * self.core.npts();
        let flen = 5 * self.core.npts();
        let s = self.z.gpu.stream.clone();
        s.memcpy_dtod(&self.z.u, &mut self.z0).map_err(err)?;
        s.memcpy_dtod(&self.core.u, &mut self.core.u0).map_err(err)?;
        self.rates()?;
        let (g, fl) = (&self.core.gpu, self.core.f_lin.clone());
        lin(g, &fl, &mut self.z.u, &self.z0, 1.0, &self.z0, 0.0, &self.z.r, dt, zlen)?;
        lin(g, &fl, &mut self.core.u, &self.core.u0, 1.0, &self.core.u0, 0.0, &self.core.k, dt, flen)?;
        s.memcpy_dtod(&self.z.u, &mut self.z1).map_err(err)?;
        s.memcpy_dtod(&self.core.u, &mut self.core.u1).map_err(err)?;
        self.rates()?;
        let g = &self.core.gpu;
        lin(g, &fl, &mut self.z.u, &self.z0, 0.75, &self.z1, 0.25, &self.z.r, 0.25 * dt, zlen)?;
        lin(g, &fl, &mut self.core.u, &self.core.u0, 0.75, &self.core.u1, 0.25, &self.core.k, 0.25 * dt, flen)?;
        s.memcpy_dtod(&self.z.u, &mut self.z1).map_err(err)?;
        s.memcpy_dtod(&self.core.u, &mut self.core.u1).map_err(err)?;
        self.rates()?;
        let g = &self.core.gpu;
        lin(g, &fl, &mut self.z.u, &self.z0, 1.0 / 3.0, &self.z1, 2.0 / 3.0, &self.z.r, 2.0 / 3.0 * dt, zlen)?;
        lin(g, &fl, &mut self.core.u, &self.core.u0, 1.0 / 3.0, &self.core.u1, 2.0 / 3.0, &self.core.k, 2.0 / 3.0 * dt, flen)?;
        self.core.metric(&self.z.u)?;
        self.core.update_primitives()
    }

    /// The fluid's (u, q), point-major.
    pub fn download_fluid(&self) -> Result<(Vec<Cons5>, Vec<Prim5>), String> {
        self.core.download()
    }

    /// The Z4c state, point-major with the 22 Z4c fields per point (as `Z4cGrid::raw`).
    pub fn download_z4c(&self) -> Result<Vec<f64>, String> {
        let nf = self.z.nf;
        let mut all = vec![0.0; nf * self.core.npts()];
        self.z.download_state(&mut all)?;
        Ok(all.chunks_exact(nf).flat_map(|c| c[..Z4C_FIELDS].to_vec()).collect())
    }
}

/// The GPU stepper of the run-file runner (`[evolution] device = "gpu"`): the fluid alone on the
/// fixed spacetime (`cowling`) or coupled to Z4c. Pass it as `RunOptions::star_gpu`.
pub fn star_stepper(fz: &FluidZ4c, cowling: bool) -> Result<Box<dyn StarStepper>, String> {
    if cowling {
        Ok(Box::new(GpuFluid::new(&fz.fluid, &fz.grid)?))
    } else {
        Ok(Box::new(GpuFluidZ4c::new(fz)?))
    }
}

impl StarStepper for GpuFluid {
    fn step(&mut self, dt: f64) -> Result<(), String> {
        GpuFluid::step(self, dt)
    }
    fn download_into(&mut self, fz: &mut FluidZ4c) -> Result<(), String> {
        (fz.fluid.u, fz.fluid.q) = self.download()?;
        Ok(())
    }
}

impl StarStepper for GpuFluidZ4c {
    fn step(&mut self, dt: f64) -> Result<(), String> {
        GpuFluidZ4c::step(self, dt)
    }
    fn download_into(&mut self, fz: &mut FluidZ4c) -> Result<(), String> {
        (fz.fluid.u, fz.fluid.q) = self.download_fluid()?;
        fz.grid.raw_mut().copy_from_slice(&self.download_z4c()?);
        // the fluid's metric follows the grid, as after a processor step
        fz.fluid.refresh_metric(&fz.grid);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_available;
    use numerical_relativity::fluid::GammaLaw;
    use numerical_relativity::fluid3d::Tov;
    use numerical_relativity::z4c_grid::Z4cBoundary;

    /// The standard star (K = 100, Γ = 2, ρ_c = 1.28e-3) on a coarse grid that holds it.
    fn star(n: usize, h: f64) -> (Z4cGrid, Fluid3d) {
        let tov = Tov::solve(100.0, 2.0, 1.28e-3);
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
        g.fill_from_adm(|x| tov.at(x).0);
        let f = Fluid3d::new(GammaLaw { gamma: 2.0 }, &g, 1e-10, |x| tov.at(x).1);
        (g, f)
    }

    fn count_diff(a: &[[f64; 5]], b: &[[f64; 5]]) -> (usize, f64) {
        a.iter().flatten().zip(b.iter().flatten()).fold((0, 0.0f64), |(c, m), (x, y)| (c + (x.to_bits() != y.to_bits()) as usize, m.max((x - y).abs())))
    }

    /// GF1: the fluid on a fixed spacetime, GPU against the processor bit for bit.
    #[test]
    fn gpu_fluid_cowling_matches_cpu() {
        if !gpu_available() {
            println!("GF1 skipped: no GPU device");
            return;
        }
        let (n, h, steps) = (25, 0.8, 6);
        let (g, mut f) = star(n, h);
        let mut gf = GpuFluid::new(&f, &g).unwrap();
        let dt = 0.25 * h;
        for _ in 0..steps {
            f.step(dt).unwrap();
            gf.step(dt).unwrap();
        }
        let (u, q) = gf.download().unwrap();
        let (du, mu) = count_diff(&f.u, &u);
        let (dq, mq) = count_diff(&f.q, &q);
        println!("GF1 Cowling, n = {n}, {steps} TVD RK3 steps: u {du} of {} values differ (max |Δ| {mu:.1e}), q {dq} differ (max {mq:.1e}); ρ_c {:.6e}", 5 * u.len(), f.central_density());
        assert_eq!((du, dq), (0, 0));
    }

    /// GF2: the fluid coupled to Z4c, GPU against the processor bit for bit (fluid and spacetime).
    #[test]
    fn gpu_fluid_z4c_matches_cpu() {
        if !gpu_available() {
            println!("GF2 skipped: no GPU device");
            return;
        }
        let (n, h, steps) = (25, 0.8, 4);
        let (g, f) = star(n, h);
        let mut fz = FluidZ4c { grid: g, fluid: f, params: Z4cParams::default(), eps_ko: 0.1 };
        let mut gz = GpuFluidZ4c::new(&fz).unwrap();
        let dt = 0.25 * h;
        for _ in 0..steps {
            fz.step(dt).unwrap();
            gz.step(dt).unwrap();
        }
        let (u, q) = gz.download_fluid().unwrap();
        let (du, mu) = count_diff(&fz.fluid.u, &u);
        let (dq, mq) = count_diff(&fz.fluid.q, &q);
        let z = gz.download_z4c().unwrap();
        let dz = fz.grid.raw().iter().zip(&z).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let mz = fz.grid.raw().iter().zip(&z).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        println!("GF2 fluid + Z4c, n = {n}, {steps} steps: fluid u {du} differ (max {mu:.1e}), q {dq} (max {mq:.1e}); Z4c {dz} of {} differ (max {mz:.1e})", z.len());
        assert_eq!((du, dq, dz), (0, 0, 0));
    }
}

#[cfg(test)]
mod run_file_tests {
    use crate::gpu_available;
    use numerical_relativity::output::RunOutput;
    use numerical_relativity::runner::{run_with, RunOptions};

    /// GF3: a star run file with `device = "gpu"` writes the same series as on the processor, bit for
    /// bit, coupled and Cowling, also when stopped and resumed from a checkpoint on the GPU.
    #[test]
    fn gpu_star_run_file_matches_cpu() {
        if !gpu_available() {
            println!("GF3 skipped: no GPU device");
            return;
        }
        let text = r#"
format = 2
[grid]
spacing = 0.5
points = 41
[initial_data]
kind = "tov"
rho_c = 1.28e-3
[evolution]
t_end = 2.0
[[observe]]
kind = "fluid"
every = 0.5
[[observe]]
kind = "constraints"
every = 1.0
r_out = 6.0
"#;
        let base = std::env::temp_dir().join(format!("nr_gpu_star_{}", std::process::id()));
        for cowling in [false, true] {
            let t = if cowling { text.replace("t_end = 2.0", "t_end = 2.0\ncowling = true") } else { text.to_string() };
            let cpu_rf = numerical_relativity::runfile::parse(&t).unwrap();
            let gpu_rf = numerical_relativity::runfile::parse(&t.replace("t_end = 2.0", "t_end = 2.0\ndevice = \"gpu\"")).unwrap();
            let opts = RunOptions { star_gpu: Some(crate::star_stepper), ..Default::default() };
            let (dc, dg, dr) = (base.join(format!("cpu{cowling}")), base.join(format!("gpu{cowling}")), base.join(format!("resume{cowling}")));
            run_with(&cpu_rf, "star", &dc, &[], &RunOptions::default(), |_| {}).unwrap();
            run_with(&gpu_rf, "star", &dg, &[], &opts, |_| {}).unwrap();
            let stop = RunOptions { stop_after_steps: Some(7), ..opts.clone() };
            run_with(&gpu_rf, "star", &dr, &[], &stop, |_| {}).unwrap();
            run_with(&gpu_rf, "star", &dr, &[], &opts, |_| {}).unwrap();
            let read = |d: &std::path::Path| RunOutput::read(&d.join("star.h5")).unwrap();
            let (c, g, r) = (read(&dc), read(&dg), read(&dr));
            for s in ["fluid", "constraints"] {
                let (sc, sg, sr) = (c.series(s).unwrap(), g.series(s).unwrap(), r.series(s).unwrap());
                let bits = |x: &Vec<Vec<f64>>| x.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
                println!("GF3 {} {s}: {} rows; GPU {} the processor, resumed GPU {}", if cowling { "Cowling" } else { "coupled" }, sc.rows.len(),
                    if bits(&sc.rows) == bits(&sg.rows) { "equals" } else { "DIFFERS from" }, if bits(&sc.rows) == bits(&sr.rows) { "equal" } else { "DIFFERENT" });
                assert_eq!(bits(&sc.rows), bits(&sg.rows), "{s}: GPU run differs from the processor");
                assert_eq!(bits(&sc.rows), bits(&sr.rows), "{s}: resumed GPU run differs");
            }
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}
