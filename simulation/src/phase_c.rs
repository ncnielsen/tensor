//! Phase C: the pump protocols in the full Einstein–Maxwell code (research
//! plan, Section "Phase C design").
//!
//! * Every packet is present at t = 0, set back along its path by its firing
//!   time ([`PumpProtocol::shots`]); one CTT solve
//!   ([`solver::initial_data::solve_with_momentum`]) gives constraint-
//!   satisfying data for the whole train.
//! * Z4c + Maxwell evolution (1+log, Gamma-driver, κ₁ = 0.02, Sommerfeld).
//! * Observables: Ψ₄ on spheres (full sphere and polar caps) with radiated
//!   energy and J_z from [`Psi4Flux`]; ADM mass and J_z on a large sphere;
//!   J_z on small spheres inside the ring (storage probe, gauge dependent);
//!   the Z4 constraint variable Θ as a constraint monitor.

use crate::pump::PumpProtocol;
use solver::initial_data::solve_with_momentum;
use solver::psi4::{ffi_flux, psi4_from_eb, Psi4Flux};
use solver::sphere::{interpolate, SphereQuadrature};
use solver::z4c::{Z4cParams, Z_ALPHA, Z_THETA};
use solver::z4c_grid::{Z4cBoundary, Z4cGrid, Z_B, Z_E};

/// Settings of one Phase C run.
#[derive(Debug, Clone)]
pub struct PhaseCConfig {
    pub protocol: PumpProtocol,
    pub h: f64,
    /// Box half-width (n = 2·half/h + 1, rounded; n is made odd).
    pub half: f64,
    pub t_end: f64,
    /// Ψ₄ extraction radii.
    pub radii: Vec<f64>,
    /// Gauss–Legendre rings of the extraction spheres.
    pub n_theta: usize,
    /// Polar caps |cos θ| ≥ this (the packets leave through the equator).
    pub cap_cos: f64,
    /// Radius of the ADM integrals.
    pub adm_radius: f64,
    /// Radii of the inner J_z probes.
    pub inner_radii: Vec<f64>,
    pub eps_ko: f64,
    pub params: Z4cParams,
    /// NewRad power for the Sommerfeld band of both the Z4c and the linear
    /// grid (None: plain condition).
    pub radpower: Option<f64>,
    /// Record a sample every this many steps.
    pub sample_every: usize,
    /// Evolve on the GPU (crate `gpu`; diagnostics stay on the CPU, on the
    /// fields copied back after every step). Bitwise the same as the CPU.
    pub gpu: bool,
}

impl PhaseCConfig {
    /// The baseline protocol at field amplitude `amplitude`, with the grid of
    /// the Phase C design (h = λ/10, half-width 11).
    pub fn baseline(amplitude: f64) -> Self {
        let protocol = PumpProtocol { amplitude, ..PumpProtocol::default() };
        Self {
            protocol,
            h: protocol.wavelength / 10.0,
            half: 11.0,
            t_end: 24.0,
            radii: vec![8.0, 9.0],
            n_theta: 12,
            cap_cos: 0.5,
            adm_radius: 9.5,
            inner_radii: vec![1.0, 2.0],
            eps_ko: 0.05,
            params: Z4cParams { kappa1: 0.02, kappa2: 0.0, eta: 2.0, evolve_lapse: true, harmonic: false, evolve_shift: true },
            radpower: Some(4.0),
            sample_every: 4,
            gpu: false,
        }
    }

    pub fn n(&self) -> usize {
        let n = (2.0 * self.half / self.h).round() as usize + 1;
        if n % 2 == 0 { n + 1 } else { n }
    }

    /// Grid spacing after rounding the box to whole cells.
    pub fn spacing(&self) -> f64 {
        2.0 * self.half / (self.n() - 1) as f64
    }
}

/// One recorded sample.
#[derive(Debug, Clone, Default)]
pub struct Sample {
    pub t: f64,
    pub adm_mass: f64,
    pub adm_jz: f64,
    /// J_z on each inner sphere.
    pub inner_jz: Vec<f64>,
    /// RMS of Θ inside the ADM sphere.
    pub theta_rms: f64,
    pub alpha_min: f64,
    /// EM energy (1/8π)∫(E² + B²) inside the ADM sphere, flat measure: what
    /// the grid dissipates shows up here (energy budget D6).
    pub em_energy: f64,
    /// Per extraction radius: (power, torque) on the full sphere and on the caps.
    pub power: Vec<f64>,
    pub torque: Vec<f64>,
    pub power_caps: Vec<f64>,
    pub torque_caps: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct PhaseCResult {
    pub samples: Vec<Sample>,
    /// Radiated energy and J_z per extraction radius, full sphere and caps.
    pub energy: Vec<f64>,
    pub angular_momentum: Vec<f64>,
    pub energy_caps: Vec<f64>,
    pub angular_momentum_caps: Vec<f64>,
    /// Fixed-frequency integration of the stored Ψ₄ series: per cut-off ω₀
    /// ([`FFI_OMEGAS`]), per extraction radius, [E, J_z, E_caps, J_caps].
    pub ffi: Vec<(f64, Vec<[f64; 4]>)>,
    /// ADM mass of the initial data: from the CTT solve (Gauss's law) in the
    /// nonlinear run, the first ADM sample in the linear run.
    pub initial_mass: f64,
    pub ctt_iterations: usize,
    pub n: usize,
    pub steps: usize,
}

/// Constraint-satisfying Einstein–Maxwell grid for the protocol's train at t = 0.
pub fn initial_grid(cfg: &PhaseCConfig) -> (Z4cGrid, f64, usize) {
    let n = cfg.n();
    let h = cfg.spacing();
    let (e, b) = cfg.protocol.fields(n, h);
    let idx = |x: [f64; 3]| {
        let i = |c: f64| ((c / h) + 0.5 * (n as f64 - 1.0)).round() as usize;
        (i(x[0]) * n + i(x[1])) * n + i(x[2])
    };
    let em = |x: [f64; 3]| {
        let p = idx(x);
        (e[p], b[p])
    };
    let d = solve_with_momentum(n, h, em, 1e-12, 100);
    let mut g = Z4cGrid::new_with_maxwell(n, h, Z4cBoundary::Sommerfeld);
    g.set_radpower(cfg.radpower);
    g.fill_from_adm(|x| {
        let p = idx(x);
        let ps = d.psi[p];
        let p4 = ps.powi(4);
        let k = d.a_bar[p].map(|a| a / (ps * ps));
        ([p4, 0.0, 0.0, p4, 0.0, p4], k, 1.0, [0.0; 3])
    });
    g.fill_em(|x| {
        let p = idx(x);
        let p6 = d.psi[p].powi(6);
        (e[p].map(|v| v / p6), b[p].map(|v| v / p6))
    });
    (g, d.adm_mass, d.iterations)
}

fn sample_psi4(w: &[f64], n: usize, h: f64, sphere: &SphereQuadrature) -> Vec<[f64; 2]> {
    sphere
        .nodes
        .iter()
        .map(|q| {
            let v: Vec<f64> = (0..12).map(|c| interpolate(w, n, h, 12, c, q.x).expect("sphere outside the grid")).collect();
            psi4_from_eb(&v[0..6].try_into().unwrap(), &v[6..12].try_into().unwrap(), q.x)
        })
        .collect()
}

/// Cut-offs ω₀ for the fixed-frequency integration of Ψ₄. The packets'
/// light has ω = 2π/λ ≈ 4.2 and the train's gravitational radiation sits at
/// and above the pattern's 2Ω ≈ 4.2; results must not depend on ω₀ well below.
pub const FFI_OMEGAS: [f64; 3] = [0.5, 1.0, 2.0];

/// Fraction of the run at its end over which the stored Ψ₄ is tapered to zero
/// before the (periodic) fixed-frequency integration.
const FFI_TAPER: f64 = 0.1;

/// Ψ₄ fluxes and the slow observables, shared by the nonlinear and the linear run.
struct Recorder {
    full: Vec<Psi4Flux>,
    caps: Vec<Psi4Flux>,
    samples: Vec<Sample>,
    /// Ψ₄ at every node of every sphere at every step: [radius][step][node].
    series_full: Vec<Vec<Vec<[f64; 2]>>>,
    series_caps: Vec<Vec<Vec<[f64; 2]>>>,
    dt: f64,
}

impl Recorder {
    fn new(cfg: &PhaseCConfig) -> Self {
        Self {
            full: cfg.radii.iter().map(|&r| Psi4Flux::new(SphereQuadrature::new(r, cfg.n_theta))).collect(),
            caps: cfg.radii.iter().map(|&r| Psi4Flux::new(SphereQuadrature::new(r, cfg.n_theta).polar_caps(cfg.cap_cos))).collect(),
            samples: Vec::new(),
            series_full: vec![Vec::new(); cfg.radii.len()],
            series_caps: vec![Vec::new(); cfg.radii.len()],
            dt: 0.0,
        }
    }

    /// Record step `step` at time t from the 3+1 grid `g` (Θ and α as stored).
    /// `em(ix, iy, iz)` gives (E, B) at a grid point; `psi4(sphere)` gives Ψ₄
    /// at the sphere's nodes. `g` is read only on sample steps
    /// (`step % sample_every == 0` or the last step).
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        cfg: &PhaseCConfig,
        g: &Z4cGrid,
        em: impl Fn(usize, usize, usize) -> ([f64; 3], [f64; 3]),
        psi4: &mut dyn FnMut(&SphereQuadrature) -> Vec<[f64; 2]>,
        step: usize,
        steps: usize,
        t: f64,
        dt: f64,
    ) {
        let (n, h) = (g.n(), g.h());
        let mut s = Sample { t, ..Sample::default() };
        let ddt = if step == 0 { 0.0 } else { dt };
        for k in 0..cfg.radii.len() {
            let vals = psi4(&self.full[k].sphere);
            let (p, tq) = self.full[k].add(&vals, ddt);
            let vals_caps = psi4(&self.caps[k].sphere);
            let (pc, tqc) = self.caps[k].add(&vals_caps, ddt);
            self.series_full[k].push(vals);
            self.series_caps[k].push(vals_caps);
            self.dt = dt;
            s.power.push(p);
            s.torque.push(tq);
            s.power_caps.push(pc);
            s.torque_caps.push(tqc);
        }
        if step % cfg.sample_every == 0 || step == steps {
            s.adm_mass = g.adm_mass(cfg.adm_radius, cfg.n_theta);
            s.adm_jz = g.adm_angular_momentum_z(cfg.adm_radius, cfg.n_theta);
            s.inner_jz = cfg.inner_radii.iter().map(|&r| g.adm_angular_momentum_z(r, cfg.n_theta)).collect();
            let (mut sum, mut cnt, mut amin, mut u) = (0.0, 0usize, f64::INFINITY, 0.0);
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        let x = g.point(ix, iy, iz);
                        if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > cfg.adm_radius * cfg.adm_radius {
                            continue;
                        }
                        let (e, b) = em(ix, iy, iz);
                        u += (e.iter().map(|v| v * v).sum::<f64>() + b.iter().map(|v| v * v).sum::<f64>()) * h * h * h / (8.0 * std::f64::consts::PI);
                        let th = g.get(ix, iy, iz, Z_THETA);
                        sum += th * th;
                        cnt += 1;
                        amin = amin.min(g.get(ix, iy, iz, Z_ALPHA));
                    }
                }
            }
            s.theta_rms = (sum / cnt as f64).sqrt();
            s.alpha_min = amin;
            s.em_energy = u;
            self.samples.push(s);
        }
    }

    fn log_line(&self, step: usize, steps: usize, t: f64) -> String {
        let last = self.samples.last().unwrap();
        format!(
            "step {step}/{steps}, t = {t:.2}, M = {:.6e}, J = {:.4e}, |Θ| = {:.2e}, α_min = {:.6}",
            last.adm_mass, last.adm_jz, last.theta_rms, last.alpha_min
        )
    }

    fn finish(self, initial_mass: f64, ctt_iterations: usize, n: usize, steps: usize) -> PhaseCResult {
        // taper the end of each series smoothly to zero (the DFT treats it as periodic)
        let taper = |series: &[Vec<[f64; 2]>]| -> Vec<Vec<[f64; 2]>> {
            let len = series.len();
            let start = ((1.0 - FFI_TAPER) * len as f64) as usize;
            series
                .iter()
                .enumerate()
                .map(|(j, row)| {
                    let x = if j <= start { 0.0 } else { (j - start) as f64 / (len - 1 - start).max(1) as f64 };
                    let f = 0.5 * (1.0 + (std::f64::consts::PI * x.min(1.0)).cos());
                    row.iter().map(|v| [v[0] * f, v[1] * f]).collect()
                })
                .collect()
        };
        let tapered_full: Vec<_> = self.series_full.iter().map(|s| taper(s)).collect();
        let tapered_caps: Vec<_> = self.series_caps.iter().map(|s| taper(s)).collect();
        let ffi = FFI_OMEGAS
            .iter()
            .map(|&w0| {
                let per_radius = (0..self.full.len())
                    .map(|k| {
                        let f = ffi_flux(&self.full[k].sphere, &tapered_full[k], self.dt, w0);
                        let c = ffi_flux(&self.caps[k].sphere, &tapered_caps[k], self.dt, w0);
                        [f.energy, f.angular_momentum, c.energy, c.angular_momentum]
                    })
                    .collect();
                (w0, per_radius)
            })
            .collect();
        PhaseCResult {
            ffi,
            energy: self.full.iter().map(|f| f.energy).collect(),
            angular_momentum: self.full.iter().map(|f| f.angular_momentum).collect(),
            energy_caps: self.caps.iter().map(|f| f.energy).collect(),
            angular_momentum_caps: self.caps.iter().map(|f| f.angular_momentum).collect(),
            samples: self.samples,
            initial_mass,
            ctt_iterations,
            n,
            steps,
        }
    }
}

/// Execute a run. `log` receives progress lines.
pub fn run(cfg: &PhaseCConfig, mut log: impl FnMut(&str)) -> PhaseCResult {
    let (mut g, initial_mass, ctt_iterations) = initial_grid(cfg);
    let n = g.n();
    let h = g.h();
    log(&format!("n = {n}, h = {h:.4}, CTT iterations {ctt_iterations}, M_ADM(data) = {initial_mass:.6e}"));
    let dt = 0.25 * h;
    let steps = (cfg.t_end / dt).round() as usize;
    let mut rec = Recorder::new(cfg);
    // GPU: the evolution, the Weyl fields and their sphere samples run on the
    // GPU; the state is copied back only on sample steps, for the slow
    // observables. Spheres are registered in the Recorder's order and found
    // again by address.
    let mut gz = cfg.gpu.then(|| {
        let nf = g.raw().len() / (n * n * n);
        let mut z = gpu::GpuZ4c::new(n, h, nf, g.raw()).expect("GPU evolution");
        z.set_radpower(cfg.radpower).expect("GPU NewRad weights");
        log("evolving on the GPU");
        z
    });
    let mut sphere_ids: Vec<(*const SphereQuadrature, usize)> = Vec::new();
    if let Some(z) = gz.as_mut() {
        for sph in rec.full.iter().chain(rec.caps.iter()).map(|f| &f.sphere) {
            let nodes: Vec<[f64; 3]> = sph.nodes.iter().map(|q| q.x).collect();
            sphere_ids.push((sph as *const _, z.register_sphere(&nodes).expect("GPU sphere")));
        }
    }
    for step in 0..=steps {
        let t = step as f64 * dt;
        let sample_step = step % cfg.sample_every == 0 || step == steps;
        let w = match gz.as_mut() {
            Some(z) => {
                if sample_step && step > 0 {
                    z.download_state(g.raw_mut()).expect("GPU download");
                }
                z.weyl().expect("GPU Weyl");
                Vec::new()
            }
            None => g.weyl_fields(),
        };
        let mut psi4 = |sph: &SphereQuadrature| -> Vec<[f64; 2]> {
            match gz.as_mut() {
                Some(z) => {
                    let id = sphere_ids.iter().find(|(p, _)| std::ptr::eq(*p, sph)).expect("unregistered sphere").1;
                    let v = z.sample_sphere(id).expect("GPU sphere sample");
                    sph.nodes.iter().zip(&v).map(|(q, c)| psi4_from_eb(&c[0..6].try_into().unwrap(), &c[6..12].try_into().unwrap(), q.x)).collect()
                }
                None => sample_psi4(&w, n, h, sph),
            }
        };
        let em = |ix, iy, iz| {
            let e = [0, 1, 2].map(|c| g.get(ix, iy, iz, Z_E + c));
            let b = [0, 1, 2].map(|c| g.get(ix, iy, iz, Z_B + c));
            (e, b)
        };
        rec.record(cfg, &g, em, &mut psi4, step, steps, t, dt);
        if step < steps {
            match gz.as_mut() {
                Some(z) => z.step_rk4(dt, &cfg.params, cfg.eps_ko).expect("GPU step"),
                None => g.step_rk4(dt, &cfg.params, cfg.eps_ko),
            }
        }
        if step % 50 == 0 {
            log(&rec.log_line(step, steps, t));
        }
    }
    rec.finish(initial_mass, ctt_iterations, n, steps)
}

/// The same train in the linear code (Gate C comparison): Maxwell plus
/// linearized gravity in Lorenz gauge with the total-field source and
/// consistent gravity data. At every step the metric perturbation is turned
/// into 3+1 data, γ_ij = δ_ij + h_ij and K_ij = −½(ḣ_ij − ∂_ih_0j − ∂_jh_0i)
/// with h_μν = h̄_μν − ½η_μν h̄, so that Ψ₄ (gauge invariant at first order) and
/// the ADM integrals are measured exactly as in the nonlinear run. Θ is
/// reported as 0; α_min is 1 − ½ max h_00.
pub fn run_linear(cfg: &PhaseCConfig, mut log: impl FnMut(&str)) -> PhaseCResult {
    use solver::linear::{
        linear_step_rk4, set_consistent_gravity_data, sym_index, GravitySource, LinearBoundary, LinearConfig, LinearGrid,
        LIN_FIELDS, OFF_B, OFF_E, OFF_H, OFF_P,
    };
    let n = cfg.n();
    let h = cfg.spacing();
    let mut lin = LinearGrid::new(n, h, LinearBoundary::Sommerfeld);
    lin.set_radpower(cfg.radpower);
    cfg.protocol.fill_linear_grid(&mut lin);
    let residual = set_consistent_gravity_data(&mut lin, 0.0, GravitySource::Electromagnetic);
    log(&format!("linear: n = {n}, h = {h:.4}, consistent data (Poisson residual {residual:.1e})"));
    let lcfg = LinearConfig { source: GravitySource::Electromagnetic, current: None, eps_ko: cfg.eps_ko };
    let dt = 0.25 * h;
    let steps = (cfg.t_end / dt).round() as usize;
    let mut rec = Recorder::new(cfg);
    let to_adm = |lin: &LinearGrid| -> Z4cGrid {
        let raw = lin.raw();
        let npts = n * n * n;
        // h_μν and ∂_t h_μν from the trace-reversed fields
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
        let hh: Vec<[f64; 10]> = (0..npts).map(|p| lower(p, OFF_H)).collect();
        let hd: Vec<[f64; 10]> = (0..npts).map(|p| lower(p, OFF_P)).collect();
        let idx = |x: [f64; 3]| {
            let i = |c: f64| ((c / h) + 0.5 * (n as f64 - 1.0)).round() as usize;
            (i(x[0]) * n + i(x[1])) * n + i(x[2])
        };
        // ∂_i h_0j, 4th order (2nd order one cell from the edge, 0 on the edge)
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
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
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
    };
    for step in 0..=steps {
        let t = step as f64 * dt;
        let g = to_adm(&lin);
        let em = |ix, iy, iz| {
            let e = [0, 1, 2].map(|c| lin.get(ix, iy, iz, OFF_E + c));
            let b = [0, 1, 2].map(|c| lin.get(ix, iy, iz, OFF_B + c));
            (e, b)
        };
        let w = g.weyl_fields();
        let mut psi4 = |sph: &SphereQuadrature| sample_psi4(&w, n, h, sph);
        rec.record(cfg, &g, em, &mut psi4, step, steps, t, dt);
        if step < steps {
            linear_step_rk4(&mut lin, t, dt, &lcfg);
        }
        if step % 50 == 0 {
            log(&rec.log_line(step, steps, t));
        }
    }
    let initial_mass = rec.samples[0].adm_mass;
    rec.finish(initial_mass, 0, n, steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smoke test on a coarse, small grid: the CTT data for the baseline train
    /// at weak amplitude evolve without NaNs, the ADM mass matches the CTT
    /// mass and stays constant while no packet has reached its sphere, and Θ
    /// stays small.
    #[test]
    fn baseline_smoke_run() {
        let mut cfg = PhaseCConfig::baseline(0.05);
        cfg.h = 0.3;
        cfg.half = 12.0;
        cfg.t_end = 0.6;
        cfg.radii = vec![8.5];
        cfg.n_theta = 8;
        cfg.adm_radius = 9.0;
        cfg.sample_every = 1;
        let r = run(&cfg, |l| println!("   {l}"));
        let first = &r.samples[0];
        let last = r.samples.last().unwrap();
        println!(
            "Phase C smoke: n = {}, M_CTT = {:.6e}, M_ADM(0) = {:.6e}, M_ADM(end) = {:.6e}, J(0) = {:.4e}, J(end) = {:.4e}, |Θ| end {:.2e}",
            r.n, r.initial_mass, first.adm_mass, last.adm_mass, first.adm_jz, last.adm_jz, last.theta_rms
        );
        assert!(r.samples.iter().all(|s| s.adm_mass.is_finite() && s.theta_rms.is_finite()));
        assert!((first.adm_mass / r.initial_mass - 1.0).abs() < 0.05, "ADM mass vs CTT mass");
        assert!((last.adm_mass / first.adm_mass - 1.0).abs() < 0.01, "mass not conserved");
        assert!(first.adm_jz > 0.0, "the train carries positive J_z (b > 0)");
        // The linear code on the same train: same ADM mass and J_z at first
        // order (relative difference O(ε) ≈ 0.2% plus truncation).
        let rl = run_linear(&cfg, |l| println!("   {l}"));
        let fl = &rl.samples[0];
        println!("linear: M_ADM(0) = {:.6e}, J(0) = {:.4e}; relative to nonlinear: {:.2e}, {:.2e}",
            fl.adm_mass, fl.adm_jz, fl.adm_mass / first.adm_mass - 1.0, fl.adm_jz / first.adm_jz - 1.0);
        assert!((fl.adm_mass / first.adm_mass - 1.0).abs() < 0.02, "linear vs nonlinear mass");
        assert!((fl.adm_jz / first.adm_jz - 1.0).abs() < 0.02, "linear vs nonlinear J_z");
    }
}
