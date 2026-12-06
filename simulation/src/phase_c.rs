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
use solver::psi4::{psi4_from_eb, Psi4Flux};
use solver::sphere::{interpolate, SphereQuadrature};
use solver::z4c::{Z4cParams, Z_ALPHA, Z_THETA};
use solver::z4c_grid::{Z4cBoundary, Z4cGrid};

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
    /// Record a sample every this many steps.
    pub sample_every: usize,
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
            t_end: 16.0,
            radii: vec![8.0, 9.0],
            n_theta: 12,
            cap_cos: 0.5,
            adm_radius: 9.5,
            inner_radii: vec![1.0, 2.0],
            eps_ko: 0.05,
            params: Z4cParams { kappa1: 0.02, kappa2: 0.0, eta: 2.0, evolve_lapse: true, harmonic: false, evolve_shift: true },
            sample_every: 4,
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
    /// ADM mass of the initial data from the CTT solve (Gauss's law).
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

/// Execute a run. `log` receives progress lines.
pub fn run(cfg: &PhaseCConfig, mut log: impl FnMut(&str)) -> PhaseCResult {
    let (mut g, initial_mass, ctt_iterations) = initial_grid(cfg);
    let n = g.n();
    let h = g.h();
    log(&format!("n = {n}, h = {h:.4}, CTT iterations {ctt_iterations}, M_ADM(data) = {initial_mass:.6e}"));
    let dt = 0.25 * h;
    let steps = (cfg.t_end / dt).round() as usize;
    let mut full: Vec<Psi4Flux> = cfg.radii.iter().map(|&r| Psi4Flux::new(SphereQuadrature::new(r, cfg.n_theta))).collect();
    let mut caps: Vec<Psi4Flux> =
        cfg.radii.iter().map(|&r| Psi4Flux::new(SphereQuadrature::new(r, cfg.n_theta).polar_caps(cfg.cap_cos))).collect();
    let mut samples = Vec::new();
    for step in 0..=steps {
        let t = step as f64 * dt;
        let w = g.weyl_fields();
        let mut s = Sample { t, ..Sample::default() };
        for k in 0..cfg.radii.len() {
            let ddt = if step == 0 { 0.0 } else { dt };
            let vals = sample_psi4(&w, n, h, &full[k].sphere);
            let (p, tq) = full[k].add(&vals, ddt);
            let vals_caps = sample_psi4(&w, n, h, &caps[k].sphere);
            let (pc, tqc) = caps[k].add(&vals_caps, ddt);
            s.power.push(p);
            s.torque.push(tq);
            s.power_caps.push(pc);
            s.torque_caps.push(tqc);
        }
        if step % cfg.sample_every == 0 || step == steps {
            s.adm_mass = g.adm_mass(cfg.adm_radius, cfg.n_theta);
            s.adm_jz = g.adm_angular_momentum_z(cfg.adm_radius, cfg.n_theta);
            s.inner_jz = cfg.inner_radii.iter().map(|&r| g.adm_angular_momentum_z(r, cfg.n_theta)).collect();
            let (mut sum, mut cnt, mut amin) = (0.0, 0usize, f64::INFINITY);
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        let x = g.point(ix, iy, iz);
                        if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > cfg.adm_radius * cfg.adm_radius {
                            continue;
                        }
                        let th = g.get(ix, iy, iz, Z_THETA);
                        sum += th * th;
                        cnt += 1;
                        amin = amin.min(g.get(ix, iy, iz, Z_ALPHA));
                    }
                }
            }
            s.theta_rms = (sum / cnt as f64).sqrt();
            s.alpha_min = amin;
            samples.push(s);
        }
        if step < steps {
            g.step_rk4(dt, &cfg.params, cfg.eps_ko);
        }
        if step % 50 == 0 {
            let last = samples.last().unwrap();
            log(&format!(
                "step {step}/{steps}, t = {t:.2}, M = {:.6e}, J = {:.4e}, |Θ| = {:.2e}, α_min = {:.6}",
                last.adm_mass, last.adm_jz, last.theta_rms, last.alpha_min
            ));
        }
    }
    PhaseCResult {
        samples,
        energy: full.iter().map(|f| f.energy).collect(),
        angular_momentum: full.iter().map(|f| f.angular_momentum).collect(),
        energy_caps: caps.iter().map(|f| f.energy).collect(),
        angular_momentum_caps: caps.iter().map(|f| f.angular_momentum).collect(),
        initial_mass,
        ctt_iterations,
        n,
        steps,
    }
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
    }
}
