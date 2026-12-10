//! Phase C: the pump protocols in the full Einstein–Maxwell code (research
//! plan, Section "Phase C design").
//!
//! * Every packet is present at t = 0, set back along its path by its firing
//!   time ([`PumpProtocol::shots`]); one CTT solve
//!   ([`numerical_relativity::initial_data::solve_with_momentum`]) gives constraint-
//!   satisfying data for the whole train.
//! * Z4c + Maxwell evolution (1+log, Gamma-driver, κ₁ = 0.02, Sommerfeld).
//! * Observables: Ψ₄ on spheres (full sphere and polar caps) with radiated
//!   energy and J_z from [`Psi4Flux`]; ADM mass and J_z on a large sphere;
//!   J_z on small spheres inside the ring (storage probe, gauge dependent);
//!   the Z4 constraint variable Θ as a constraint monitor.

use crate::pump::PumpProtocol;
use numerical_relativity::initial_data::solve_with_momentum;
use numerical_relativity::psi4::{ffi_flux, Psi4Flux};
use numerical_relativity::sphere::SphereQuadrature;
use numerical_relativity::z4c::{Z4cParams, Z_ALPHA, Z_THETA};
use numerical_relativity::z4c_grid::{Z4cBoundary, Z4cGrid};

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
    /// Checkpoint file: if it exists the run resumes from it; it is
    /// rewritten every `checkpoint_minutes` of wall time and removed at the end.
    pub checkpoint: Option<std::path::PathBuf>,
    pub checkpoint_minutes: f64,
    /// Record a sample every this many steps.
    pub sample_every: usize,
    /// Evolve on the GPU (crate `gpu`; diagnostics stay on the CPU, on the
    /// fields copied back after every step). Bitwise the same as the CPU.
    pub gpu: bool,
    /// GPU only: the 5-stage 4th-order low-storage RK of Carpenter & Kennedy
    /// instead of classical RK4 (about half the GPU memory, 25% more work;
    /// no longer bitwise the CPU's RK4).
    pub lsrk: bool,
    /// Also record the Komar J_z and the Killing-defect storage S_V on the
    /// inner spheres (nonlinear code only; run-file key `komar`). They are
    /// appended to `Sample::inner_jz` (J_z, then J_K, then S_V per radius), so
    /// the checkpoint format is unchanged.
    pub komar: bool,
    /// GPU, nonlinear code: keep the state in host RAM and stream it through the
    /// GPU in slabs of x-planes (`numerical_relativity_gpu::OutOfCoreZ4c`; needs `lsrk`). `Some(0)`
    /// chooses the slab from an 18 GB budget, `Some(k)` uses k planes.
    /// Bitwise the same as the in-core GPU run (test GP10).
    pub out_of_core: Option<usize>,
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
            lsrk: false,
            komar: false,
            out_of_core: None,
            checkpoint: None,
            checkpoint_minutes: 15.0,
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
    /// EM angular momentum L_z = ∫(x × (E × B)/4π)_z dV (flat measure) inside
    /// each inner radius, then inside the ADM radius. At first order the
    /// quasi-local J_z on a sphere equals the EM L_z inside it, so the storage
    /// of hypothesis H3 is S(r, t) = J_z(r) − L_z(r).
    pub em_jz: Vec<f64>,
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


/// Cut-offs ω₀ for the fixed-frequency integration of Ψ₄. The packets'
/// light has ω = 2π/λ ≈ 4.2 and the train's gravitational radiation sits at
/// and above the pattern's 2Ω ≈ 4.2; results must not depend on ω₀ well below.
pub const FFI_OMEGAS: [f64; 3] = [0.5, 1.0, 2.0];

/// Fraction of the run at its end over which the stored Ψ₄ is tapered to zero
/// before the (periodic) fixed-frequency integration.
const FFI_TAPER: f64 = 0.1;

/// Ψ₄ fluxes and the slow observables, shared by the nonlinear and the linear run.
struct Recorder {
    /// Measure the EM angular momentum with the evolved metric (nonlinear
    /// run) instead of the flat one (linear run).
    curved_em: bool,
    full: Vec<Psi4Flux>,
    caps: Vec<Psi4Flux>,
    samples: Vec<Sample>,
    /// Ψ₄ at every node of every sphere at every step: [radius][step][node].
    series_full: Vec<Vec<Vec<[f64; 2]>>>,
    series_caps: Vec<Vec<Vec<[f64; 2]>>>,
    dt: f64,
}

impl Recorder {
    fn new(cfg: &PhaseCConfig, curved_em: bool) -> Self {
        Self {
            curved_em,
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
            if cfg.komar && self.curved_em {
                let jk: Vec<f64> = cfg.inner_radii.iter().map(|&r| g.komar_angular_momentum_z(r, cfg.n_theta)).collect();
                s.inner_jz.extend(jk);
                s.inner_jz.extend(g.killing_defect_storage(&cfg.inner_radii));
            }
            let (mut sum, mut cnt, mut amin, mut u) = (0.0, 0usize, f64::INFINITY, 0.0);
            let radii_l: Vec<f64> = cfg.inner_radii.iter().copied().chain([cfg.adm_radius]).collect();
            let mut lz = vec![0.0; radii_l.len()];
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        let x = g.point(ix, iy, iz);
                        let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                        if r2 > cfg.adm_radius * cfg.adm_radius {
                            continue;
                        }
                        let (e, b) = em(ix, iy, iz);
                        u += (e.iter().map(|v| v * v).sum::<f64>() + b.iter().map(|v| v * v).sum::<f64>()) * h * h * h / (8.0 * std::f64::consts::PI);
                        // φ^i S_i √γ d³x, φ = (−y, x, 0), with the momentum density
                        // S_i = √γ ε_ijk E^j B^k / 4π (numerical_relativity::maxwell::em_matter) and
                        // √γ = χ^(−3/2) in the nonlinear run; flat (E × B / 4π) in the linear run
                        let dl = if self.curved_em {
                            let chi = g.get(ix, iy, iz, numerical_relativity::z4c::Z_CHI);
                            let gamma: [f64; 6] = std::array::from_fn(|c| g.get(ix, iy, iz, numerical_relativity::z4c::Z_GT + c) / chi);
                            let (_, s_i, _, _) = numerical_relativity::maxwell::em_matter(&e, &b, &gamma);
                            (x[0] * s_i[1] - x[1] * s_i[0]) * chi.powf(-1.5) * h * h * h
                        } else {
                            let (sx, sy) = (e[1] * b[2] - e[2] * b[1], e[2] * b[0] - e[0] * b[2]);
                            (x[0] * sy - x[1] * sx) * h * h * h / (4.0 * std::f64::consts::PI)
                        };
                        for (k, r) in radii_l.iter().enumerate() {
                            if r2 <= r * r {
                                lz[k] += dl;
                            }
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
            s.em_energy = u;
            s.em_jz = lz;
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

impl Recorder {
    /// Everything recorded so far, as a flat list (for checkpoints).
    fn state(&self) -> Vec<f64> {
        let mut v = Vec::new();
        let vec = |v: &mut Vec<f64>, x: &[f64]| {
            v.push(x.len() as f64);
            v.extend_from_slice(x);
        };
        for f in self.full.iter().chain(&self.caps) {
            vec(&mut v, &f.checkpoint_state());
        }
        v.push(self.samples.len() as f64);
        for s in &self.samples {
            v.extend([s.t, s.adm_mass, s.adm_jz, s.theta_rms, s.alpha_min, s.em_energy]);
            for x in [&s.inner_jz, &s.power, &s.torque, &s.power_caps, &s.torque_caps, &s.em_jz] {
                vec(&mut v, x);
            }
        }
        for series in self.series_full.iter().chain(&self.series_caps) {
            v.push(series.len() as f64);
            for step in series {
                let flat: Vec<f64> = step.iter().flatten().copied().collect();
                vec(&mut v, &flat);
            }
        }
        v.push(self.dt);
        v
    }

    /// Restore what [`Self::state`] wrote (into a Recorder made for the same config).
    fn restore(&mut self, v: &[f64]) {
        let mut o = 0;
        let mut take = |k: usize| -> &[f64] {
            let s = &v[o..o + k];
            o += k;
            s
        };
        fn vec_of(take: &mut dyn FnMut(usize) -> Vec<f64>) -> Vec<f64> {
            let k = take(1)[0] as usize;
            take(k)
        }
        let mut tk = |k: usize| take(k).to_vec();
        for f in self.full.iter_mut().chain(self.caps.iter_mut()) {
            f.restore_state(&vec_of(&mut tk));
        }
        let ns = tk(1)[0] as usize;
        self.samples = (0..ns)
            .map(|_| {
                let h = tk(6);
                Sample {
                    t: h[0],
                    adm_mass: h[1],
                    adm_jz: h[2],
                    theta_rms: h[3],
                    alpha_min: h[4],
                    em_energy: h[5],
                    inner_jz: vec_of(&mut tk),
                    power: vec_of(&mut tk),
                    torque: vec_of(&mut tk),
                    power_caps: vec_of(&mut tk),
                    torque_caps: vec_of(&mut tk),
                    em_jz: vec_of(&mut tk),
                }
            })
            .collect();
        for series in self.series_full.iter_mut().chain(self.series_caps.iter_mut()) {
            let len = tk(1)[0] as usize;
            *series = (0..len).map(|_| vec_of(&mut tk).chunks(2).map(|c| [c[0], c[1]]).collect()).collect();
        }
        self.dt = tk(1)[0];
        let rest = tk(0);
        assert!(rest.is_empty());
        drop(tk);
        assert_eq!(o, v.len(), "Recorder checkpoint length");
    }
}

/// A run's state on disk: the grid after `next_step − 1` steps and the
/// recorder. Little-endian f64 throughout; written to `<path>.tmp` and renamed,
/// so a run killed while writing keeps the previous checkpoint. [`Checkpoint::save`]
/// also keeps the one before as `<path>.prev` and refuses a non-finite state;
/// [`Checkpoint::load`] falls back to `.prev` if the latest is damaged.
/// Execute a run. `log` receives progress lines.
pub fn run(cfg: &PhaseCConfig, log: impl FnMut(&str)) -> PhaseCResult {
    run_until(cfg, log, None).expect("run halted")
}

/// [`run`], resuming from `cfg.checkpoint` if that file exists. With
/// `halt_at = Some(k)` the run writes a checkpoint after step k and returns
/// None (for tests of the resume path).
pub fn run_until(cfg: &PhaseCConfig, mut log: impl FnMut(&str), halt_at: Option<usize>) -> Option<PhaseCResult> {
    use numerical_relativity::simulation::{CheckpointConfig, CpuZ4c, Integrator, Simulation};
    use numerical_relativity_gpu::evolvers::{GpuZ4cEvolver, OutOfCoreZ4cEvolver};
    // On a resume the initial data come from the checkpoint: skip the CTT solve.
    let resuming = cfg.checkpoint.as_ref().is_some_and(|p| p.exists() || checkpoint_prev(p).exists());
    let (g, mut initial_mass, mut ctt_iterations) = if resuming {
        let mut g = Z4cGrid::new_with_maxwell(cfg.n(), cfg.spacing(), Z4cBoundary::Sommerfeld);
        g.set_radpower(cfg.radpower);
        (g, 0.0, 0)
    } else {
        initial_grid(cfg)
    };
    let (n, h) = (g.n(), g.h());
    let evolver: Box<dyn numerical_relativity::simulation::Evolver> = match (cfg.gpu, cfg.out_of_core) {
        (true, Some(planes)) => {
            assert!(cfg.lsrk, "out-of-core needs the low-storage RK");
            let e = OutOfCoreZ4cEvolver::new(g, cfg.params, cfg.eps_ko, planes, None).expect("GPU out-of-core evolution");
            log("evolving out-of-core on the GPU (low-storage RK)");
            Box::new(e)
        }
        (true, None) => {
            let integ = if cfg.lsrk { Integrator::LowStorageRk4 } else { Integrator::Rk4 };
            log(if cfg.lsrk { "evolving on the GPU (low-storage RK)" } else { "evolving on the GPU" });
            Box::new(GpuZ4cEvolver::new(g, cfg.params, integ, cfg.eps_ko, None).expect("GPU evolution"))
        }
        _ => Box::new(CpuZ4c::from_params(g, cfg.params, Integrator::Rk4, cfg.eps_ko)),
    };
    let mut sim = Simulation::new(evolver, cfg.t_end, 0.25);
    sim.sample_every(cfg.sample_every);
    let steps = sim.steps();
    let rec = std::rc::Rc::new(std::cell::RefCell::new(Recorder::new(cfg, true)));
    sim.observe(Box::new(RecorderObserver { cfg: cfg.clone(), rec: rec.clone() }));
    if let Some(path) = &cfg.checkpoint {
        let ck = CheckpointConfig { path: path.clone(), minutes: cfg.checkpoint_minutes, config: checkpoint_identity(cfg, "nonlinear"), meta: vec![initial_mass, ctt_iterations as f64] };
        sim.checkpoint(ck, &mut log).expect("checkpoint");
        if let Some(m) = sim.resumed_meta() {
            initial_mass = m[0];
            ctt_iterations = m[1] as usize;
        }
    }
    log(&format!("n = {n}, h = {h:.4}, CTT iterations {ctt_iterations}, M_ADM(data) = {initial_mass:.6e}"));
    let done = sim.run_until(&mut log, halt_at).expect("run");
    drop(sim);
    if !done {
        return None;
    }
    let rec = std::rc::Rc::try_unwrap(rec).ok().expect("recorder still shared").into_inner();
    Some(rec.finish(initial_mass, ctt_iterations, n, steps))
}

/// The run's identity for checkpoints: everything that shapes the result, not where or how
/// often it is saved.
fn checkpoint_identity(cfg: &PhaseCConfig, code: &str) -> String {
    let mut c = cfg.clone();
    c.checkpoint = None;
    c.checkpoint_minutes = 0.0;
    format!("{code}: {c:?}")
}

fn checkpoint_prev(path: &std::path::Path) -> std::path::PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(".prev");
    p.into()
}

/// The [`Recorder`] as an observer of a [`numerical_relativity::simulation::Simulation`].
struct RecorderObserver {
    cfg: PhaseCConfig,
    rec: std::rc::Rc<std::cell::RefCell<Recorder>>,
}

impl numerical_relativity::simulation::Observer for RecorderObserver {
    fn spheres(&self) -> Vec<SphereQuadrature> {
        let r = self.rec.borrow();
        r.full.iter().chain(r.caps.iter()).map(|f| f.sphere.clone()).collect()
    }
    fn observe(&mut self, v: &numerical_relativity::simulation::View, psi4: &mut dyn FnMut(&SphereQuadrature) -> Vec<[f64; 2]>) {
        self.rec.borrow_mut().record(&self.cfg, v.grid, v.em, psi4, v.step, v.steps, v.t, v.dt);
    }
    fn log_line(&self, v: &numerical_relativity::simulation::View) -> Option<String> {
        Some(self.rec.borrow().log_line(v.step, v.steps, v.t))
    }
    fn checkpoint_state(&self) -> Vec<f64> {
        self.rec.borrow().state()
    }
    fn restore(&mut self, st: &[f64]) {
        self.rec.borrow_mut().restore(st);
    }
}

/// The same train in the linear code (Gate C comparison): Maxwell plus
/// linearized gravity in Lorenz gauge with the total-field source and
/// consistent gravity data, observed through its Z4c image
/// ([`numerical_relativity::linear::z4c_image`]), so that Ψ₄ and the ADM integrals are
/// measured exactly as in the nonlinear run. Θ is reported as 0.
pub fn run_linear(cfg: &PhaseCConfig, log: impl FnMut(&str)) -> PhaseCResult {
    run_linear_until(cfg, log, None).expect("run halted")
}

/// [`run_linear`] with checkpoints, as [`run_until`].
pub fn run_linear_until(cfg: &PhaseCConfig, mut log: impl FnMut(&str), halt_at: Option<usize>) -> Option<PhaseCResult> {
    use numerical_relativity::linear::{set_consistent_gravity_data, GravitySource, LinearBoundary, LinearGrid};
    use numerical_relativity::simulation::{CheckpointConfig, CpuLinear, Simulation};
    use numerical_relativity_gpu::evolvers::{GpuLinearEvolver, OutOfCoreLinearEvolver};
    let (n, h) = (cfg.n(), cfg.spacing());
    let mut lin = LinearGrid::new(n, h, LinearBoundary::Sommerfeld);
    lin.set_radpower(cfg.radpower);
    let resuming = cfg.checkpoint.as_ref().is_some_and(|p| p.exists() || checkpoint_prev(p).exists());
    if !resuming {
        cfg.protocol.fill_linear_grid(&mut lin);
        let residual = set_consistent_gravity_data(&mut lin, 0.0, GravitySource::Electromagnetic);
        log(&format!("linear: n = {n}, h = {h:.4}, consistent data (Poisson residual {residual:.1e})"));
    }
    let evolver: Box<dyn numerical_relativity::simulation::Evolver> = match (cfg.gpu, cfg.out_of_core) {
        (true, Some(planes)) => {
            assert!(cfg.lsrk, "out-of-core needs the low-storage RK");
            log("linear code out-of-core on the GPU (low-storage RK)");
            Box::new(OutOfCoreLinearEvolver::new(lin, cfg.eps_ko, cfg.radpower, planes).expect("GPU out-of-core linear evolution"))
        }
        (true, None) => {
            log(if cfg.lsrk { "linear code on the GPU (low-storage RK)" } else { "linear code on the GPU" });
            Box::new(GpuLinearEvolver::new(lin, cfg.lsrk, cfg.eps_ko, cfg.radpower).expect("GPU linear evolution"))
        }
        _ => Box::new(CpuLinear::new(lin, cfg.eps_ko)),
    };
    let mut sim = Simulation::new(evolver, cfg.t_end, 0.25);
    sim.sample_every(cfg.sample_every);
    let steps = sim.steps();
    let rec = std::rc::Rc::new(std::cell::RefCell::new(Recorder::new(cfg, false)));
    sim.observe(Box::new(RecorderObserver { cfg: cfg.clone(), rec: rec.clone() }));
    if let Some(path) = &cfg.checkpoint {
        let ck = CheckpointConfig { path: path.clone(), minutes: cfg.checkpoint_minutes, config: checkpoint_identity(cfg, "linear"), meta: Vec::new() };
        sim.checkpoint(ck, &mut log).expect("checkpoint");
    }
    let done = sim.run_until(&mut log, halt_at).expect("run");
    drop(sim);
    if !done {
        return None;
    }
    let rec = std::rc::Rc::try_unwrap(rec).ok().expect("recorder still shared").into_inner();
    let initial_mass = rec.samples[0].adm_mass;
    Some(rec.finish(initial_mass, 0, n, steps))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rotation and guards: save keeps the previous checkpoint, refuses NaN,
    /// and load falls back to `.prev` when the latest file is damaged.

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

    /// A run stopped after a checkpoint and resumed gives the same result as
    /// an uninterrupted run (nonlinear and linear).
    #[test]
    fn checkpoint_resume_matches_straight_run() {
        let mut cfg = PhaseCConfig::baseline(0.05);
        cfg.h = 0.4;
        cfg.half = 10.0;
        cfg.t_end = 1.0;
        cfg.radii = vec![8.0];
        cfg.n_theta = 8;
        cfg.adm_radius = 8.5;
        cfg.inner_radii = vec![2.0];
        let dir = std::env::temp_dir().join(format!("phase_c_ckpt_test_{}", std::process::id()));
        for linear in [false, true] {
            // one thread: the parallel sums (CTT solver, diagnostics) are then
            // deterministic, so resumed and straight runs must agree bit for bit
            let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
            let go = |cfg: &PhaseCConfig, halt| pool.install(|| if linear { run_linear_until(cfg, |_| (), halt) } else { run_until(cfg, |_| (), halt) });
            let straight = go(&cfg, None).unwrap();
            let mut c2 = cfg.clone();
            c2.checkpoint = Some(dir.join(if linear { "lin.ckpt" } else { "nl.ckpt" }));
            assert!(go(&c2, Some(4)).is_none());
            assert!(c2.checkpoint.as_ref().unwrap().exists());
            let resumed = go(&c2, None).unwrap();
            // the runner keeps the checkpoint until the caller has written the results (review C2)
            assert!(c2.checkpoint.as_ref().unwrap().exists(), "checkpoint removed before the results were written");
            numerical_relativity::simulation::remove_checkpoint(c2.checkpoint.as_ref().unwrap());
            assert!(!c2.checkpoint.as_ref().unwrap().exists());
            assert_eq!(straight.samples.len(), resumed.samples.len());
            for (a, b) in straight.samples.iter().zip(&resumed.samples) {
                assert_eq!(a.t, b.t);
                assert_eq!(a.power, b.power);
                assert_eq!(a.power_caps, b.power_caps);
                assert_eq!(a.torque, b.torque);
                assert_eq!(a.torque_caps, b.torque_caps);
                assert_eq!([a.adm_mass, a.adm_jz, a.em_energy, a.theta_rms, a.alpha_min], [b.adm_mass, b.adm_jz, b.em_energy, b.theta_rms, b.alpha_min]);
                assert_eq!(a.inner_jz, b.inner_jz);
                assert_eq!(a.em_jz, b.em_jz);
            }
            assert_eq!(straight.ffi, resumed.ffi, "FFI results differ");
            println!("checkpoint resume ({}): {} samples, all values and FFI results bitwise identical", if linear { "linear" } else { "nonlinear" }, straight.samples.len());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Out-of-core GPU runs (iconia; skipped without CUDA), one CPU thread so all
    /// sums are deterministic: (a) out-of-core equals in-core GPU bit for bit in
    /// every recorded value, nonlinear and linear; (b) an out-of-core run halted
    /// at a checkpoint and resumed equals the straight run bit for bit.
    #[test]
    fn out_of_core_matches_in_core_and_resumes() {
        if !numerical_relativity_gpu::gpu_available() {
            println!("out-of-core runner test skipped: no CUDA device");
            return;
        }
        let mut cfg = PhaseCConfig::baseline(0.05);
        cfg.h = 0.4;
        cfg.half = 10.0;
        cfg.t_end = 1.0;
        cfg.radii = vec![8.0];
        cfg.n_theta = 8;
        cfg.adm_radius = 8.5;
        cfg.inner_radii = vec![1.0, 2.0];
        cfg.komar = true;
        cfg.gpu = true;
        cfg.lsrk = true;
        let dir = std::env::temp_dir().join(format!("phase_c_ooc_test_{}", std::process::id()));
        let same = |a: &PhaseCResult, b: &PhaseCResult, what: &str| {
            assert_eq!(a.samples.len(), b.samples.len(), "{what}");
            for (x, y) in a.samples.iter().zip(&b.samples) {
                assert_eq!(x.t, y.t, "{what}");
                assert_eq!([x.adm_mass, x.adm_jz, x.em_energy, x.theta_rms, x.alpha_min], [y.adm_mass, y.adm_jz, y.em_energy, y.theta_rms, y.alpha_min], "{what}");
                assert_eq!((&x.power, &x.power_caps, &x.torque, &x.torque_caps), (&y.power, &y.power_caps, &y.torque, &y.torque_caps), "{what}");
                assert_eq!(x.inner_jz, y.inner_jz, "{what}");
                assert_eq!(x.em_jz, y.em_jz, "{what}");
            }
            assert_eq!(a.ffi, b.ffi, "{what}: FFI");
        };
        for linear in [false, true] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
            let go = |cfg: &PhaseCConfig, halt| pool.install(|| if linear { run_linear_until(cfg, |_| (), halt) } else { run_until(cfg, |_| (), halt) });
            let in_core = go(&cfg, None).unwrap();
            let mut oc = cfg.clone();
            oc.out_of_core = Some(5);
            let straight = go(&oc, None).unwrap();
            same(&in_core, &straight, "out-of-core vs in-core");
            let mut c2 = oc.clone();
            c2.checkpoint = Some(dir.join(if linear { "lin.ckpt" } else { "nl.ckpt" }));
            assert!(go(&c2, Some(4)).is_none());
            let resumed = go(&c2, None).unwrap();
            same(&straight, &resumed, "out-of-core resumed vs straight");
            println!("out-of-core runner ({}): {} samples; equal to in-core and resumed equal to straight, bit for bit", if linear { "linear" } else { "nonlinear" }, straight.samples.len());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
