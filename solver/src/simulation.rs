//! Running a simulation: an [`Evolver`] (a system on a backend) advanced in time, with
//! [`Observer`]s measuring it, and checkpoints for pausing and resuming.
//!
//! ```no_run
//! use numerical_relativity::simulation::{CpuZ4c, Gauge, Integrator, Simulation};
//! use numerical_relativity::z4c_grid::{Z4cBoundary, Z4cGrid};
//! let mut grid = Z4cGrid::new_with_maxwell(65, 0.2, Z4cBoundary::Sommerfeld);
//! grid.fill_from_adm(|_| ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], 1.0, [0.0; 3]));
//! let evolver = CpuZ4c::new(grid, Gauge::default(), Integrator::Rk4, 0.1);
//! let mut sim = Simulation::new(Box::new(evolver), 2.0, 0.25);
//! sim.run(|line| println!("{line}")).unwrap();
//! ```
//!
//! The GPU evolvers (in-core and out-of-core) live in `numerical-relativity-gpu` and
//! implement the same trait.

use crate::linear::{linear_step_rk4, z4c_image, GravitySource, LinearConfig, LinearGrid, OFF_B, OFF_E};
use crate::psi4::sample_psi4;
use crate::sphere::SphereQuadrature;
use crate::z4c::Z4cParams;
use crate::z4c_grid::{Z4cGrid, Z_B, Z_E};
use std::path::{Path, PathBuf};

/// Errors at the public boundary.
#[derive(Debug)]
pub enum Error {
    /// The configuration is inconsistent.
    Config(String),
    /// The chosen backend cannot run this system or matter.
    Unsupported(String),
    /// The backend failed (GPU driver, memory, kernel compilation).
    Backend(String),
    /// A checkpoint could not be read or written, or belongs to another run.
    Checkpoint(String),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(m) => write!(f, "configuration: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
            Error::Backend(m) => write!(f, "backend: {m}"),
            Error::Checkpoint(m) => write!(f, "checkpoint: {m}"),
            Error::Io(e) => write!(f, "I/O: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Lapse condition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lapse {
    /// 1+log slicing, ∂_t α = −2α K̂ (+ advection).
    OnePlusLog,
    /// Harmonic slicing, ∂_t α = −α² K̂ (+ advection).
    Harmonic,
    /// The lapse is not evolved.
    Frozen,
}

/// Shift condition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shift {
    /// Integrated Gamma-driver with damping η.
    GammaDriver { eta: f64 },
    /// The shift is not evolved.
    Frozen,
    /// Harmonic shift (with harmonic slicing: harmonic coordinates).
    Harmonic,
}

/// Gauge and constraint damping of the Z4c evolution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gauge {
    pub lapse: Lapse,
    pub shift: Shift,
    /// Z4c constraint damping κ₁, κ₂.
    pub kappa1: f64,
    pub kappa2: f64,
}

impl Default for Gauge {
    /// 1+log slicing, Gamma-driver shift, and the default damping of [`Z4cParams`].
    fn default() -> Self {
        let p = Z4cParams::default();
        Self::from_params(&p)
    }
}

impl Gauge {
    pub fn from_params(p: &Z4cParams) -> Self {
        let lapse = if !p.evolve_lapse {
            Lapse::Frozen
        } else if p.harmonic {
            Lapse::Harmonic
        } else {
            Lapse::OnePlusLog
        };
        let shift = match (p.evolve_shift, p.harmonic_shift) {
            (false, _) => Shift::Frozen,
            (true, true) => Shift::Harmonic,
            (true, false) => Shift::GammaDriver { eta: p.eta },
        };
        Self { lapse, shift, kappa1: p.kappa1, kappa2: p.kappa2 }
    }

    /// The solver's parameter set.
    pub fn params(&self) -> Z4cParams {
        Z4cParams {
            kappa1: self.kappa1,
            kappa2: self.kappa2,
            eta: match self.shift {
                Shift::GammaDriver { eta } => eta,
                Shift::Frozen | Shift::Harmonic => Z4cParams::default().eta,
            },
            evolve_lapse: self.lapse != Lapse::Frozen,
            harmonic: self.lapse == Lapse::Harmonic,
            evolve_shift: self.shift != Shift::Frozen,
            harmonic_shift: self.shift == Shift::Harmonic,
            driver_unit: false,
            scheme: crate::z4c::Scheme::Z4c,
        }
    }
}

/// Time integrator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integrator {
    /// Classical 4th-order Runge–Kutta.
    Rk4,
    /// The 5-stage 4th-order low-storage Runge–Kutta of Carpenter & Kennedy (half the memory).
    LowStorageRk4,
}

/// Carpenter & Kennedy (1994), 5-stage 4th-order 2N-storage RK: du = A_i du + dt f(u); u += B_i du.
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

/// A system evolved on a backend, seen by observers through a Z4c view of the geometry.
pub trait Evolver {
    /// Short description for logs.
    fn describe(&self) -> String;
    /// The geometry observers read (for the linear code: its Z4c image). Current after
    /// [`Self::before_observe`] on sample steps.
    fn host(&self) -> &Z4cGrid;
    /// Electric and magnetic field at a grid point (zero without electromagnetic matter).
    fn em(&self, ix: usize, iy: usize, iz: usize) -> ([f64; 3], [f64; 3]);
    /// Register a sphere that observers will sample Ψ₄ on (GPU backends sample on the card).
    fn register_sphere(&mut self, sphere: &SphereQuadrature) -> Result<()>;
    /// Prepare the step's observations: the Weyl fields always, the host view on sample steps.
    fn before_observe(&mut self, step: usize, sample_step: bool) -> Result<()>;
    /// Ψ₄ at the nodes of a registered sphere, after [`Self::before_observe`].
    fn psi4(&mut self, sphere: &SphereQuadrature) -> Result<Vec<[f64; 2]>>;
    /// Advance by dt from time t.
    fn step(&mut self, t: f64, dt: f64) -> Result<()>;
    /// The evolved state for a checkpoint (downloaded from the GPU if needed).
    fn checkpoint_data(&mut self) -> Result<Vec<f64>>;
    /// Restore the evolved state from a checkpoint.
    fn restore(&mut self, data: &[f64]) -> Result<()>;
}

/// Identifies a sphere by its nodes (count and coordinates), so observers may register
/// copies of the spheres they sample.
pub fn sphere_key(s: &SphereQuadrature) -> u64 {
    let mut k = s.nodes.len() as u64;
    for q in &s.nodes {
        for c in q.x {
            k = k.wrapping_mul(0x100000001b3).wrapping_add(c.to_bits());
        }
    }
    k
}

/// Measures the simulation; called on every step with a view of it.
pub trait Observer {
    /// Spheres this observer samples Ψ₄ on (registered with the evolver before the run;
    /// identified by their nodes, see [`sphere_key`]).
    fn spheres(&self) -> Vec<SphereQuadrature> {
        Vec::new()
    }
    /// One step's observation.
    fn observe(&mut self, view: &View, psi4: &mut dyn FnMut(&SphereQuadrature) -> Vec<[f64; 2]>);
    /// A progress line, logged every 50 steps.
    fn log_line(&self, _view: &View) -> Option<String> {
        None
    }
    /// State to store in a checkpoint, and to restore from it.
    fn checkpoint_state(&self) -> Vec<f64> {
        Vec::new()
    }
    fn restore(&mut self, _state: &[f64]) {}
}

/// What an observer sees at one step.
pub struct View<'a> {
    pub grid: &'a Z4cGrid,
    pub em: &'a dyn Fn(usize, usize, usize) -> ([f64; 3], [f64; 3]),
    pub step: usize,
    pub steps: usize,
    pub t: f64,
    pub dt: f64,
    /// The host view is current (observers that need the full state measure only now).
    pub sample_step: bool,
}

/// Records the Hamiltonian and momentum constraints inside a sphere on sample steps
/// (see [`Z4cGrid::constraints`]): (t, H_rms, |M|_rms, (1/8π)∫√γ φ·M).
pub struct ConstraintNorms {
    pub radius: f64,
    pub samples: Vec<[f64; 4]>,
}

impl ConstraintNorms {
    pub fn new(radius: f64) -> Self {
        Self { radius, samples: Vec::new() }
    }
}

impl Observer for ConstraintNorms {
    fn observe(&mut self, view: &View, _psi4: &mut dyn FnMut(&SphereQuadrature) -> Vec<[f64; 2]>) {
        if view.sample_step {
            let c = view.grid.constraints(self.radius);
            self.samples.push([view.t, c.hamiltonian_rms, c.momentum_rms, c.phi_momentum]);
        }
    }
    fn checkpoint_state(&self) -> Vec<f64> {
        self.samples.iter().flatten().copied().collect()
    }
    fn restore(&mut self, state: &[f64]) {
        self.samples = state.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
    }
}

/// Z4c, plus any matter of the grid, on the CPU.
pub struct CpuZ4c {
    grid: Z4cGrid,
    params: Z4cParams,
    integrator: Integrator,
    eps_ko: f64,
    du: Vec<f64>,
    weyl: Vec<f64>,
}

impl CpuZ4c {
    /// `eps_ko`: Kreiss–Oliger dissipation strength.
    pub fn new(grid: Z4cGrid, gauge: Gauge, integrator: Integrator, eps_ko: f64) -> Self {
        Self::from_params(grid, gauge.params(), integrator, eps_ko)
    }

    /// As [`Self::new`] with the solver's parameter set.
    pub fn from_params(grid: Z4cGrid, params: Z4cParams, integrator: Integrator, eps_ko: f64) -> Self {
        Self { grid, params, integrator, eps_ko, du: Vec::new(), weyl: Vec::new() }
    }
}

impl Evolver for CpuZ4c {
    fn describe(&self) -> String {
        let m = self.grid.matter().map_or("vacuum".to_string(), |m| m.name().to_string());
        format!("Z4c + {m} on the CPU ({:?})", self.integrator)
    }
    fn host(&self) -> &Z4cGrid {
        &self.grid
    }
    fn em(&self, ix: usize, iy: usize, iz: usize) -> ([f64; 3], [f64; 3]) {
        if !self.grid.has_maxwell() {
            return ([0.0; 3], [0.0; 3]);
        }
        let g = &self.grid;
        ([0, 1, 2].map(|c| g.get(ix, iy, iz, Z_E + c)), [0, 1, 2].map(|c| g.get(ix, iy, iz, Z_B + c)))
    }
    fn register_sphere(&mut self, _sphere: &SphereQuadrature) -> Result<()> {
        Ok(())
    }
    fn before_observe(&mut self, _step: usize, _sample_step: bool) -> Result<()> {
        self.weyl = self.grid.weyl_fields();
        Ok(())
    }
    fn psi4(&mut self, sphere: &SphereQuadrature) -> Result<Vec<[f64; 2]>> {
        Ok(sample_psi4(&self.weyl, self.grid.n(), self.grid.h(), sphere))
    }
    fn step(&mut self, _t: f64, dt: f64) -> Result<()> {
        match self.integrator {
            Integrator::Rk4 => self.grid.step_rk4(dt, &self.params, self.eps_ko),
            Integrator::LowStorageRk4 => {
                if self.du.len() != self.grid.raw().len() {
                    self.du = vec![0.0; self.grid.raw().len()];
                }
                for (a, b) in LSRK_A.iter().zip(LSRK_B.iter()) {
                    let r = self.grid.rhs(&self.params, self.eps_ko);
                    for (d, k) in self.du.iter_mut().zip(&r) {
                        *d = if *a == 0.0 { dt * k } else { a * *d + dt * k };
                    }
                    for (u, d) in self.grid.raw_mut().iter_mut().zip(&self.du) {
                        *u = *u + b * d;
                    }
                }
            }
        }
        Ok(())
    }
    fn checkpoint_data(&mut self) -> Result<Vec<f64>> {
        Ok(self.grid.raw().to_vec())
    }
    fn restore(&mut self, data: &[f64]) -> Result<()> {
        if data.len() != self.grid.raw().len() {
            return Err(Error::Checkpoint("grid size differs".into()));
        }
        self.grid.raw_mut().copy_from_slice(data);
        Ok(())
    }
}

/// Maxwell plus linearised gravity (Lorenz gauge) on the CPU, observed through its Z4c image.
pub struct CpuLinear {
    lin: LinearGrid,
    eps_ko: f64,
    image: Z4cGrid,
    weyl: Vec<f64>,
}

impl CpuLinear {
    pub fn new(lin: LinearGrid, eps_ko: f64) -> Self {
        let image = z4c_image(&lin);
        Self { lin, eps_ko, image, weyl: Vec::new() }
    }
}

impl Evolver for CpuLinear {
    fn describe(&self) -> String {
        "linear Maxwell + gravity on the CPU (RK4)".into()
    }
    fn host(&self) -> &Z4cGrid {
        &self.image
    }
    fn em(&self, ix: usize, iy: usize, iz: usize) -> ([f64; 3], [f64; 3]) {
        let l = &self.lin;
        ([0, 1, 2].map(|c| l.get(ix, iy, iz, OFF_E + c)), [0, 1, 2].map(|c| l.get(ix, iy, iz, OFF_B + c)))
    }
    fn register_sphere(&mut self, _sphere: &SphereQuadrature) -> Result<()> {
        Ok(())
    }
    fn before_observe(&mut self, _step: usize, _sample_step: bool) -> Result<()> {
        self.image = z4c_image(&self.lin);
        self.weyl = self.image.weyl_fields();
        Ok(())
    }
    fn psi4(&mut self, sphere: &SphereQuadrature) -> Result<Vec<[f64; 2]>> {
        Ok(sample_psi4(&self.weyl, self.image.n(), self.image.h(), sphere))
    }
    fn step(&mut self, t: f64, dt: f64) -> Result<()> {
        let cfg = LinearConfig { source: GravitySource::Electromagnetic, current: None, eps_ko: self.eps_ko };
        linear_step_rk4(&mut self.lin, t, dt, &cfg);
        Ok(())
    }
    fn checkpoint_data(&mut self) -> Result<Vec<f64>> {
        Ok(self.lin.raw().to_vec())
    }
    fn restore(&mut self, data: &[f64]) -> Result<()> {
        if data.len() != self.lin.raw().len() {
            return Err(Error::Checkpoint("grid size differs".into()));
        }
        self.lin.raw_mut().copy_from_slice(data);
        Ok(())
    }
}

/// Where and how often to save checkpoints.
#[derive(Debug, Clone)]
pub struct CheckpointConfig {
    pub path: PathBuf,
    pub minutes: f64,
    /// The run's full configuration (e.g. the run-file text): a checkpoint written under a
    /// different configuration is refused on resume.
    pub config: String,
    /// Extra numbers to keep with the checkpoint (e.g. results of the initial-data solve).
    pub meta: Vec<f64>,
}

/// An evolver, observers, the time grid and checkpoints.
pub struct Simulation {
    evolver: Box<dyn Evolver>,
    observers: Vec<Box<dyn Observer>>,
    dt: f64,
    steps: usize,
    sample_every: usize,
    checkpoint: Option<CheckpointConfig>,
    first_step: usize,
    resumed_meta: Option<Vec<f64>>,
}

impl Simulation {
    /// Evolve to `t_end` with dt = `dt_factor`·h (the run takes round(t_end/dt) steps).
    pub fn new(evolver: Box<dyn Evolver>, t_end: f64, dt_factor: f64) -> Self {
        let h = evolver.host().h();
        let dt = dt_factor * h;
        let steps = (t_end / dt).round() as usize;
        Self { evolver, observers: Vec::new(), dt, steps, sample_every: 4, checkpoint: None, first_step: 0, resumed_meta: None }
    }

    /// Add an observer (observers are called in the order added).
    pub fn observe(&mut self, o: Box<dyn Observer>) -> &mut Self {
        self.observers.push(o);
        self
    }

    /// Full-state observations every `k` steps (and on the last step). Default 4.
    pub fn sample_every(&mut self, k: usize) -> &mut Self {
        self.sample_every = k.max(1);
        self
    }

    /// Save checkpoints; if one exists for this configuration, resume from it.
    pub fn checkpoint(&mut self, cfg: CheckpointConfig, log: &mut dyn FnMut(&str)) -> Result<&mut Self> {
        if let Some(ck) = Checkpoint::load(&cfg.path, log)? {
            if ck.config != cfg.config {
                return Err(Error::Checkpoint(format!("{} was written by a different configuration", cfg.path.display())));
            }
            if ck.steps != self.steps {
                return Err(Error::Checkpoint("checkpoint from a run with a different number of steps".into()));
            }
            self.evolver.restore(&ck.data)?;
            if ck.observers.len() != self.observers.len() {
                return Err(Error::Checkpoint("observer count differs".into()));
            }
            for (o, st) in self.observers.iter_mut().zip(&ck.observers) {
                o.restore(st);
            }
            self.first_step = ck.next_step;
            self.resumed_meta = Some(ck.meta.clone());
            log(&format!("resumed from checkpoint at step {}/{}", ck.next_step, self.steps));
        }
        self.checkpoint = Some(cfg);
        Ok(self)
    }

    /// The `meta` numbers of the checkpoint this run resumed from, if any.
    pub fn resumed_meta(&self) -> Option<&[f64]> {
        self.resumed_meta.as_deref()
    }

    pub fn dt(&self) -> f64 {
        self.dt
    }
    pub fn steps(&self) -> usize {
        self.steps
    }
    pub fn evolver(&self) -> &dyn Evolver {
        self.evolver.as_ref()
    }

    /// Run to the end. The checkpoint (if any) is kept: remove it with [`remove_checkpoint`]
    /// once the results are safely written (a kill in between then loses nothing).
    pub fn run(&mut self, log: impl FnMut(&str)) -> Result<()> {
        self.run_until(log, None).map(|_| ())
    }

    /// Run, stopping before step `halt_at` with a checkpoint written. Returns `false` if halted.
    pub fn run_until(&mut self, mut log: impl FnMut(&str), halt_at: Option<usize>) -> Result<bool> {
        let mut spheres: Vec<SphereQuadrature> = Vec::new();
        for o in &self.observers {
            for s in o.spheres() {
                if !spheres.iter().any(|x| sphere_key(x) == sphere_key(&s)) {
                    self.evolver.register_sphere(&s)?;
                    spheres.push(s);
                }
            }
        }
        let (dt, steps) = (self.dt, self.steps);
        let mut last_save = std::time::Instant::now();
        for step in self.first_step..=steps {
            let t = step as f64 * dt;
            let sample_step = step % self.sample_every == 0 || step == steps;
            self.evolver.before_observe(step, sample_step)?;
            // Ψ₄ on every registered sphere first (GPU: sampled on the card), then the
            // observers with a read-only view
            let mut samples: Vec<(u64, Vec<[f64; 2]>)> = Vec::with_capacity(spheres.len());
            for sph in &spheres {
                samples.push((sphere_key(sph), self.evolver.psi4(sph)?));
            }
            {
                let ev = self.evolver.as_ref();
                let em = |ix, iy, iz| ev.em(ix, iy, iz);
                let view = View { grid: ev.host(), em: &em, step, steps, t, dt, sample_step };
                for o in self.observers.iter_mut() {
                    let mut psi4 = |sph: &SphereQuadrature| {
                        let key = sphere_key(sph);
                        samples.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone()).expect("sphere not registered by this observer")
                    };
                    o.observe(&view, &mut psi4);
                }
            }
            if step < steps {
                self.evolver.step(t, dt)?;
                let halt = halt_at == Some(step + 1);
                if let Some(ck) = &self.checkpoint
                    && (halt || last_save.elapsed().as_secs_f64() > 60.0 * ck.minutes)
                {
                    let data = self.evolver.checkpoint_data()?;
                    let c = Checkpoint {
                        steps,
                        next_step: step + 1,
                        config: ck.config.clone(),
                        meta: ck.meta.clone(),
                        observers: self.observers.iter().map(|o| o.checkpoint_state()).collect(),
                        data,
                    };
                    c.save(&ck.path)?;
                    log(&format!("checkpoint at step {}", step + 1));
                    last_save = std::time::Instant::now();
                }
                if halt {
                    return Ok(false);
                }
            }
            if step % 50 == 0 {
                let ev = self.evolver.as_ref();
                let em = |ix, iy, iz| ev.em(ix, iy, iz);
                let view = View { grid: ev.host(), em: &em, step, steps, t, dt, sample_step };
                for o in &self.observers {
                    if let Some(l) = o.log_line(&view) {
                        log(&l);
                    }
                }
            }
        }
        Ok(true)
    }

    /// The observers, for reading their results after the run.
    pub fn observers(&self) -> &[Box<dyn Observer>] {
        &self.observers
    }

    /// Take the observers out (to downcast and collect results).
    pub fn into_observers(self) -> Vec<Box<dyn Observer>> {
        self.observers
    }
}

/// Remove a checkpoint and its `.prev` (call after the run's results are written).
pub fn remove_checkpoint(path: &Path) {
    Checkpoint::remove(path);
}

/// Checkpoint file: header, configuration text, meta numbers, observer states, evolved data.
/// The previous checkpoint is kept as `<path>.prev`; a non-finite state is never written.
struct Checkpoint {
    steps: usize,
    next_step: usize,
    config: String,
    meta: Vec<f64>,
    observers: Vec<Vec<f64>>,
    data: Vec<f64>,
}

/// Version 3 (11 Dec 2026): configuration text and per-observer states.
const CHECKPOINT_MAGIC: f64 = 7.0723e7 + 3.0;

impl Checkpoint {
    fn prev_path(path: &Path) -> PathBuf {
        let mut p = path.as_os_str().to_owned();
        p.push(".prev");
        p.into()
    }

    fn save(&self, path: &Path) -> Result<()> {
        if !self.data.iter().chain(self.observers.iter().flatten()).all(|x| x.is_finite()) {
            return Err(Error::Checkpoint(format!("state not finite before step {}: checkpoint refused, {} and its .prev kept", self.next_step, path.display())));
        }
        if path.exists() {
            std::fs::rename(path, Self::prev_path(path))?;
        }
        use std::io::Write;
        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = std::io::BufWriter::with_capacity(1 << 24, std::fs::File::create(&tmp)?);
        let cfg = self.config.as_bytes();
        let mut head = vec![CHECKPOINT_MAGIC, self.steps as f64, self.next_step as f64, cfg.len() as f64, self.meta.len() as f64, self.observers.len() as f64];
        head.extend(self.observers.iter().map(|o| o.len() as f64));
        head.push(self.data.len() as f64);
        for x in &head {
            f.write_all(&x.to_le_bytes())?;
        }
        f.write_all(cfg)?;
        for x in self.meta.iter().chain(self.observers.iter().flatten()).chain(&self.data) {
            f.write_all(&x.to_le_bytes())?;
        }
        f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    fn load(path: &Path, log: &mut dyn FnMut(&str)) -> Result<Option<Self>> {
        let prev = Self::prev_path(path);
        if path.exists() {
            match Self::read(path) {
                Ok(ck) => return Ok(Some(ck)),
                Err(e) if prev.exists() => log(&format!("checkpoint unreadable ({e}); falling back to {}", prev.display())),
                Err(e) => return Err(e),
            }
        }
        if prev.exists() {
            let ck = Self::read(&prev)?;
            log(&format!("resuming from the previous checkpoint (step {})", ck.next_step));
            return Ok(Some(ck));
        }
        Ok(None)
    }

    fn remove(path: &Path) {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(Self::prev_path(path));
    }

    fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let bad = |m: &str| Error::Checkpoint(format!("{}: {m}", path.display()));
        let f = |i: usize| -> Result<f64> {
            bytes.get(8 * i..8 * i + 8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).ok_or_else(|| bad("truncated"))
        };
        if f(0)? != CHECKPOINT_MAGIC {
            return Err(bad("not a version-3 checkpoint"));
        }
        let (steps, next_step, ncfg, nmeta, nobs) = (f(1)? as usize, f(2)? as usize, f(3)? as usize, f(4)? as usize, f(5)? as usize);
        let mut obs_len = Vec::with_capacity(nobs);
        for i in 0..nobs {
            obs_len.push(f(6 + i)? as usize);
        }
        let ndata = f(6 + nobs)? as usize;
        let head = 8 * (7 + nobs);
        let cfg = bytes.get(head..head + ncfg).ok_or_else(|| bad("truncated"))?;
        let config = String::from_utf8(cfg.to_vec()).map_err(|_| bad("configuration is not UTF-8"))?;
        let rest = &bytes[head + ncfg..];
        let total = nmeta + obs_len.iter().sum::<usize>() + ndata;
        if rest.len() != 8 * total {
            return Err(bad("truncated"));
        }
        let v: Vec<f64> = rest.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        let meta = v[..nmeta].to_vec();
        let mut at = nmeta;
        let mut observers = Vec::with_capacity(nobs);
        for l in obs_len {
            observers.push(v[at..at + l].to_vec());
            at += l;
        }
        Ok(Self { steps, next_step, config, meta, observers, data: v[at..].to_vec() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checkpoint rotation and guards (moved from the pump runner, now on the version-3 format).
    #[test]
    fn checkpoint_rotation_and_guards() {
        let dir = std::env::temp_dir().join(format!("ckpt_rot_{}", std::process::id()));
        let path = dir.join("run.ckpt");
        let ck = |k: usize, x: f64| Checkpoint { steps: 10, next_step: k, config: "cfg".into(), meta: vec![1.0], observers: vec![vec![0.5], vec![]], data: vec![x; 4] };
        let mut log = |l: &str| println!("{l}");
        assert!(Checkpoint::load(&path, &mut log).unwrap().is_none());
        ck(3, 1.0).save(&path).unwrap();
        ck(6, 2.0).save(&path).unwrap();
        let back = Checkpoint::read(&path).unwrap();
        assert_eq!((back.next_step, back.config.as_str(), back.meta.clone(), back.observers.clone()), (6, "cfg", vec![1.0], vec![vec![0.5], vec![]]));
        assert_eq!(Checkpoint::read(&Checkpoint::prev_path(&path)).unwrap().next_step, 3);
        // a blown-up state is refused and both good files stay
        let err = ck(9, f64::NAN).save(&path).unwrap_err();
        assert!(err.to_string().contains("not finite"));
        assert_eq!(Checkpoint::load(&path, &mut log).unwrap().unwrap().next_step, 6);
        assert_eq!(Checkpoint::read(&Checkpoint::prev_path(&path)).unwrap().next_step, 3);
        // a damaged latest file: resume from .prev
        std::fs::write(&path, [0u8; 20]).unwrap();
        let back = Checkpoint::load(&path, &mut log).unwrap().unwrap();
        assert_eq!((back.next_step, back.data[0]), (3, 1.0));
        // killed between the two renames: only .prev exists
        std::fs::remove_file(&path).unwrap();
        assert_eq!(Checkpoint::load(&path, &mut log).unwrap().unwrap().next_step, 3);
        Checkpoint::remove(&path);
        assert!(!path.exists() && !Checkpoint::prev_path(&path).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A resume under a different configuration is refused (review C3).
    #[test]
    fn checkpoint_refuses_a_different_configuration() {
        use crate::z4c_grid::{Z4cBoundary, Z4cGrid};
        let dir = std::env::temp_dir().join(format!("ckpt_cfg_{}", std::process::id()));
        let path = dir.join("run.ckpt");
        let grid = || {
            let mut g = Z4cGrid::new(13, 0.5, Z4cBoundary::Sommerfeld);
            g.fill_from_adm(|_| ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], 1.0, [0.0; 3]));
            g
        };
        let mut log = |l: &str| println!("{l}");
        let mut a = Simulation::new(Box::new(CpuZ4c::new(grid(), Gauge::default(), Integrator::Rk4, 0.0)), 1.0, 0.25);
        a.checkpoint(CheckpointConfig { path: path.clone(), minutes: 1e9, config: "A".into(), meta: vec![] }, &mut log).unwrap();
        assert!(!a.run_until(&mut log, Some(2)).unwrap());
        let mut b = Simulation::new(Box::new(CpuZ4c::new(grid(), Gauge::default(), Integrator::Rk4, 0.0)), 1.0, 0.25);
        let r = b.checkpoint(CheckpointConfig { path: path.clone(), minutes: 1e9, config: "B".into(), meta: vec![] }, &mut log);
        assert!(matches!(r, Err(Error::Checkpoint(m)) if m.contains("different configuration")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
