//! Running a format-2 run file ([`crate::runfile`]) on the CPU, with output to one HDF5 file
//! ([`crate::output`]).
//!
//! The levels are nested boxes centred on `[grid] centre` (one level is a plain grid). Observers:
//!
//! | kind | keys (defaults) | columns |
//! |---|---|---|
//! | `constraints` | `level` (finest), `r_in` (0), `r_out` (0.8 × the level's half-width), `centre` (grid centre) | t, H_rms, M_rms |
//! | `adm` | `radius` (0.8 × the coarsest half-width), `n_theta` (16) | t, M_ADM, J_z |
//! | `horizon` | `puncture` (1-based) or `centre`, `level` (finest), `r0` (1.0), `l_max` (6) | t, M_irr, mean_radius, residual |
//! | `track` | — | t, then x_i, y_i, z_i per puncture |
//! | `psi4` | `radius` (0.8 × the coarsest half-width), `n_theta` (12) | t, abs_psi4_20, abs_psi4_22, E_rad |
//!
//! Every column of every observer is a dataset in the output file. Checkpoints make runs resumable
//! ([`RunOptions`]). On the GPU with `[evolution] device = "gpu"` through a program that supplies
//! the steppers (nr-run), bit for bit.

use crate::horizon::{find_horizon, HorizonSettings};
use crate::output::RunOutput;
use crate::punctures::{brill_lindquist, psi, BowenYork, BowenYorkData, InitialLapse, Puncture};
use crate::refinement::Refined;
use crate::runfile::{InitialDataSpec, ObserveSpec, RunFile};
use crate::z4c_grid::{Z4cBoundary, Z4cGrid};
use std::path::Path;

fn key_f64(o: &ObserveSpec, k: &str, d: f64) -> f64 {
    o.keys.get(k).and_then(|v| v.as_float().or(v.as_integer().map(|i| i as f64))).unwrap_or(d)
}
fn key_usize(o: &ObserveSpec, k: &str, d: usize) -> usize {
    o.keys.get(k).and_then(|v| v.as_integer()).map_or(d, |v| v as usize)
}

/// Half-width of level `l`.
fn half_width(r: &Refined, l: usize) -> f64 {
    (r.levels[l].n() - 1) as f64 / 2.0 * r.levels[l].h()
}

/// The levels of `rf` with their initial data.
pub fn build(rf: &RunFile) -> Result<Refined, String> {
    let g = &rf.grid;
    let levels: Vec<Z4cGrid> = (0..g.levels)
        .map(|l| {
            let h = g.spacing / (1u64 << l) as f64;
            Z4cGrid::new(g.points, h, if g.periodic { Z4cBoundary::Periodic } else { Z4cBoundary::Sommerfeld })
        })
        .collect();
    let mut r = Refined::new_centred(levels, g.centre);
    if !g.periodic {
        r.levels[0].set_radpower(Some(1.0));
    }
    let lapse = if rf.gauge.pre_collapsed_lapse { InitialLapse::PreCollapsed } else { InitialLapse::One };
    match &rf.initial_data {
        InitialDataSpec::Flat => r.fill_from_adm(|_| ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], 1.0, [0.0; 3])),
        InitialDataSpec::Punctures(ps) => {
            // no puncture on a grid point of any level
            for (i, p) in ps.iter().enumerate() {
                for l in 0..r.levels.len() {
                    let (h, o) = (r.levels[l].h(), r.origin(l));
                    let on_point = (0..3).all(|a| {
                        let s = (p.position[a] - o[a]) / h + 0.5 * (r.levels[l].n() - 1) as f64;
                        (s - s.round()).abs() < 1e-6
                    });
                    if on_point {
                        return Err(format!("puncture {} at {:?} lies on a grid point of level {l}: move it by half a cell", i + 1, p.position));
                    }
                }
            }
            let bowen_york = ps.iter().any(|p| p.momentum != [0.0; 3] || p.spin != [0.0; 3]);
            if !bowen_york {
                let bl: Vec<Puncture> = ps.iter().map(|p| Puncture { mass: p.mass, position: p.position }).collect();
                r.fill_from_adm(brill_lindquist(bl, lapse));
            } else {
                // the puncture equation is solved on every level in its own (local) coordinates
                for l in 0..r.levels.len() {
                    let o = r.origin(l);
                    let local: Vec<BowenYork> = ps
                        .iter()
                        .map(|p| BowenYork { mass: p.mass, position: [p.position[0] - o[0], p.position[1] - o[1], p.position[2] - o[2]], momentum: p.momentum, spin: p.spin })
                        .collect();
                    let (n, h) = (r.levels[l].n(), r.levels[l].h());
                    let data = BowenYorkData::solve(local, n, h, 1e-10)?;
                    r.levels[l].fill_from_adm(data.adm(lapse));
                }
            }
        }
        // the star's spacetime on its one level (the fluid itself is set up by the fluid branch of run_with)
        InitialDataSpec::Tov { k, gamma, rho_c, .. } => {
            let tov = crate::fluid3d::Tov::solve(*k, *gamma, *rho_c);
            r.levels[0].fill_from_adm(|x| tov.at(x).0);
        }
        InitialDataSpec::Other { kind, .. } => return Err(format!("initial data kind '{kind}' is provided by a study's crate, not by the package")),
    }
    let _ = psi;
    Ok(r)
}

/// Checks that need the levels' geometry: every horizon search must start inside its level, with
/// the four cells of margin the finder's stencils need (the start is 1.3 × r0 about its centre).
pub fn validate(rf: &RunFile) -> Result<(), String> {
    let g = &rf.grid;
    let punctures: Vec<[f64; 3]> = match &rf.initial_data {
        InitialDataSpec::Punctures(ps) => ps.iter().map(|p| p.position).collect(),
        _ => Vec::new(),
    };
    for (i, o) in rf.observe.iter().enumerate() {
        if o.kind != "horizon" {
            continue;
        }
        let l = key_usize(o, "level", g.levels).clamp(1, g.levels) - 1;
        let h = g.spacing / (1u64 << l) as f64;
        let half = (g.points - 1) as f64 / 2.0 * h;
        let centre = match o.keys.get("puncture").and_then(|v| v.as_integer()) {
            Some(k) if k >= 1 && (k as usize) <= punctures.len() => punctures[k as usize - 1],
            Some(k) => return Err(format!("[[observe {}]] puncture = {k}: there are {} punctures", i + 1, punctures.len())),
            None => g.centre,
        };
        let off = (0..3).map(|a| (centre[a] - g.centre[a]).abs()).fold(0.0, f64::max);
        let reach = 1.3 * key_f64(o, "r0", 1.0) + off;
        if reach > half - 4.0 * h {
            return Err(format!(
                "[[observe {}]] horizon: the search starts at radius {:.3} about its centre, which needs a level of half-width ≥ {:.3}; level {} has {half:.3}: lower r0 or choose a coarser level",
                i + 1,
                1.3 * key_f64(o, "r0", 1.0),
                reach + 4.0 * h,
                l + 1
            ));
        }
    }
    Ok(())
}

/// What `nr-run check` reports: levels, points, memory, observers.
pub fn describe(rf: &RunFile) -> String {
    let g = &rf.grid;
    let pts = g.points.pow(3) * g.levels;
    let mut s = format!(
        "{} level(s) of {}³, spacing {:.4} … {:.4}, half-width {:.3} … {:.3}, {:.3} M points, about {:.2} GB",
        g.levels,
        g.points,
        g.spacing,
        g.spacing / (1u64 << (g.levels - 1)) as f64,
        (g.points - 1) as f64 / 2.0 * g.spacing,
        (g.points - 1) as f64 / 2.0 * g.spacing / (1u64 << (g.levels - 1)) as f64,
        pts as f64 / 1e6,
        pts as f64 * 22.0 * 8.0 * 6.0 / 1e9
    );
    s += &format!("; t_end {}, dt {}; observers: {}", rf.evolution.t_end, rf.evolution.courant * g.spacing, rf.observe.iter().map(|o| o.kind.as_str()).collect::<Vec<_>>().join(", "));
    s
}

/// Run `rf`, writing `out_dir/<name>.h5`. `attrs` go into the file (version, git commit, run file).
/// Checkpointing of a run.
#[derive(Clone, Debug)]
pub struct RunOptions {
    /// Minutes between checkpoints (written atomically to `<out>/checkpoints/<name>.ckpt`, the
    /// previous one kept as `.prev`); a run started again resumes from it.
    pub checkpoint_minutes: f64,
    /// Stop (with a checkpoint) after this many coarse steps: for tests of stop and resume.
    pub stop_after_steps: Option<usize>,
    /// The GPU stepper for stars (`[evolution] device = "gpu"`), supplied by a program that links the
    /// GPU crate (`nr-run`: `numerical_relativity_gpu::star_stepper`).
    pub star_gpu: Option<StarStepperFactory>,
    /// The GPU stepper for every other run (`[evolution] device = "gpu"`: a refined hierarchy, e.g.
    /// black holes), supplied by a program that links the GPU crate (`nr-run`:
    /// `numerical_relativity_gpu::refined_stepper`).
    pub refined_gpu: Option<RefinedStepperFactory>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self { checkpoint_minutes: 15.0, stop_after_steps: None, star_gpu: None, refined_gpu: None }
    }
}

/// A star evolved elsewhere than in the processor objects (on the GPU), equal to them bit for bit.
pub trait StarStepper {
    /// One TVD RK3 step (coupled, or the fluid alone for a Cowling run).
    fn step(&mut self, dt: f64) -> Result<(), String>;
    /// Copy the current state into the processor objects (grid and fluid), for observers and
    /// checkpoints.
    fn download_into(&mut self, fz: &mut crate::fluid3d::FluidZ4c) -> Result<(), String>;
}

/// A refined hierarchy evolved elsewhere than in the processor objects (on the GPU), equal to them bit
/// for bit. The runner copies back only what it needs: the shift for puncture tracking at every step,
/// level 0 at every step when a Ψ₄ flux is accumulated, everything for observers and checkpoints.
pub trait RefinedStepper {
    /// One coarse step (finer levels take 2^l steps), as `Refined::step`.
    fn step(&mut self, dt: f64, params: &crate::z4c::Z4cParams, eps_ko: f64) -> Result<(), String>;
    /// Copy the whole state into `r` (fields of every level, time, origins, time history).
    fn download_into(&mut self, r: &mut crate::refinement::Refined) -> Result<(), String>;
    /// Copy the fields of level `l` into `r.levels[l]`.
    fn download_level(&mut self, l: usize, r: &mut crate::refinement::Refined) -> Result<(), String>;
    /// Copy the shift β^i of every level into `r` (the other fields stay as they are).
    fn download_shift(&mut self, r: &mut crate::refinement::Refined) -> Result<(), String>;
    /// Replace the state by `r`'s (after moving levels on the processor).
    fn upload_from(&mut self, r: &crate::refinement::Refined) -> Result<(), String>;
}

/// Makes a [`RefinedStepper`] from the processor hierarchy (the state to start from).
pub type RefinedStepperFactory = fn(&crate::refinement::Refined) -> Result<Box<dyn RefinedStepper>, String>;

/// Makes a [`StarStepper`] from the processor objects (the state to start from) and the Cowling flag.
pub type StarStepperFactory = fn(&crate::fluid3d::FluidZ4c, bool) -> Result<Box<dyn StarStepper>, String>;

/// A little-endian byte stream for checkpoints.
struct Ck(Vec<u8>);
impl Ck {
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f64s(&mut self, v: &[f64]) {
        self.u64(v.len() as u64);
        for x in v {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
    }
    fn bytes(&mut self, v: &[u8]) {
        self.u64(v.len() as u64);
        self.0.extend_from_slice(v);
    }
}
struct CkRead<'a>(&'a [u8], usize);
impl CkRead<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let s = self.0.get(self.1..self.1 + n).ok_or("checkpoint is truncated")?;
        self.1 += n;
        Ok(s)
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f64s(&mut self) -> Result<Vec<f64>, String> {
        let n = self.u64()? as usize;
        let b = self.take(8 * n)?;
        Ok(b.chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u64()? as usize;
        Ok(self.take(n)?.to_vec())
    }
}
const CK_MAGIC: &[u8; 8] = b"NRCKPT03";
/// The previous format (without the horizon surfaces), still read.
const CK_MAGIC_02: &[u8; 8] = b"NRCKPT02";

/// The mutable state of a run between steps.
struct RunState {
    step: usize,
    tracked: Vec<[f64; 3]>,
    guesses: Vec<f64>,
    next: Vec<f64>,
    flux_states: Vec<Option<(Vec<f64>, f64)>>,
    /// Per observer: the last common horizon found (its Y_lm coefficients), the next search's start.
    horizon_coefs: Vec<Option<Vec<f64>>>,
}

fn save_checkpoint(path: &Path, identity: &str, r: &Refined, st: &RunState, out: &RunOutput) -> Result<(), String> {
    let mut c = Ck(CK_MAGIC.to_vec());
    c.bytes(identity.as_bytes());
    c.u64(st.step as u64);
    let (t, origins, older) = r.checkpoint_state();
    c.f64s(&[t]);
    c.f64s(&origins.iter().flatten().copied().collect::<Vec<_>>());
    for o in &older {
        match o {
            Some(v) => {
                c.u64(1);
                c.f64s(v);
            }
            None => c.u64(0),
        }
    }
    for g in &r.levels {
        c.f64s(g.raw());
    }
    c.f64s(&st.tracked.iter().flatten().copied().collect::<Vec<_>>());
    c.f64s(&st.guesses);
    c.f64s(&st.next);
    for f in &st.flux_states {
        match f {
            Some((v, e)) => {
                c.u64(1);
                c.f64s(v);
                c.f64s(&[*e]);
            }
            None => c.u64(0),
        }
    }
    for h in &st.horizon_coefs {
        match h {
            Some(v) => {
                c.u64(1);
                c.f64s(v);
            }
            None => c.u64(0),
        }
    }
    c.bytes(&out.to_bytes()?);
    let tmp = path.with_extension("ckpt.tmp");
    std::fs::write(&tmp, &c.0).map_err(|e| format!("{}: {e}", tmp.display()))?;
    if path.exists() {
        std::fs::rename(path, path.with_extension("ckpt.prev")).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

fn load_checkpoint(path: &Path, identity: &str, r: &mut Refined, n_obs: usize) -> Result<Option<(RunState, RunOutput)>, String> {
    let Ok(bytes) = std::fs::read(path) else { return Ok(None) };
    let mut c = CkRead(&bytes, 0);
    let magic = c.take(8)?;
    let v3 = magic == CK_MAGIC;
    if !v3 && magic != CK_MAGIC_02 {
        return Err(format!("{}: not a format-2 checkpoint", path.display()));
    }
    if c.bytes()? != identity.as_bytes() {
        return Err(format!("{}: written by a different run file; remove it to start again", path.display()));
    }
    let step = c.u64()? as usize;
    let t = c.f64s()?[0];
    let o = c.f64s()?;
    let origins: Vec<[f64; 3]> = o.chunks(3).map(|v| [v[0], v[1], v[2]]).collect();
    let mut older = Vec::new();
    for _ in 0..r.levels.len() {
        older.push(if c.u64()? == 1 { Some(c.f64s()?) } else { None });
    }
    for g in r.levels.iter_mut() {
        let v = c.f64s()?;
        if v.len() != g.raw().len() {
            return Err("checkpoint: grid sizes differ".into());
        }
        g.raw_mut().copy_from_slice(&v);
    }
    r.restore_state(t, origins, older);
    let tr = c.f64s()?;
    let tracked = tr.chunks(3).map(|v| [v[0], v[1], v[2]]).collect();
    let guesses = c.f64s()?;
    let next = c.f64s()?;
    let mut flux_states = Vec::new();
    for _ in 0..n_obs {
        flux_states.push(if c.u64()? == 1 { Some((c.f64s()?, c.f64s()?[0])) } else { None });
    }
    let mut horizon_coefs = vec![None; n_obs];
    if v3 {
        for h in horizon_coefs.iter_mut() {
            *h = if c.u64()? == 1 { Some(c.f64s()?) } else { None };
        }
    }
    let out = RunOutput::from_bytes(c.bytes()?)?;
    Ok(Some((RunState { step, tracked, guesses, next, flux_states, horizon_coefs }, out)))
}

/// Run `rf` with checkpoints every 15 minutes; see [`run_with`].
pub fn run(rf: &RunFile, name: &str, out_dir: &Path, attrs: &[(&str, &str)], log: impl FnMut(&str)) -> Result<(), String> {
    run_with(rf, name, out_dir, attrs, &RunOptions::default(), log)
}

/// Run `rf`, writing `out_dir/<name>.h5`; resumes from `out_dir/checkpoints/<name>.ckpt` if a
/// checkpoint of the same run file exists, and removes it when the run is complete.
pub fn run_with(rf: &RunFile, name: &str, out_dir: &Path, attrs: &[(&str, &str)], opts: &RunOptions, mut log: impl FnMut(&str)) -> Result<(), String> {
    if let InitialDataSpec::Tov { .. } = rf.initial_data {
        return run_fluid(rf, name, out_dir, attrs, opts, log);
    }
    validate(rf)?;
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let path = out_dir.join(format!("{name}.h5"));
    let ck_dir = out_dir.join("checkpoints");
    std::fs::create_dir_all(&ck_dir).map_err(|e| format!("{}: {e}", ck_dir.display()))?;
    let ck_path = ck_dir.join(format!("{name}.ckpt"));
    let identity = format!("{rf:?}");
    let mut r = build(rf)?;
    let punctures: Vec<[f64; 3]> = match &rf.initial_data {
        InitialDataSpec::Punctures(ps) => ps.iter().map(|p| p.position).collect(),
        _ => Vec::new(),
    };
    let mut tracked = punctures.clone();
    let total_mass: f64 = match &rf.initial_data {
        InitialDataSpec::Punctures(ps) => ps.iter().map(|p| p.mass).sum(),
        _ => 0.0,
    };
    let mut out = RunOutput::new();
    for (k, v) in attrs {
        out.set_attr(k, v);
    }
    // declare the series
    let names: Vec<String> = rf
        .observe
        .iter()
        .enumerate()
        .map(|(i, o)| if rf.observe.iter().filter(|p| p.kind == o.kind).count() > 1 { format!("{}_{}", o.kind, i + 1) } else { o.kind.clone() })
        .collect();
    for (o, n) in rf.observe.iter().zip(&names) {
        let cols: Vec<String> = match o.kind.as_str() {
            "constraints" => vec!["t".into(), "H_rms".into(), "M_rms".into()],
            "adm" => vec!["t".into(), "M_ADM".into(), "J_z".into()],
            "horizon" => vec!["t".into(), "M_irr".into(), "mean_radius".into(), "residual".into()],
            "track" => std::iter::once("t".to_string()).chain((1..=tracked.len()).flat_map(|i| [format!("x{i}"), format!("y{i}"), format!("z{i}")])).collect(),
            "psi4" => vec!["t".into(), "abs_psi4_20".into(), "abs_psi4_22".into(), "E_rad".into()],
            k => return Err(format!("observer {k}")),
        };
        let refs: Vec<&str> = cols.iter().map(|c| c.as_str()).collect();
        out.declare(n, &refs);
    }
    // per-observer state
    let fine = r.levels.len() - 1;
    let mut guesses: Vec<f64> = rf.observe.iter().map(|o| key_f64(o, "r0", 1.0)).collect();
    let mut horizon_coefs: Vec<Option<Vec<f64>>> = vec![None; rf.observe.len()];
    let mut fluxes: Vec<Option<(crate::sphere::SphereQuadrature, crate::psi4::Psi4Flux, f64)>> = rf
        .observe
        .iter()
        .map(|o| {
            (o.kind == "psi4").then(|| {
                let s = crate::sphere::SphereQuadrature::new(key_f64(o, "radius", 0.8 * half_width(&r, 0)), key_usize(o, "n_theta", 12));
                (s.clone(), crate::psi4::Psi4Flux::new(s), 0.0)
            })
        })
        .collect();
    let dt = rf.evolution.courant * rf.grid.spacing;
    let steps = (rf.evolution.t_end / dt).round() as usize;
    let mut next: Vec<f64> = vec![0.0; rf.observe.len()];
    let mut first = 0usize;
    if let Some((st, saved)) = load_checkpoint(&ck_path, &identity, &mut r, rf.observe.len())? {
        log(&format!("{name}: resuming at step {} (t = {})", st.step, st.step as f64 * dt));
        first = st.step;
        tracked = st.tracked;
        guesses = st.guesses;
        horizon_coefs = st.horizon_coefs;
        next = st.next;
        for (f, saved_f) in fluxes.iter_mut().zip(st.flux_states) {
            if let (Some(f), Some((v, e))) = (f.as_mut(), saved_f) {
                f.1.restore_state(&v);
                f.2 = e;
            }
        }
        out = saved;
    }
    // on the GPU the processor hierarchy is brought up to date only where the runner reads it: the
    // shift after every step (tracking), level 0 at every step when a flux is accumulated, all of it
    // for observers and checkpoints; the steps are the same, so the output is the same bit for bit
    let mut gpu = match rf.evolution.device.as_str() {
        "gpu" => {
            let make = opts.refined_gpu.ok_or("[evolution] device = \"gpu\": this program has no GPU stepper (use nr-run)")?;
            log(&format!("{name}: evolving on the GPU"));
            Some(make(&r)?)
        }
        _ => None,
    };
    let start = std::time::Instant::now();
    let mut last_write = std::time::Instant::now();
    let mut last_ck = std::time::Instant::now();
    for s in first..=steps {
        let t = s as f64 * dt;
        // checkpoint at the start of a step (before its observations), so a resume repeats nothing
        let stop_now = opts.stop_after_steps.is_some_and(|k| s == k && s > first);
        let ck_due = s > first && (stop_now || last_ck.elapsed().as_secs_f64() > 60.0 * opts.checkpoint_minutes);
        let mut fresh = true;
        if let Some(g) = gpu.as_mut() {
            let obs_due = rf.observe.iter().enumerate().any(|(i, _)| t + 1e-9 >= next[i]);
            fresh = s == first || ck_due || obs_due || s == steps;
            if s > first {
                if fresh {
                    g.download_into(&mut r)?;
                } else if fluxes.iter().any(|f| f.is_some()) {
                    g.download_level(0, &mut r)?;
                }
            }
        }
        if ck_due {
            let st = RunState {
                step: s,
                tracked: tracked.clone(),
                guesses: guesses.clone(),
                horizon_coefs: horizon_coefs.clone(),
                next: next.clone(),
                flux_states: fluxes.iter().map(|f| f.as_ref().map(|f| (f.1.checkpoint_state(), f.2))).collect(),
            };
            save_checkpoint(&ck_path, &identity, &r, &st, &out)?;
            out.write(&path)?;
            last_ck = std::time::Instant::now();
            if stop_now {
                log(&format!("== {name}: stopped at step {s} with a checkpoint"));
                return Ok(());
            }
        }
        // Ψ₄ is accumulated every step for the energy integral
        for f in fluxes.iter_mut().flatten() {
            let c = &r.levels[0];
            let psi4 = crate::psi4::sample_psi4(&c.weyl_fields(), c.n(), c.h(), &f.0);
            let (de, _) = f.1.add(&psi4, dt);
            f.2 += de * dt;
        }
        for (i, o) in rf.observe.iter().enumerate() {
            if t + 1e-9 < next[i] {
                continue;
            }
            next[i] += o.every;
            let row: Vec<f64> = match o.kind.as_str() {
                "constraints" => {
                    let l = key_usize(o, "level", fine + 1).clamp(1, fine + 1) - 1;
                    let hw = half_width(&r, l);
                    let c = r.levels[l].constraints_in_shell([0.0; 3], key_f64(o, "r_in", 0.0), key_f64(o, "r_out", 0.8 * hw));
                    vec![t, c.hamiltonian_rms, c.momentum_rms]
                }
                "adm" => {
                    let (rad, nt) = (key_f64(o, "radius", 0.8 * half_width(&r, 0)), key_usize(o, "n_theta", 16));
                    vec![t, r.levels[0].adm_mass(rad, nt), r.levels[0].adm_angular_momentum_z(rad, nt)]
                }
                "horizon" => {
                    let l = key_usize(o, "level", fine + 1).clamp(1, fine + 1) - 1;
                    let o_l = r.origin(l);
                    let centre = match o.keys.get("puncture").and_then(|v| v.as_integer()) {
                        Some(k) if k >= 1 && (k as usize) <= tracked.len() => tracked[k as usize - 1],
                        _ => rf.grid.centre,
                    };
                    let local = [centre[0] - o_l[0], centre[1] - o_l[1], centre[2] - o_l[2]];
                    let hs = HorizonSettings { l_max: key_usize(o, "l_max", 6), n_theta: 2 * key_usize(o, "l_max", 6) + 2, tol: 1e-7, ..Default::default() };
                    // the common horizon of several punctures (no `puncture` key): from the last surface
                    // found, else from ellipsoids along the punctures' axis (find_common_horizon)
                    let common = !o.keys.contains_key("puncture") && tracked.len() >= 2;
                    let found = if common {
                        let warm = horizon_coefs[i].clone().filter(|c| c.len() == (hs.l_max + 1) * (hs.l_max + 1)).and_then(|c| crate::horizon::find_horizon_from(&r.levels[l], local, c, &hs));
                        warm.or_else(|| {
                            let pl: Vec<[f64; 3]> = tracked.iter().map(|p| [p[0] - o_l[0], p[1] - o_l[1], p[2] - o_l[2]]).collect();
                            crate::horizon::find_common_horizon(&r.levels[l], local, &pl, total_mass, &hs)
                        })
                    } else {
                        find_horizon(&r.levels[l], local, guesses[i] * 1.3, &hs)
                    };
                    if common {
                        horizon_coefs[i] = found.as_ref().map(|h| h.coefficients.clone());
                    }
                    match found {
                        Some(h) => {
                            guesses[i] = h.mean_radius;
                            vec![t, h.irreducible_mass, h.mean_radius, h.max_expansion]
                        }
                        None => vec![t, f64::NAN, f64::NAN, f64::NAN],
                    }
                }
                "track" => std::iter::once(t).chain(tracked.iter().flat_map(|p| *p)).collect(),
                "psi4" => {
                    let f = fluxes[i].as_ref().unwrap();
                    let c = &r.levels[0];
                    let psi4 = crate::psi4::sample_psi4(&c.weyl_fields(), c.n(), c.h(), &f.0);
                    let m = |l: i64, mm: i64| {
                        let v = crate::psi4::psi4_mode(&f.0, &psi4, l, mm);
                        (v[0] * v[0] + v[1] * v[1]).sqrt()
                    };
                    vec![t, m(2, 0), m(2, 2), f.2]
                }
                _ => unreachable!(),
            };
            out.push(&names[i], &row);
        }
        if s % 10 == 0 {
            log(&format!("{name}: t = {t:.3} / {} ({:.0} s)", rf.evolution.t_end, start.elapsed().as_secs_f64()));
        }
        let finite = !fresh || r.levels.iter().all(|g| g.raw().iter().all(|v| v.is_finite()));
        if !finite {
            out.set_attr("result", &format!("non-finite state at t = {t}"));
            out.write(&path)?;
            return Err(format!("non-finite state at t = {t}"));
        }
        if last_write.elapsed().as_secs() > 300 {
            out.write(&path)?;
            last_write = std::time::Instant::now();
        }
        if s < steps {
            match gpu.as_mut() {
                Some(g) => {
                    g.step(dt, &rf.gauge.params, rf.evolution.dissipation)?;
                    if !tracked.is_empty() {
                        g.download_shift(&mut r)?;
                    }
                }
                None => r.step(dt, &rf.gauge.params, rf.evolution.dissipation),
            }
            for p in tracked.iter_mut() {
                *p = r.track(*p, dt);
            }
            // moving boxes: the refined levels follow their target (whole parent cells at a time);
            // on the GPU the move goes through the processor hierarchy
            if let Some(f) = rf.grid.follow {
                let target = match f {
                    crate::runfile::Follow::Puncture(k) => tracked[k - 1],
                    crate::runfile::Follow::Mean => {
                        let k = tracked.len() as f64;
                        std::array::from_fn(|a| tracked.iter().map(|p| p[a]).sum::<f64>() / k)
                    }
                };
                if r.needs_follow(rf.grid.follow_from, target) {
                    if let Some(g) = gpu.as_mut() {
                        g.download_into(&mut r)?;
                    }
                    let t_now = (s + 1) as f64 * dt;
                    r.try_follow(rf.grid.follow_from, target).map_err(|e| format!("t = {t_now}: {e}"))?;
                    if let Some(g) = gpu.as_mut() {
                        g.upload_from(&r)?;
                    }
                }
            }
        }
    }
    out.set_attr("result", &format!("completed to t = {}", rf.evolution.t_end));
    out.write(&path)?;
    // the results are on disk: the checkpoint is no longer needed
    for p in [ck_path.clone(), ck_path.with_extension("ckpt.prev")] {
        let _ = std::fs::remove_file(p);
    }
    log(&format!("== {name}: completed in {:.0} s, {}", start.elapsed().as_secs_f64(), path.display()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small single-black-hole run file runs end to end and writes every observer.
    #[test]
    fn runs_a_small_puncture_file() {
        let text = r#"
format = 2
[grid]
spacing = 0.4
points = 25
levels = 3
[initial_data]
kind = "punctures"
[[initial_data.puncture]]
mass = 1.0
position = [0.05, 0.05, 0.05]
[gauge]
initial_lapse = "pre-collapsed"
[evolution]
t_end = 0.4
[[observe]]
kind = "constraints"
every = 0.2
r_in = 1.5
r_out = 2.2
[[observe]]
kind = "horizon"
every = 0.4
puncture = 1
r0 = 0.55
[[observe]]
kind = "track"
every = 0.2
[[observe]]
kind = "adm"
every = 0.4
radius = 3.5
"#;
        let rf = crate::runfile::parse(text).unwrap();
        let dir = std::env::temp_dir().join(format!("nr_runner_{}", std::process::id()));
        run(&rf, "bh", &dir, &[("run_file", text)], |_| {}).unwrap();
        let o = RunOutput::read(&dir.join("bh.h5")).unwrap();
        assert_eq!(o.series("constraints").unwrap().rows.len(), 3);
        let h = &o.series("horizon").unwrap().rows;
        assert!(h.iter().all(|r| (r[1] - 1.0).abs() < 0.05), "M_irr {h:?}");
        assert_eq!(o.series("track").unwrap().columns, ["t", "x1", "y1", "z1"]);
        assert!(o.attr("result").unwrap().starts_with("completed"));
        assert_eq!(o.attr("run_file"), Some(text));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A TOV star from a run file (0.3 item 4), coupled and Cowling: the fluid observer, its
    /// equilibrium over a short run, and a stop-and-resume equal to the straight run bit for bit.
    #[test]
    fn a_star_from_a_run_file() {
        let text = r#"
format = 2
[grid]
spacing = 0.5
points = 41
[initial_data]
kind = "tov"
rho_c = 1.28e-3
[evolution]
t_end = 1.5
[[observe]]
kind = "fluid"
every = 0.5
[[observe]]
kind = "constraints"
every = 0.5
r_out = 6.0
"#;
        let base = std::env::temp_dir().join(format!("nr_star_{}", std::process::id()));
        for cowling in [false, true] {
            let t = if cowling { text.replace("t_end = 1.5", "t_end = 1.5\ncowling = true") } else { text.to_string() };
            let rf = crate::runfile::parse(&t).unwrap();
            let (a, b) = (base.join(format!("straight{cowling}")), base.join(format!("resumed{cowling}")));
            run(&rf, "star", &a, &[], |_| {}).unwrap();
            run_with(&rf, "star", &b, &[], &RunOptions { checkpoint_minutes: 1e9, stop_after_steps: Some(5), star_gpu: None, refined_gpu: None }, |_| {}).unwrap();
            assert!(b.join("checkpoints/star.ckpt").exists());
            run(&rf, "star", &b, &[], |_| {}).unwrap();
            let (oa, ob) = (RunOutput::read(&a.join("star.h5")).unwrap(), RunOutput::read(&b.join("star.h5")).unwrap());
            let fa = oa.series("fluid").unwrap();
            assert_eq!(fa.columns, ["t", "rho_c", "rho_max", "rest_mass", "alpha_c"]);
            let (rho0, rho1) = (fa.rows[0][1], fa.rows.last().unwrap()[1]);
            assert!((rho1 / rho0 - 1.0).abs() < 0.01, "cowling {cowling}: central density {rho0} -> {rho1}");
            for name in ["fluid", "constraints"] {
                let (sa, sb) = (oa.series(name).unwrap(), ob.series(name).unwrap());
                assert_eq!(sa.rows.len(), sb.rows.len());
                for (ra, rb) in sa.rows.iter().zip(&sb.rows) {
                    assert!(ra.iter().zip(rb).all(|(x, y)| x.to_bits() == y.to_bits()), "{name}: {ra:?} vs {rb:?}");
                }
            }
            assert!(oa.attr("star").unwrap().contains(if cowling { "Cowling" } else { "Z4c" }));
        }
        // refinement with a star is refused, and cowling needs a fluid
        assert!(crate::runfile::parse(&text.replace("points = 41", "points = 41\nlevels = 2")).unwrap_err().contains("one level"));
        std::fs::remove_dir_all(&base).ok();
    }

    /// Stop halfway with a checkpoint, resume: the output equals the straight run's bit for bit,
    /// and the checkpoint is removed at the end. A checkpoint of another run file is refused.
    #[test]
    fn stop_and_resume_equals_a_straight_run() {
        let text = r#"
format = 2
[grid]
spacing = 0.4
points = 25
levels = 2
[initial_data]
kind = "punctures"
[[initial_data.puncture]]
mass = 1.0
position = [0.05, 0.05, 0.05]
[gauge]
initial_lapse = "pre-collapsed"
[evolution]
t_end = 0.8
[[observe]]
kind = "constraints"
every = 0.2
r_in = 1.5
r_out = 2.2
[[observe]]
kind = "track"
every = 0.1
[[observe]]
kind = "psi4"
every = 0.2
radius = 3.5
"#;
        let rf = crate::runfile::parse(text).unwrap();
        let base = std::env::temp_dir().join(format!("nr_resume_{}", std::process::id()));
        let (a, b) = (base.join("straight"), base.join("resumed"));
        run(&rf, "bh", &a, &[], |_| {}).unwrap();
        run_with(&rf, "bh", &b, &[], &RunOptions { checkpoint_minutes: 1e9, stop_after_steps: Some(4), star_gpu: None, refined_gpu: None }, |_| {}).unwrap();
        assert!(b.join("checkpoints/bh.ckpt").exists());
        // another run file must not resume from it
        let other = crate::runfile::parse(&text.replace("t_end = 0.8", "t_end = 1.2")).unwrap();
        assert!(run(&other, "bh", &b, &[], |_| {}).unwrap_err().contains("different run file"));
        run(&rf, "bh", &b, &[], |_| {}).unwrap();
        let (oa, ob) = (RunOutput::read(&a.join("bh.h5")).unwrap(), RunOutput::read(&b.join("bh.h5")).unwrap());
        for name in ["constraints", "track", "psi4"] {
            let (sa, sb) = (oa.series(name).unwrap(), ob.series(name).unwrap());
            assert_eq!(sa.rows.len(), sb.rows.len(), "{name}");
            for (ra, rb) in sa.rows.iter().zip(&sb.rows) {
                assert!(ra.iter().zip(rb).all(|(x, y)| x.to_bits() == y.to_bits()), "{name}: {ra:?} vs {rb:?}");
            }
        }
        assert!(!b.join("checkpoints/bh.ckpt").exists());
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn refuses_a_horizon_search_that_does_not_fit() {
        let text = "format = 2\n[grid]\nspacing = 0.4\npoints = 25\nlevels = 3\n[initial_data]\nkind = \"punctures\"\n[[initial_data.puncture]]\nmass = 1.0\nposition = [0.05, 0.05, 0.05]\n[evolution]\nt_end = 1.0\n[[observe]]\nkind = \"horizon\"\npuncture = 1\nr0 = 0.7\n";
        let err = validate(&crate::runfile::parse(text).unwrap()).unwrap_err();
        assert!(err.contains("lower r0"), "{err}");
        assert!(validate(&crate::runfile::parse(&text.replace("r0 = 0.7", "r0 = 0.55")).unwrap()).is_ok());
    }

    #[test]
    fn refuses_a_puncture_on_a_grid_point() {
        let text = "format = 2\n[grid]\nspacing = 0.4\npoints = 25\n[initial_data]\nkind = \"punctures\"\n[[initial_data.puncture]]\nmass = 1.0\n[evolution]\nt_end = 1.0\n";
        let err = build(&crate::runfile::parse(text).unwrap()).err().unwrap();
        assert!(err.contains("lies on a grid point"), "{err}");
    }
}

const CK_FLUID_MAGIC: &[u8; 8] = b"NRCKFL01";

/// The fluid branch of [`run_with`] (0.3 item 4): a polytropic TOV star on one level, the fluid
/// coupled to Z4c, or on the fixed spacetime with `[evolution] cowling = true`. Observers:
/// `constraints`, `adm` and `fluid` (t, ρ_c, ρ_max, rest mass, α_c). Checkpoints hold the grid, the
/// fluid's conserved and primitive variables (the primitives seed the next recovery, so a resumed
/// run equals an uninterrupted one bit for bit) and the output so far.
fn run_fluid(rf: &RunFile, name: &str, out_dir: &Path, attrs: &[(&str, &str)], opts: &RunOptions, mut log: impl FnMut(&str)) -> Result<(), String> {
    use crate::fluid::GammaLaw;
    use crate::fluid3d::{Fluid3d, FluidZ4c, Tov};
    let InitialDataSpec::Tov { k, gamma, rho_c, rho_atm } = rf.initial_data else { unreachable!() };
    for o in &rf.observe {
        if !["constraints", "adm", "fluid"].contains(&o.kind.as_str()) {
            return Err(format!("observer '{}' is not available for a star (constraints, adm, fluid)", o.kind));
        }
    }
    let g = &rf.grid;
    let tov = Tov::solve(k, gamma, rho_c);
    let half = (g.points - 1) as f64 / 2.0 * g.spacing;
    if half < 1.2 * tov.radius_isotropic {
        return Err(format!("[grid] half-width {half:.2} does not hold the star (isotropic radius {:.2}) with a margin: use at least {:.2}", tov.radius_isotropic, 1.2 * tov.radius_isotropic));
    }
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let path = out_dir.join(format!("{name}.h5"));
    let ck_dir = out_dir.join("checkpoints");
    std::fs::create_dir_all(&ck_dir).map_err(|e| format!("{}: {e}", ck_dir.display()))?;
    let ck_path = ck_dir.join(format!("{name}.ckpt"));
    let identity = format!("{rf:?}");
    let mut grid = Z4cGrid::new(g.points, g.spacing, crate::z4c_grid::Z4cBoundary::Sommerfeld);
    grid.set_radpower(Some(1.0));
    grid.fill_from_adm(|x| tov.at(x).0);
    let fluid = Fluid3d::new(GammaLaw { gamma }, &grid, rho_atm, |x| tov.at(x).1);
    let mut fz = FluidZ4c { grid, fluid, params: rf.gauge.params, eps_ko: rf.evolution.dissipation };
    let c = (g.points - 1) / 2;
    let mut out = RunOutput::new();
    for (k, v) in attrs {
        out.set_attr(k, v);
    }
    out.set_attr("star", &format!("TOV K = {k}, Gamma = {gamma}, rho_c = {rho_c}: M = {:.6}, R = {:.4} (areal), {}", tov.mass, tov.radius, if rf.evolution.cowling { "Cowling" } else { "coupled to Z4c" }));
    let names: Vec<String> = rf
        .observe
        .iter()
        .enumerate()
        .map(|(i, o)| if rf.observe.iter().filter(|p| p.kind == o.kind).count() > 1 { format!("{}_{}", o.kind, i + 1) } else { o.kind.clone() })
        .collect();
    for (o, n) in rf.observe.iter().zip(&names) {
        let cols: &[&str] = match o.kind.as_str() {
            "constraints" => &["t", "H_rms", "M_rms"],
            "adm" => &["t", "M_ADM", "J_z"],
            _ => &["t", "rho_c", "rho_max", "rest_mass", "alpha_c"],
        };
        out.declare(n, cols);
    }
    let dt = rf.evolution.courant * g.spacing;
    let steps = (rf.evolution.t_end / dt).round() as usize;
    let mut next: Vec<f64> = vec![0.0; rf.observe.len()];
    let mut first = 0usize;
    if let Ok(bytes) = std::fs::read(&ck_path) {
        let mut cr = CkRead(&bytes, 0);
        if cr.take(8)? != CK_FLUID_MAGIC {
            return Err(format!("{}: not a fluid checkpoint", ck_path.display()));
        }
        if cr.bytes()? != identity.as_bytes() {
            return Err(format!("{}: written by a different run file; remove it to start again", ck_path.display()));
        }
        first = cr.u64()? as usize;
        let raw = cr.f64s()?;
        if raw.len() != fz.grid.raw().len() {
            return Err("checkpoint: grid sizes differ".into());
        }
        fz.grid.raw_mut().copy_from_slice(&raw);
        let u = cr.f64s()?;
        let q = cr.f64s()?;
        fz.fluid.u = u.chunks(5).map(|v| [v[0], v[1], v[2], v[3], v[4]]).collect();
        fz.fluid.q = q.chunks(5).map(|v| [v[0], v[1], v[2], v[3], v[4]]).collect();
        next = cr.f64s()?;
        out = RunOutput::from_bytes(cr.bytes()?)?;
        log(&format!("{name}: resuming at step {first} (t = {})", first as f64 * dt));
    }
    // on the GPU, the processor objects are brought up to date only when an observer or a checkpoint
    // needs them (or at the end); the steps are the same, so the output is the same bit for bit
    let mut gpu = match rf.evolution.device.as_str() {
        "gpu" => {
            let make = opts.star_gpu.ok_or("[evolution] device = \"gpu\": this program has no GPU stepper (use nr-run)")?;
            log(&format!("{name}: evolving the star on the GPU"));
            Some(make(&fz, rf.evolution.cowling)?)
        }
        _ => None,
    };
    let start = std::time::Instant::now();
    let (mut last_write, mut last_ck) = (std::time::Instant::now(), std::time::Instant::now());
    for s in first..=steps {
        let t = s as f64 * dt;
        let stop_now = opts.stop_after_steps.is_some_and(|k| s == k && s > first);
        let ck_due = s > first && (stop_now || last_ck.elapsed().as_secs_f64() > 60.0 * opts.checkpoint_minutes);
        let mut fresh = true;
        if let Some(g) = gpu.as_mut() {
            let obs_due = rf.observe.iter().enumerate().any(|(i, _)| t + 1e-9 >= next[i]);
            fresh = s == first || ck_due || obs_due || s == steps;
            if fresh && s > first {
                g.download_into(&mut fz)?;
            }
        }
        if ck_due {
            let mut ck = Ck(CK_FLUID_MAGIC.to_vec());
            ck.bytes(identity.as_bytes());
            ck.u64(s as u64);
            ck.f64s(fz.grid.raw());
            ck.f64s(&fz.fluid.u.iter().flatten().copied().collect::<Vec<_>>());
            ck.f64s(&fz.fluid.q.iter().flatten().copied().collect::<Vec<_>>());
            ck.f64s(&next);
            ck.bytes(&out.to_bytes()?);
            let tmp = ck_path.with_extension("ckpt.tmp");
            std::fs::write(&tmp, &ck.0).map_err(|e| format!("{}: {e}", tmp.display()))?;
            std::fs::rename(&tmp, &ck_path).map_err(|e| format!("{}: {e}", ck_path.display()))?;
            out.write(&path)?;
            last_ck = std::time::Instant::now();
            if stop_now {
                log(&format!("== {name}: stopped at step {s} with a checkpoint"));
                return Ok(());
            }
        }
        for (i, o) in rf.observe.iter().enumerate() {
            if t + 1e-9 < next[i] {
                continue;
            }
            next[i] += o.every;
            let hw = half;
            let row: Vec<f64> = match o.kind.as_str() {
                "constraints" => {
                    let cs = fz.grid.constraints_in_shell([0.0; 3], key_f64(o, "r_in", 0.0), key_f64(o, "r_out", 0.8 * hw));
                    vec![t, cs.hamiltonian_rms, cs.momentum_rms]
                }
                "adm" => {
                    let (rad, nt) = (key_f64(o, "radius", 0.8 * hw), key_usize(o, "n_theta", 16));
                    vec![t, fz.grid.adm_mass(rad, nt), fz.grid.adm_angular_momentum_z(rad, nt)]
                }
                _ => {
                    let rho_max = fz.fluid.q.iter().fold(0.0f64, |m, q| m.max(q[0]));
                    vec![t, fz.fluid.central_density(), rho_max, fz.fluid.rest_mass(), fz.grid.get(c, c, c, crate::z4c::Z_ALPHA)]
                }
            };
            out.push(&names[i], &row);
        }
        if s % 10 == 0 {
            log(&format!("{name}: t = {t:.3} / {} ({:.0} s)", rf.evolution.t_end, start.elapsed().as_secs_f64()));
        }
        let finite = !fresh || fz.grid.raw().iter().all(|v| v.is_finite()) && fz.fluid.u.iter().flatten().all(|v| v.is_finite());
        if !finite {
            out.set_attr("result", &format!("non-finite state at t = {t}"));
            out.write(&path)?;
            return Err(format!("non-finite state at t = {t}"));
        }
        if last_write.elapsed().as_secs() > 300 {
            out.write(&path)?;
            last_write = std::time::Instant::now();
        }
        if s < steps {
            let r = match gpu.as_mut() {
                Some(g) => g.step(dt),
                None if rf.evolution.cowling => fz.fluid.step(dt),
                None => fz.step(dt),
            };
            if let Err(e) = r {
                out.set_attr("result", &format!("failed at t = {t}: {e}"));
                out.write(&path)?;
                return Err(format!("t = {t}: {e}"));
            }
        }
    }
    out.set_attr("result", &format!("completed to t = {}", rf.evolution.t_end));
    out.write(&path)?;
    let _ = std::fs::remove_file(&ck_path);
    log(&format!("== {name}: completed in {:.0} s, {}", start.elapsed().as_secs_f64(), path.display()));
    Ok(())
}
