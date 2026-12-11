//! Phase D: pump experiments from run files (research plan, M9).
//!
//! A *run file* fixes one scan point: the pump protocol, the grid, the
//! diagnostics and which codes to run (the nonlinear Z4c–Maxwell code and/or
//! the linear partner). Format: one `key = value` per line, `#` starts a
//! comment, unknown keys are errors, missing keys keep the Phase C baseline
//! ([`PhaseCConfig::baseline`]). Lists are comma separated. Example:
//!
//! ```text
//! # baseline protocol at ε ≈ 2·10⁻³
//! amplitude = 0.042426
//! h = 0.1486
//! half = 15
//! codes = nonlinear, linear
//! gpu = true
//! ```
//!
//! `integrator = lsrk` (with `gpu = true`) evolves with the low-storage RK of
//! the `gpu` crate instead of RK4: about half the GPU memory, so twice the
//! grid points fit (pump-rate runs at h ≈ 0.075).
//!
//! [`RunSpec::to_text`] writes every key, so writing, parsing and writing
//! again gives the same text (test R1). [`run_spec`] runs the codes with
//! checkpoints and writes the outputs (test R3); a point whose output exists
//! and has no checkpoint left is skipped, so a stopped scan restarts with the
//! same command.

use crate::phase_c::{run, run_linear, PhaseCConfig, PhaseCResult};
use crate::pump::{Focus, Polarisation};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

/// One scan point: the configuration and the codes to run.
#[derive(Debug, Clone)]
pub struct RunSpec {
    pub cfg: PhaseCConfig,
    pub nonlinear: bool,
    pub linear: bool,
}

fn list(v: &[f64]) -> String {
    v.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(", ")
}

impl RunSpec {
    /// Every key, in a fixed order (floats in Rust's shortest round-trip form).
    pub fn to_text(&self) -> String {
        let c = &self.cfg;
        let p = &c.protocol;
        let mut s = String::new();
        let codes: Vec<&str> = [(self.nonlinear, "nonlinear"), (self.linear, "linear")].iter().filter(|x| x.0).map(|x| x.1).collect();
        let pol = match p.polarisation {
            Polarisation::Linear => "linear",
            Polarisation::CircularPlus => "circular+",
            Polarisation::CircularMinus => "circular-",
            Polarisation::SpinAligned => "spin-aligned",
            Polarisation::SpinAnti => "spin-anti",
        };
        let _ = writeln!(s, "# protocol");
        let _ = writeln!(s, "emitters = {}", p.emitters);
        let _ = writeln!(s, "ring_radius = {}", p.ring_radius);
        let _ = writeln!(s, "impact_parameter = {}", p.impact_parameter);
        let _ = writeln!(s, "cycles = {}", p.cycles);
        let _ = writeln!(s, "interval = {}", p.interval);
        let _ = writeln!(s, "wavelength = {}", p.wavelength);
        let _ = writeln!(s, "width = {}", p.width);
        let _ = writeln!(s, "amplitude = {}", p.amplitude);
        let _ = writeln!(s, "polarisation = {pol}");
        let _ = writeln!(s, "tilt_degrees = {}", p.tilt_degrees);
        if p.focus == Focus::Emitter {
            let _ = writeln!(s, "focus = emitter");
        }
        let _ = writeln!(s, "# grid and evolution");
        let _ = writeln!(s, "h = {}", c.h);
        let _ = writeln!(s, "half = {}", c.half);
        let _ = writeln!(s, "t_end = {}", c.t_end);
        let _ = writeln!(s, "eps_ko = {}", c.eps_ko);
        let _ = writeln!(s, "kappa1 = {}", c.params.kappa1);
        let _ = writeln!(s, "kappa2 = {}", c.params.kappa2);
        let _ = writeln!(s, "eta = {}", c.params.eta);
        let _ = writeln!(s, "evolve_lapse = {}", c.params.evolve_lapse);
        if c.params.harmonic {
            let _ = writeln!(s, "harmonic = true");
        }
        let _ = writeln!(s, "evolve_shift = {}", c.params.evolve_shift);
        let _ = writeln!(s, "radpower = {}", c.radpower.map_or("none".to_string(), |v| format!("{v}")));
        let _ = writeln!(s, "# diagnostics");
        let _ = writeln!(s, "radii = {}", list(&c.radii));
        let _ = writeln!(s, "n_theta = {}", c.n_theta);
        let _ = writeln!(s, "cap_cos = {}", c.cap_cos);
        let _ = writeln!(s, "adm_radius = {}", c.adm_radius);
        let _ = writeln!(s, "inner_radii = {}", list(&c.inner_radii));
        if c.komar {
            let _ = writeln!(s, "komar = true");
        }
        let _ = writeln!(s, "sample_every = {}", c.sample_every);
        let _ = writeln!(s, "# execution");
        let _ = writeln!(s, "codes = {}", codes.join(", "));
        let _ = writeln!(s, "gpu = {}", c.gpu);
        let _ = writeln!(s, "integrator = {}", if c.lsrk { "lsrk" } else { "rk4" });
        match c.out_of_core {
            Some(0) => {
                let _ = writeln!(s, "out_of_core = auto");
            }
            Some(k) => {
                let _ = writeln!(s, "out_of_core = {k}");
            }
            None => {}
        }
        let _ = writeln!(s, "checkpoint_minutes = {}", c.checkpoint_minutes);
        s
    }

    /// Parse a run file (see the module documentation).
    pub fn parse(text: &str) -> Result<Self, String> {
        // missing keys keep the Phase C baseline; the amplitude (which sets ε)
        // must be given
        let mut spec = RunSpec { cfg: PhaseCConfig::baseline(f64::NAN), nonlinear: true, linear: false };
        for (no, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap().trim();
            if line.is_empty() {
                continue;
            }
            let (key, val) = line.split_once('=').ok_or(format!("line {}: expected key = value", no + 1))?;
            let (key, val) = (key.trim(), val.trim());
            let err = |what: &str| format!("line {}: {key}: {what} '{val}'", no + 1);
            let f = || val.parse::<f64>().map_err(|_| err("not a number"));
            let u = || val.parse::<usize>().map_err(|_| err("not an integer"));
            let b = || val.parse::<bool>().map_err(|_| err("not true/false"));
            let l = || -> Result<Vec<f64>, String> {
                if val.is_empty() {
                    return Ok(Vec::new());
                }
                val.split(',').map(|x| x.trim().parse::<f64>().map_err(|_| err("not a list of numbers"))).collect()
            };
            let c = &mut spec.cfg;
            match key {
                "emitters" => c.protocol.emitters = u()?,
                "ring_radius" => c.protocol.ring_radius = f()?,
                "impact_parameter" => c.protocol.impact_parameter = f()?,
                "cycles" => c.protocol.cycles = u()?,
                "interval" => c.protocol.interval = f()?,
                "wavelength" => c.protocol.wavelength = f()?,
                "width" => c.protocol.width = f()?,
                "amplitude" => c.protocol.amplitude = f()?,
                "polarisation" => {
                    c.protocol.polarisation = match val {
                        "linear" => Polarisation::Linear,
                        "circular+" => Polarisation::CircularPlus,
                        "circular-" => Polarisation::CircularMinus,
                        "spin-aligned" => Polarisation::SpinAligned,
                        "spin-anti" => Polarisation::SpinAnti,
                        _ => return Err(err("not linear/circular+/circular-/spin-aligned/spin-anti")),
                    }
                }
                "tilt_degrees" => c.protocol.tilt_degrees = f()?,
                "focus" => {
                    c.protocol.focus = match val {
                        "start" => Focus::Start,
                        "emitter" => Focus::Emitter,
                        _ => return Err(err("not start/emitter")),
                    }
                }
                "h" => c.h = f()?,
                "half" => c.half = f()?,
                "t_end" => c.t_end = f()?,
                "eps_ko" => c.eps_ko = f()?,
                "kappa1" => c.params.kappa1 = f()?,
                "kappa2" => c.params.kappa2 = f()?,
                "eta" => c.params.eta = f()?,
                "evolve_lapse" => c.params.evolve_lapse = b()?,
                // harmonic slicing ∂_t α = −α² K̂ instead of 1+log (review A8)
                "harmonic" => c.params.harmonic = b()?,
                "evolve_shift" => c.params.evolve_shift = b()?,
                "radpower" => c.radpower = if val == "none" { None } else { Some(f()?) },
                "radii" => c.radii = l()?,
                "n_theta" => c.n_theta = u()?,
                "cap_cos" => c.cap_cos = f()?,
                "adm_radius" => c.adm_radius = f()?,
                "inner_radii" => c.inner_radii = l()?,
                "komar" => c.komar = b()?,
                "out_of_core" => {
                    c.out_of_core = match val {
                        "no" | "false" => None,
                        "auto" | "yes" | "true" => Some(0),
                        v => Some(v.parse::<usize>().map_err(|_| err("not auto/no or a number of x-planes (at least 4)"))?),
                    }
                }
                "sample_every" => c.sample_every = u()?,
                "codes" => {
                    spec.nonlinear = false;
                    spec.linear = false;
                    for code in val.split(',').map(str::trim) {
                        match code {
                            "nonlinear" => spec.nonlinear = true,
                            "linear" => spec.linear = true,
                            _ => return Err(err("codes must be nonlinear and/or linear")),
                        }
                    }
                }
                "gpu" => c.gpu = b()?,
                "integrator" => {
                    c.lsrk = match val {
                        "rk4" => false,
                        "lsrk" => true,
                        _ => return Err(err("integrator must be rk4 or lsrk")),
                    }
                }
                "checkpoint_minutes" => c.checkpoint_minutes = f()?,
                _ => return Err(format!("line {}: unknown key {key}", no + 1)),
            }
        }
        let c = &spec.cfg;
        if c.protocol.amplitude.is_nan() {
            return Err("amplitude must be given".into());
        }
        if c.h <= 0.0 || c.half <= 0.0 || c.t_end <= 0.0 || c.sample_every == 0 || c.protocol.emitters == 0 {
            return Err("h, half, t_end, sample_every and emitters must be positive".into());
        }
        let p = &c.protocol;
        if !(0.0..90.0).contains(&p.tilt_degrees) {
            return Err("tilt_degrees must lie in [0, 90)".into());
        }
        if p.tilt_degrees != 0.0 && p.emitters % 2 != 0 {
            return Err("a tilted pump needs an even number of emitters".into());
        }
        if matches!(p.polarisation, Polarisation::SpinAligned | Polarisation::SpinAnti) && p.tilt_degrees == 0.0 {
            return Err("spin-aligned/spin-anti need tilt_degrees > 0 (in-plane packets have no spin along z)".into());
        }
        if c.lsrk && !c.gpu {
            return Err("integrator = lsrk needs gpu = true".into());
        }
        if let Some(k) = c.out_of_core {
            if !(c.gpu && c.lsrk) {
                return Err("out_of_core needs gpu = true and integrator = lsrk".into());
            }
            if k != 0 && k < 4 {
                return Err("out_of_core slabs need at least 4 x-planes".into());
            }
        }
        if c.radii.iter().chain([&c.adm_radius]).any(|&r| r >= c.half - 1.0) {
            return Err(format!("extraction and ADM radii must lie inside the box (half-width {})", c.half));
        }
        Ok(spec)
    }

    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Write `<dir>/<name>.csv` (time series) and append to `<dir>/summary.csv`
/// and `<dir>/ffi_summary.csv` (the Phase C formats; the time series has the
/// EM angular momentum `lz_r<r>` and the storage `S_r<r>` = J_z − L_z at the
/// inner radii and the ADM radius as extra columns at the end).
pub fn write_outputs(dir: &Path, name: &str, cfg: &PhaseCConfig, r: &PhaseCResult, seconds: f64, mut log: impl FnMut(&str)) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let csv_path = dir.join(format!("{name}.csv"));
    let tmp_path = dir.join(format!("{name}.csv.tmp"));
    let mut f = std::fs::File::create(&tmp_path)?;
    let mut head = String::from("t,adm_mass,adm_jz,theta_rms,alpha_min,em_energy");
    for r_in in &cfg.inner_radii {
        head += &format!(",jz_r{r_in}");
    }
    for rad in &cfg.radii {
        head += &format!(",P_R{rad},T_R{rad},Pcap_R{rad},Tcap_R{rad}");
    }
    let lradii: Vec<f64> = cfg.inner_radii.iter().copied().chain([cfg.adm_radius]).collect();
    for r_l in &lradii {
        head += &format!(",lz_r{r_l}");
    }
    for r_l in &lradii {
        head += &format!(",S_r{r_l}");
    }
    // Komar columns (run-file key `komar`, nonlinear code): J_K, the storage
    // S_K = J_K − L_z and the Killing-defect storage S_V on each inner sphere
    let ni = cfg.inner_radii.len();
    let komar = r.samples.first().is_some_and(|s| s.inner_jz.len() == 3 * ni);
    if komar {
        for (pre, _) in [("jk_r", 0), ("SK_r", 1), ("SV_r", 2)] {
            for r_in in &cfg.inner_radii {
                head += &format!(",{pre}{r_in}");
            }
        }
    }
    writeln!(f, "{head}")?;
    for s in &r.samples {
        let mut line = format!("{},{:.10e},{:.10e},{:.6e},{:.10},{:.10e}", s.t, s.adm_mass, s.adm_jz, s.theta_rms, s.alpha_min, s.em_energy);
        for j in &s.inner_jz[..ni] {
            line += &format!(",{j:.10e}");
        }
        for k in 0..cfg.radii.len() {
            line += &format!(",{:.6e},{:.6e},{:.6e},{:.6e}", s.power[k], s.torque[k], s.power_caps[k], s.torque_caps[k]);
        }
        for l in &s.em_jz {
            line += &format!(",{l:.10e}");
        }
        let jz: Vec<f64> = s.inner_jz[..ni].iter().copied().chain([s.adm_jz]).collect();
        for (j, l) in jz.iter().zip(&s.em_jz) {
            line += &format!(",{:.10e}", j - l);
        }
        if komar {
            let (jk, sv) = (&s.inner_jz[ni..2 * ni], &s.inner_jz[2 * ni..3 * ni]);
            for j in jk {
                line += &format!(",{j:.10e}");
            }
            for (j, l) in jk.iter().zip(&s.em_jz) {
                line += &format!(",{:.10e}", j - l);
            }
            for v in sv {
                line += &format!(",{v:.10e}");
            }
        }
        writeln!(f, "{line}")?;
    }
    let summary = dir.join("summary.csv");
    let new = !summary.exists();
    // the time series appears complete or not at all (review C2)
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp_path, &csv_path)?;
    let mut sf = std::fs::OpenOptions::new().create(true).append(true).open(&summary)?;
    if new {
        writeln!(sf, "name,n,h,amplitude,M_ctt,radius,E_rad,J_rad,E_caps,J_caps,seconds")?;
    }
    for k in 0..cfg.radii.len() {
        writeln!(
            sf,
            "{name},{},{:.4},{},{:.8e},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.0}",
            r.n,
            cfg.spacing(),
            cfg.protocol.amplitude,
            r.initial_mass,
            cfg.radii[k],
            r.energy[k],
            r.angular_momentum[k],
            r.energy_caps[k],
            r.angular_momentum_caps[k],
            seconds
        )?;
        log(&format!(
            "R = {}: E_rad = {:.4e}, J_rad = {:.4e}; caps: E = {:.4e}, J = {:.4e}",
            cfg.radii[k], r.energy[k], r.angular_momentum[k], r.energy_caps[k], r.angular_momentum_caps[k]
        ));
    }
    let ffi_path = dir.join("ffi_summary.csv");
    let new = !ffi_path.exists();
    let mut ff = std::fs::OpenOptions::new().create(true).append(true).open(&ffi_path)?;
    if new {
        writeln!(ff, "name,omega0,radius,E_ffi,J_ffi,E_caps_ffi,J_caps_ffi")?;
    }
    for (w0, per_radius) in &r.ffi {
        for (k, v) in per_radius.iter().enumerate() {
            writeln!(ff, "{name},{w0},{},{:.6e},{:.6e},{:.6e},{:.6e}", cfg.radii[k], v[0], v[1], v[2], v[3])?;
            log(&format!("FFI ω₀ = {w0}, R = {}: E = {:.4e}, J = {:.4e}; caps: E = {:.4e}, J = {:.4e}", cfg.radii[k], v[0], v[1], v[2], v[3]));
        }
    }
    Ok(())
}

/// Run the codes of `spec` under `name` (the linear run is `lin_<name>`),
/// resumable through checkpoints in `<dir>/checkpoints/`, and write the
/// outputs to `dir`. The run file itself is copied to `<dir>/<name>.run`.
pub fn run_spec(spec: &RunSpec, dir: &Path, name: &str, mut log: impl FnMut(&str)) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let jobs: Vec<(String, bool)> = [(spec.nonlinear, false), (spec.linear, true)]
        .iter()
        .filter(|j| j.0)
        .map(|&(_, lin)| (if lin { format!("lin_{name}") } else { name.to_string() }, lin))
        .collect();
    for (job, linear) in jobs {
        let mut cfg = spec.cfg.clone();
        let ckpt = dir.join("checkpoints").join(format!("{job}.ckpt"));
        let mut prev = ckpt.clone().into_os_string();
        prev.push(".prev");
        // finished earlier: output written and no checkpoint left
        if dir.join(format!("{job}.csv")).exists() && !ckpt.exists() && !std::path::Path::new(&prev).exists() {
            log(&format!("== {job}: already done ({}), skipped", dir.join(format!("{job}.csv")).display()));
            continue;
        }
        // the run-file copy describes the CSV next to it: write it only when a job really runs
        // (review C1), atomically
        write_atomic(&dir.join(format!("{name}.run")), spec.to_text().as_bytes())?;
        cfg.checkpoint = Some(ckpt.clone());
        let start = std::time::Instant::now();
        log(&format!("== {job}: n = {}, h = {:.4}, {}", cfg.n(), cfg.spacing(), if linear { "linear code" } else if cfg.gpu { "nonlinear, GPU" } else { "nonlinear, CPU" }));
        let r = if linear { run_linear(&cfg, |l| log(&format!("   [{job}] {l}"))) } else { run(&cfg, |l| log(&format!("   [{job}] {l}"))) };
        let secs = start.elapsed().as_secs_f64();
        write_outputs(dir, &job, &cfg, &r, secs, |l| log(&format!("   [{job}] {l}")))?;
        write_atomic(&dir.join(format!("{job}.provenance.txt")), provenance(spec).as_bytes())?;
        // only now, with the outputs on disk, the checkpoint goes (review C2)
        numerical_relativity::simulation::remove_checkpoint(&ckpt);
        log(&format!("== {job} done in {secs:.0} s"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// R1: writing, parsing and writing again gives the same text, and a
    /// hand-written file with comments and defaults parses as intended.
    #[test]
    fn run_file_round_trip() {
        let mut spec = RunSpec { cfg: PhaseCConfig::baseline(0.042426), nonlinear: true, linear: true };
        spec.cfg.h = 0.1486;
        spec.cfg.half = 15.0;
        spec.cfg.protocol.polarisation = Polarisation::CircularMinus;
        spec.cfg.protocol.cycles = 3;
        spec.cfg.radpower = None;
        spec.cfg.inner_radii = vec![0.5, 1.0, 2.0];
        spec.cfg.gpu = true;
        spec.cfg.lsrk = true;
        spec.cfg.komar = true;
        let text = spec.to_text();
        let again = RunSpec::parse(&text).unwrap();
        assert_eq!(again.to_text(), text);
        assert!(again.cfg.lsrk && text.contains("integrator = lsrk"));
        assert!(again.cfg.komar && text.contains("komar = true"));
        assert!(!RunSpec::parse("amplitude = 1").unwrap().cfg.komar, "no Komar columns by default");
        spec.cfg.protocol.polarisation = Polarisation::SpinAnti;
        spec.cfg.protocol.tilt_degrees = 45.0;
        spec.cfg.protocol.focus = Focus::Emitter;
        let text = spec.to_text();
        let again = RunSpec::parse(&text).unwrap();
        assert_eq!(again.to_text(), text);
        assert!(again.cfg.protocol.polarisation == Polarisation::SpinAnti && again.cfg.protocol.tilt_degrees == 45.0);
        assert_eq!(again.cfg.protocol.focus, Focus::Emitter);
        assert!(RunSpec::parse("amplitude = 1\npolarisation = spin-aligned").unwrap_err().contains("tilt"));
        assert!(RunSpec::parse("amplitude = 1\ntilt_degrees = 30\nemitters = 3").unwrap_err().contains("even"));
        assert_eq!(again.cfg.protocol.amplitude, 0.042426);
        assert_eq!(again.cfg.h, 0.1486);
        assert!(again.linear && again.nonlinear && again.cfg.gpu && again.cfg.radpower.is_none());

        let hand = "# a scan point\namplitude = 0.3   # ε ≈ 0.1\nhalf = 15\ncodes = linear\n\nimpact_parameter=2\n";
        let s = RunSpec::parse(hand).unwrap();
        assert_eq!(s.cfg.protocol.amplitude, 0.3);
        assert_eq!(s.cfg.protocol.impact_parameter, 2.0);
        assert!(s.linear && !s.nonlinear);
        assert_eq!(s.cfg.protocol.emitters, 4, "missing keys keep the baseline");
        assert_eq!(s.cfg.t_end, 24.0);
        assert!(RunSpec::parse("amplitud = 1").unwrap_err().contains("unknown key"));
        assert!(RunSpec::parse("amplitude = 1\nhalf = 9").unwrap_err().contains("inside the box"));
        assert!(RunSpec::parse("amplitude = 1\ncodes = both").is_err());
        assert!(RunSpec::parse("amplitude = 1\nintegrator = lsrk").unwrap_err().contains("needs gpu"));
        assert!(RunSpec::parse("amplitude = 1\ngpu = true\nintegrator = rk5").is_err());
        assert!(!RunSpec::parse("amplitude = 1").unwrap().cfg.lsrk, "RK4 by default");
        assert!(RunSpec::parse("half = 15").unwrap_err().contains("amplitude"));
        println!("R1 run file round trip: {} keys, identical after write–parse–write", text.lines().filter(|l| l.contains('=')).count());
    }

    /// R3: a short scan point runs end to end from a run file (both codes),
    /// writes parseable output without NaNs, and the storage columns equal
    /// J_z − L_z.
    #[test]
    fn short_run_end_to_end() {
        let text = "h = 0.4\nhalf = 10\nt_end = 0.8\nradii = 8\nn_theta = 8\nadm_radius = 8.5\ninner_radii = 1, 2\nsample_every = 2\ncodes = nonlinear, linear\namplitude = 0.05\nkomar = true\n";
        let spec = RunSpec::parse(text).unwrap();
        let dir = std::env::temp_dir().join(format!("phase_d_r3_{}", std::process::id()));
        run_spec(&spec, &dir, "r3", |l| println!("{l}")).unwrap();
        for name in ["r3", "lin_r3"] {
            let csv = std::fs::read_to_string(dir.join(format!("{name}.csv"))).unwrap();
            let mut lines = csv.lines();
            let head: Vec<&str> = lines.next().unwrap().split(',').collect();
            let rows: Vec<Vec<f64>> = lines.map(|l| l.split(',').map(|v| v.parse::<f64>().unwrap()).collect()).collect();
            assert!(rows.len() >= 2);
            let col = |k: &str| head.iter().position(|h| *h == k).unwrap();
            for row in &rows {
                assert_eq!(row.len(), head.len());
                assert!(row.iter().all(|v| v.is_finite()), "{name}: NaN in output");
                let (j, l, s) = (row[col("jz_r2")], row[col("lz_r2")], row[col("S_r2")]);
                assert!((s - (j - l)).abs() <= 1e-9 * j.abs().max(l.abs()).max(1e-30));
            }
            // Komar columns only for the nonlinear code; S_K = J_K − L_z
            assert_eq!(head.contains(&"SV_r2"), name == "r3", "{name}: Komar columns");
            if name == "r3" {
                for row in &rows {
                    let (jk, l, sk) = (row[col("jk_r2")], row[col("lz_r2")], row[col("SK_r2")]);
                    assert!((sk - (jk - l)).abs() <= 1e-9 * jk.abs().max(l.abs()).max(1e-30));
                }
                let r0 = &rows[0];
                println!(
                    "R3 Komar at t = 0: r = 2: J_ADM-form {:.4e}, J_K {:.4e}, L_z {:.4e}; S = {:.3e}, S_K = {:.3e}, S_V = {:.3e}",
                    r0[col("jz_r2")], r0[col("jk_r2")], r0[col("lz_r2")], r0[col("S_r2")], r0[col("SK_r2")], r0[col("SV_r2")]
                );
            }
            let last = rows.last().unwrap();
            println!(
                "R3 {name}: {} samples; at t = {}: J_z(2) = {:.3e}, L_z(2) = {:.3e}, S(2) = {:.3e}; J_ADM = {:.3e}, L_z(8.5) = {:.3e}",
                rows.len(), last[0], last[col("jz_r2")], last[col("lz_r2")], last[col("S_r2")], last[col("adm_jz")], last[col("lz_r8.5")]
            );
        }
        assert!(dir.join("r3.run").exists() && dir.join("summary.csv").exists() && dir.join("ffi_summary.csv").exists());
        assert!(!dir.join("checkpoints/r3.ckpt").exists(), "checkpoint not removed after completion");
        assert!(!dir.join("checkpoints/r3.ckpt.prev").exists(), "previous checkpoint not removed after completion");
        // a finished point is skipped when the file is run again
        let mut lines = Vec::new();
        run_spec(&spec, &dir, "r3", |l| lines.push(l.to_string())).unwrap();
        assert!(lines.iter().filter(|l| l.contains("already done")).count() == 2, "{lines:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Write a file atomically: to `<path>.tmp`, then rename.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

/// Where a result came from (review C6): crate version, git commit at build time, run file.
fn provenance(spec: &RunSpec) -> String {
    format!(
        "numerical-relativity-pump {}\ngit commit {}\n\n{}",
        env!("CARGO_PKG_VERSION"),
        option_env!("NR_GIT_COMMIT").unwrap_or("unknown"),
        spec.to_text()
    )
}
