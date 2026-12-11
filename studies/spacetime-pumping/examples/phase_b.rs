//! Phase B runs (research plan, M4b): the linear pump experiment.
//!
//! Usage: `cargo run --release -p simulation --example phase_b -- <name>...`
//! Names: baseline, baseline_fine, baseline_box, k2, k3, b0, slow_k1, slow_k2,
//! circular, baseline_noko, baseline_h010 (flux-loss diagnostics),
//! b2, any name with the suffix `_radii` (six extraction spheres, Gate B), or `all`.
//!
//! Each run writes `studies/spacetime-pumping/results/phase_b/<name>.csv` (time series) and
//! appends one line to `studies/spacetime-pumping/results/phase_b/summary.csv`.

use numerical_relativity_pump::phase_b::{run, PhaseBConfig, PhaseBResult};
use numerical_relativity_pump::pump::{Polarisation, PumpProtocol};
use std::fs;
use std::io::Write;
use std::time::Instant;

fn config(name: &str) -> PhaseBConfig {
    // Any run with the suffix `_radii` gets six extraction spheres R = 4..9
    // (Gate B: separate radiation from the near-zone field by a fit).
    if let Some(stem) = name.strip_suffix("_radii") {
        let mut c = config(if stem == "baseline" { "baseline" } else { stem });
        c.extraction = vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        return c;
    }
    let base = PumpProtocol::default();
    let mut cfg = match name {
        "baseline" => PhaseBConfig::for_protocol(base),
        "baseline_fine" => {
            let mut c = PhaseBConfig::for_protocol(base);
            c.h = base.wavelength / 12.0;
            c
        }
        "baseline_box" => {
            let mut c = PhaseBConfig::for_protocol(base);
            c.half *= 1.5;
            c
        }
        "k2" => PhaseBConfig::for_protocol(PumpProtocol { cycles: 2, ..base }),
        "k3" => PhaseBConfig::for_protocol(PumpProtocol { cycles: 3, ..base }),
        "b0" => PhaseBConfig::for_protocol(PumpProtocol { impact_parameter: 0.0, ..base }),
        "b2" => PhaseBConfig::for_protocol(PumpProtocol { impact_parameter: 2.0, ..base }),
        "slow_k1" => PhaseBConfig::for_protocol(PumpProtocol { interval: 3.0, ..base }),
        "slow_k2" => PhaseBConfig::for_protocol(PumpProtocol { interval: 3.0, cycles: 2, ..base }),
        "circular" => PhaseBConfig::for_protocol(PumpProtocol { polarisation: Polarisation::CircularPlus, ..base }),
        // Diagnostics for the GW flux loss between R = 5 and R = 7 (plan §"first look"):
        // without dissipation (damping vs dispersion), and with a finer grid
        // (≈ 7.5 points per gravitational wavelength instead of 5).
        "baseline_noko" => {
            let mut c = PhaseBConfig::for_protocol(base);
            c.eps_ko = 0.0;
            c
        }
        "baseline_h010" => {
            let mut c = PhaseBConfig::for_protocol(base);
            c.h = 0.1;
            c
        }
        other => panic!("unknown run {other}"),
    };
    cfg.sample_every = 2;
    cfg
}

const ALL: [&str; 9] = ["baseline", "k2", "k3", "b0", "slow_k1", "slow_k2", "circular", "baseline_fine", "baseline_box"];

fn write_series(name: &str, cfg: &PhaseBConfig, r: &PhaseBResult) -> std::io::Result<()> {
    let mut f = fs::File::create(format!("studies/spacetime-pumping/results/phase_b/{name}.csv"))?;
    let nr = cfg.extraction.len();
    write!(f, "t,em_ball,omega_centre,omega_qs,lorenz_ball,max_hbar")?;
    for k in 0..nr {
        let r = cfg.extraction[k];
        write!(f, ",P_sphere_R{r},tau_sphere_R{r},P_caps_R{r},tau_caps_R{r}")?;
    }
    writeln!(f)?;
    for s in &r.samples {
        write!(f, "{:.6},{:.9e},{:.9e},{:.9e},{:.6e},{:.6e}", s.t, s.em_ball, s.omega_centre, s.omega_qs, s.lorenz_ball, s.max_hbar)?;
        for k in 0..nr {
            write!(f, ",{:.9e},{:.9e},{:.9e},{:.9e}", s.sphere[k].gw_power, s.sphere[k].gw_torque_z, s.caps[k].gw_power, s.caps[k].gw_torque_z)?;
        }
        writeln!(f)?;
    }
    Ok(())
}

fn write_radiation(name: &str, r: &PhaseBResult) -> std::io::Result<()> {
    let mut f = fs::File::create(format!("studies/spacetime-pumping/results/phase_b/{name}_rad.csv"))?;
    writeln!(f, "# wave-zone radiation from the source integral: E_rad = {:.9e}, J_rad = {:.9e}", r.rad_energy, r.rad_angular_momentum)?;
    writeln!(f, "# sources inside |x| < R + 3 only: E_rad = {:.9e}, J_rad = {:.9e}", r.rad_energy_inner, r.rad_angular_momentum_inner)?;
    writeln!(f, "u,P")?;
    for (u, p) in &r.rad_power {
        writeln!(f, "{u:.6},{p:.9e}")?;
    }
    Ok(())
}

fn main() -> std::io::Result<()> {
    fs::create_dir_all("studies/spacetime-pumping/results/phase_b")?;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let names: Vec<&str> = if args.iter().any(|a| a == "all") { ALL.to_vec() } else { args.iter().map(|s| s.as_str()).collect() };
    let summary_path = "studies/spacetime-pumping/results/phase_b/summary.csv";
    let new_summary = !std::path::Path::new(summary_path).exists();
    let mut summary = fs::OpenOptions::new().create(true).append(true).open(summary_path)?;
    if new_summary {
        writeln!(
            summary,
            "name,n,h,half,emitters,cycles,interval,b,polarisation,injected_U,peak_em_ball,final_em_ball,\
             E_gw_sphere_R1,E_gw_sphere_R2,J_gw_sphere_R1,J_gw_sphere_R2,E_gw_caps_R1,E_gw_caps_R2,J_gw_caps_R1,J_gw_caps_R2,\
             omega_peak,omega_mean_pumping,lorenz_max,max_hbar_peak,wall_seconds"
        )?;
    }
    for name in names {
        let cfg = config(name);
        let p = cfg.protocol;
        eprintln!("== {name}: {:?}", p);
        let t0 = Instant::now();
        let r = run(&cfg, |line| eprintln!("   [{name}] {line}"));
        let wall = t0.elapsed().as_secs_f64();
        write_series(name, &cfg, &r)?;
        write_radiation(name, &r)?;
        eprintln!("   [{name}] wave-zone radiation: E_rad = {:.4e}, J_rad = {:.4e}", r.rad_energy, r.rad_angular_momentum);
        eprintln!("   [{name}] inner sources only: E_rad = {:.4e}, J_rad = {:.4e}", r.rad_energy_inner, r.rad_angular_momentum_inner);
        let e = |k: usize, caps: bool, torque: bool| {
            r.integrate(|s| {
                let f = if caps { s.caps[k] } else { s.sphere[k] };
                if torque { f.gw_torque_z } else { f.gw_power }
            })
        };
        let peak = r.samples.iter().map(|s| s.em_ball).fold(0.0, f64::max);
        let last = r.samples.last().unwrap();
        let t_last_fire = p.shots().last().unwrap().fire_time;
        let pumping: Vec<f64> = r.samples.iter().filter(|s| s.t >= 0.0 && s.t <= t_last_fire + p.ring_radius).map(|s| s.omega_centre).collect();
        let omega_mean = pumping.iter().sum::<f64>() / pumping.len().max(1) as f64;
        let omega_peak = r.samples.iter().map(|s| s.omega_centre).fold(0.0f64, |m, v| if v.abs() > m.abs() { v } else { m });
        let lorenz_max = r.samples.iter().map(|s| s.lorenz_ball).fold(0.0, f64::max);
        let hmax = r.samples.iter().map(|s| s.max_hbar).fold(0.0, f64::max);
        writeln!(
            summary,
            "{name},{},{},{},{},{},{},{},{:?},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.0}",
            r.n, cfg.h, cfg.half, p.emitters, p.cycles, p.interval, p.impact_parameter, p.polarisation,
            r.injected_energy, peak, last.em_ball,
            e(0, false, false), e(1, false, false), e(0, false, true), e(1, false, true),
            e(0, true, false), e(1, true, false), e(0, true, true), e(1, true, true),
            omega_peak, omega_mean, lorenz_max, hmax, wall
        )?;
        summary.flush()?;
        eprintln!("== {name} done in {wall:.0} s");
    }
    Ok(())
}
