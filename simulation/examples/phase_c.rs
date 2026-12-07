//! Phase C runs (research plan, "Phase C design"): the pump in the full
//! Einstein–Maxwell code.
//!
//! Usage: `cargo run --release -p simulation --example phase_c -- <name>...`
//! Names: `base_a<A>` (baseline protocol at field amplitude A, e.g. base_a0.03),
//! with the optional suffix `_coarse` (h = 0.2 instead of λ/10 = 0.15), and
//! the optional prefix `lin_` for the same train in the linear code (Gate C).
//! Further options: `_h<h>` (spacing), `_half<w>` (box half-width),
//! `_te<t>` (end time), `_plainbc` (Sommerfeld without the NewRad
//! correction), `_gpu` (evolve on the GPU; nonlinear runs only), `_frozen`
//! (α and β frozen), `_frozenshift` (β frozen), e.g.
//! `lin_base_a0.042426_h0.3_half11_te4.5`.
//!
//! Runs are resumable: every 15 minutes the state is saved to
//! `simulation/results/phase_c/checkpoints/<name>.ckpt`; starting the same name
//! again continues from there (the file is removed when the run completes).
//! `PHASE_C_CHECKPOINT_MINUTES` changes the interval.
//!
//! Each run writes `simulation/results/phase_c/<name>.csv` (time series) and
//! appends one line to `simulation/results/phase_c/summary.csv`.

use simulation::phase_c::{run, run_linear, PhaseCConfig};
use std::fs;
use std::io::Write;
use std::time::Instant;

fn config(name: &str) -> PhaseCConfig {
    let name = name.strip_prefix("lin_").unwrap_or(name);
    // base_a<A>[_coarse][_h<h>][_half<w>][_te<t_end>]
    let mut parts = name.split('_');
    let amp: f64 = match (parts.next(), parts.next()) {
        (Some("base"), Some(a)) => a.strip_prefix('a').and_then(|a| a.parse().ok()),
        _ => None,
    }
    .unwrap_or_else(|| panic!("unknown run {name}"));
    let mut cfg = PhaseCConfig::baseline(amp);
    for p in parts {
        let num = |pre: &str| p.strip_prefix(pre).and_then(|v| v.parse::<f64>().ok());
        if p == "coarse" {
            cfg.h = 0.2;
        } else if p == "plainbc" {
            cfg.radpower = None;
        } else if p == "gpu" {
            cfg.gpu = true;
        } else if p == "frozen" {
            cfg.params.evolve_lapse = false;
            cfg.params.evolve_shift = false;
        } else if p == "frozenshift" {
            cfg.params.evolve_shift = false;
        } else if let Some(v) = num("half") {
            cfg.half = v;
        } else if let Some(v) = num("te") {
            cfg.t_end = v;
        } else if let Some(v) = num("h") {
            cfg.h = v;
        } else {
            panic!("unknown run option {p} in {name}");
        }
    }
    cfg
}

fn main() -> std::io::Result<()> {
    let dir = "simulation/results/phase_c";
    fs::create_dir_all(dir)?;
    for name in std::env::args().skip(1) {
        let mut cfg = config(&name);
        // resumable: a stopped run continues from here when started again
        cfg.checkpoint = Some(format!("{dir}/checkpoints/{name}.ckpt").into());
        if let Some(m) = std::env::var("PHASE_C_CHECKPOINT_MINUTES").ok().and_then(|v| v.parse().ok()) {
            cfg.checkpoint_minutes = m;
        }
        let start = Instant::now();
        println!("== {name}: n = {}, h = {:.4}, ε ≈ M/R (see log)", cfg.n(), cfg.spacing());
        let r = if name.starts_with("lin_") {
            run_linear(&cfg, |l| println!("   [{name}] {l}"))
        } else {
            run(&cfg, |l| println!("   [{name}] {l}"))
        };
        let mut f = fs::File::create(format!("{dir}/{name}.csv"))?;
        let mut head = String::from("t,adm_mass,adm_jz,theta_rms,alpha_min,em_energy");
        for r_in in &cfg.inner_radii {
            head += &format!(",jz_r{r_in}");
        }
        for rad in &cfg.radii {
            head += &format!(",P_R{rad},T_R{rad},Pcap_R{rad},Tcap_R{rad}");
        }
        writeln!(f, "{head}")?;
        for s in &r.samples {
            let mut line = format!("{},{:.10e},{:.10e},{:.6e},{:.10},{:.10e}", s.t, s.adm_mass, s.adm_jz, s.theta_rms, s.alpha_min, s.em_energy);
            for j in &s.inner_jz {
                line += &format!(",{j:.10e}");
            }
            for k in 0..cfg.radii.len() {
                line += &format!(",{:.6e},{:.6e},{:.6e},{:.6e}", s.power[k], s.torque[k], s.power_caps[k], s.torque_caps[k]);
            }
            writeln!(f, "{line}")?;
        }
        let summary = format!("{dir}/summary.csv");
        let new = !std::path::Path::new(&summary).exists();
        let mut sf = fs::OpenOptions::new().create(true).append(true).open(&summary)?;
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
                start.elapsed().as_secs_f64()
            )?;
            println!(
                "   [{name}] R = {}: E_rad = {:.4e}, J_rad = {:.4e}; caps: E = {:.4e}, J = {:.4e}",
                cfg.radii[k], r.energy[k], r.angular_momentum[k], r.energy_caps[k], r.angular_momentum_caps[k]
            );
        }
        let ffi_path = format!("{dir}/ffi_summary.csv");
        let new = !std::path::Path::new(&ffi_path).exists();
        let mut ff = fs::OpenOptions::new().create(true).append(true).open(&ffi_path)?;
        if new {
            writeln!(ff, "name,omega0,radius,E_ffi,J_ffi,E_caps_ffi,J_caps_ffi")?;
        }
        for (w0, per_radius) in &r.ffi {
            for (k, v) in per_radius.iter().enumerate() {
                writeln!(ff, "{name},{w0},{},{:.6e},{:.6e},{:.6e},{:.6e}", cfg.radii[k], v[0], v[1], v[2], v[3])?;
                println!(
                    "   [{name}] FFI ω₀ = {w0}, R = {}: E = {:.4e}, J = {:.4e}; caps: E = {:.4e}, J = {:.4e}",
                    cfg.radii[k], v[0], v[1], v[2], v[3]
                );
            }
        }
        println!("== {name} done in {:.0} s", start.elapsed().as_secs_f64());
    }
    Ok(())
}
