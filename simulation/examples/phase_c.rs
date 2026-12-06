//! Phase C runs (research plan, "Phase C design"): the pump in the full
//! Einstein–Maxwell code.
//!
//! Usage: `cargo run --release -p simulation --example phase_c -- <name>...`
//! Names: `base_a<A>` (baseline protocol at field amplitude A, e.g. base_a0.03),
//! with the optional suffix `_coarse` (h = 0.2 instead of λ/10 = 0.15), and
//! the optional prefix `lin_` for the same train in the linear code (Gate C).
//!
//! Each run writes `simulation/results/phase_c/<name>.csv` (time series) and
//! appends one line to `simulation/results/phase_c/summary.csv`.

use simulation::phase_c::{run, run_linear, PhaseCConfig};
use std::fs;
use std::io::Write;
use std::time::Instant;

fn config(name: &str) -> PhaseCConfig {
    let name = name.strip_prefix("lin_").unwrap_or(name);
    let (stem, coarse) = match name.strip_suffix("_coarse") {
        Some(s) => (s, true),
        None => (name, false),
    };
    let amp: f64 = stem.strip_prefix("base_a").and_then(|a| a.parse().ok()).unwrap_or_else(|| panic!("unknown run {name}"));
    let mut cfg = PhaseCConfig::baseline(amp);
    if coarse {
        cfg.h = 0.2;
    }
    cfg
}

fn main() -> std::io::Result<()> {
    let dir = "simulation/results/phase_c";
    fs::create_dir_all(dir)?;
    for name in std::env::args().skip(1) {
        let cfg = config(&name);
        let start = Instant::now();
        println!("== {name}: n = {}, h = {:.4}, ε ≈ M/R (see log)", cfg.n(), cfg.spacing());
        let r = if name.starts_with("lin_") {
            run_linear(&cfg, |l| println!("   [{name}] {l}"))
        } else {
            run(&cfg, |l| println!("   [{name}] {l}"))
        };
        let mut f = fs::File::create(format!("{dir}/{name}.csv"))?;
        let mut head = String::from("t,adm_mass,adm_jz,theta_rms,alpha_min");
        for r_in in &cfg.inner_radii {
            head += &format!(",jz_r{r_in}");
        }
        for rad in &cfg.radii {
            head += &format!(",P_R{rad},T_R{rad},Pcap_R{rad},Tcap_R{rad}");
        }
        writeln!(f, "{head}")?;
        for s in &r.samples {
            let mut line = format!("{},{:.10e},{:.10e},{:.6e},{:.10}", s.t, s.adm_mass, s.adm_jz, s.theta_rms, s.alpha_min);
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
        println!("== {name} done in {:.0} s", start.elapsed().as_secs_f64());
    }
    Ok(())
}
