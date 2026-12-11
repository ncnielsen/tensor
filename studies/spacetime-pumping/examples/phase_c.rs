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
//! `studies/spacetime-pumping/results/phase_c/checkpoints/<name>.ckpt`; starting the same name
//! again continues from there (the file is removed when the run completes).
//! `PHASE_C_CHECKPOINT_MINUTES` changes the interval.
//!
//! Each run writes `studies/spacetime-pumping/results/phase_c/<name>.csv` (time series) and
//! appends one line to `studies/spacetime-pumping/results/phase_c/summary.csv`.

use numerical_relativity_pump::phase_c::{run, run_linear, PhaseCConfig};
use std::fs;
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
    let dir = "studies/spacetime-pumping/results/phase_c";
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
        numerical_relativity_pump::phase_d::write_outputs(std::path::Path::new(dir), &name, &cfg, &r, start.elapsed().as_secs_f64(), |l| println!("   [{name}] {l}"))?;
        println!("== {name} done in {:.0} s", start.elapsed().as_secs_f64());
    }
    Ok(())
}
