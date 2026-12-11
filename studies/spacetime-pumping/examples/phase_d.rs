//! Phase D runner: run scan points from run files (research plan, M9).
//!
//! Usage: `phase_d [--check] <file.run>...` — for each file `<stem>.run`, runs
//! the codes it lists (nonlinear, on the GPU if `gpu = true`, and/or
//! `lin_<stem>`) and writes `studies/spacetime-pumping/results/phase_d/<stem>.csv`,
//! `summary.csv`, `ffi_summary.csv` and a copy of the run file. Runs are
//! resumable: stopped, the same command continues from the last checkpoint
//! (`studies/spacetime-pumping/results/phase_d/checkpoints/`, every `checkpoint_minutes`),
//! and finished points are skipped. A point that fails (for example a
//! blown-up strong-field run) is reported and the queue goes on.
//! `--check` only parses the files and prints the grid and the packets'
//! largest distance from the centre at t = 0.
//! See `numerical_relativity_pump::phase_d` for the run-file format.

use numerical_relativity_pump::phase_d::{run_spec, RunSpec};
use std::path::Path;

fn main() {
    let dir = Path::new("studies/spacetime-pumping/results/phase_d");
    let args: Vec<String> = std::env::args().skip(1).collect();
    let check = args.iter().any(|a| a == "--check");
    let mut failed = Vec::new();
    for arg in args.iter().filter(|a| *a != "--check") {
        let path = Path::new(arg);
        let spec = RunSpec::read(path).unwrap_or_else(|e| panic!("{e}"));
        let name = path.file_stem().and_then(|s| s.to_str()).expect("run file name").to_string();
        if check {
            let c = &spec.cfg;
            let p = &c.protocol;
            let ext = p.extent();
            println!(
                "{name}: n = {}, h = {:.4}, half = {}, t_end = {}, K = {}, A = {}, {:?}, focus {:?}, train extent {ext:.2} (centres + 3 widths at t = 0), ADM sphere {}, codes {}{}",
                c.n(), c.spacing(), c.half, c.t_end, p.cycles, p.amplitude, p.polarisation, p.focus, c.adm_radius,
                if spec.nonlinear { "nonlinear " } else { "" }, if spec.linear { "linear" } else { "" }
            );
            if p.focus == numerical_relativity_pump::pump::Focus::Emitter && ext > c.half {
                failed.push(format!("{name}: the train (extent {ext:.2}) does not fit the box (half {})", c.half));
            }
            continue;
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_spec(&spec, dir, &name, |l| println!("{l}"))));
        match r {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                println!("== {name} FAILED writing outputs: {e}");
                failed.push(name);
            }
            Err(_) => {
                println!("== {name} FAILED (panic above); continuing with the next file");
                failed.push(name);
            }
        }
    }
    if !failed.is_empty() {
        println!("== failed: {}", failed.join(", "));
        // non-zero exit so scripts (and the queue's --check guard) see it (review C7)
        std::process::exit(1);
    }
}
