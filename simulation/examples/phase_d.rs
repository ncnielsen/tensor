//! Phase D runner: run scan points from run files (research plan, M9).
//!
//! Usage: `phase_d <file.run>...` — for each file `<stem>.run`, runs the codes
//! it lists (nonlinear, on the GPU if `gpu = true`, and/or `lin_<stem>`) and
//! writes `simulation/results/phase_d/<stem>.csv`, `summary.csv`,
//! `ffi_summary.csv` and a copy of the run file. Runs are resumable: stopped,
//! the same command continues from the last checkpoint
//! (`simulation/results/phase_d/checkpoints/`, every `checkpoint_minutes`).
//! See `simulation::phase_d` for the run-file format.

use simulation::phase_d::{run_spec, RunSpec};
use std::path::Path;

fn main() {
    let dir = Path::new("simulation/results/phase_d");
    for arg in std::env::args().skip(1) {
        let path = Path::new(&arg);
        let spec = RunSpec::read(path).unwrap_or_else(|e| panic!("{e}"));
        let name = path.file_stem().and_then(|s| s.to_str()).expect("run file name");
        run_spec(&spec, dir, name, |l| println!("{l}")).expect("writing outputs");
    }
}
