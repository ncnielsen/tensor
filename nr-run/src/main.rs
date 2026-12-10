//! `nr-run`: run, check and convert numerical-relativity run files.
//!
//! ```text
//! nr-run run [--out DIR] FILE...     run each file (nonlinear and/or linear code); resumable:
//!                                    finished runs are skipped, interrupted ones continue
//!                                    from their checkpoint (DIR/checkpoints/)
//! nr-run check FILE...               parse every file and report grid, train and box;
//!                                    exits non-zero on any problem
//! nr-run convert FILE...             write FILE.toml (format 1) next to each older run file
//! ```
//!
//! Run files: TOML (format 1, see `numerical_relativity_pump::runfile`) or the older
//! `key = value` form. Results (`DIR`, default `results`): `<name>.csv` (time series),
//! `lin_<name>.csv` (linear partner), `summary.csv`, `ffi_summary.csv`, a copy of the run
//! file and `<name>.provenance.txt` (version, git commit, run file).
use numerical_relativity_pump::phase_d::{run_spec, RunSpec};
use numerical_relativity_pump::pump::Focus;
use numerical_relativity_pump::runfile::{parse_any, to_toml};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!("usage: nr-run run [--out DIR] FILE... | nr-run check FILE... | nr-run convert FILE...");
    ExitCode::from(2)
}

fn read(path: &Path) -> Result<RunSpec, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_any(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn name_of(path: &Path) -> String {
    path.file_stem().and_then(|s| s.to_str()).unwrap_or("run").to_string()
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else { return usage() };
    let mut out = PathBuf::from("results");
    let mut files = Vec::new();
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        if a == "--out" {
            match it.next() {
                Some(d) => out = PathBuf::from(d),
                None => return usage(),
            }
        } else {
            files.push(PathBuf::from(a));
        }
    }
    if files.is_empty() {
        return usage();
    }
    // parse everything first: a bad file is found before hours of computing (review C5)
    let mut specs = Vec::new();
    let mut bad = Vec::new();
    for f in &files {
        match read(f) {
            Ok(s) => specs.push((f.clone(), s)),
            Err(e) => bad.push(e),
        }
    }
    for e in &bad {
        eprintln!("{e}");
    }
    match cmd.as_str() {
        "check" => {
            for (f, s) in &specs {
                let (c, p) = (&s.cfg, &s.cfg.protocol);
                let ext = p.extent();
                println!(
                    "{}: n = {}, h = {:.4}, half = {}, t_end = {}, K = {}, A = {}, {:?}, focus {:?}, train extent {ext:.2}, ADM sphere {}, codes {}{}",
                    name_of(f), c.n(), c.spacing(), c.half, c.t_end, p.cycles, p.amplitude, p.polarisation, p.focus, c.adm_radius,
                    if s.nonlinear { "nonlinear " } else { "" }, if s.linear { "linear" } else { "" }
                );
                if p.focus == Focus::Emitter && ext > c.half {
                    bad.push(format!("{}: the train (extent {ext:.2}) does not fit the box (half {})", name_of(f), c.half));
                    eprintln!("{}", bad.last().unwrap());
                }
            }
            if bad.is_empty() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "convert" => {
            for (f, s) in &specs {
                let target = f.with_extension("toml");
                if let Err(e) = std::fs::write(&target, to_toml(s)) {
                    bad.push(format!("{}: {e}", target.display()));
                    eprintln!("{}", bad.last().unwrap());
                } else {
                    println!("{} -> {}", f.display(), target.display());
                }
            }
            if bad.is_empty() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        "run" => {
            if !bad.is_empty() {
                eprintln!("nothing run: fix the files above first");
                return ExitCode::FAILURE;
            }
            let mut failed = Vec::new();
            for (f, s) in &specs {
                let name = name_of(f);
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_spec(s, &out, &name, |l| println!("{l}"))));
                match r {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        println!("== {name} failed: {e}");
                        failed.push(name);
                    }
                    Err(_) => {
                        println!("== {name} failed (panic); continuing with the next file");
                        failed.push(name);
                    }
                }
            }
            if failed.is_empty() {
                ExitCode::SUCCESS
            } else {
                println!("== failed: {}", failed.join(", "));
                ExitCode::FAILURE
            }
        }
        _ => usage(),
    }
}
