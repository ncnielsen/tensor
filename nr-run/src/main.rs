//! `nr-run`: run, check and convert numerical-relativity run files.
//!
//! ```text
//! nr-run run [--out DIR] FILE...     run each file (nonlinear and/or linear code); resumable:
//!                                    finished runs are skipped, interrupted ones continue
//!                                    from their checkpoint (DIR/checkpoints/)
//! nr-run check FILE...               parse every file and report grid, train and box;
//!                                    exits non-zero on any problem
//! nr-run convert FILE...             write FILE.toml (format 1) next to each older run file
//! nr-run testbed TEST [options]      a standard "Apples with Apples" testbed: TEST is
//!                                    robust-stability, linear-wave, gauge-wave-A or
//!                                    shifted-gauge-wave-A (A = 0.01, 0.1, ...),
//!                                    gowdy-expanding or gowdy-collapsing; options --rho 1,2,4 --t-end 1000
//!                                    --every 10 --ko 0 --kappa1 0
//!                                    --gauge specified|puncture|puncture-ch [--scheme z4c|ccz4|z4cc] --out DIR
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
    eprintln!("usage: nr-run run [--out DIR] FILE... | nr-run check FILE... | nr-run convert FILE... | nr-run testbed TEST [--rho 1,2,4] [--t-end 1000] [--every 10] [--ko 0] [--kappa1 0] [--gauge specified|puncture|puncture-ch] [--scheme z4c|ccz4|z4cc] [--out DIR]");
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
    if cmd == "testbed" {
        return testbed(&args[1..]);
    }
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
    let _ = &files;
    // parse everything first: a bad file is found before hours of computing (review C5)
    let mut specs = Vec::new();
    let mut specs2: Vec<(PathBuf, String, numerical_relativity::runfile::RunFile)> = Vec::new();
    let mut bad = Vec::new();
    for f in &files {
        // format 2 (any evolution) is read by the package; format 1 by the pumping study
        if let Ok(text) = std::fs::read_to_string(f) {
            if numerical_relativity::runfile::is_format_2(&text) {
                match numerical_relativity::runfile::parse(&text) {
                    Ok(rf) => specs2.push((f.clone(), text, rf)),
                    Err(e) => bad.push(format!("{}: {e}", f.display())),
                }
                continue;
            }
        }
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
            for (f, _, rf) in &specs2 {
                println!("{}: format 2: {}", name_of(f), numerical_relativity::runner::describe(rf));
                if let Err(e) = numerical_relativity::runner::validate(rf).and_then(|_| numerical_relativity::runner::build(rf).map(|_| ())) {
                    bad.push(format!("{}: {e}", name_of(f)));
                    eprintln!("{}", bad.last().unwrap());
                }
            }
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
            for (f, text, rf) in &specs2 {
                let name = name_of(f);
                let version = env!("CARGO_PKG_VERSION");
                let attrs = [("format", "2"), ("version", version), ("git_commit", numerical_relativity_pump::GIT_COMMIT), ("run_file", text.as_str())];
                let opts = numerical_relativity::runner::RunOptions { star_gpu: Some(numerical_relativity_gpu::star_stepper), refined_gpu: Some(numerical_relativity_gpu::refined_stepper), ..Default::default() };
                if let Err(e) = numerical_relativity::runner::run_with(rf, &name, &out, &attrs, &opts, |l| println!("{l}")) {
                    println!("== {name} failed: {e}");
                    failed.push(name);
                }
            }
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

/// `nr-run testbed`: run one testbed at each ρ (one after another) and write
/// DIR/<test>_rho<ρ>.csv (atomically, at the end; `.partial` while running) and a
/// `.provenance.txt` with the settings.
fn testbed(args: &[String]) -> ExitCode {
    use numerical_relativity::testbeds::{run, Testbed, TestbedGauge, TestbedRow, TestbedRun};
    use std::io::Write;
    let Some(test) = args.first().and_then(|a| Testbed::parse(a)) else {
        eprintln!("unknown testbed; use robust-stability, linear-wave, gauge-wave-A, shifted-gauge-wave-A (e.g. 0.01), gowdy-expanding or gowdy-collapsing");
        return usage();
    };
    let (mut rhos, mut t_end, mut every, mut eps_ko, mut kappa1, mut out) = (vec![1usize, 2, 4], 1000.0, 10.0, 0.0, 0.0, PathBuf::from("results"));
    let mut gauge = TestbedGauge::Specified;
    let mut scheme = numerical_relativity::z4c::Scheme::Z4c;
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let Some(v) = it.next() else { return usage() };
        let ok = match a.as_str() {
            "--rho" => v.split(',').map(|r| r.trim().parse::<usize>()).collect::<Result<Vec<_>, _>>().map(|r| rhos = r).is_ok(),
            "--t-end" => v.parse().map(|x| t_end = x).is_ok(),
            "--every" => v.parse().map(|x| every = x).is_ok(),
            "--ko" => v.parse().map(|x| eps_ko = x).is_ok(),
            "--kappa1" => v.parse().map(|x| kappa1 = x).is_ok(),
            "--gauge" => TestbedGauge::parse(v).map(|g| gauge = g).is_some(),
            "--scheme" => match v.as_str() {
                "z4c" => { scheme = numerical_relativity::z4c::Scheme::Z4c; true }
                "ccz4" => { scheme = numerical_relativity::z4c::Scheme::Ccz4; true }
                "z4cc" => { scheme = numerical_relativity::z4c::Scheme::Z4cc; true }
                _ => false,
            },
            "--out" => {
                out = PathBuf::from(v);
                true
            }
            _ => false,
        };
        if !ok {
            return usage();
        }
    }
    if let Err(e) = std::fs::create_dir_all(&out) {
        eprintln!("{}: {e}", out.display());
        return ExitCode::FAILURE;
    }
    let mut status = ExitCode::SUCCESS;
    for rho in rhos {
        // the scheme appears in the name only when it is not the default, so Z4c names are unchanged
        let sname = match scheme {
            numerical_relativity::z4c::Scheme::Z4c => String::new(),
            numerical_relativity::z4c::Scheme::Ccz4 => "_ccz4".into(),
            numerical_relativity::z4c::Scheme::Z4cc => "_z4cc".into(),
        };
        let name = format!("{}_{}{sname}_rho{rho}", test.name(), gauge.name());
        let r = TestbedRun { test, rho, t_end, every, eps_ko, kappa1, gauge, scheme };
        let partial = out.join(format!("{name}.csv.partial"));
        let mut f = match std::fs::File::create(&partial) {
            Ok(f) => std::io::BufWriter::new(f),
            Err(e) => {
                eprintln!("{}: {e}", partial.display());
                return ExitCode::FAILURE;
            }
        };
        let _ = writeln!(f, "{}", TestbedRow::HEADER);
        let start = std::time::Instant::now();
        let res = run(&r, |row| {
            let _ = writeln!(f, "{}", row.csv());
            let _ = f.flush();
            println!("{name}: t = {:>7.1}  H∞ {:.3e}  H2 {:.3e}  error {:.3e}  α ∈ [{:.6}, {:.6}]", row.t, row.hamiltonian_linf, row.hamiltonian_l2, row.error, row.alpha_min, row.alpha_max);
        });
        drop(f);
        let end = match res {
            Ok(()) => format!("completed to t = {t_end}"),
            Err(t) => {
                status = ExitCode::FAILURE;
                format!("crashed (non-finite state) at t = {t}")
            }
        };
        let secs = start.elapsed().as_secs_f64();
        println!("== {name}: {end} in {secs:.0} s");
        let _ = std::fs::rename(&partial, out.join(format!("{name}.csv")));
        let prov = format!(
            "nr-run {} (git {})\ntestbed {}\nrho {rho} (nx = {}, dx = 1/{}), dt = {} dx, ko {eps_ko}, kappa1 {kappa1}, gauge {}, scheme {scheme:?}\nt_end {t_end}, output every {every}\nresult: {end}, {secs:.0} s\n",
            env!("CARGO_PKG_VERSION"), numerical_relativity_pump::GIT_COMMIT, test.name(), 50 * rho, 50 * rho, test.courant(), gauge.name()
        );
        let _ = std::fs::write(out.join(format!("{name}.provenance.txt")), prov);
    }
    status
}
