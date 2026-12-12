//! Print the series of an `nr-run` HDF5 output as CSV: `cargo run --example h5dump -- FILE.h5 [SERIES]`.
use numerical_relativity::output::RunOutput;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let o = RunOutput::read(std::path::Path::new(a.first().ok_or("usage: h5dump FILE.h5 [SERIES]")?))?;
    let all = ["constraints", "adm", "horizon", "track", "psi4", "fluid"];
    for name in all {
        if a.get(1).is_some_and(|s| s != name) {
            continue;
        }
        if let Some(s) = o.series(name) {
            println!("# {name}: {}", s.columns.join(", "));
            for r in &s.rows {
                println!("{}", r.iter().map(|v| format!("{v:.6e}")).collect::<Vec<_>>().join(", "));
            }
        }
    }
    Ok(())
}
