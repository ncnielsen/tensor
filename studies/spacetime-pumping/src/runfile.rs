//! Run files in TOML (format 1), and the older `key = value` files (format 0).
//!
//! ```toml
//! format = 1
//!
//! [pump]
//! amplitude = 0.042426
//! cycles = 3
//! interval = 0.5
//! focus = "emitter"
//!
//! [grid]
//! h = 0.11
//! half = 18.6
//! t_end = 26.0
//!
//! [gauge]
//! lapse = "1+log"          # or "harmonic", "frozen"
//! shift = "gamma-driver"   # or "frozen"
//!
//! [observe]
//! inner_radii = [1.0, 2.0]
//! komar = true
//!
//! [run]
//! codes = ["nonlinear", "linear"]
//! gpu = true
//! integrator = "lsrk"
//! out_of_core = "auto"
//! ```
//!
//! Every key keeps the meaning it has in the older format: a TOML file is translated
//! key by key and read by the same parser ([`RunSpec::parse`]), so both formats give the
//! same configuration. Missing keys keep the Phase C baseline; `amplitude` is required.

use crate::phase_d::RunSpec;

/// The current run-file format.
pub const FORMAT: i64 = 1;

/// Section of each key in the TOML format.
const SECTIONS: &[(&str, &[&str])] = &[
    ("pump", &["emitters", "ring_radius", "impact_parameter", "cycles", "interval", "wavelength", "width", "amplitude", "polarisation", "tilt_degrees", "focus"]),
    ("grid", &["h", "half", "t_end", "eps_ko", "radpower", "sample_every"]),
    ("gauge", &["lapse", "shift", "kappa1", "kappa2", "eta"]),
    ("observe", &["radii", "n_theta", "cap_cos", "adm_radius", "inner_radii", "komar"]),
    ("run", &["codes", "gpu", "integrator", "out_of_core", "checkpoint_minutes"]),
];

/// True if `text` is a TOML run file (format ≥ 1).
pub fn is_toml(text: &str) -> bool {
    text.lines().any(|l| {
        let l = l.trim();
        l.starts_with("format") && l.contains('=') || l.starts_with('[')
    })
}

/// Read a run file of either format.
pub fn parse_any(text: &str) -> Result<RunSpec, String> {
    if is_toml(text) { parse_toml(text) } else { RunSpec::parse(text) }
}

fn value_text(key: &str, v: &toml::Value) -> Result<String, String> {
    use toml::Value as V;
    Ok(match v {
        V::Float(x) => format!("{x}"),
        V::Integer(i) => format!("{i}"),
        V::Boolean(b) => format!("{b}"),
        V::String(s) => s.clone(),
        V::Array(a) => a.iter().map(|x| value_text(key, x)).collect::<Result<Vec<_>, _>>()?.join(", "),
        _ => return Err(format!("{key}: unsupported value {v}")),
    })
}

/// Read a TOML run file (format 1).
pub fn parse_toml(text: &str) -> Result<RunSpec, String> {
    let table: toml::Table = text.parse().map_err(|e| format!("TOML: {e}"))?;
    match table.get("format").and_then(|v| v.as_integer()) {
        Some(FORMAT) => {}
        Some(f) => return Err(format!("run-file format {f} is not supported (this program reads format {FORMAT})")),
        None => return Err("a TOML run file needs `format = 1`".into()),
    }
    let mut lines = Vec::new();
    for (sec, v) in &table {
        if sec == "format" {
            continue;
        }
        let keys = SECTIONS.iter().find(|(s, _)| s == sec).ok_or(format!("unknown section [{sec}]"))?.1;
        let t = v.as_table().ok_or(format!("[{sec}] must be a table"))?;
        for (k, val) in t {
            if !keys.contains(&k.as_str()) {
                return Err(format!("[{sec}] has no key `{k}`"));
            }
            let txt = value_text(k, val)?;
            match k.as_str() {
                "lapse" => match txt.as_str() {
                    "1+log" => lines.push("evolve_lapse = true\nharmonic = false".to_string()),
                    "harmonic" => lines.push("evolve_lapse = true\nharmonic = true".to_string()),
                    "frozen" => lines.push("evolve_lapse = false".to_string()),
                    _ => return Err(format!("[gauge] lapse: not 1+log/harmonic/frozen '{txt}'")),
                },
                "shift" => match txt.as_str() {
                    "gamma-driver" => lines.push("evolve_shift = true".to_string()),
                    "frozen" => lines.push("evolve_shift = false".to_string()),
                    _ => return Err(format!("[gauge] shift: not gamma-driver/frozen '{txt}'")),
                },
                "out_of_core" if val.as_bool() == Some(false) => lines.push("out_of_core = no".to_string()),
                _ => lines.push(format!("{k} = {txt}")),
            }
        }
    }
    RunSpec::parse(&lines.join("\n"))
}

/// The run file in TOML (format 1), every value explicit.
pub fn to_toml(spec: &RunSpec) -> String {
    let old = spec.to_text();
    let mut kv: Vec<(String, String)> = Vec::new();
    for line in old.lines() {
        let l = line.split('#').next().unwrap().trim();
        if let Some((k, v)) = l.split_once('=') {
            kv.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let get = |k: &str| kv.iter().find(|(a, _)| a == k).map(|(_, v)| v.clone());
    let num_list = |v: &str| format!("[{}]", v.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).map(|x| if x.contains('.') || x.contains('e') { x.to_string() } else { format!("{x}.0") }).collect::<Vec<_>>().join(", "));
    let float = |v: &str| if v.contains('.') || v.contains('e') || v.contains("inf") || v.contains("NaN") { v.to_string() } else { format!("{v}.0") };
    let mut out = format!("format = {FORMAT}\n");
    for (sec, keys) in SECTIONS {
        out += &format!("\n[{sec}]\n");
        for k in *keys {
            let line = match *k {
                "lapse" => {
                    let lapse = match (get("evolve_lapse").as_deref(), get("harmonic").as_deref()) {
                        (Some("false"), _) => "frozen",
                        (_, Some("true")) => "harmonic",
                        _ => "1+log",
                    };
                    Some(format!("lapse = \"{lapse}\""))
                }
                "shift" => Some(format!("shift = \"{}\"", if get("evolve_shift").as_deref() == Some("false") { "frozen" } else { "gamma-driver" })),
                _ => get(k).map(|v| match *k {
                    "emitters" | "cycles" | "n_theta" | "sample_every" => format!("{k} = {v}"),
                    "polarisation" | "focus" | "integrator" => format!("{k} = \"{v}\""),
                    "komar" | "gpu" => format!("{k} = {v}"),
                    "radii" | "inner_radii" => format!("{k} = {}", num_list(&v)),
                    "codes" => format!("codes = [{}]", v.split(',').map(|c| format!("\"{}\"", c.trim())).collect::<Vec<_>>().join(", ")),
                    "radpower" if v == "none" => "radpower = \"none\"".to_string(),
                    "out_of_core" => if v == "auto" { "out_of_core = \"auto\"".to_string() } else { format!("out_of_core = {v}") },
                    _ => format!("{k} = {}", float(&v)),
                }),
            };
            if let Some(l) = line {
                out += &l;
                out.push('\n');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every run file in the repository reads the same in TOML as in its original form.
    #[test]
    fn every_run_file_converts_losslessly() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runs/phase_d");
        let mut n = 0;
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            if p.extension().and_then(|x| x.to_str()) != Some("run") {
                continue;
            }
            let text = std::fs::read_to_string(&p).unwrap();
            let a = RunSpec::parse(&text).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            let t = to_toml(&a);
            let b = parse_toml(&t).unwrap_or_else(|e| panic!("{}: {e}\n{t}", p.display()));
            assert_eq!(a.to_text(), b.to_text(), "{} differs after conversion:\n{t}", p.display());
            assert!(is_toml(&t) && !is_toml(&text));
            n += 1;
        }
        println!("{n} run files convert losslessly");
        assert!(n > 100);
    }

    #[test]
    fn toml_errors_are_reported() {
        assert!(parse_toml("format = 2\n[pump]\namplitude = 0.1\n").unwrap_err().contains("format 2"));
        assert!(parse_toml("format = 1\n[pump]\nh = 0.1\n").unwrap_err().contains("no key `h`"));
        assert!(parse_toml("format = 1\n[pumps]\n").unwrap_err().contains("unknown section"));
        let s = parse_toml("format = 1\n[pump]\namplitude = 0.04\n[gauge]\nlapse = \"harmonic\"\n").unwrap();
        assert!(s.cfg.params.harmonic && s.cfg.params.evolve_lapse);
    }
}
