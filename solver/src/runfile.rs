//! Run files, format 2 (api_design §10): any evolution the library can do, described in TOML.
//!
//! ```toml
//! format = 2
//! [grid]
//! spacing = 0.5            # coarsest spacing
//! points = 49              # per side (n ≡ 1 mod 4 when levels > 1)
//! levels = 3               # nested boxes, spacing halved each, centred on `centre`
//! centre = [0.0, 0.0, 0.0]
//! follow = 1               # optional: levels follow_from.. follow puncture 1 (or "mean": the punctures' mean)
//! follow_from = 1          # the coarsest level that moves
//! boundary = "radiative"   # or "periodic"
//! [initial_data]
//! kind = "punctures"       # "flat", "punctures", "tov", or a kind a study provides (its keys kept as a table)
//! [[initial_data.puncture]]
//! mass = 0.5
//! position = [0.0, 0.0, 1.0]
//! momentum = [0.0, 0.0, 0.0]
//! spin = [0.0, 0.0, 0.0]
//! [gauge]
//! lapse = "1+log"          # "1+log", "harmonic", "frozen"
//! shift = "gamma-driver"   # "gamma-driver", "harmonic", "frozen"
//! eta = 2.0
//! kappa1 = 0.02
//! initial_lapse = "pre-collapsed"   # or "one"
//! [evolution]
//! t_end = 40.0
//! courant = 0.25
//! dissipation = 0.1
//! [[observe]]
//! kind = "constraints"     # "constraints", "adm", "horizon", "track", "psi4", "fluid"
//! every = 1.0
//! ```
//!
//! A neutron star (one level, radiative boundary):
//! ```toml
//! [initial_data]
//! kind = "tov"             # a polytropic TOV star p = K ρ^Γ, evolved as a Γ-law perfect fluid
//! k = 100.0
//! gamma = 2.0
//! rho_c = 1.28e-3
//! rho_atm = 1e-10          # the atmosphere's density
//! [evolution]
//! cowling = false          # true: the spacetime stays fixed, only the fluid evolves
//! device = "cpu"           # "gpu": evolve on the graphics card (through nr-run), bit for bit
//! ```
//!
//! Format 1 files (the spacetime-pumping study's) are read by that study's crate and keep working.
//! Refinement boxes are centred on `centre`; with `follow` they move with the punctures (whole cells
//! of their parent at a time).

use std::collections::BTreeMap;

pub const FORMAT: i64 = 2;

/// The `[grid]` section.
#[derive(Clone, Debug, PartialEq)]
pub struct GridSpec {
    pub spacing: f64,
    pub points: usize,
    pub levels: usize,
    pub centre: [f64; 3],
    pub periodic: bool,
    /// Refined levels from `follow_from` on move with this target (whole parent cells at a time).
    pub follow: Option<Follow>,
    pub follow_from: usize,
}

/// What moving refinement boxes follow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Follow {
    /// Puncture number k (1-based), as tracked along −β.
    Puncture(usize),
    /// The mean position of the tracked punctures.
    Mean,
}

/// One puncture of `kind = "punctures"`.
#[derive(Clone, Debug, PartialEq)]
pub struct PunctureSpec {
    pub mass: f64,
    pub position: [f64; 3],
    pub momentum: [f64; 3],
    pub spin: [f64; 3],
}

/// The `[initial_data]` section.
#[derive(Clone, Debug, PartialEq)]
pub enum InitialDataSpec {
    Flat,
    Punctures(Vec<PunctureSpec>),
    /// A polytropic TOV star (p = K ρ^Γ) at the centre, evolved as a Γ-law perfect fluid.
    Tov { k: f64, gamma: f64, rho_c: f64, rho_atm: f64 },
    /// A kind provided by a study crate: its name and the section's other keys, unparsed.
    Other { kind: String, table: toml::Table },
}

/// The `[gauge]` section.
#[derive(Clone, Debug, PartialEq)]
pub struct GaugeSpec {
    pub params: crate::z4c::Z4cParams,
    pub pre_collapsed_lapse: bool,
}

/// The `[evolution]` section.
#[derive(Clone, Debug, PartialEq)]
pub struct EvolutionSpec {
    pub t_end: f64,
    pub courant: f64,
    pub dissipation: f64,
    /// Fluids only: keep the spacetime fixed (Cowling approximation).
    pub cowling: bool,
    /// "cpu" (default) or "gpu", through a program that supplies the GPU steppers (`nr-run`; see
    /// [`crate::runner::RunOptions`]).
    pub device: String,
}

/// One `[[observe]]` entry: its kind, output interval and kind-specific keys.
#[derive(Clone, Debug, PartialEq)]
pub struct ObserveSpec {
    pub kind: String,
    pub every: f64,
    pub keys: BTreeMap<String, toml::Value>,
}

/// A parsed format-2 run file.
#[derive(Clone, Debug, PartialEq)]
pub struct RunFile {
    pub grid: GridSpec,
    pub initial_data: InitialDataSpec,
    pub gauge: GaugeSpec,
    pub evolution: EvolutionSpec,
    pub observe: Vec<ObserveSpec>,
}

pub const OBSERVER_KINDS: [&str; 6] = ["constraints", "adm", "horizon", "track", "psi4", "fluid"];

fn table<'a>(root: &'a toml::Table, name: &str) -> Result<&'a toml::Table, String> {
    match root.get(name) {
        Some(toml::Value::Table(t)) => Ok(t),
        Some(_) => Err(format!("[{name}] must be a table")),
        None => Err(format!("[{name}] is missing")),
    }
}

fn check_keys(t: &toml::Table, section: &str, allowed: &[&str]) -> Result<(), String> {
    for k in t.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(format!("[{section}]: unknown key '{k}' (allowed: {})", allowed.join(", ")));
        }
    }
    Ok(())
}

fn num(t: &toml::Table, section: &str, key: &str, default: Option<f64>) -> Result<f64, String> {
    match t.get(key) {
        Some(toml::Value::Float(v)) => Ok(*v),
        Some(toml::Value::Integer(v)) => Ok(*v as f64),
        Some(_) => Err(format!("[{section}] {key} must be a number")),
        None => default.ok_or(format!("[{section}] {key} is required")),
    }
}

fn int(t: &toml::Table, section: &str, key: &str, default: Option<usize>) -> Result<usize, String> {
    match t.get(key) {
        Some(toml::Value::Integer(v)) if *v >= 0 => Ok(*v as usize),
        Some(_) => Err(format!("[{section}] {key} must be a non-negative integer")),
        None => default.ok_or(format!("[{section}] {key} is required")),
    }
}

fn text<'a>(t: &'a toml::Table, section: &str, key: &str, default: &'a str) -> Result<&'a str, String> {
    match t.get(key) {
        Some(toml::Value::String(s)) => Ok(s),
        Some(_) => Err(format!("[{section}] {key} must be a string")),
        None => Ok(default),
    }
}

fn vec3(t: &toml::Table, section: &str, key: &str) -> Result<[f64; 3], String> {
    match t.get(key) {
        None => Ok([0.0; 3]),
        Some(toml::Value::Array(a)) if a.len() == 3 => {
            let mut v = [0.0; 3];
            for (i, x) in a.iter().enumerate() {
                v[i] = match x {
                    toml::Value::Float(f) => *f,
                    toml::Value::Integer(n) => *n as f64,
                    _ => return Err(format!("[{section}] {key} must hold three numbers")),
                };
            }
            Ok(v)
        }
        Some(_) => Err(format!("[{section}] {key} must be an array of three numbers")),
    }
}

/// Parse a format-2 run file.
pub fn parse(text_in: &str) -> Result<RunFile, String> {
    let root: toml::Table = text_in.parse().map_err(|e| format!("TOML: {e}"))?;
    match root.get("format") {
        Some(toml::Value::Integer(2)) => {}
        Some(v) => return Err(format!("format = {v}: this reader handles format 2")),
        None => return Err("format = 2 is missing".into()),
    }
    for k in root.keys() {
        if !["format", "grid", "initial_data", "gauge", "evolution", "observe"].contains(&k.as_str()) {
            return Err(format!("unknown section or key '{k}'"));
        }
    }
    // grid
    let g = table(&root, "grid")?;
    check_keys(g, "grid", &["spacing", "points", "levels", "centre", "boundary", "follow", "follow_from"])?;
    let follow = match g.get("follow") {
        None => None,
        Some(v) => match (v.as_integer(), v.as_str()) {
            (Some(k), _) if k >= 1 => Some(Follow::Puncture(k as usize)),
            (_, Some("mean")) => Some(Follow::Mean),
            _ => return Err("[grid] follow: a puncture number (1, 2, …) or \"mean\"".into()),
        },
    };
    let boundary = text(g, "grid", "boundary", "radiative")?;
    let periodic = match boundary {
        "radiative" => false,
        "periodic" => true,
        b => return Err(format!("[grid] boundary: '{b}' (radiative or periodic)")),
    };
    let grid = GridSpec {
        spacing: num(g, "grid", "spacing", None)?,
        points: int(g, "grid", "points", None)?,
        levels: int(g, "grid", "levels", Some(1))?,
        centre: vec3(g, "grid", "centre")?,
        periodic,
        follow,
        follow_from: int(g, "grid", "follow_from", Some(1))?,
    };
    if grid.follow.is_some() && (grid.levels < 2 || grid.follow_from < 1 || grid.follow_from >= grid.levels) {
        return Err(format!("[grid] follow needs refined levels and 1 ≤ follow_from < levels (levels = {}, follow_from = {})", grid.levels, grid.follow_from));
    }
    if grid.spacing <= 0.0 || grid.points < 9 || grid.levels == 0 {
        return Err("[grid] needs spacing > 0, points ≥ 9 and levels ≥ 1".into());
    }
    if grid.levels > 1 && grid.points % 4 != 1 {
        return Err(format!("[grid] points = {}: refined levels need points ≡ 1 (mod 4)", grid.points));
    }
    if grid.levels > 1 && periodic {
        return Err("[grid] refinement needs the radiative boundary".into());
    }
    // initial data
    let id = table(&root, "initial_data")?;
    let kind = text(id, "initial_data", "kind", "")?;
    let initial_data = match kind {
        "flat" => {
            check_keys(id, "initial_data", &["kind"])?;
            InitialDataSpec::Flat
        }
        "punctures" => {
            check_keys(id, "initial_data", &["kind", "puncture"])?;
            let list = match id.get("puncture") {
                Some(toml::Value::Array(a)) if !a.is_empty() => a,
                _ => return Err("[initial_data] kind = \"punctures\" needs at least one [[initial_data.puncture]]".into()),
            };
            let mut ps = Vec::new();
            for (i, p) in list.iter().enumerate() {
                let sec = format!("initial_data.puncture {}", i + 1);
                let t = p.as_table().ok_or(format!("[{sec}] must be a table"))?;
                check_keys(t, &sec, &["mass", "position", "momentum", "spin"])?;
                let m = num(t, &sec, "mass", None)?;
                if m <= 0.0 {
                    return Err(format!("[{sec}] mass must be positive"));
                }
                ps.push(PunctureSpec { mass: m, position: vec3(t, &sec, "position")?, momentum: vec3(t, &sec, "momentum")?, spin: vec3(t, &sec, "spin")? });
            }
            InitialDataSpec::Punctures(ps)
        }
        "tov" => {
            check_keys(id, "initial_data", &["kind", "k", "gamma", "rho_c", "rho_atm"])?;
            let t = InitialDataSpec::Tov {
                k: num(id, "initial_data", "k", Some(100.0))?,
                gamma: num(id, "initial_data", "gamma", Some(2.0))?,
                rho_c: num(id, "initial_data", "rho_c", None)?,
                rho_atm: num(id, "initial_data", "rho_atm", Some(1e-10))?,
            };
            if let InitialDataSpec::Tov { k, gamma, rho_c, rho_atm } = t {
                if !(k > 0.0 && gamma > 1.0 && rho_c > 0.0 && rho_atm > 0.0 && rho_atm < rho_c) {
                    return Err(format!("[initial_data] tov: need k > 0, gamma > 1, 0 < rho_atm < rho_c (got k = {k}, gamma = {gamma}, rho_c = {rho_c}, rho_atm = {rho_atm})"));
                }
            }
            t
        }
        "" => return Err("[initial_data] kind is required".into()),
        other => {
            let mut t = id.clone();
            t.remove("kind");
            InitialDataSpec::Other { kind: other.to_string(), table: t }
        }
    };
    // gauge
    let empty = toml::Table::new();
    let ga = match root.get("gauge") {
        Some(toml::Value::Table(t)) => t,
        Some(_) => return Err("[gauge] must be a table".into()),
        None => &empty,
    };
    check_keys(ga, "gauge", &["lapse", "shift", "eta", "kappa1", "kappa2", "initial_lapse", "scheme"])?;
    let lapse = text(ga, "gauge", "lapse", "1+log")?;
    let shift = text(ga, "gauge", "shift", "gamma-driver")?;
    let (evolve_lapse, harmonic) = match lapse {
        "1+log" => (true, false),
        "harmonic" => (true, true),
        "frozen" => (false, false),
        l => return Err(format!("[gauge] lapse: '{l}' (1+log, harmonic, frozen)")),
    };
    let (evolve_shift, harmonic_shift) = match shift {
        "gamma-driver" => (true, false),
        "harmonic" => (true, true),
        "frozen" => (false, false),
        s => return Err(format!("[gauge] shift: '{s}' (gamma-driver, harmonic, frozen)")),
    };
    let pre = match text(ga, "gauge", "initial_lapse", "one")? {
        "one" => false,
        "pre-collapsed" => true,
        v => return Err(format!("[gauge] initial_lapse: '{v}' (one, pre-collapsed)")),
    };
    let scheme = match text(ga, "gauge", "scheme", "z4c")? {
        "z4c" => crate::z4c::Scheme::Z4c,
        "ccz4" => crate::z4c::Scheme::Ccz4,
        "z4cc" => crate::z4c::Scheme::Z4cc,
        v => return Err(format!("[gauge] scheme: '{v}' (z4c, ccz4, z4cc)")),
    };
    let d = crate::z4c::Z4cParams::default();
    let gauge = GaugeSpec {
        params: crate::z4c::Z4cParams {
            kappa1: num(ga, "gauge", "kappa1", Some(d.kappa1))?,
            kappa2: num(ga, "gauge", "kappa2", Some(d.kappa2))?,
            eta: num(ga, "gauge", "eta", Some(d.eta))?,
            evolve_lapse,
            harmonic,
            evolve_shift,
            harmonic_shift,
            driver_unit: false,
            scheme,
        },
        pre_collapsed_lapse: pre,
    };
    // evolution
    let ev = table(&root, "evolution")?;
    check_keys(ev, "evolution", &["t_end", "courant", "dissipation", "cowling", "device"])?;
    let device = match ev.get("device") {
        None => "cpu".to_string(),
        Some(v) => match v.as_str() {
            Some(d @ ("cpu" | "gpu")) => d.to_string(),
            _ => return Err("[evolution] device: \"cpu\" or \"gpu\"".into()),
        },
    };
    let cowling = match ev.get("cowling") {
        None => false,
        Some(v) => v.as_bool().ok_or("[evolution] cowling: true or false")?,
    };
    let evolution = EvolutionSpec {
        t_end: num(ev, "evolution", "t_end", None)?,
        courant: num(ev, "evolution", "courant", Some(0.25))?,
        dissipation: num(ev, "evolution", "dissipation", Some(0.1))?,
        cowling,
        device,
    };
    if let Some(f) = grid.follow {
        let n = match &initial_data {
            InitialDataSpec::Punctures(p) => p.len(),
            _ => return Err("[grid] follow needs initial_data kind = \"punctures\"".into()),
        };
        if let Follow::Puncture(k) = f {
            if k > n {
                return Err(format!("[grid] follow = {k}, but there are {n} punctures"));
            }
        }
    }
    if evolution.device == "gpu" && matches!(initial_data, InitialDataSpec::Other { .. }) {
        return Err("[evolution] device = \"gpu\" is available for the package's kinds (flat, punctures, tov), not for a study's".into());
    }
    if cowling && !matches!(initial_data, InitialDataSpec::Tov { .. }) {
        return Err("[evolution] cowling applies to fluids (initial_data kind = \"tov\") only".into());
    }
    if let InitialDataSpec::Tov { .. } = initial_data {
        if grid.levels != 1 {
            return Err(format!("[grid] levels = {}: a star runs on one level (refinement with fluids is planned)", grid.levels));
        }
    }
    if !(evolution.courant > 0.0 && evolution.courant <= 0.5) {
        return Err(format!("[evolution] courant = {}: use 0 < courant ≤ 0.5", evolution.courant));
    }
    // observers
    let mut observe = Vec::new();
    match root.get("observe") {
        None => {}
        Some(toml::Value::Array(a)) => {
            for (i, o) in a.iter().enumerate() {
                let sec = format!("observe {}", i + 1);
                let t = o.as_table().ok_or(format!("[[{sec}]] must be a table"))?;
                let kind = text(t, &sec, "kind", "")?;
                if !OBSERVER_KINDS.contains(&kind) {
                    return Err(format!("[[{sec}]] kind: '{kind}' (one of {})", OBSERVER_KINDS.join(", ")));
                }
                let every = num(t, &sec, "every", Some(1.0))?;
                let keys = t.iter().filter(|(k, _)| k.as_str() != "kind" && k.as_str() != "every").map(|(k, v)| (k.clone(), v.clone())).collect();
                observe.push(ObserveSpec { kind: kind.to_string(), every, keys });
            }
        }
        Some(_) => return Err("observe must be [[observe]] tables".into()),
    }
    Ok(RunFile { grid, initial_data, gauge, evolution, observe })
}

/// Whether `text` is a format-2 file (so callers can dispatch format 1 to a study's reader).
pub fn is_format_2(text_in: &str) -> bool {
    text_in.parse::<toml::Table>().ok().and_then(|t| t.get("format").and_then(|v| v.as_integer())) == Some(FORMAT)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = r#"
format = 2
[grid]
spacing = 0.5
points = 49
levels = 3
[initial_data]
kind = "punctures"
[[initial_data.puncture]]
mass = 0.5
position = [0.0, 0.0, 1.0]
[[initial_data.puncture]]
mass = 0.5
position = [0.0, 0.0, -1.0]
[gauge]
initial_lapse = "pre-collapsed"
[evolution]
t_end = 60.0
[[observe]]
kind = "horizon"
every = 1.0
level = 3
[[observe]]
kind = "psi4"
radius = 10.0
"#;

    #[test]
    fn parses_the_example() {
        let r = parse(EXAMPLE).unwrap();
        assert_eq!(r.grid.levels, 3);
        assert!(!r.grid.periodic);
        match &r.initial_data {
            InitialDataSpec::Punctures(p) => {
                assert_eq!(p.len(), 2);
                assert_eq!(p[1].position, [0.0, 0.0, -1.0]);
                assert_eq!(p[0].momentum, [0.0; 3]);
            }
            other => panic!("{other:?}"),
        }
        assert!(r.gauge.pre_collapsed_lapse && r.gauge.params == crate::z4c::Z4cParams::default());
        assert_eq!(r.evolution.courant, 0.25);
        assert_eq!(r.observe.len(), 2);
        assert_eq!(r.observe[1].every, 1.0);
        assert_eq!(r.observe[0].keys.get("level").and_then(|v| v.as_integer()), Some(3));
        assert!(is_format_2(EXAMPLE));
    }

    #[test]
    fn errors_name_the_section() {
        let bad = |from: &str, to: &str| parse(&EXAMPLE.replacen(from, to, 1)).unwrap_err();
        assert!(bad("points = 49", "points = 50").contains("[grid] points = 50"));
        assert!(bad("t_end = 60.0", "t_end = 60.0\nfoo = 1").contains("[evolution]: unknown key 'foo'"));
        assert!(bad("kind = \"horizon\"", "kind = \"hrizon\"").contains("[[observe 1]] kind"));
        assert!(bad("mass = 0.5", "mass = -0.5").contains("[initial_data.puncture 1] mass"));
        assert!(bad("[gauge]", "[gauge]\nlapse = \"maximal\"").contains("[gauge] lapse"));
        assert!(parse("format = 1").unwrap_err().contains("format 2"));
    }

    /// A kind the package does not know is kept for a study's crate to interpret.
    #[test]
    fn study_kinds_are_passed_through() {
        let t = EXAMPLE.replace("kind = \"punctures\"", "kind = \"pump-train\"\namplitude = 0.04\n#").replace("[[initial_data.puncture]]", "#").replace("mass = 0.5", "#").replace("position = [0.0, 0.0, 1.0]", "#").replace("position = [0.0, 0.0, -1.0]", "#");
        match parse(&t).unwrap().initial_data {
            InitialDataSpec::Other { kind, table } => {
                assert_eq!(kind, "pump-train");
                assert_eq!(table.get("amplitude").and_then(|v| v.as_float()), Some(0.04));
            }
            other => panic!("{other:?}"),
        }
    }
}
