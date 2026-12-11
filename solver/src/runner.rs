//! Running a format-2 run file ([`crate::runfile`]) on the CPU, with output to one HDF5 file
//! ([`crate::output`]).
//!
//! The levels are nested boxes centred on `[grid] centre` (one level is a plain grid). Observers:
//!
//! | kind | keys (defaults) | columns |
//! |---|---|---|
//! | `constraints` | `level` (finest), `r_in` (0), `r_out` (0.8 × the level's half-width), `centre` (grid centre) | t, H_rms, M_rms |
//! | `adm` | `radius` (0.8 × the coarsest half-width), `n_theta` (16) | t, M_ADM, J_z |
//! | `horizon` | `puncture` (1-based) or `centre`, `level` (finest), `r0` (1.0), `l_max` (6) | t, M_irr, mean_radius, residual |
//! | `track` | — | t, then x_i, y_i, z_i per puncture |
//! | `psi4` | `radius` (0.8 × the coarsest half-width), `n_theta` (12) | t, abs_psi4_20, abs_psi4_22, E_rad |
//!
//! Every column of every observer is a dataset in the output file. Not yet: GPU (refined levels
//! on the GPU are roadmap 3b), checkpoints (a stopped run starts again).

use crate::horizon::{find_horizon, HorizonSettings};
use crate::output::RunOutput;
use crate::punctures::{brill_lindquist, psi, BowenYork, BowenYorkData, InitialLapse, Puncture};
use crate::refinement::Refined;
use crate::runfile::{InitialDataSpec, ObserveSpec, RunFile};
use crate::z4c_grid::{Z4cBoundary, Z4cGrid};
use std::path::Path;

fn key_f64(o: &ObserveSpec, k: &str, d: f64) -> f64 {
    o.keys.get(k).and_then(|v| v.as_float().or(v.as_integer().map(|i| i as f64))).unwrap_or(d)
}
fn key_usize(o: &ObserveSpec, k: &str, d: usize) -> usize {
    o.keys.get(k).and_then(|v| v.as_integer()).map_or(d, |v| v as usize)
}

/// Half-width of level `l`.
fn half_width(r: &Refined, l: usize) -> f64 {
    (r.levels[l].n() - 1) as f64 / 2.0 * r.levels[l].h()
}

/// The levels of `rf` with their initial data.
pub fn build(rf: &RunFile) -> Result<Refined, String> {
    let g = &rf.grid;
    let levels: Vec<Z4cGrid> = (0..g.levels)
        .map(|l| {
            let h = g.spacing / (1u64 << l) as f64;
            Z4cGrid::new(g.points, h, if g.periodic { Z4cBoundary::Periodic } else { Z4cBoundary::Sommerfeld })
        })
        .collect();
    let mut r = Refined::new_centred(levels, g.centre);
    if !g.periodic {
        r.levels[0].set_radpower(Some(1.0));
    }
    let lapse = if rf.gauge.pre_collapsed_lapse { InitialLapse::PreCollapsed } else { InitialLapse::One };
    match &rf.initial_data {
        InitialDataSpec::Flat => r.fill_from_adm(|_| ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], 1.0, [0.0; 3])),
        InitialDataSpec::Punctures(ps) => {
            // no puncture on a grid point of any level
            for (i, p) in ps.iter().enumerate() {
                for l in 0..r.levels.len() {
                    let (h, o) = (r.levels[l].h(), r.origin(l));
                    let on_point = (0..3).all(|a| {
                        let s = (p.position[a] - o[a]) / h + 0.5 * (r.levels[l].n() - 1) as f64;
                        (s - s.round()).abs() < 1e-6
                    });
                    if on_point {
                        return Err(format!("puncture {} at {:?} lies on a grid point of level {l}: move it by half a cell", i + 1, p.position));
                    }
                }
            }
            let bowen_york = ps.iter().any(|p| p.momentum != [0.0; 3] || p.spin != [0.0; 3]);
            if !bowen_york {
                let bl: Vec<Puncture> = ps.iter().map(|p| Puncture { mass: p.mass, position: p.position }).collect();
                r.fill_from_adm(brill_lindquist(bl, lapse));
            } else {
                // the puncture equation is solved on every level in its own (local) coordinates
                for l in 0..r.levels.len() {
                    let o = r.origin(l);
                    let local: Vec<BowenYork> = ps
                        .iter()
                        .map(|p| BowenYork { mass: p.mass, position: [p.position[0] - o[0], p.position[1] - o[1], p.position[2] - o[2]], momentum: p.momentum, spin: p.spin })
                        .collect();
                    let (n, h) = (r.levels[l].n(), r.levels[l].h());
                    let data = BowenYorkData::solve(local, n, h, 1e-10)?;
                    r.levels[l].fill_from_adm(data.adm(lapse));
                }
            }
        }
        InitialDataSpec::Other { kind, .. } => return Err(format!("initial data kind '{kind}' is provided by a study's crate, not by the package")),
    }
    let _ = psi;
    Ok(r)
}

/// Checks that need the levels' geometry: every horizon search must start inside its level, with
/// the four cells of margin the finder's stencils need (the start is 1.3 × r0 about its centre).
pub fn validate(rf: &RunFile) -> Result<(), String> {
    let g = &rf.grid;
    let punctures: Vec<[f64; 3]> = match &rf.initial_data {
        InitialDataSpec::Punctures(ps) => ps.iter().map(|p| p.position).collect(),
        _ => Vec::new(),
    };
    for (i, o) in rf.observe.iter().enumerate() {
        if o.kind != "horizon" {
            continue;
        }
        let l = key_usize(o, "level", g.levels).clamp(1, g.levels) - 1;
        let h = g.spacing / (1u64 << l) as f64;
        let half = (g.points - 1) as f64 / 2.0 * h;
        let centre = match o.keys.get("puncture").and_then(|v| v.as_integer()) {
            Some(k) if k >= 1 && (k as usize) <= punctures.len() => punctures[k as usize - 1],
            Some(k) => return Err(format!("[[observe {}]] puncture = {k}: there are {} punctures", i + 1, punctures.len())),
            None => g.centre,
        };
        let off = (0..3).map(|a| (centre[a] - g.centre[a]).abs()).fold(0.0, f64::max);
        let reach = 1.3 * key_f64(o, "r0", 1.0) + off;
        if reach > half - 4.0 * h {
            return Err(format!(
                "[[observe {}]] horizon: the search starts at radius {:.3} about its centre, which needs a level of half-width ≥ {:.3}; level {} has {half:.3}: lower r0 or choose a coarser level",
                i + 1,
                1.3 * key_f64(o, "r0", 1.0),
                reach + 4.0 * h,
                l + 1
            ));
        }
    }
    Ok(())
}

/// What `nr-run check` reports: levels, points, memory, observers.
pub fn describe(rf: &RunFile) -> String {
    let g = &rf.grid;
    let pts = g.points.pow(3) * g.levels;
    let mut s = format!(
        "{} level(s) of {}³, spacing {:.4} … {:.4}, half-width {:.3} … {:.3}, {:.3} M points, about {:.2} GB",
        g.levels,
        g.points,
        g.spacing,
        g.spacing / (1u64 << (g.levels - 1)) as f64,
        (g.points - 1) as f64 / 2.0 * g.spacing,
        (g.points - 1) as f64 / 2.0 * g.spacing / (1u64 << (g.levels - 1)) as f64,
        pts as f64 / 1e6,
        pts as f64 * 22.0 * 8.0 * 6.0 / 1e9
    );
    s += &format!("; t_end {}, dt {}; observers: {}", rf.evolution.t_end, rf.evolution.courant * g.spacing, rf.observe.iter().map(|o| o.kind.as_str()).collect::<Vec<_>>().join(", "));
    s
}

/// Run `rf`, writing `out_dir/<name>.h5`. `attrs` go into the file (version, git commit, run file).
pub fn run(rf: &RunFile, name: &str, out_dir: &Path, attrs: &[(&str, &str)], mut log: impl FnMut(&str)) -> Result<(), String> {
    validate(rf)?;
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let path = out_dir.join(format!("{name}.h5"));
    let mut r = build(rf)?;
    let punctures: Vec<[f64; 3]> = match &rf.initial_data {
        InitialDataSpec::Punctures(ps) => ps.iter().map(|p| p.position).collect(),
        _ => Vec::new(),
    };
    let mut tracked = punctures.clone();
    let mut out = RunOutput::new();
    for (k, v) in attrs {
        out.set_attr(k, v);
    }
    // declare the series
    let names: Vec<String> = rf
        .observe
        .iter()
        .enumerate()
        .map(|(i, o)| if rf.observe.iter().filter(|p| p.kind == o.kind).count() > 1 { format!("{}_{}", o.kind, i + 1) } else { o.kind.clone() })
        .collect();
    for (o, n) in rf.observe.iter().zip(&names) {
        let cols: Vec<String> = match o.kind.as_str() {
            "constraints" => vec!["t".into(), "H_rms".into(), "M_rms".into()],
            "adm" => vec!["t".into(), "M_ADM".into(), "J_z".into()],
            "horizon" => vec!["t".into(), "M_irr".into(), "mean_radius".into(), "residual".into()],
            "track" => std::iter::once("t".to_string()).chain((1..=tracked.len()).flat_map(|i| [format!("x{i}"), format!("y{i}"), format!("z{i}")])).collect(),
            "psi4" => vec!["t".into(), "abs_psi4_20".into(), "abs_psi4_22".into(), "E_rad".into()],
            k => return Err(format!("observer {k}")),
        };
        let refs: Vec<&str> = cols.iter().map(|c| c.as_str()).collect();
        out.declare(n, &refs);
    }
    // per-observer state
    let fine = r.levels.len() - 1;
    let mut guesses: Vec<f64> = rf.observe.iter().map(|o| key_f64(o, "r0", 1.0)).collect();
    let mut fluxes: Vec<Option<(crate::sphere::SphereQuadrature, crate::psi4::Psi4Flux, f64)>> = rf
        .observe
        .iter()
        .map(|o| {
            (o.kind == "psi4").then(|| {
                let s = crate::sphere::SphereQuadrature::new(key_f64(o, "radius", 0.8 * half_width(&r, 0)), key_usize(o, "n_theta", 12));
                (s.clone(), crate::psi4::Psi4Flux::new(s), 0.0)
            })
        })
        .collect();
    let dt = rf.evolution.courant * rf.grid.spacing;
    let steps = (rf.evolution.t_end / dt).round() as usize;
    let mut next: Vec<f64> = vec![0.0; rf.observe.len()];
    let start = std::time::Instant::now();
    let mut last_write = std::time::Instant::now();
    for s in 0..=steps {
        let t = s as f64 * dt;
        // Ψ₄ is accumulated every step for the energy integral
        for f in fluxes.iter_mut().flatten() {
            let c = &r.levels[0];
            let psi4 = crate::psi4::sample_psi4(&c.weyl_fields(), c.n(), c.h(), &f.0);
            let (de, _) = f.1.add(&psi4, dt);
            f.2 += de * dt;
        }
        for (i, o) in rf.observe.iter().enumerate() {
            if t + 1e-9 < next[i] {
                continue;
            }
            next[i] += o.every;
            let row: Vec<f64> = match o.kind.as_str() {
                "constraints" => {
                    let l = key_usize(o, "level", fine + 1).clamp(1, fine + 1) - 1;
                    let hw = half_width(&r, l);
                    let c = r.levels[l].constraints_in_shell([0.0; 3], key_f64(o, "r_in", 0.0), key_f64(o, "r_out", 0.8 * hw));
                    vec![t, c.hamiltonian_rms, c.momentum_rms]
                }
                "adm" => {
                    let (rad, nt) = (key_f64(o, "radius", 0.8 * half_width(&r, 0)), key_usize(o, "n_theta", 16));
                    vec![t, r.levels[0].adm_mass(rad, nt), r.levels[0].adm_angular_momentum_z(rad, nt)]
                }
                "horizon" => {
                    let l = key_usize(o, "level", fine + 1).clamp(1, fine + 1) - 1;
                    let o_l = r.origin(l);
                    let centre = match o.keys.get("puncture").and_then(|v| v.as_integer()) {
                        Some(k) if k >= 1 && (k as usize) <= tracked.len() => tracked[k as usize - 1],
                        _ => rf.grid.centre,
                    };
                    let local = [centre[0] - o_l[0], centre[1] - o_l[1], centre[2] - o_l[2]];
                    let hs = HorizonSettings { l_max: key_usize(o, "l_max", 6), n_theta: 2 * key_usize(o, "l_max", 6) + 2, tol: 1e-7, ..Default::default() };
                    match find_horizon(&r.levels[l], local, guesses[i] * 1.3, &hs) {
                        Some(h) => {
                            guesses[i] = h.mean_radius;
                            vec![t, h.irreducible_mass, h.mean_radius, h.max_expansion]
                        }
                        None => vec![t, f64::NAN, f64::NAN, f64::NAN],
                    }
                }
                "track" => std::iter::once(t).chain(tracked.iter().flat_map(|p| *p)).collect(),
                "psi4" => {
                    let f = fluxes[i].as_ref().unwrap();
                    let c = &r.levels[0];
                    let psi4 = crate::psi4::sample_psi4(&c.weyl_fields(), c.n(), c.h(), &f.0);
                    let m = |l: i64, mm: i64| {
                        let v = crate::psi4::psi4_mode(&f.0, &psi4, l, mm);
                        (v[0] * v[0] + v[1] * v[1]).sqrt()
                    };
                    vec![t, m(2, 0), m(2, 2), f.2]
                }
                _ => unreachable!(),
            };
            out.push(&names[i], &row);
        }
        if s % 10 == 0 {
            log(&format!("{name}: t = {t:.3} / {} ({:.0} s)", rf.evolution.t_end, start.elapsed().as_secs_f64()));
        }
        let finite = r.levels.iter().all(|g| g.raw().iter().all(|v| v.is_finite()));
        if !finite {
            out.set_attr("result", &format!("non-finite state at t = {t}"));
            out.write(&path)?;
            return Err(format!("non-finite state at t = {t}"));
        }
        if last_write.elapsed().as_secs() > 300 {
            out.write(&path)?;
            last_write = std::time::Instant::now();
        }
        if s < steps {
            r.step(dt, &rf.gauge.params, rf.evolution.dissipation);
            for p in tracked.iter_mut() {
                *p = r.track(*p, dt);
            }
        }
    }
    out.set_attr("result", &format!("completed to t = {}", rf.evolution.t_end));
    out.write(&path)?;
    log(&format!("== {name}: completed in {:.0} s, {}", start.elapsed().as_secs_f64(), path.display()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small single-black-hole run file runs end to end and writes every observer.
    #[test]
    fn runs_a_small_puncture_file() {
        let text = r#"
format = 2
[grid]
spacing = 0.4
points = 25
levels = 3
[initial_data]
kind = "punctures"
[[initial_data.puncture]]
mass = 1.0
position = [0.05, 0.05, 0.05]
[gauge]
initial_lapse = "pre-collapsed"
[evolution]
t_end = 0.4
[[observe]]
kind = "constraints"
every = 0.2
r_in = 1.5
r_out = 2.2
[[observe]]
kind = "horizon"
every = 0.4
puncture = 1
r0 = 0.55
[[observe]]
kind = "track"
every = 0.2
[[observe]]
kind = "adm"
every = 0.4
radius = 3.5
"#;
        let rf = crate::runfile::parse(text).unwrap();
        let dir = std::env::temp_dir().join(format!("nr_runner_{}", std::process::id()));
        run(&rf, "bh", &dir, &[("run_file", text)], |_| {}).unwrap();
        let o = RunOutput::read(&dir.join("bh.h5")).unwrap();
        assert_eq!(o.series("constraints").unwrap().rows.len(), 3);
        let h = &o.series("horizon").unwrap().rows;
        assert!(h.iter().all(|r| (r[1] - 1.0).abs() < 0.05), "M_irr {h:?}");
        assert_eq!(o.series("track").unwrap().columns, ["t", "x1", "y1", "z1"]);
        assert!(o.attr("result").unwrap().starts_with("completed"));
        assert_eq!(o.attr("run_file"), Some(text));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn refuses_a_horizon_search_that_does_not_fit() {
        let text = "format = 2\n[grid]\nspacing = 0.4\npoints = 25\nlevels = 3\n[initial_data]\nkind = \"punctures\"\n[[initial_data.puncture]]\nmass = 1.0\nposition = [0.05, 0.05, 0.05]\n[evolution]\nt_end = 1.0\n[[observe]]\nkind = \"horizon\"\npuncture = 1\nr0 = 0.7\n";
        let err = validate(&crate::runfile::parse(text).unwrap()).unwrap_err();
        assert!(err.contains("lower r0"), "{err}");
        assert!(validate(&crate::runfile::parse(&text.replace("r0 = 0.7", "r0 = 0.55")).unwrap()).is_ok());
    }

    #[test]
    fn refuses_a_puncture_on_a_grid_point() {
        let text = "format = 2\n[grid]\nspacing = 0.4\npoints = 25\n[initial_data]\nkind = \"punctures\"\n[[initial_data.puncture]]\nmass = 1.0\n[evolution]\nt_end = 1.0\n";
        let err = build(&crate::runfile::parse(text).unwrap()).err().unwrap();
        assert!(err.contains("lies on a grid point"), "{err}");
    }
}
