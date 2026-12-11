//! A single Schwarzschild black hole (mass 1) on nested refinement levels, moving-puncture
//! gauge (1+log, Gamma driver), pre-collapsed lapse. Every `every` M: the smallest lapse,
//! the constraints in the shell 1.2 < r ≤ 2.4 on the finest level, and the apparent horizon
//! (irreducible mass and mean coordinate radius).
//!
//!     cargo run --release -p numerical-relativity --example schwarzschild_refined -- [n] [h0] [levels] [t_end] [every] [r_in] [r_out] [constraint level]
//!
//! The constraint shell defaults to 1.2 < r ≤ 2.4 on the finest level; the settled horizon sits near
//! r ≈ 1.2, so use e.g. 1.6 3.0 and a level that contains the shell.
use numerical_relativity::horizon::{find_horizon, HorizonSettings};
use numerical_relativity::punctures::{brill_lindquist, staggered, InitialLapse, Puncture};
use numerical_relativity::refinement::{nested_cubes, Refined};
use numerical_relativity::z4c::{Z4cParams, Z_ALPHA};

fn main() {
    let a: Vec<f64> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let n = a.first().map_or(49, |&v| v as usize);
    let h0 = a.get(1).copied().unwrap_or(0.5);
    let nl = a.get(2).map_or(3, |&v| v as usize);
    let t_end = a.get(3).copied().unwrap_or(30.0);
    let every = a.get(4).copied().unwrap_or(2.0);
    let (r_in, r_out) = (a.get(5).copied().unwrap_or(1.2), a.get(6).copied().unwrap_or(2.4));
    let mut levels = nested_cubes(n, h0, nl);
    levels[0].set_radpower(Some(1.0));
    let hf = h0 / (1u64 << (nl - 1)) as f64;
    let cl = a.get(7).map_or(nl - 1, |&v| v as usize);
    let centre = staggered([0.0; 3], hf);
    let mut r = Refined::new(levels);
    r.fill_from_adm(brill_lindquist(vec![Puncture { mass: 1.0, position: centre }], InitialLapse::PreCollapsed));
    let params = Z4cParams::default();
    let dt = 0.25 * h0;
    let steps = (t_end / dt).round() as usize;
    let out_every = ((every / dt).round() as usize).max(1);
    println!("# {nl} levels of {n}^3, h = {h0} .. {hf} (M/{:.0}), outer half-width {}, dt0 = {dt}", 1.0 / hf, (n - 1) as f64 / 2.0 * h0);
    println!("# t, alpha_min(finest), H_rms({r_in}<r<={r_out}, level {cl}), M_rms, M_irr, AH mean radius, wall s");
    let start = std::time::Instant::now();
    let mut guess = 1.0;
    for s in 0..=steps {
        if s % out_every == 0 {
            let f = r.levels.last().unwrap();
            let amin = f.raw().chunks(f.raw().len() / (n * n * n)).map(|p| p[Z_ALPHA]).fold(f64::INFINITY, f64::min);
            let c = r.levels[cl].constraints_in_shell(centre, r_in, r_out);
            let ah = find_horizon(f, centre, guess * 1.3, &HorizonSettings { l_max: 4, n_theta: 8, tol: 1e-7, ..Default::default() });
            let (m, rad) = ah.as_ref().map_or((f64::NAN, f64::NAN), |h| (h.irreducible_mass, h.mean_radius));
            if rad.is_finite() {
                guess = rad;
            }
            println!("{:.2}, {amin:.5}, {:.3e}, {:.3e}, {m:.5}, {rad:.4}, {:.0}", s as f64 * dt, c.hamiltonian_rms, c.momentum_rms, start.elapsed().as_secs_f64());
            if !f.raw().iter().all(|v| v.is_finite()) {
                println!("# non-finite state");
                std::process::exit(1);
            }
        }
        if s < steps {
            r.step(dt, &params, 0.1);
        }
    }
}
