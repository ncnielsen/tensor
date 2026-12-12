//! A TOV star (K = 100, Γ = 2, ρ_c = 1.28e-3: M = 1.400) evolved for many radial oscillation periods,
//! for the F-mode frequency (0.3 item 2): the spacetime fixed (Cowling) or evolving with Z4c or CCZ4
//! (the same damping κ₁ = 0.02, as a cross-check of the formulations). Prints
//! t, ρ_c, α_c and the rest mass; `benchmarks/tools/tov_frequency.py` takes the spectrum.
//!
//!     cargo run --release -p numerical-relativity --features unstable-fluids --example tov_oscillation -- \
//!         [cowling|z4c|ccz4] [n] [h] [t_end] [every]
use numerical_relativity::fluid::GammaLaw;
use numerical_relativity::fluid3d::{Fluid3d, FluidZ4c, Tov};
use numerical_relativity::z4c::{Scheme, Z4cParams, Z_ALPHA};
use numerical_relativity::z4c_grid::{Z4cBoundary, Z4cGrid};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("cowling").to_string();
    let num = |i: usize, d: f64| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (n, h, t_end, every) = (num(1, 49.0) as usize, num(2, 0.5), num(3, 1000.0), num(4, 1.0));
    let tov = Tov::solve(100.0, 2.0, 1.28e-3);
    let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
    g.fill_from_adm(|x| tov.at(x).0);
    let eos = GammaLaw { gamma: 2.0 };
    let fluid = Fluid3d::new(eos, &g, 1e-10, |x| tov.at(x).1);
    let c = (n - 1) / 2;
    let dt = 0.25 * h;
    println!("# TOV K=100 Gamma=2 rho_c=1.28e-3 (M = {:.4}, R = {:.3}), {mode}, n = {n}, h = {h}, dt = {dt}", tov.mass, tov.radius);
    println!("# t, rho_c, alpha_c, rest_mass");
    let steps = (t_end / dt).round() as usize;
    let out_every = ((every / dt).round() as usize).max(1);
    let report = |t: f64, f: &Fluid3d, a: f64| println!("{t:.4}, {:.12e}, {:.12e}, {:.12e}", f.central_density(), a, f.rest_mass());
    match mode.as_str() {
        "cowling" => {
            let a = g.get(c, c, c, Z_ALPHA);
            let mut f = fluid;
            for s in 0..=steps {
                if s % out_every == 0 {
                    report(s as f64 * dt, &f, a);
                }
                if s < steps {
                    f.step(dt).unwrap_or_else(|e| panic!("t = {}: {e}", s as f64 * dt));
                }
            }
        }
        "z4c" | "ccz4" => {
            let scheme = if mode == "ccz4" { Scheme::Ccz4 } else { Scheme::Z4c };
            let mut fz = FluidZ4c { grid: g, fluid, params: Z4cParams { scheme, ..Z4cParams::default() }, eps_ko: 0.1 };
            for s in 0..=steps {
                if s % out_every == 0 {
                    report(s as f64 * dt, &fz.fluid, fz.grid.get(c, c, c, Z_ALPHA));
                }
                if s < steps {
                    fz.step(dt).unwrap_or_else(|e| panic!("t = {}: {e}", s as f64 * dt));
                }
            }
        }
        other => panic!("mode {other}: cowling, z4c or ccz4"),
    }
}
