//! A single Schwarzschild black hole (mass 1) evolved with the moving-puncture method:
//! Brill–Lindquist data with a pre-collapsed lapse, 1+log slicing and the Gamma driver.
//! Prints t, the smallest lapse, and the constraints in the shell 1.5 < r ≤ 4 (outside
//! the horizon, which settles near r ≈ 0.8–1 in these coordinates).
//!
//!     cargo run --release -p numerical-relativity --example schwarzschild_puncture -- [n] [half] [t_end]
use numerical_relativity::punctures::{brill_lindquist, staggered, InitialLapse, Puncture};
use numerical_relativity::z4c::{Z4cParams, Z_ALPHA};
use numerical_relativity::z4c_grid::{Z4cBoundary, Z4cGrid};

fn main() {
    let a: Vec<f64> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let n = a.first().map_or(73, |&v| v as usize);
    let half = a.get(1).copied().unwrap_or(6.0);
    let t_end = a.get(2).copied().unwrap_or(40.0);
    let h = 2.0 * half / (n - 1) as f64;
    let centre = staggered([0.0; 3], h);
    let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
    g.set_radpower(Some(1.0));
    g.fill_from_adm(brill_lindquist(vec![Puncture { mass: 1.0, position: centre }], InitialLapse::PreCollapsed));
    let params = Z4cParams::default(); // κ1 = 0.02, 1+log, Gamma driver η = 2
    let (dt, eps_ko) = (0.25 * h, 0.1);
    let steps = (t_end / dt).round() as usize;
    let every = ((1.0 / dt).round() as usize).max(1);
    println!("# n = {n}, h = {h:.4} (M/{:.1}), half = {half}, dt = {dt:.4}", 1.0 / h);
    println!("# t, alpha_min, H_rms(1.5<r<=4), M_rms(1.5<r<=4)");
    let start = std::time::Instant::now();
    for s in 0..=steps {
        if s % every == 0 {
            let amin = g.raw().chunks(g.raw().len() / (n * n * n)).map(|p| p[Z_ALPHA]).fold(f64::INFINITY, f64::min);
            let c = g.constraints_in_shell(centre, 1.5, 4.0);
            println!("{:.3}, {amin:.6}, {:.3e}, {:.3e}   ({:.0} s)", s as f64 * dt, c.hamiltonian_rms, c.momentum_rms, start.elapsed().as_secs_f64());
            if !g.raw().iter().all(|v| v.is_finite()) {
                println!("# non-finite state at t = {:.3}", s as f64 * dt);
                std::process::exit(1);
            }
        }
        if s < steps {
            g.step_rk4(dt, &params, eps_ko);
        }
    }
}
