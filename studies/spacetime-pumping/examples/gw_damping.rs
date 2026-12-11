//! Flux-loss diagnostic (plan §"first look at Phase B"): how much of a
//! gravitational plane wave survives a trip of length 2 (the distance between
//! the two extraction spheres) on the Phase B grid?
//!
//! Hypothesis: the interaction stress–energy E₁·E₂ radiates at the *sum*
//! wavenumber, λ_GW ≈ λ_EM/2 = 0.75, which at h = 0.15 has only 5 points per
//! wavelength and is damped by Kreiss–Oliger dissipation and grid dispersion.
//!
//! Usage: `cargo run --release -p simulation --example gw_damping`

use numerical_relativity::linear::{linear_step_rk4, sym_index, GravitySource, LinearBoundary, LinearConfig, LinearGrid, LIN_FIELDS, OFF_H, OFF_P};
use std::f64::consts::PI;

/// Fraction of the energy (amplitude²) left after the wave travels distance 2.
fn surviving_energy(lambda: f64, h: f64, eps_ko: f64) -> f64 {
    // Periodic box of 2 wavelengths along x; h must divide it.
    let n = (2.0 * lambda / h).round() as usize;
    let h = 2.0 * lambda / n as f64;
    let k = 2.0 * PI / lambda;
    let mut g = LinearGrid::new(n.max(7), h, LinearBoundary::Periodic);
    g.fill(|x| {
        let mut r = [0.0; LIN_FIELDS];
        r[OFF_H + sym_index(1, 2)] = (k * x[0]).cos();
        r[OFF_P + sym_index(1, 2)] = k * (k * x[0]).sin();
        r
    });
    let amp2 = |g: &LinearGrid| {
        let nn = g.n();
        (0..nn).map(|i| g.get(i, 0, 0, OFF_H + sym_index(1, 2)).powi(2)).sum::<f64>() / nn as f64
    };
    let e0 = amp2(&g);
    let cfg = LinearConfig { source: GravitySource::None, current: None, eps_ko };
    let dt = 0.25 * h;
    let steps = (2.0 / dt).round() as usize;
    for s in 0..steps {
        linear_step_rk4(&mut g, s as f64 * dt, dt, &cfg);
    }
    amp2(&g) / e0
}

fn main() {
    println!("energy surviving a trip of length 2 (fraction):");
    println!("{:>8} {:>6} {:>8} {:>10}", "λ_GW", "h", "eps_KO", "surviving");
    for &lambda in &[1.5, 0.75] {
        for &h in &[0.15, 0.075] {
            for &eps in &[0.05, 0.0] {
                println!("{lambda:>8} {h:>6} {eps:>8} {:>10.4}", surviving_energy(lambda, h, eps));
            }
        }
    }
}
