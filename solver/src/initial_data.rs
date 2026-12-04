//! Constraint-satisfying initial data for Einstein–Maxwell (research plan, M7).
//!
//! # Time-symmetric, conformally flat data (M7a)
//!
//! With K_ij = 0 the momentum constraint D_j K^j_i = 8π S_i requires S_i = 0,
//! i.e. E × B = 0 (for example a purely electric pulse at its moment of time
//! symmetry). Take γ_ij = ψ⁴ δ_ij and conformal fields Ē^i, B̄^i (divergence-
//! free in flat space) with physical fields E^i = ψ⁻⁶ Ē^i, B^i = ψ⁻⁶ B̄^i.
//! This keeps them divergence-free, D_iE^i = ψ⁻⁶ ∂_i Ē^i = 0, and gives
//! ρ = (γ_ij E^iE^j + γ_ij B^iB^j)/8π = ψ⁻⁸ ρ̄ with ρ̄ = (Ē² + B̄²)/8π.
//! The Hamiltonian constraint R = 16πρ becomes
//! ```text
//!   ∇²ψ = −2π ψ⁻³ ρ̄,       ψ → 1 at infinity,
//! ```
//! whose ψ⁻³ source makes the solution unique and well-behaved. It is solved
//! by fixed-point iteration: each step is a linear free-space Poisson solve
//! ([`crate::poisson::solve_free_space`]) for u = ψ − 1. The ADM mass follows
//! from Gauss's law: M = −(1/2π)∮∂_rψ dS = ∫ ψ⁻³ ρ̄ d³x, and far away
//! ψ ≈ 1 + M/2r.

use crate::boundary::coord;
use crate::poisson::solve_free_space;
use std::f64::consts::PI;

/// Result of the time-symmetric Hamiltonian-constraint solve.
#[derive(Debug, Clone)]
pub struct TimeSymmetricData {
    /// Conformal factor ψ on all n³ points.
    pub psi: Vec<f64>,
    /// ADM mass M = ∫ ψ⁻³ ρ̄.
    pub adm_mass: f64,
    /// Fixed-point iterations used.
    pub iterations: usize,
    /// Final max |ψ_{k+1} − ψ_k|.
    pub last_change: f64,
}

/// Solve ∇²ψ = −2π ψ⁻³ ρ̄ for a conformal energy density `rho_bar` on the
/// n³ grid (grid-centred coordinates, spacing h).
pub fn solve_time_symmetric(rho_bar: &[f64], n: usize, h: f64, tol: f64, max_iter: usize) -> TimeSymmetricData {
    assert_eq!(rho_bar.len(), n * n * n);
    let mut psi = vec![1.0; rho_bar.len()];
    let mut iterations = 0;
    let mut change = f64::INFINITY;
    while iterations < max_iter && change > tol {
        let f: Vec<f64> = rho_bar.iter().zip(&psi).map(|(r, p)| -2.0 * PI * r / (p * p * p)).collect();
        let sol = solve_free_space(&f, n, h, 1e-13, 20_000);
        let new: Vec<f64> = sol.phi.iter().map(|u| 1.0 + u).collect();
        change = new.iter().zip(&psi).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        psi = new;
        iterations += 1;
    }
    let h3 = h * h * h;
    let adm_mass = rho_bar.iter().zip(&psi).map(|(r, p)| r / (p * p * p)).sum::<f64>() * h3;
    TimeSymmetricData { psi, adm_mass, iterations, last_change: change }
}

/// Conformal energy density ρ̄ = (Ē² + B̄²)/8π of conformal fields on the grid.
pub fn conformal_energy_density(n: usize, h: f64, em: impl Fn([f64; 3]) -> ([f64; 3], [f64; 3])) -> Vec<f64> {
    let mut out = vec![0.0; n * n * n];
    for ix in 0..n {
        for iy in 0..n {
            for iz in 0..n {
                let (e, b) = em([coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)]);
                let s: f64 = e.iter().chain(b.iter()).map(|v| v * v).sum();
                out[(ix * n + iy) * n + iz] = s / (8.0 * PI);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::z4c::{Z4cParams, Z_THETA};
    use crate::z4c_grid::{Z4cBoundary, Z4cGrid};

    /// Conformal field: a divergence-free electric pulse Ē = ∇ × (ẑ A e^{−r²/s²}), B̄ = 0.
    fn pulse(amp: f64, s: f64) -> impl Fn([f64; 3]) -> ([f64; 3], [f64; 3]) + Sync + Copy {
        move |x: [f64; 3]| {
            let g = amp * (-(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) / (s * s)).exp();
            let k = -2.0 / (s * s) * g;
            ([k * x[1], -k * x[0], 0.0], [0.0; 3])
        }
    }

    /// Build the Einstein–Maxwell grid for the solved data and return the
    /// Hamiltonian-constraint residual |Θ̇| = ½α|H − 16πρ| (Z4c with Θ = 0)
    /// as the RMS over |x| ≤ 2.
    fn residual(n: usize, amp: f64) -> (f64, TimeSymmetricData) {
        let (half, s) = (6.0, 1.0);
        let h = 2.0 * half / (n - 1) as f64;
        let em = pulse(amp, s);
        let rho_bar = conformal_energy_density(n, h, em);
        let data = solve_time_symmetric(&rho_bar, n, h, 1e-13, 100);
        let psi = data.psi.clone();
        let idx = |x: [f64; 3]| {
            let i = |c: f64| ((c / h) + 0.5 * (n as f64 - 1.0)).round() as usize;
            (i(x[0]) * n + i(x[1])) * n + i(x[2])
        };
        let mut g = Z4cGrid::new_with_maxwell(n, h, Z4cBoundary::Sommerfeld);
        g.fill_from_adm(|x| {
            let p4 = psi[idx(x)].powi(4);
            ([p4, 0.0, 0.0, p4, 0.0, p4], [0.0; 6], 1.0, [0.0; 3])
        });
        g.fill_em(|x| {
            let p6 = psi[idx(x)].powi(6);
            let (e, b) = em(x);
            ([e[0] / p6, e[1] / p6, e[2] / p6], [b[0] / p6, b[1] / p6, b[2] / p6])
        });
        let params = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: false, harmonic: false, evolve_shift: false };
        let r = g.rhs_at_t0(&params);
        let (mut sum, mut count) = (0.0, 0usize);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = g.point(ix, iy, iz);
                    if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] <= 4.0 {
                        let v = r[g.index(ix, iy, iz) + Z_THETA];
                        sum += v * v;
                        count += 1;
                    }
                }
            }
        }
        ((sum / count as f64).sqrt(), data)
    }

    /// Test I1: the Hamiltonian-constraint residual of the solved data,
    /// read off the Z4c right-hand side (Θ̇ = ½α × residual), converges to
    /// zero with resolution (measured order 3.28, n = 25 → 49).
    #[test]
    fn hamiltonian_residual_converges() {
        let amp = 0.3;
        let (r1, d1) = residual(25, amp);
        let (r2, d2) = residual(49, amp);
        let order = (r1 / r2).log2();
        println!(
            "I1: residual {r1:.2e} → {r2:.2e} (order {order:.2}); fixed-point iterations {}, {}; M = {:.5}, {:.5}",
            d1.iterations, d2.iterations, d1.adm_mass, d2.adm_mass
        );
        assert!(order > 3.0, "order {order:.2}");
        assert!(d2.last_change < 1e-12);
    }

    /// Test I2: far from the source ψ = 1 + M/2r with M = ∫ψ⁻³ρ̄ (Gauss's law),
    /// and in the weak-field limit M → ∫ρ̄ (ψ ≈ 1).
    #[test]
    fn far_field_and_weak_field_limit() {
        let (n, half, s) = (49, 6.0, 1.0);
        let h = 2.0 * half / (n - 1) as f64;
        for amp in [0.3, 0.01] {
            let rho_bar = conformal_energy_density(n, h, pulse(amp, s));
            let data = solve_time_symmetric(&rho_bar, n, h, 1e-13, 100);
            let m = data.adm_mass;
            let int_rho: f64 = rho_bar.iter().sum::<f64>() * h * h * h;
            // ψ on the x-axis at r = 5
            let i = ((5.0 / h) + 0.5 * (n as f64 - 1.0)).round() as usize;
            let c = (n - 1) / 2;
            let r = coord(i, n, h);
            let psi_far = data.psi[(i * n + c) * n + c];
            let fit = 2.0 * r * (psi_far - 1.0);
            println!("A = {amp}: M = {m:.6e}, ∫ρ̄ = {int_rho:.6e}, 2r(ψ−1) at r = {r} → {fit:.6e}");
            assert!((fit / m - 1.0).abs() < 0.01, "far field");
            if amp < 0.1 {
                assert!((m / int_rho - 1.0).abs() < 1e-3, "weak-field limit");
            }
        }
    }
}
