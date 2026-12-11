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

// ---------------------------------------------------------------------------
// Data with momentum: conformal transverse-traceless method (M7b)
// ---------------------------------------------------------------------------

/// 4th-order ∂_axis of a scalar grid function at an interior point
/// (2 ≤ index ≤ n−3); zero elsewhere.
fn d1_scalar(u: &[f64], n: usize, h: f64, ix: usize, iy: usize, iz: usize, axis: usize) -> f64 {
    let ok = |i: usize| (2..n - 2).contains(&i);
    if !(ok(ix) && ok(iy) && ok(iz)) {
        return 0.0;
    }
    let at = |k: isize| {
        let (x, y, z) = match axis {
            0 => ((ix as isize + k) as usize, iy, iz),
            1 => (ix, (iy as isize + k) as usize, iz),
            _ => (ix, iy, (iz as isize + k) as usize),
        };
        u[(x * n + y) * n + z]
    };
    (-at(2) + 8.0 * at(1) - 8.0 * at(-1) + at(-2)) / (12.0 * h)
}

/// Result of the CTT solve.
#[derive(Debug, Clone)]
pub struct MomentumData {
    pub psi: Vec<f64>,
    /// Conformal trace-free extrinsic curvature Ā_ij (6 components, flat
    /// indices); physical K_ij = ψ⁻² Ā_ij (K = 0, maximal slice).
    pub a_bar: Vec<[f64; 6]>,
    pub adm_mass: f64,
    pub iterations: usize,
}

/// Conformally flat, maximal-slice (K = 0) Einstein–Maxwell data for
/// conformal fields with Ē × B̄ ≠ 0. With E = ψ⁻⁶Ē, B = ψ⁻⁶B̄ the momentum
/// density scales as S^i = ψ⁻¹⁰ S̄^i, S̄ = (Ē × B̄)/4π, like Ā^ij = ψ¹⁰ A^ij,
/// so the momentum constraint is linear and independent of ψ:
/// ```text
///   ∂_j Ā^ij = 8π S̄^i,   Ā_ij = ∂_iW_j + ∂_jW_i − ⅔ δ_ij ∂_kW_k
///   ⇔ ∇²W^i + ⅓ ∂^i ∂_k W^k = 8π S̄^i,
/// ```
/// solved as W = V − ¼∇U with ∇²V^i = 8πS̄^i and ∇²U = ∂_iV^i. Then the
/// Hamiltonian constraint ∇²ψ = −2πψ⁻³ρ̄ − ⅛ψ⁻⁷ Ā_ij Ā^ij is solved by
/// fixed-point iteration.
pub fn solve_with_momentum(
    n: usize,
    h: f64,
    em: impl Fn([f64; 3]) -> ([f64; 3], [f64; 3]),
    tol: f64,
    max_iter: usize,
) -> MomentumData {
    let npts = n * n * n;
    let mut rho_bar = vec![0.0; npts];
    let mut s_bar = [vec![0.0; npts], vec![0.0; npts], vec![0.0; npts]];
    for ix in 0..n {
        for iy in 0..n {
            for iz in 0..n {
                let p = (ix * n + iy) * n + iz;
                let (e, b) = em([coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)]);
                rho_bar[p] = e.iter().chain(b.iter()).map(|v| v * v).sum::<f64>() / (8.0 * PI);
                let c = [e[1] * b[2] - e[2] * b[1], e[2] * b[0] - e[0] * b[2], e[0] * b[1] - e[1] * b[0]];
                for i in 0..3 {
                    s_bar[i][p] = c[i] / (4.0 * PI);
                }
            }
        }
    }
    // ∇²V^i = 8π S̄^i
    let v: Vec<Vec<f64>> = (0..3)
        .map(|i| {
            let f: Vec<f64> = s_bar[i].iter().map(|s| 8.0 * PI * s).collect();
            solve_free_space(&f, n, h, 1e-13, 20_000).phi
        })
        .collect();
    // ∇²U = ∂_iV^i
    let mut div_v = vec![0.0; npts];
    for ix in 0..n {
        for iy in 0..n {
            for iz in 0..n {
                div_v[(ix * n + iy) * n + iz] = (0..3).map(|i| d1_scalar(&v[i], n, h, ix, iy, iz, i)).sum();
            }
        }
    }
    let u = solve_free_space(&div_v, n, h, 1e-13, 20_000).phi;
    // W = V − ¼∇U
    let mut w = [vec![0.0; npts], vec![0.0; npts], vec![0.0; npts]];
    for ix in 0..n {
        for iy in 0..n {
            for iz in 0..n {
                let p = (ix * n + iy) * n + iz;
                for i in 0..3 {
                    w[i][p] = v[i][p] - 0.25 * d1_scalar(&u, n, h, ix, iy, iz, i);
                }
            }
        }
    }
    // Ā_ij
    let mut a_bar = vec![[0.0; 6]; npts];
    let mut a2 = vec![0.0; npts];
    for ix in 0..n {
        for iy in 0..n {
            for iz in 0..n {
                let p = (ix * n + iy) * n + iz;
                let mut dw = [[0.0; 3]; 3]; // dw[i][j] = ∂_i W_j
                for i in 0..3 {
                    for j in 0..3 {
                        dw[i][j] = d1_scalar(&w[j], n, h, ix, iy, iz, i);
                    }
                }
                let div = dw[0][0] + dw[1][1] + dw[2][2];
                let mut a = [0.0; 6];
                for (c, &(i, j)) in crate::z4c::SYM6.iter().enumerate() {
                    a[c] = dw[i][j] + dw[j][i] - if i == j { 2.0 / 3.0 * div } else { 0.0 };
                }
                a2[p] = (0..3).map(|i| (0..3).map(|j| a[crate::z4c::sym6(i, j)].powi(2)).sum::<f64>()).sum();
                a_bar[p] = a;
            }
        }
    }
    // Hamiltonian constraint
    let mut psi: Vec<f64> = vec![1.0; npts];
    let mut iterations = 0;
    let mut change = f64::INFINITY;
    while iterations < max_iter && change > tol {
        let f: Vec<f64> = (0..npts).map(|p| -2.0 * PI * rho_bar[p] / psi[p].powi(3) - a2[p] / (8.0 * psi[p].powi(7))).collect();
        let sol = solve_free_space(&f, n, h, 1e-13, 20_000);
        let new: Vec<f64> = sol.phi.iter().map(|u| 1.0 + u).collect();
        change = new.iter().zip(&psi).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        psi = new;
        iterations += 1;
    }
    // M = −(1/2π)∮∂_rψ = −(1/2π)∫∇²ψ
    let adm_mass = (0..npts).map(|p| 2.0 * PI * rho_bar[p] / psi[p].powi(3) + a2[p] / (8.0 * psi[p].powi(7))).sum::<f64>() * h * h * h / (2.0 * PI);
    MomentumData { psi, a_bar, adm_mass, iterations }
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
        let params = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: false, harmonic: false, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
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

    /// Conformal fields with momentum: Ē = ∇ × (ẑ g), B̄ = ∇ × (x̂ g),
    /// g = A e^{−r²/s²} (both divergence-free, Ē × B̄ ≠ 0).
    fn moving_pulse(amp: f64, s: f64) -> impl Fn([f64; 3]) -> ([f64; 3], [f64; 3]) + Sync + Copy {
        move |x: [f64; 3]| {
            let g = amp * (-(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) / (s * s)).exp();
            let k = -2.0 / (s * s) * g;
            ([k * x[1], -k * x[0], 0.0], [0.0, k * x[2], -k * x[1]])
        }
    }

    /// Test I3: data with momentum satisfies both constraints. The
    /// conformal momentum constraint ∂_jĀ^ij − 8πS̄^i and the Hamiltonian
    /// residual (Z4c Θ̇) both converge with resolution in |x| ≤ 2.
    #[test]
    fn momentum_data_satisfies_constraints() {
        let (half, s, amp) = (6.0, 1.0, 0.3);
        let check = |n: usize| {
            let h = 2.0 * half / (n - 1) as f64;
            let em = moving_pulse(amp, s);
            let d = solve_with_momentum(n, h, em, 1e-13, 100);
            // Momentum residual (flat, conformal)
            let (mut mom, mut cnt) = (0.0, 0usize);
            let comp = |c: usize| -> Vec<f64> { d.a_bar.iter().map(|a| a[c]).collect() };
            let ac: Vec<Vec<f64>> = (0..6).map(comp).collect();
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        let x = [coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)];
                        if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > 4.0 {
                            continue;
                        }
                        let (e, b) = em(x);
                        let sb = [e[1] * b[2] - e[2] * b[1], e[2] * b[0] - e[0] * b[2], e[0] * b[1] - e[1] * b[0]];
                        for i in 0..3 {
                            let div: f64 = (0..3).map(|j| d1_scalar(&ac[crate::z4c::sym6(i, j)], n, h, ix, iy, iz, j)).sum();
                            let r = div - 2.0 * sb[i]; // 8π S̄ = 8π (Ē×B̄)/4π = 2 Ē×B̄
                            mom += r * r;
                        }
                        cnt += 1;
                    }
                }
            }
            // Hamiltonian residual via Z4c
            let psi = d.psi.clone();
            let a_bar = d.a_bar.clone();
            let idx = |x: [f64; 3]| {
                let i = |c: f64| ((c / h) + 0.5 * (n as f64 - 1.0)).round() as usize;
                (i(x[0]) * n + i(x[1])) * n + i(x[2])
            };
            let mut g = Z4cGrid::new_with_maxwell(n, h, Z4cBoundary::Sommerfeld);
            g.fill_from_adm(|x| {
                let p = idx(x);
                let p4 = psi[p].powi(4);
                let k: Vec<f64> = a_bar[p].iter().map(|a| a / (psi[p] * psi[p])).collect();
                ([p4, 0.0, 0.0, p4, 0.0, p4], [k[0], k[1], k[2], k[3], k[4], k[5]], 1.0, [0.0; 3])
            });
            g.fill_em(|x| {
                let p6 = psi[idx(x)].powi(6);
                let (e, b) = em(x);
                ([e[0] / p6, e[1] / p6, e[2] / p6], [b[0] / p6, b[1] / p6, b[2] / p6])
            });
            let params = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: false, harmonic: false, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
            let r = g.rhs_at_t0(&params);
            let (mut ham, mut hc) = (0.0, 0usize);
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        let x = g.point(ix, iy, iz);
                        if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] <= 4.0 {
                            ham += r[g.index(ix, iy, iz) + Z_THETA].powi(2);
                            hc += 1;
                        }
                    }
                }
            }
            ((mom / cnt as f64).sqrt(), (ham / hc as f64).sqrt(), d.adm_mass)
        };
        let ((m1, h1, mass1), (m2, h2, mass2)) = (check(25), check(49));
        println!("I3: momentum residual {m1:.2e} → {m2:.2e} (order {:.2}); Hamiltonian {h1:.2e} → {h2:.2e} (order {:.2}); M = {mass1:.5}, {mass2:.5}", (m1 / m2).log2(), (h1 / h2).log2());
        assert!((m1 / m2).log2() > 3.0, "momentum constraint not converging");
        assert!((h1 / h2).log2() > 3.0, "Hamiltonian constraint not converging");
    }

    /// Test X1 (initial data): in the weak-field limit the nonlinear data
    /// agree with the linear code's consistent data. Linear theory gives
    /// h_ij = ½ δ_ij h̄_00 = −8π ∇⁻²ρ δ_ij; the nonlinear conformally flat data
    /// give γ_ij − δ_ij = (ψ⁴ − 1) δ_ij ≈ 4(ψ − 1) δ_ij = −8π ∇⁻²ρ δ_ij. Their
    /// relative difference is a nonlinear O(ε) effect, so halving the field
    /// amplitude A (ε ∝ A²) must divide it by ≈ 4.
    #[test]
    fn weak_field_limit_matches_linear_code() {
        use crate::linear::{set_consistent_gravity_data, sym_index, GravitySource, LinearBoundary, LinearGrid, LIN_FIELDS, OFF_E, OFF_H};
        let (n, half, s) = (33, 6.0, 1.0);
        let h = 2.0 * half / (n - 1) as f64;
        let rel = |amp: f64| {
            let em = pulse(amp, s);
            let rho_bar = conformal_energy_density(n, h, em);
            let data = solve_time_symmetric(&rho_bar, n, h, 1e-14, 100);
            let mut lin = LinearGrid::new(n, h, LinearBoundary::Sommerfeld);
            lin.fill(|x| {
                let (e, _) = em(x);
                let mut r = [0.0; LIN_FIELDS];
                r[OFF_E..OFF_E + 3].copy_from_slice(&e);
                r
            });
            set_consistent_gravity_data(&mut lin, 0.0, GravitySource::Electromagnetic);
            let (mut diff, mut scale): (f64, f64) = (0.0, 0.0);
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        let x = lin.point(ix, iy, iz);
                        if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > 9.0 {
                            continue;
                        }
                        let h_xx = 0.5 * lin.get(ix, iy, iz, OFF_H + sym_index(0, 0));
                        let nonlin = data.psi[(ix * n + iy) * n + iz].powi(4) - 1.0;
                        diff = diff.max((nonlin - h_xx).abs());
                        scale = scale.max(h_xx.abs());
                    }
                }
            }
            diff / scale
        };
        let (r1, r2) = (rel(0.3), rel(0.15));
        println!("X1 (initial data): relative difference nonlinear vs linear {r1:.3e} (A = 0.3), {r2:.3e} (A = 0.15), ratio {:.2}", r1 / r2);
        assert!(r1 < 0.05, "not in the weak-field regime");
        assert!((r1 / r2 - 4.0).abs() < 0.4, "difference does not scale like ε ∝ A²");
    }

    /// Linearized 3-Ricci tensor R_ij = ½(∂_k∂_i h_kj + ∂_k∂_j h_ki − ∂_i∂_j h_kk
    /// − ∇²h_ij) at interior point (ix, iy, iz), 4th-order differences.
    /// `hc[c]` holds h_ij on the n³ grid in (xx, xy, xz, yy, yz, zz) order.
    fn linearized_ricci(hc: &[Vec<f64>; 6], n: usize, h: f64, p: [usize; 3]) -> [f64; 6] {
        let idx = |q: [isize; 3]| (q[0] as usize * n + q[1] as usize) * n + q[2] as usize;
        let comp = |i: usize, j: usize| match (i.min(j), i.max(j)) {
            (0, 0) => 0, (0, 1) => 1, (0, 2) => 2, (1, 1) => 3, (1, 2) => 4, _ => 5,
        };
        let pp = [p[0] as isize, p[1] as isize, p[2] as isize];
        let at = |c: usize, d: [isize; 3]| hc[c][idx([pp[0] + d[0], pp[1] + d[1], pp[2] + d[2]])];
        let unit = |a: usize, k: isize| {
            let mut d = [0isize; 3];
            d[a] = k;
            d
        };
        // 4th-order ∂_a∂_b of component c
        let d2 = |c: usize, a: usize, b: usize| -> f64 {
            if a == b {
                let w = [(-2, -1.0 / 12.0), (-1, 16.0 / 12.0), (0, -30.0 / 12.0), (1, 16.0 / 12.0), (2, -1.0 / 12.0)];
                w.iter().map(|&(k, wk)| wk * at(c, unit(a, k))).sum::<f64>() / (h * h)
            } else {
                let w1 = [(-2isize, 1.0 / 12.0), (-1, -8.0 / 12.0), (1, 8.0 / 12.0), (2, -1.0 / 12.0)];
                let mut s = 0.0;
                for &(ka, wa) in &w1 {
                    for &(kb, wb) in &w1 {
                        let mut d = unit(a, ka);
                        d[b] += kb;
                        s += wa * wb * at(c, d);
                    }
                }
                s / (h * h)
            }
        };
        let mut r = [0.0; 6];
        for (out, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].into_iter().enumerate() {
            let mut v = 0.0;
            for k in 0..3 {
                v += 0.5 * (d2(comp(k, j), k, i) + d2(comp(k, i), k, j) - d2(comp(k, k), i, j) - d2(comp(i, j), k, k));
            }
            r[out] = v;
        }
        r
    }

    /// Test X1 (evolution): the same electric pulse, released from rest, is
    /// evolved by the nonlinear Einstein–Maxwell code (Z4c, 1+log lapse,
    /// constraint-solved data) and by the linear code (Lorenz gauge,
    /// consistent data). The linearized 3-Ricci tensor of the slice is
    /// invariant under first-order gauge changes (they shift h_ij by
    /// ∂_iξ_j + ∂_jξ_i, which leaves it unchanged), so it can be compared
    /// directly although the two codes use different gauges. Compared in
    /// |x| ≤ 2.5 at t = 1.5, where the pulse has already spread, before the
    /// boundary can matter. Returns the relative difference max|ΔR_ij|/max|R_ij|.
    fn evolved_ricci_difference(n: usize, amp: f64) -> f64 {
        use crate::linear::{linear_step_rk4, set_consistent_gravity_data, sym_index, GravitySource, LinearBoundary, LinearConfig, LinearGrid, LIN_FIELDS, OFF_E, OFF_H};
        use crate::z4c::{Z_CHI, Z_GT};
        let (half, s, t_end, ball) = (6.0, 1.0, 1.5, 2.5);
        let h = 2.0 * half / (n - 1) as f64;
        let em = pulse(amp, s);
        let dt = 0.25 * h;
        let steps = (t_end / dt).round() as usize;
        // nonlinear
        let rho_bar = conformal_energy_density(n, h, em);
        let data = solve_time_symmetric(&rho_bar, n, h, 1e-14, 100);
        let psi = data.psi.clone();
        let idx = move |x: [f64; 3]| {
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
        let params = Z4cParams { kappa1: 0.02, kappa2: 0.0, eta: 0.0, evolve_lapse: true, harmonic: false, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
        for _ in 0..steps {
            g.step_rk4(dt, &params, 0.0);
        }
        // linear
        let mut lin = LinearGrid::new(n, h, LinearBoundary::Sommerfeld);
        lin.fill(|x| {
            let (e, _) = em(x);
            let mut r = [0.0; LIN_FIELDS];
            r[OFF_E..OFF_E + 3].copy_from_slice(&e);
            r
        });
        set_consistent_gravity_data(&mut lin, 0.0, GravitySource::Electromagnetic);
        let cfg = LinearConfig { source: GravitySource::Electromagnetic, current: None, eps_ko: 0.0 };
        for k in 0..steps {
            linear_step_rk4(&mut lin, k as f64 * dt, dt, &cfg);
        }
        // h_ij in both codes; linear: h_ij = h̄_ij − ½δ_ij h̄, h̄ = −h̄_00 + h̄_kk
        let comps = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
        let n3 = n * n * n;
        let mut h_nl: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0; n3]);
        let mut h_li: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0; n3]);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let p = (ix * n + iy) * n + iz;
                    let chi = g.get(ix, iy, iz, Z_CHI);
                    let hb = |a: usize, b: usize| lin.get(ix, iy, iz, OFF_H + sym_index(a, b));
                    let trace = -hb(0, 0) + hb(1, 1) + hb(2, 2) + hb(3, 3);
                    for (c, &(i, j)) in comps.iter().enumerate() {
                        let delta = if i == j { 1.0 } else { 0.0 };
                        h_nl[c][p] = g.get(ix, iy, iz, Z_GT + c) / chi - delta;
                        h_li[c][p] = hb(i + 1, j + 1) - 0.5 * delta * trace;
                    }
                }
            }
        }
        let (mut diff, mut scale): (f64, f64) = (0.0, 0.0);
        for ix in 2..n - 2 {
            for iy in 2..n - 2 {
                for iz in 2..n - 2 {
                    let x = g.point(ix, iy, iz);
                    if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > ball * ball {
                        continue;
                    }
                    let a = linearized_ricci(&h_nl, n, h, [ix, iy, iz]);
                    let b = linearized_ricci(&h_li, n, h, [ix, iy, iz]);
                    for c in 0..6 {
                        diff = diff.max((a[c] - b[c]).abs());
                        scale = scale.max(b[c].abs());
                    }
                }
            }
        }
        diff / scale
    }

    /// Test X1 (evolution): the relative difference between the two codes is
    /// a truncation part plus a nonlinear part ∝ ε ∝ A²; see
    /// [`evolved_ricci_difference`].
    #[test]
    fn evolution_weak_field_limit_matches_linear_code() {
        let n = 49;
        let amps = [0.3, 0.15, 0.075];
        let d: Vec<f64> = amps.iter().map(|&a| evolved_ricci_difference(n, a)).collect();
        println!("X1 (evolution, t = 1.5): relative R_ij difference {:.3e} (A = 0.3), {:.3e} (A = 0.15), {:.3e} (A = 0.075); ratios {:.2}, {:.2}",
            d[0], d[1], d[2], d[0] / d[1], d[1] / d[2]);
        // d(A) = a + b A²: b from the two smaller amplitudes; then the step
        // ratio (d₀ − d₁)/(d₁ − d₂) must be (0.09 − 0.0225)/(0.0225 − 0.005625) = 4.
        let b = (d[1] - d[2]) / (amps[1] * amps[1] - amps[2] * amps[2]);
        let a49 = d[2] - b * amps[2] * amps[2];
        let step_ratio = (d[0] - d[1]) / (d[1] - d[2]);
        // The truncation part a must converge at the codes' order.
        let a33 = evolved_ricci_difference(33, 0.075) - b * amps[2] * amps[2];
        let order = (a33 / a49).ln() / (48.0f64 / 32.0).ln();
        println!("   fit d = a + b A²: b = {b:.3}, step ratio {step_ratio:.2} (expected 4); truncation a = {a33:.3e} (n = 33) → {a49:.3e} (n = 49), order {order:.2}");
        assert!((step_ratio - 4.0).abs() < 0.4, "nonlinear difference not ∝ ε ∝ A²");
        assert!(order > 3.0, "truncation part does not converge: order {order:.2}");
    }
}
