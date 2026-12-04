//! Poisson solver ∇²φ = f on the uniform grid (conjugate gradients).
//!
//! Used for initial data: the linear-gravity starting data of M3, and later
//! the constraint equations of M7.
//!
//! The Laplacian is the same 4th-order 5-point-per-axis stencil the evolution
//! uses, so the solution is consistent with the evolved equations to round-off.
//! Unknowns are the points `[2, n−2)³`; the two outermost layers hold Dirichlet
//! values. For a source of compact support those are set from the multipole
//! expansion of the free-space solution,
//! ```text
//!   φ(x) = −(1/4π) ∫ f(x′)/|x − x′| d³x′ ≈ −(1/4π) [ M/r + D·x/r³ ],
//!   M = ∫ f,  D = ∫ f x′,
//! ```
//! so the error from truncating the domain falls like 1/r³ at the boundary.
//! Coordinates are grid-centred ([`crate::boundary::coord`]).

use crate::boundary::coord;
use rayon::prelude::*;

/// Width of the Dirichlet layer (reach of the 4th-order stencil).
const DIRICHLET: usize = 2;

/// Result of a solve.
#[derive(Debug, Clone)]
pub struct PoissonSolution {
    /// φ on all n³ points (flat, stride 1).
    pub phi: Vec<f64>,
    pub iterations: usize,
    /// Final residual ‖∇²φ − f‖₂ / ‖f‖₂ over the unknowns.
    pub relative_residual: f64,
}

#[inline]
fn idx(n: usize, ix: usize, iy: usize, iz: usize) -> usize {
    (ix * n + iy) * n + iz
}

/// 4th-order Laplacian of `u` at every unknown point (zero elsewhere).
fn laplacian(u: &[f64], n: usize, h: f64) -> Vec<f64> {
    let c = 1.0 / (12.0 * h * h);
    let r = DIRICHLET..n - DIRICHLET;
    let mut out = vec![0.0; u.len()];
    out.par_chunks_mut(n * n).enumerate().for_each(|(ix, slab)| {
        if !r.contains(&ix) {
            return;
        }
        for iy in r.clone() {
            for iz in r.clone() {
                let u0 = u[idx(n, ix, iy, iz)];
                let d2 = |p2: f64, p1: f64, m1: f64, m2: f64| -p2 + 16.0 * p1 - 30.0 * u0 + 16.0 * m1 - m2;
                let s = d2(u[idx(n, ix + 2, iy, iz)], u[idx(n, ix + 1, iy, iz)], u[idx(n, ix - 1, iy, iz)], u[idx(n, ix - 2, iy, iz)])
                    + d2(u[idx(n, ix, iy + 2, iz)], u[idx(n, ix, iy + 1, iz)], u[idx(n, ix, iy - 1, iz)], u[idx(n, ix, iy - 2, iz)])
                    + d2(u[idx(n, ix, iy, iz + 2)], u[idx(n, ix, iy, iz + 1)], u[idx(n, ix, iy, iz - 1)], u[idx(n, ix, iy, iz - 2)]);
                slab[iy * n + iz] = c * s;
            }
        }
    });
    out
}

fn is_unknown(n: usize, ix: usize, iy: usize, iz: usize) -> bool {
    let r = DIRICHLET..n - DIRICHLET;
    r.contains(&ix) && r.contains(&iy) && r.contains(&iz)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.par_iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Solve ∇²φ = f with Dirichlet values `boundary(x)` on the two outermost
/// layers, to relative residual `tol` (or `max_iter` iterations).
///
/// `f` is given on all n³ points (values outside the unknowns are ignored).
pub fn solve_dirichlet(
    f: &[f64],
    n: usize,
    h: f64,
    boundary: impl Fn([f64; 3]) -> f64,
    tol: f64,
    max_iter: usize,
) -> PoissonSolution {
    assert_eq!(f.len(), n * n * n);
    assert!(n > 2 * DIRICHLET, "grid too small");

    // φ = φ_b + u, where φ_b carries the boundary values (zero inside) and u
    // vanishes on the boundary. Then ∇²u = f − ∇²φ_b on the unknowns.
    let mut phi_b = vec![0.0; f.len()];
    for ix in 0..n {
        for iy in 0..n {
            for iz in 0..n {
                if !is_unknown(n, ix, iy, iz) {
                    phi_b[idx(n, ix, iy, iz)] = boundary([coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)]);
                }
            }
        }
    }
    let lap_b = laplacian(&phi_b, n, h);
    let mask: Vec<f64> = (0..f.len())
        .map(|p| {
            let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
            if is_unknown(n, ix, iy, iz) { 1.0 } else { 0.0 }
        })
        .collect();
    // Solve A u = b with A = −∇² (SPD on the unknowns), b = −(f − ∇²φ_b).
    let b: Vec<f64> = (0..f.len()).map(|p| -(f[p] - lap_b[p]) * mask[p]).collect();
    let fnorm = dot(&b, &b).sqrt().max(1e-300);

    let apply = |u: &[f64]| -> Vec<f64> { laplacian(u, n, h).into_iter().map(|v| -v).collect() };

    let mut u = vec![0.0; f.len()];
    let mut r = b.clone();
    let mut p = r.clone();
    let mut rr = dot(&r, &r);
    let mut iterations = 0;
    while iterations < max_iter && rr.sqrt() / fnorm > tol {
        let ap = apply(&p);
        let alpha = rr / dot(&p, &ap);
        u.par_iter_mut().zip(&p).for_each(|(u, p)| *u += alpha * p);
        r.par_iter_mut().zip(&ap).for_each(|(r, ap)| *r -= alpha * ap);
        let rr_new = dot(&r, &r);
        let beta = rr_new / rr;
        p.par_iter_mut().zip(&r).for_each(|(p, r)| *p = r + beta * *p);
        rr = rr_new;
        iterations += 1;
    }

    let phi: Vec<f64> = phi_b.iter().zip(&u).map(|(a, b)| a + b).collect();
    PoissonSolution { phi, iterations, relative_residual: rr.sqrt() / fnorm }
}

/// Solve ∇²φ = f for a source of (effectively) compact support, with
/// boundary values from the monopole + dipole free-space expansion.
pub fn solve_free_space(f: &[f64], n: usize, h: f64, tol: f64, max_iter: usize) -> PoissonSolution {
    let h3 = h * h * h;
    let mut m = 0.0;
    let mut d = [0.0; 3];
    for ix in 0..n {
        for iy in 0..n {
            for iz in 0..n {
                let v = f[idx(n, ix, iy, iz)] * h3;
                m += v;
                let x = [coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)];
                for k in 0..3 {
                    d[k] += v * x[k];
                }
            }
        }
    }
    let four_pi = 4.0 * std::f64::consts::PI;
    solve_dirichlet(
        f,
        n,
        h,
        |x| {
            let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            -(m / r + (d[0] * x[0] + d[1] * x[1] + d[2] * x[2]) / (r * r * r)) / four_pi
        },
        tol,
        max_iter,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Manufactured solution: φ_exact = e^{−|x−c|²/s²}, f = ∇²φ_exact, with
    /// exact Dirichlet values. Returns the max error of the solve.
    fn gaussian_case(n: usize) -> f64 {
        let s = 0.8;
        let half = 5.0;
        let h = 2.0 * half / (n - 1) as f64;
        let c = [0.3, -0.2, 0.1];
        let exact = |x: [f64; 3]| {
            let r2 = (x[0] - c[0]).powi(2) + (x[1] - c[1]).powi(2) + (x[2] - c[2]).powi(2);
            (-r2 / (s * s)).exp()
        };
        // ∇² e^{−r²/s²} = (4r²/s⁴ − 6/s²) e^{−r²/s²}
        let lap = |x: [f64; 3]| {
            let r2 = (x[0] - c[0]).powi(2) + (x[1] - c[1]).powi(2) + (x[2] - c[2]).powi(2);
            (4.0 * r2 / s.powi(4) - 6.0 / (s * s)) * (-r2 / (s * s)).exp()
        };
        let mut f = vec![0.0; n * n * n];
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    f[idx(n, ix, iy, iz)] = lap([coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)]);
                }
            }
        }
        let sol = solve_dirichlet(&f, n, h, exact, 1e-12, 5000);
        assert!(sol.relative_residual < 1e-12, "CG did not converge: {:e}", sol.relative_residual);
        let mut err: f64 = 0.0;
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = [coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)];
                    err = err.max((sol.phi[idx(n, ix, iy, iz)] - exact(x)).abs());
                }
            }
        }
        err
    }

    /// With exact Dirichlet values the solution converges at 4th order.
    #[test]
    fn dirichlet_solution_converges_at_fourth_order() {
        // n = 21 has under 2 points per Gaussian width and is pre-asymptotic
        // (measured order 3.40 for 21 → 41); 41 → 81 gives 3.87.
        let (e1, e2) = (gaussian_case(41), gaussian_case(81));
        let order = (e1 / e2).log2();
        println!("Poisson: {e1:.2e} → {e2:.2e}, order {order:.2}");
        assert!(order > 3.6, "order {order:.2}");
    }

    /// Free-space solve of ∇²φ = 4πρ for a unit Gaussian charge reproduces
    /// the exact potential φ = −Q erf(r/s)/r with Q = ∫ρ.
    #[test]
    fn free_space_gaussian_charge() {
        // Measured: 1.96e-2 (n=25), 1.39e-3 (49), 9.17e-5 (97): order 3.8–3.9,
        // so the multipole boundary values add no visible error.
        let (e1, e2) = (free_space_case(49), free_space_case(97));
        let order = (e1 / e2).log2();
        assert!(order > 3.6, "order {order:.2}");
        assert!(e2 < 2e-4, "error {e2:e}");
    }
    fn free_space_case(n: usize) -> f64 {
        let (half, s) = (6.0, 0.7);
        let h = 2.0 * half / (n - 1) as f64;
        let norm = 1.0 / (PI.powf(1.5) * s * s * s); // ∫ρ = 1
        let mut f = vec![0.0; n * n * n];
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = [coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)];
                    let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                    f[idx(n, ix, iy, iz)] = 4.0 * PI * norm * (-r2 / (s * s)).exp();
                }
            }
        }
        let sol = solve_free_space(&f, n, h, 1e-12, 5000);
        // erf(x) = (2/√π) ∫₀ˣ e^{−t²} dt by composite Simpson (≈1e-15 for x ≤ 6);
        // erf(x) = 1 to double precision for x > 6.
        let erf = |x: f64| {
            if x > 6.0 {
                return 1.0;
            }
            let m = 4000;
            let dt = x / m as f64;
            let mut sum = 1.0 + (-x * x).exp();
            for k in 1..m {
                let t = k as f64 * dt;
                sum += if k % 2 == 1 { 4.0 } else { 2.0 } * (-t * t).exp();
            }
            2.0 / PI.sqrt() * sum * dt / 3.0
        };
        let mut err: f64 = 0.0;
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = [coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)];
                    let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                    let exact = if r < 1e-12 { -2.0 / (PI.sqrt() * s) } else { -erf(r / s) / r };
                    err = err.max((sol.phi[idx(n, ix, iy, iz)] - exact).abs());
                }
            }
        }
        println!("free-space Gaussian n={n}: max error {err:.2e} ({} iterations)", sol.iterations);
        err
    }
}
