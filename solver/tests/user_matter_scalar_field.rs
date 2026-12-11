//! A massless scalar field written as *user code*, outside the crate, through the
//! public `Matter` trait only. At weak amplitude it must follow the flat-space wave
//! equation: compared against the exact regular spherical wave
//! φ = [F(t − r) − F(t + r)]/r, F Gaussian, with the error falling at high order.
use numerical_relativity::matter::{Matter, MatterDerivs, MatterPoint, StressEnergy};
use numerical_relativity::z4c::Z4cParams;
use numerical_relativity::z4c_grid::{Z4cBoundary, Z4cGrid};
use std::sync::Arc;

/// Massless scalar field, first-order form: φ, Π = (∂_t φ − β^i ∂_i φ)/α, Ψ_i = ∂_i φ.
///   ∂_t φ   = α Π + β^i Ψ_i
///   ∂_t Ψ_i = ∂_i(α Π + β^j Ψ_j)
///   ∂_t Π   = β^i ∂_i Π + γ^{-1/2} ∂_i(α √γ γ^ij Ψ_j) + α K Π
/// with T_μν = ∂_μφ ∂_νφ − ½ g_μν (∂φ)² (no 4π: the coupling is G T_μν).
struct ScalarField;

fn inverse(g: &[f64; 6]) -> ([f64; 6], f64) {
    let [xx, xy, xz, yy, yz, zz] = *g;
    let det = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
    let inv = [
        (yy * zz - yz * yz) / det,
        (xz * yz - xy * zz) / det,
        (xy * yz - xz * yy) / det,
        (xx * zz - xz * xz) / det,
        (xy * xz - xx * yz) / det,
        (xx * yy - xy * xy) / det,
    ];
    (inv, det)
}
fn sym(i: usize, j: usize) -> usize {
    match (i.min(j), i.max(j)) {
        (0, 0) => 0,
        (0, 1) => 1,
        (0, 2) => 2,
        (1, 1) => 3,
        (1, 2) => 4,
        _ => 5,
    }
}

impl Matter for ScalarField {
    fn name(&self) -> &str {
        "scalar-field"
    }
    fn field_names(&self) -> &[&'static str] {
        &["phi", "pi", "psi_x", "psi_y", "psi_z"]
    }
    fn stress_energy(&self, p: &MatterPoint) -> StressEnergy {
        let (gi, _) = inverse(&p.gamma);
        let (pi, psi) = (p.fields[1], [p.fields[2], p.fields[3], p.fields[4]]);
        let mut psi2 = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                psi2 += gi[sym(i, j)] * psi[i] * psi[j];
            }
        }
        let mut s_ij = [0.0; 6];
        for i in 0..3 {
            for j in i..3 {
                s_ij[sym(i, j)] = psi[i] * psi[j] - 0.5 * p.gamma[sym(i, j)] * (psi2 - pi * pi);
            }
        }
        StressEnergy { rho: 0.5 * (pi * pi + psi2), s_i: [-pi * psi[0], -pi * psi[1], -pi * psi[2]], s_ij, s: -0.5 * psi2 + 1.5 * pi * pi }
    }
    fn rhs(&self, p: &MatterPoint, d: &MatterDerivs, out: &mut [f64]) {
        let (pi, psi) = (p.fields[1], [p.fields[2], p.fields[3], p.fields[4]]);
        let (gi, det) = inverse(&p.gamma);
        let sqrtg = det.sqrt();
        // ∂_k of the inverse metric and of √γ from ∂_k γ_ij
        let mut dgi = [[0.0; 6]; 3];
        let mut dsqrtg = [0.0; 3];
        for k in 0..3 {
            for a in 0..3 {
                for b in a..3 {
                    let mut v = 0.0;
                    for c in 0..3 {
                        for e in 0..3 {
                            v -= gi[sym(a, c)] * d.dgamma[k][sym(c, e)] * gi[sym(e, b)];
                        }
                    }
                    dgi[k][sym(a, b)] = v;
                }
            }
            let mut tr = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    tr += gi[sym(a, b)] * d.dgamma[k][sym(a, b)];
                }
            }
            dsqrtg[k] = 0.5 * sqrtg * tr;
        }
        let (dpi, dpsi) = (d.dfields[1], [d.dfields[2], d.dfields[3], d.dfields[4]]);
        // ∂_t φ
        out[0] = p.alpha * pi + (0..3).map(|i| p.beta[i] * psi[i]).sum::<f64>();
        // ∂_t Ψ_i = ∂_i(α Π + β^j Ψ_j)
        for i in 0..3 {
            let mut v = d.dalpha[i] * pi + p.alpha * dpi[i];
            for j in 0..3 {
                v += d.dbeta[i][j] * psi[j] + p.beta[j] * dpsi[j][i];
            }
            out[2 + i] = v;
        }
        // ∂_t Π
        let mut div = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                let g = gi[sym(i, j)];
                div += (d.dalpha[i] * sqrtg * g + p.alpha * dsqrtg[i] * g + p.alpha * sqrtg * dgi[i][sym(i, j)]) * psi[j] + p.alpha * sqrtg * g * dpsi[j][i];
            }
        }
        out[1] = (0..3).map(|i| p.beta[i] * dpi[i]).sum::<f64>() + div / sqrtg + p.alpha * p.ktr * pi;
    }
}

/// F(u) = A exp(−u²/σ²); φ = [F(t − r) − F(t + r)]/r and its Π, Ψ_i on flat space.
fn exact(x: [f64; 3], t: f64) -> [f64; 5] {
    let (a, s2) = (1e-4, 0.5_f64);
    let f = |u: f64| a * (-u * u / s2).exp();
    let fp = |u: f64| -2.0 * u / s2 * f(u);
    let fpp = |u: f64| (4.0 * u * u / (s2 * s2) - 2.0 / s2) * f(u);
    let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
    if r < 1e-9 {
        // limit r → 0: φ = −2F'(t), ∂_t φ = −2F''(t), ∂_i φ = 0
        return [-2.0 * fp(t), -2.0 * fpp(t), 0.0, 0.0, 0.0];
    }
    let phi = (f(t - r) - f(t + r)) / r;
    let dphi_dt = (fp(t - r) - fp(t + r)) / r;
    let dphi_dr = (-fp(t - r) - fp(t + r)) / r - phi / r;
    [phi, dphi_dt, dphi_dr * x[0] / r, dphi_dr * x[1] / r, dphi_dr * x[2] / r]
}

/// The exact-wave check for any scalar-field model; returns (error at n = 49, order).
fn wave_check(matter: Arc<dyn Matter>, label: &str) -> (f64, f64) {
    let t_end = 1.0;
    let mut errs = Vec::new();
    for n in [33usize, 49] {
        let half = 4.0;
        let h = 2.0 * half / (n - 1) as f64;
        let mut g = Z4cGrid::new_with_matter(n, h, Z4cBoundary::Sommerfeld, matter.clone());
        g.fill_from_adm(|_| ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], 1.0, [0.0; 3]));
        let st = g.raw().len() / (n * n * n);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let v = exact(g.point(ix, iy, iz), 0.0);
                    let b = g.index(ix, iy, iz) + (st - 5);
                    g.raw_mut()[b..b + 5].copy_from_slice(&v);
                }
            }
        }
        // frozen gauge: the field is weak, so the test is the matter evolution itself
        let p = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: false, harmonic: false, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: numerical_relativity::z4c::Scheme::Z4c };
        let dt = 0.25 * h;
        let steps = (t_end / dt).round() as usize;
        for _ in 0..steps {
            g.step_rk4(dt, &p, 0.0);
        }
        let t = steps as f64 * dt;
        // compare φ inside r ≤ 1.5 (the outer boundary cannot reach it by t = 1)
        let (mut e, mut smax) = (0.0f64, 0.0f64);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = g.point(ix, iy, iz);
                    if (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt() > 1.5 {
                        continue;
                    }
                    let b = g.index(ix, iy, iz) + (st - 5);
                    let ex = exact(x, t)[0];
                    e = e.max((g.raw()[b] - ex).abs());
                    smax = smax.max(ex.abs());
                }
            }
        }
        // normalise by the largest exact |φ| at time t in the compared region
        // (φ is identically zero at t = 0: the wave starts in Π)
        let scale = smax;
        println!("{label}, n = {n}: max |φ − exact| / max|φ_exact| = {:.3e} at t = {t:.3}", e / scale);
        errs.push(e / scale);
    }
    let order = (errs[0] / errs[1]).ln() / (48.0f64 / 32.0).ln();
    println!("{label}: convergence order {order:.2}");
    (errs[1], order)
}

#[test]
fn user_scalar_field_follows_the_flat_space_wave_equation() {
    let (e, order) = wave_check(Arc::new(ScalarField), "user scalar field");
    assert!(e < 2e-2, "error {e}");
    assert!(order > 3.0, "convergence order {order}");
}

/// The built-in model (`numerical_relativity::matter::ScalarField`) passes the same check.
#[test]
fn built_in_scalar_field_follows_the_flat_space_wave_equation() {
    let (e, order) = wave_check(Arc::new(numerical_relativity::matter::ScalarField), "built-in scalar field");
    assert!(e < 2e-2, "error {e}");
    assert!(order > 3.0, "convergence order {order}");
}
