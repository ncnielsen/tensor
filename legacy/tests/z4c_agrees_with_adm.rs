//! Moved from numerical_relativity::z4c_grid (test Z5) when the ADM code became the `legacy` crate.
use numerical_relativity::z4c::{Z4cParams, Z_ALPHA, Z_CHI, Z_GT};
use numerical_relativity::boundary::coord;
use numerical_relativity::z4c_grid::*;

/// Test Z5: Z4c and the verified ADM code evolve the same smooth,
/// constraint-satisfying data (flat γ, K = 0, a Gaussian bump in α,
/// 1+log slicing, zero shift) for a short time. Both solve the same PDEs,
/// so their difference in γ_xx and α is truncation error and must
/// converge to zero at 4th order. Compared in |x| ≤ 1, which boundary
/// effects cannot reach by t = 0.5.
#[test]
fn z4c_agrees_with_adm() {
    use legacy::adm::Gauge;
    use legacy::grid::{adm_step_rk4_with_boundary, AdmGrid, FdOrder, OuterBoundary};
    let (amp, sigma, half, t_end) = (0.01, 1.0, 3.0, 0.5);
    let alpha0 = move |x: [f64; 3]| 1.0 + amp * (-(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) / (sigma * sigma)).exp();
    let diff = |n: usize| {
        let h = 2.0 * half / (n - 1) as f64;
        let dt = 0.25 * h;
        let steps = (t_end / dt).round() as usize;
        // ADM
        let mut a = AdmGrid::new(n, h);
        a.init_flat_all();
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    a.set_alpha_val(ix, iy, iz, alpha0([coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)]));
                }
            }
        }
        for _ in 0..steps {
            adm_step_rk4_with_boundary(&mut a, dt, Gauge::OnePlusLog, FdOrder::Fourth, 0.0, OuterBoundary::Sommerfeld);
        }
        // Z4c
        let mut z = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
        z.fill_from_adm(|x| ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], alpha0(x), [0.0; 3]));
        let params = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: true, harmonic: false, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: numerical_relativity::z4c::Scheme::Z4c };
        for _ in 0..steps {
            z.step_rk4(dt, &params, 0.0);
        }
        let mut d: f64 = 0.0;
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = z.point(ix, iy, iz);
                    if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > 1.0 {
                        continue;
                    }
                    let gxx_z = z.get(ix, iy, iz, Z_GT) / z.get(ix, iy, iz, Z_CHI);
                    let gxx_a = a.gamma(ix, iy, iz).component(&[0, 0]);
                    d = d.max((gxx_z - gxx_a).abs()).max((z.get(ix, iy, iz, Z_ALPHA) - a.alpha_val(ix, iy, iz)).abs());
                }
            }
        }
        d / amp
    };
    let (d1, d2) = (diff(25), diff(49));
    let order = (d1 / d2).log2();
    println!("Z5 Z4c vs ADM (t = 0.5): relative difference {d1:.2e} → {d2:.2e}, order {order:.2}");
    assert!(order > 3.0, "order {order:.2}");
}
