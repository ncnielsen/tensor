//! Energy and angular-momentum fluxes through spheres (research plan, M3).
//!
//! Fluxes are evaluated on a [`SphereQuadrature`] centred on the grid centre,
//! with fields interpolated from a [`LinearGrid`] in Sommerfeld mode.
//! All quantities are *outgoing* rates (G = c = 1, Gaussian units).
//!
//! # Electromagnetic
//!
//! ```text
//!   P_EM  = ∮ (E × B)·n / 4π  dA
//!   τ_EM  = ∮ [x × (T·n)]_z dA = −(R/4π) ∮ [(E·n)(n × E) + (B·n)(n × B)]_z dA
//! ```
//! where T_ij is the Maxwell momentum-flux tensor (the isotropic part of T·n
//! is parallel to n and drops out of x × T·n).
//!
//! # Gravitational (linearized, Lorenz gauge)
//!
//! With the transverse-traceless projection h^TT_ab = Λ_ab,cd(n) h̄_cd,
//! Λ_ab,cd = P_ac P_bd − ½ P_ab P_cd, P = δ − nn, and ḣ = Π:
//! ```text
//!   P_GW = (R²/32π) ∮ ḣ^TT_ab ḣ^TT_ab dΩ
//!   τ_GW = (R²/32π) ∮ [ −ḣ^TT_ab ∂_φ h^TT_ab + 2 (h^TT_ax ḣ^TT_ay − h^TT_ay ḣ^TT_ax) ] dΩ
//! ```
//! i.e. dJ^i/dt = (R²/32π) ∮ [−ε^{ikl} ḣ_ab x^k ∂_l h_ab + 2 ε^{ikl} h_ak ḣ_al] dΩ
//! (cf. Maggiore, *Gravitational Waves* vol. 1, §1.4). The orbital term
//! (with ∂_φ acting on Cartesian components, i.e. including the rotation of
//! the polarisation basis) and the spin term contribute 1/3 and 2/3 of the
//! total for a rotating quadrupole; the total reproduces dJ/dE = m/ω. With
//! the two spin indices swapped the total would be −1/3 — checked both on the
//! analytic far field and in `rotating_quadrupole_matches_quadrupole_formula`.
//!
//! These are exact at
//! large R; at finite R they carry near-zone corrections that fall off with
//! R, so results should be extrapolated in 1/R. ∂_φ along each ring of the
//! quadrature is taken spectrally (the φ nodes are equally spaced).

use crate::pmath::Portable;
use crate::linear::{sym_index, LinearBoundary, LinearGrid, LIN_FIELDS, OFF_B, OFF_E, OFF_H, OFF_P};
use crate::sphere::{interpolate, OutsideGrid, SphereQuadrature};
use std::f64::consts::PI;

/// Outgoing fluxes through one sphere at one instant.
#[derive(Debug, Clone, Copy, Default)]
pub struct Fluxes {
    /// Electromagnetic power (energy per unit time).
    pub em_power: f64,
    /// Electromagnetic angular momentum about z per unit time.
    pub em_torque_z: f64,
    /// Gravitational-wave power.
    pub gw_power: f64,
    /// Gravitational-wave angular momentum about z per unit time.
    pub gw_torque_z: f64,
}

/// Spectral derivative along one equally spaced periodic ring of samples.
pub fn ring_derivative(f: &[f64]) -> Vec<f64> {
    let n = f.len();
    let mut out = vec![0.0; n];
    let kmax = (n - 1) / 2; // Nyquist mode dropped for even n
    for k in 1..=kmax {
        let (mut a, mut b) = (0.0, 0.0);
        for (j, v) in f.iter().enumerate() {
            let ang = 2.0 * PI * (k * j) as f64 / n as f64;
            a += v * ang.pcos();
            b += v * ang.psin();
        }
        let (a, b) = (2.0 * a / n as f64, 2.0 * b / n as f64);
        // f ⊃ a cos kφ + b sin kφ  ⇒  f' ⊃ k(−a sin kφ + b cos kφ)
        for (j, o) in out.iter_mut().enumerate() {
            let ang = 2.0 * PI * (k * j) as f64 / n as f64;
            *o += k as f64 * (-a * ang.psin() + b * ang.pcos());
        }
    }
    out
}

/// TT projection of a symmetric 3×3 tensor for direction n.
pub fn tt_project(x: &[[f64; 3]; 3], n: [f64; 3]) -> [[f64; 3]; 3] {
    let mut p = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            p[a][b] = if a == b { 1.0 } else { 0.0 } - n[a] * n[b];
        }
    }
    // P X P
    let mut pxp = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let mut s = 0.0;
            for c in 0..3 {
                for d in 0..3 {
                    s += p[a][c] * x[c][d] * p[d][b];
                }
            }
            pxp[a][b] = s;
        }
    }
    let tr: f64 = (0..3).map(|a| pxp[a][a]).sum();
    let mut out = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            out[a][b] = pxp[a][b] - 0.5 * p[a][b] * tr;
        }
    }
    out
}

/// Where the fields live in a flat-storage grid (stride and offsets).
/// `e`/`b` may be `None` to skip the electromagnetic fluxes.
#[derive(Debug, Clone, Copy)]
pub struct FieldLayout {
    pub stride: usize,
    pub e: Option<usize>,
    pub b: Option<usize>,
    /// Offset of h̄_μν (10 components in `sym_index` order).
    pub hbar: usize,
    /// Offset of Π_μν = ∂_t h̄_μν.
    pub pi: usize,
}

/// Layout of a [`LinearGrid`].
pub const LINEAR_LAYOUT: FieldLayout = FieldLayout { stride: LIN_FIELDS, e: Some(OFF_E), b: Some(OFF_B), hbar: OFF_H, pi: OFF_P };

/// Outgoing EM and GW fluxes through the sphere `q` at the current instant.
pub fn sphere_fluxes(grid: &LinearGrid, q: &SphereQuadrature) -> Result<Fluxes, OutsideGrid> {
    assert_eq!(grid.boundary(), LinearBoundary::Sommerfeld, "fluxes need grid-centred coordinates");
    sphere_fluxes_raw(grid.raw(), grid.n(), grid.h(), LINEAR_LAYOUT, q)
}

/// Fluxes for any n³ grid with grid-centred coordinates and the given layout.
/// The quadrature may be a subset of whole rings (e.g. polar caps).
pub fn sphere_fluxes_raw(
    raw: &[f64],
    n: usize,
    h: f64,
    layout: FieldLayout,
    q: &SphereQuadrature,
) -> Result<Fluxes, OutsideGrid> {
    let field = |off: usize, x: [f64; 3]| interpolate(raw, n, h, layout.stride, off, x);
    let r = q.radius;
    let nodes = &q.nodes;

    // Sample everything at every node.
    let mut hs: Vec<[[f64; 3]; 3]> = Vec::with_capacity(nodes.len()); // h^TT
    let mut ps: Vec<[[f64; 3]; 3]> = Vec::with_capacity(nodes.len()); // ḣ^TT
    let mut out = Fluxes::default();
    for node in nodes {
        let x = node.x;
        let nv = [x[0] / r, x[1] / r, x[2] / r];
        let mut e = [0.0; 3];
        let mut b = [0.0; 3];
        if let (Some(oe), Some(ob)) = (layout.e, layout.b) {
            for i in 0..3 {
                e[i] = field(oe + i, x)?;
                b[i] = field(ob + i, x)?;
            }
        }
        // EM power: (E × B)·n / 4π
        let s = [e[1] * b[2] - e[2] * b[1], e[2] * b[0] - e[0] * b[2], e[0] * b[1] - e[1] * b[0]];
        let sn = s[0] * nv[0] + s[1] * nv[1] + s[2] * nv[2];
        out.em_power += node.weight * r * r * sn / (4.0 * PI);
        // EM torque: −(R/4π)[(E·n)(n×E) + (B·n)(n×B)]_z
        let en = e[0] * nv[0] + e[1] * nv[1] + e[2] * nv[2];
        let bn = b[0] * nv[0] + b[1] * nv[1] + b[2] * nv[2];
        let nxe_z = nv[0] * e[1] - nv[1] * e[0];
        let nxb_z = nv[0] * b[1] - nv[1] * b[0];
        out.em_torque_z += node.weight * r * r * (-(r / (4.0 * PI)) * (en * nxe_z + bn * nxb_z));

        // Spatial h̄_ab and Π_ab, TT-projected.
        let mut hb = [[0.0; 3]; 3];
        let mut pb = [[0.0; 3]; 3];
        for a in 0..3 {
            for c in a..3 {
                let k = sym_index(a + 1, c + 1);
                let (hv, pv) = (field(layout.hbar + k, x)?, field(layout.pi + k, x)?);
                hb[a][c] = hv;
                hb[c][a] = hv;
                pb[a][c] = pv;
                pb[c][a] = pv;
            }
        }
        hs.push(tt_project(&hb, nv));
        ps.push(tt_project(&pb, nv));
    }

    // ∂_φ h^TT_ab along each ring.
    let nphi = q.n_phi;
    let mut dphi_h = vec![[[0.0; 3]; 3]; nodes.len()];
    for ring in 0..q.n_theta {
        let base = ring * nphi;
        for a in 0..3 {
            for c in 0..3 {
                let vals: Vec<f64> = (0..nphi).map(|j| hs[base + j][a][c]).collect();
                let d = ring_derivative(&vals);
                for j in 0..nphi {
                    dphi_h[base + j][a][c] = d[j];
                }
            }
        }
    }

    let pref = r * r / (32.0 * PI);
    for (k, node) in nodes.iter().enumerate() {
        let (hh, pp, dh) = (&hs[k], &ps[k], &dphi_h[k]);
        let mut pdot = 0.0;
        let mut orbital = 0.0;
        for a in 0..3 {
            for c in 0..3 {
                pdot += pp[a][c] * pp[a][c];
                orbital -= pp[a][c] * dh[a][c];
            }
        }
        let mut spin = 0.0;
        for a in 0..3 {
            spin += 2.0 * (hh[a][0] * pp[a][1] - hh[a][1] * pp[a][0]);
        }
        out.gw_power += node.weight * pref * pdot;
        out.gw_torque_z += node.weight * pref * (orbital + spin);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::{
        linear_step_rk4, set_consistent_gravity_data, GravitySource, LinearConfig, RotatingDipole, RotatingQuadrupole,
    };

    #[test]
    fn ring_derivative_is_spectral() {
        let n = 16;
        let f: Vec<f64> = (0..n).map(|j| (3.0 * 2.0 * PI * j as f64 / n as f64 + 0.4).sin()).collect();
        let d = ring_derivative(&f);
        for j in 0..n {
            let exact = 3.0 * (3.0 * 2.0 * PI * j as f64 / n as f64 + 0.4).cos();
            assert!((d[j] - exact).abs() < 1e-12);
        }
    }

    #[test]
    fn tt_projection_is_transverse_and_traceless() {
        let x = [[1.0, 0.3, -0.2], [0.3, -0.5, 0.7], [-0.2, 0.7, 0.9]];
        let n = [0.36, 0.48, 0.8];
        let t = tt_project(&x, n);
        let tr: f64 = (0..3).map(|a| t[a][a]).sum();
        assert!(tr.abs() < 1e-14);
        for a in 0..3 {
            let tn: f64 = (0..3).map(|b| t[a][b] * n[b]).sum();
            assert!(tn.abs() < 1e-14);
        }
        // Idempotent
        let tt = tt_project(&t, n);
        for a in 0..3 {
            for b in 0..3 {
                assert!((tt[a][b] - t[a][b]).abs() < 1e-14);
            }
        }
    }

    /// Run a Sommerfeld-box evolution and average the fluxes through spheres
    /// of the given radii over the last `periods` periods.
    struct Run {
        avg: Vec<Fluxes>,
        work: f64,
        torque: f64,
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        n: usize,
        h: f64,
        cfg: &LinearConfig,
        period: f64,
        t_start_avg: f64,
        periods: usize,
        radii: &[f64],
        dipole: Option<&RotatingDipole>,
    ) -> Run {
        let mut g = LinearGrid::new(n, h, LinearBoundary::Sommerfeld);
        let steps_per_period = ((period / (0.25 * h)).ceil() as usize).max(8);
        let dt = period / steps_per_period as f64;
        let start = (t_start_avg / dt).round() as usize;
        let total = start + periods * steps_per_period;
        let spheres: Vec<SphereQuadrature> = radii.iter().map(|&r| SphereQuadrature::new(r, 16)).collect();
        let mut avg = vec![Fluxes::default(); radii.len()];
        let (mut work, mut torque) = (0.0, 0.0);
        let samples = (periods * steps_per_period) as f64;
        for step in 0..total {
            let t = step as f64 * dt;
            linear_step_rk4(&mut g, t, dt, cfg);
            if step + 1 > start {
                // Fluxes at the end of this step (t + dt); a rectangle rule
                // over whole periods is spectrally accurate for periodic data.
                for (k, q) in spheres.iter().enumerate() {
                    let f = sphere_fluxes(&g, q).unwrap();
                    avg[k].em_power += f.em_power / samples;
                    avg[k].em_torque_z += f.em_torque_z / samples;
                    avg[k].gw_power += f.gw_power / samples;
                    avg[k].gw_torque_z += f.gw_torque_z / samples;
                }
                if let Some(d) = dipole {
                    let (w, tq) = source_work_and_torque(&g, d, t + dt);
                    work += w / samples;
                    torque += tq / samples;
                }
            }
        }
        Run { avg, work, torque }
    }

    /// Rate at which the dipole's charges and currents give energy and
    /// z-angular momentum to the field: −∫ J·E and −∫ [x × (ρE + J × B)]_z.
    fn source_work_and_torque(g: &LinearGrid, d: &RotatingDipole, t: f64) -> (f64, f64) {
        let n = g.n();
        let h3 = g.h().powi(3);
        let (mut w, mut tq) = (0.0, 0.0);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = g.point(ix, iy, iz);
                    let j = d.current(t, x);
                    let rho = d.charge(t, x);
                    let e = [g.get(ix, iy, iz, OFF_E), g.get(ix, iy, iz, OFF_E + 1), g.get(ix, iy, iz, OFF_E + 2)];
                    let b = [g.get(ix, iy, iz, OFF_B), g.get(ix, iy, iz, OFF_B + 1), g.get(ix, iy, iz, OFF_B + 2)];
                    w -= (j[0] * e[0] + j[1] * e[1] + j[2] * e[2]) * h3;
                    let f = [
                        rho * e[0] + j[1] * b[2] - j[2] * b[1],
                        rho * e[1] + j[2] * b[0] - j[0] * b[2],
                    ];
                    tq -= (x[0] * f[1] - x[1] * f[0]) * h3;
                }
            }
        }
        (w, tq)
    }

    /// Tests L2, D1, D2: a rotating electric dipole.
    /// - L2: radiated power and angular momentum match Larmor (with the
    ///   finite-size factor) within 2%.
    /// - D1/D2: in steady state the work and torque the source exerts on the
    ///   field equal the energy and angular momentum leaving through the
    ///   sphere (time averages over whole periods).
    #[test]
    fn rotating_dipole_radiation_and_balance() {
        let d = RotatingDipole::default();
        let current = |t: f64, x: [f64; 3]| d.current(t, x);
        let cfg = LinearConfig { source: GravitySource::None, current: Some(&current), eps_ko: 0.0 };
        let period = 2.0 * PI / d.omega;
        let r = run(49, 0.25, &cfg, period, 9.0, 2, &[3.0, 4.0, 5.0], Some(&d));
        let (p_exact, tq_exact) = (d.radiated_power(), d.radiated_torque());
        for (k, rad) in [3.0, 4.0, 5.0].iter().enumerate() {
            let f = r.avg[k];
            println!(
                "dipole R={rad}: P/P_exact = {:.4}, τ/τ_exact = {:.4}",
                f.em_power / p_exact,
                f.em_torque_z / tq_exact
            );
            assert!((f.em_power / p_exact - 1.0).abs() < 0.02, "L2 power at R={rad}");
            assert!((f.em_torque_z / tq_exact - 1.0).abs() < 0.02, "L2 torque at R={rad}");
        }
        println!(
            "dipole balance: work/flux = {:.5}, torque/flux = {:.5}",
            r.work / r.avg[1].em_power,
            r.torque / r.avg[1].em_torque_z
        );
        assert!((r.work / r.avg[1].em_power - 1.0).abs() < 0.01, "D1 energy balance");
        assert!((r.torque / r.avg[1].em_torque_z - 1.0).abs() < 0.01, "D2 angular-momentum balance");
    }

    /// Test L3: a rotating mass quadrupole radiates the power and angular
    /// momentum of the quadrupole formula (with the finite-size factor).
    /// Fluxes are extracted at several radii and extrapolated linearly in 1/R.
    #[test]
    fn rotating_quadrupole_matches_quadrupole_formula() {
        let q = RotatingQuadrupole { omega: 1.0, ..RotatingQuadrupole::default() };
        let src = move |t: f64, x: [f64; 3]| q.stress_energy(t, x);
        let cfg = LinearConfig { source: GravitySource::Prescribed(&src), current: None, eps_ko: 0.0 };
        let period = PI / q.omega; // GW period 2π/(2Ω)
        let radii = [4.0, 5.0, 6.0];
        let r = run(65, 0.25, &cfg, period, 9.0, 2, &radii, None);
        let (p_exact, tq_exact) = (q.radiated_power(), q.radiated_torque());
        for (k, rad) in radii.iter().enumerate() {
            println!(
                "quadrupole R={rad}: P/P_exact = {:.4}, τ/τ_exact = {:.4}",
                r.avg[k].gw_power / p_exact,
                r.avg[k].gw_torque_z / tq_exact
            );
        }
        // Linear fit in 1/R through the outer two radii.
        let extrap = |a: f64, b: f64, ra: f64, rb: f64| (a * ra - b * rb) / (ra - rb);
        let p_inf = extrap(r.avg[2].gw_power, r.avg[1].gw_power, 6.0, 5.0);
        let t_inf = extrap(r.avg[2].gw_torque_z, r.avg[1].gw_torque_z, 6.0, 5.0);
        println!("extrapolated: P/P_exact = {:.4}, τ/τ_exact = {:.4}", p_inf / p_exact, t_inf / tq_exact);
        assert!((p_inf / p_exact - 1.0).abs() < 0.02, "L3 power");
        assert!((t_inf / tq_exact - 1.0).abs() < 0.02, "L3 torque");
    }

    /// Gauge-consistent starting data for gravity sourced by an EM field that
    /// is already present at t = 0. With h̄ = Π = 0 the Lorenz condition is
    /// violated at O(1); with `set_consistent_gravity_data` the violation is
    /// truncation error and converges.
    ///
    /// The violation is measured inside r ≤ 3 of a box of half-width 5 at
    /// t = 1. The Sommerfeld condition (1/r fall-off per component) does not
    /// preserve the gauge for the static 1/r² dipole part of h̄_0j, so the
    /// boundary creates a resolution-independent violation; it travels inward
    /// at light speed and cannot reach r ≤ 3 by t = 1. Measured in the ball:
    /// consistent 2.0e-2, 9.6e-3, 1.8e-3, 7.4e-4 for n = 33, 41, 65, 81
    /// (order 3.5–3.7); naive 0.28 at every n. Over the whole grid the
    /// consistent order drops to 1.3 because of the boundary contribution.
    #[test]
    fn consistent_data_for_em_sourced_gravity() {
        use crate::linear::lorenz_constraint_l2_in_ball;
        let violation = |n: usize, consistent: bool| {
            let half = 5.0;
            let h = 2.0 * half / (n - 1) as f64;
            let sigma = 0.8;
            let mut g = LinearGrid::new(n, h, LinearBoundary::Sommerfeld);
            // E = ∇ × (ẑ ψ), B = ∇ × (x̂ ψ): divergence-free, with E × B ≠ 0.
            g.fill(|x| {
                let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                let psi = (-r2 / (sigma * sigma)).exp();
                let k = -2.0 / (sigma * sigma) * psi;
                let mut row = [0.0; LIN_FIELDS];
                row[OFF_E] = k * x[1];
                row[OFF_E + 1] = -k * x[0];
                row[OFF_B + 1] = k * x[2];
                row[OFF_B + 2] = -k * x[1];
                row
            });
            if consistent {
                let res = set_consistent_gravity_data(&mut g, 0.0, GravitySource::Electromagnetic);
                assert!(res < 1e-10);
            }
            let cfg = LinearConfig { source: GravitySource::Electromagnetic, current: None, eps_ko: 0.0 };
            let dt = 0.25 * h;
            for s in 0..(1.0 / dt).round() as usize {
                linear_step_rk4(&mut g, s as f64 * dt, dt, &cfg);
            }
            lorenz_constraint_l2_in_ball(&g, 3.0)
        };
        let (c1, c2) = (violation(33, true), violation(65, true));
        let naive = violation(65, false);
        let order = (c1 / c2).log2();
        println!("EM-sourced gauge violation: consistent {c1:.2e} → {c2:.2e} (order {order:.2}); naive {naive:.2e}");
        assert!(order > 3.0, "order {order:.2}");
        assert!(naive > 30.0 * c2, "naive data not distinguishable: {naive:e} vs {c2:e}");
    }
}
