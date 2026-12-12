//! Apparent-horizon finder (roadmap item 2d).
//!
//! An apparent horizon is a closed surface of vanishing outgoing null expansion,
//! Θ = (γ^ij − s^i s^j)(D_i s_j − K_ij) = 0, with s the outward unit normal. For a surface
//! F = |x − c| − h(θ, φ) = 0, star-shaped about a centre c,
//! Θ = (γ^ij − s^i s^j)(∂_i∂_j F − Γ^k_ij ∂_k F)/|∂F| − (γ^ij − s^i s^j) K_ij,
//! s_i = ∂_i F/|∂F|, |∂F|² = γ^ij ∂_i F ∂_j F (the derivative of |∂F| drops out under the
//! projector). h is a sum of real spherical harmonics up to degree `l_max`; the finder flows
//! h ← h − ε Θ, damping each harmonic by 1/(1 + l(l+1)/l_damp), until the projection of Θ
//! on the harmonics up to l_max (RMS over the sphere) is below `tol`: a
//! simplified fast flow (Gundlach, PRD 57, 863, 1998). Started outside the horizon, the flow
//! moves inward to the outermost surface with Θ = 0.
//!
//! γ_ij, ∂_kγ_ij and K_ij come from the grid by 4th-order Lagrange interpolation of their
//! grid values (derivatives by 4th-order differences); ∂F and ∂∂F of the analytic surface by
//! central differences. Results: the area A, the irreducible mass √(A/16π), and the mean
//! coordinate radius.

use crate::sphere::{axis_stencil, gauss_legendre, ylm};
use crate::z4c_grid::Z4cGrid;

/// A horizon found by [`find_horizon`].
#[derive(Clone, Debug)]
pub struct Horizon {
    pub centre: [f64; 3],
    pub l_max: usize,
    /// Real harmonic coefficients of h, ordered by (l, m), m = −l..l.
    pub coefficients: Vec<f64>,
    pub area: f64,
    pub irreducible_mass: f64,
    pub mean_radius: f64,
    /// Largest |Θ| on the surface at the end: the part the surface cannot represent (grid-
    /// scale truncation error of the interpolated fields), a measure of the finder's accuracy.
    pub max_expansion: f64,
    pub iterations: usize,
}

/// Settings of the finder.
#[derive(Clone, Copy, Debug)]
pub struct HorizonSettings {
    pub l_max: usize,
    /// Gauss–Legendre nodes in θ (2× in φ); must exceed l_max.
    pub n_theta: usize,
    pub tol: f64,
    pub max_iter: usize,
    /// Flow step ε (in units of the current mean radius squared).
    pub step: f64,
    pub l_damp: f64,
}

impl Default for HorizonSettings {
    fn default() -> Self {
        Self { l_max: 6, n_theta: 14, tol: 1e-6, max_iter: 2000, step: 0.5, l_damp: 6.0 }
    }
}

/// Real spherical harmonics: Y_l0, √2 Re Y_lm (m > 0), √2 Im Y_l|m| (m < 0).
fn real_ylm(l: usize, m: i64, theta: f64, phi: f64) -> f64 {
    let y = ylm(l, m.unsigned_abs() as i64, theta, phi);
    match m.cmp(&0) {
        std::cmp::Ordering::Equal => y[0],
        std::cmp::Ordering::Greater => std::f64::consts::SQRT_2 * y[0],
        std::cmp::Ordering::Less => std::f64::consts::SQRT_2 * y[1],
    }
}

fn shape(coef: &[f64], l_max: usize, theta: f64, phi: f64) -> f64 {
    let mut v = 0.0;
    let mut i = 0;
    for l in 0..=l_max {
        for m in -(l as i64)..=(l as i64) {
            v += coef[i] * real_ylm(l, m, theta, phi);
            i += 1;
        }
    }
    v
}

/// γ_ij, K_ij, ∂_kγ_ij interpolated to `p`.
fn fields_at(g: &Z4cGrid, p: [f64; 3]) -> Option<([f64; 6], [f64; 6], [[f64; 6]; 3])> {
    let (n, h) = (g.n(), g.h());
    let (bx, wx) = axis_stencil(p[0], n, h)?;
    let (by, wy) = axis_stencil(p[1], n, h)?;
    let (bz, wz) = axis_stencil(p[2], n, h)?;
    // the derivative stencils need two more points on each side
    if bx < 2 || by < 2 || bz < 2 || bx + 6 > n || by + 6 > n || bz + 6 > n {
        return None;
    }
    let (mut gm, mut km, mut dgm) = ([0.0; 6], [0.0; 6], [[0.0; 6]; 3]);
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                let w = wx[a] * wy[b] * wz[c];
                let (gg, kk, dd) = g.adm_with_derivatives(bx + a, by + b, bz + c);
                for q in 0..6 {
                    gm[q] += w * gg[q];
                    km[q] += w * kk[q];
                    for k in 0..3 {
                        dgm[k][q] += w * dd[k][q];
                    }
                }
            }
        }
    }
    Some((gm, km, dgm))
}

const SYM: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

/// The expansion Θ at the surface point in direction (θ, φ).
fn expansion(g: &Z4cGrid, centre: [f64; 3], coef: &[f64], l_max: usize, theta: f64, phi: f64) -> Option<f64> {
    let r = shape(coef, l_max, theta, phi);
    let nv = [theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()];
    let x = [centre[0] + r * nv[0], centre[1] + r * nv[1], centre[2] + r * nv[2]];
    let fval = |y: [f64; 3]| {
        let d = [y[0] - centre[0], y[1] - centre[1], y[2] - centre[2]];
        let rr = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let th = (d[2] / rr).clamp(-1.0, 1.0).acos();
        let ph = d[1].atan2(d[0]);
        rr - shape(coef, l_max, th, ph)
    };
    let del = 1e-4 * r.max(1e-3);
    let off = |i: usize, s: f64| {
        let mut y = x;
        y[i] += s;
        y
    };
    let mut df = [0.0; 3];
    let mut ddf = [[0.0; 3]; 3];
    let f0 = fval(x);
    for i in 0..3 {
        df[i] = (fval(off(i, del)) - fval(off(i, -del))) / (2.0 * del);
        ddf[i][i] = (fval(off(i, del)) - 2.0 * f0 + fval(off(i, -del))) / (del * del);
        for j in 0..i {
            let pp = |si: f64, sj: f64| {
                let mut y = x;
                y[i] += si;
                y[j] += sj;
                fval(y)
            };
            let v = (pp(del, del) - pp(del, -del) - pp(-del, del) + pp(-del, -del)) / (4.0 * del * del);
            ddf[i][j] = v;
            ddf[j][i] = v;
        }
    }
    let (gm, km, dgm) = fields_at(g, x)?;
    let gi = crate::z4c::inverse(&gm);
    let gu = |i: usize, j: usize| gi[SYM[i][j]];
    // Γ^k_ij ∂_k F = γ^kl Γ_lij ∂_k F, Γ_lij = ½(∂_i γ_lj + ∂_j γ_li − ∂_l γ_ij)
    let mut norm2 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            norm2 += gu(i, j) * df[i] * df[j];
        }
    }
    let norm = norm2.sqrt();
    let mut s_up = [0.0; 3];
    for i in 0..3 {
        for j in 0..3 {
            s_up[i] += gu(i, j) * df[j] / norm;
        }
    }
    let mut dfu = [0.0; 3];
    for k in 0..3 {
        for l in 0..3 {
            dfu[l] += gu(l, k) * df[k];
        }
    }
    let mut theta_exp = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            let proj = gu(i, j) - s_up[i] * s_up[j];
            let mut gam = 0.0;
            for l in 0..3 {
                gam += dfu[l] * 0.5 * (dgm[i][SYM[l][j]] + dgm[j][SYM[l][i]] - dgm[l][SYM[i][j]]);
            }
            theta_exp += proj * ((ddf[i][j] - gam) / norm - km[SYM[i][j]]);
        }
    }
    Some(theta_exp)
}

/// Area of the surface: ∮ √det q dθ dφ, q_ab = γ_ij e_a^i e_b^j, e_a = ∂x/∂(θ, φ).
fn area(g: &Z4cGrid, centre: [f64; 3], coef: &[f64], l_max: usize, n_theta: usize) -> Option<(f64, f64)> {
    let (mu, w) = gauss_legendre(n_theta);
    let n_phi = 2 * n_theta;
    let dphi = 2.0 * std::f64::consts::PI / n_phi as f64;
    let pos = |th: f64, ph: f64| {
        let r = shape(coef, l_max, th, ph);
        [centre[0] + r * th.sin() * ph.cos(), centre[1] + r * th.sin() * ph.sin(), centre[2] + r * th.cos()]
    };
    let (mut a, mut rsum, mut wsum) = (0.0, 0.0, 0.0);
    let d = 1e-5;
    for (k, &ct) in mu.iter().enumerate() {
        let th = ct.acos();
        for j in 0..n_phi {
            let ph = j as f64 * dphi;
            let x = pos(th, ph);
            let (gm, _, _) = fields_at(g, x)?;
            let et: [f64; 3] = std::array::from_fn(|i| (pos(th + d, ph)[i] - pos(th - d, ph)[i]) / (2.0 * d));
            let ep: [f64; 3] = std::array::from_fn(|i| (pos(th, ph + d)[i] - pos(th, ph - d)[i]) / (2.0 * d));
            let q = |u: &[f64; 3], v: &[f64; 3]| {
                let mut s = 0.0;
                for i in 0..3 {
                    for jj in 0..3 {
                        s += gm[SYM[i][jj]] * u[i] * v[jj];
                    }
                }
                s
            };
            let det = q(&et, &et) * q(&ep, &ep) - q(&et, &ep).powi(2);
            // dθ = dμ / sin θ
            a += det.sqrt() / th.sin() * w[k] * dphi;
            rsum += shape(coef, l_max, th, ph) * w[k] * dphi;
            wsum += w[k] * dphi;
        }
    }
    Some((a, rsum / wsum))
}

/// The projections of Θ on the real harmonics up to l_max (and the largest |Θ| at the nodes) for
/// the surface `coef`; None if the surface leaves the grid.
fn projections(g: &Z4cGrid, centre: [f64; 3], coef: &[f64], l_max: usize, nodes: &[(f64, f64, f64)]) -> Option<(Vec<f64>, f64)> {
    let vals: Vec<f64> = nodes.iter().map(|&(th, ph, _)| expansion(g, centre, coef, l_max, th, ph)).collect::<Option<_>>()?;
    let max = vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut projs = Vec::with_capacity(coef.len());
    for l in 0..=l_max {
        for m in -(l as i64)..=(l as i64) {
            projs.push(nodes.iter().zip(&vals).map(|(&(th, ph, wt), v)| wt * v * real_ylm(l, m, th, ph)).sum::<f64>());
        }
    }
    Some((projs, max))
}

/// Solve A x = b (dense, partial pivoting); None if singular.
fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-300 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            if f != 0.0 {
                for k in c..n {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// Newton's method on the shape coefficients: the projections of Θ up to l_max vanish. The Jacobian
/// comes from finite differences, the step is halved until the residual falls. Converges where the
/// flow cannot, e.g. for the strongly non-spherical common horizon of two close holes, provided the
/// start `coef` is near the horizon (a sphere about its size is enough there).
fn newton_horizon(g: &Z4cGrid, centre: [f64; 3], mut coef: Vec<f64>, s: &HorizonSettings, nodes: &[(f64, f64, f64)]) -> Option<(Vec<f64>, f64, usize)> {
    let norm = |p: &[f64]| p.iter().map(|v| v * v).sum::<f64>().sqrt() / (4.0 * std::f64::consts::PI).sqrt();
    let debug = std::env::var_os("NR_HORIZON_DEBUG").is_some();
    let (mut p, mut max) = projections(g, centre, &coef, s.l_max, nodes)?;
    let first = norm(&p);
    for it in 1..=40 {
        let res = norm(&p);
        // a converging iteration is far below half its start after 10 steps; one that is not has
        // stalled (e.g. near the punctures, or no horizon exists yet): give up early
        if it > 10 && res > 0.5 * first {
            return None;
        }
        if debug {
            eprintln!("newton it {it}: mean r {:.6}, resolved Θ {res:.3e}", coef[0] / (4.0 * std::f64::consts::PI).sqrt());
        }
        if res < s.tol {
            return Some((coef, max, it));
        }
        let rbar = coef[0] / (4.0 * std::f64::consts::PI).sqrt();
        let del = 1e-5 * rbar.max(1e-3);
        let nc = coef.len();
        let mut jac = vec![vec![0.0; nc]; nc];
        for i in 0..nc {
            let mut c2 = coef.clone();
            c2[i] += del;
            let (p2, _) = projections(g, centre, &c2, s.l_max, nodes)?;
            for k in 0..nc {
                jac[k][i] = (p2[k] - p[k]) / del;
            }
        }
        let step = solve_dense(jac, p.iter().map(|v| -v).collect())?;
        let mut lambda = 1.0;
        loop {
            let trial: Vec<f64> = coef.iter().zip(&step).map(|(c, d)| c + lambda * d).collect();
            if trial[0] > 0.0 {
                if let Some((pt, mt)) = projections(g, centre, &trial, s.l_max, nodes) {
                    if norm(&pt) < res {
                        coef = trial;
                        p = pt;
                        max = mt;
                        break;
                    }
                }
            }
            lambda *= 0.5;
            if lambda < 1e-3 {
                return None;
            }
        }
    }
    None
}

/// Find an apparent horizon around `centre`, starting from a sphere of coordinate radius
/// `r0` outside it: first the flow, and if the flow does not converge, Newton's method from the
/// same sphere. Returns None if the surface leaves the grid or neither converges.
pub fn find_horizon(g: &Z4cGrid, centre: [f64; 3], r0: f64, s: &HorizonSettings) -> Option<Horizon> {
    if let Some(h) = find_horizon_flow(g, centre, r0, s) {
        return Some(h);
    }
    let nc = (s.l_max + 1) * (s.l_max + 1);
    let (mu, w) = gauss_legendre(s.n_theta);
    let n_phi = 2 * s.n_theta;
    let dphi = 2.0 * std::f64::consts::PI / n_phi as f64;
    let nodes: Vec<(f64, f64, f64)> = mu.iter().zip(&w).flat_map(|(&ct, &wk)| (0..n_phi).map(move |j| (ct.acos(), j as f64 * dphi, wk * dphi))).collect();
    let mut coef = vec![0.0; nc];
    coef[0] = r0 * (4.0 * std::f64::consts::PI).sqrt();
    let (coef, max_theta, iterations) = newton_horizon(g, centre, coef, s, &nodes)?;
    let (a, mean_radius) = area(g, centre, &coef, s.l_max, s.n_theta)?;
    Some(Horizon { centre, l_max: s.l_max, coefficients: coef, area: a, irreducible_mass: (a / (16.0 * std::f64::consts::PI)).sqrt(), mean_radius, max_expansion: max_theta, iterations })
}

/// Largest |Θ| at the quadrature nodes for a surface found by Newton's method to count as a horizon.
/// Correct surfaces with l ≤ 8 reach 0.34 for the most pinched common horizon (two Brill–Lindquist holes
/// at separation 0.7 M, grid spacing 0.03) and 1.6e-4 for a round one; a spurious surface accepted in a
/// head-on evolution had 1.87.
pub const MAX_EXPANSION: f64 = 1.0;

fn quadrature_nodes(n_theta: usize) -> Vec<(f64, f64, f64)> {
    let (mu, w) = gauss_legendre(n_theta);
    let n_phi = 2 * n_theta;
    let dphi = 2.0 * std::f64::consts::PI / n_phi as f64;
    mu.iter().zip(&w).flat_map(|(&ct, &wk)| (0..n_phi).map(move |j| (ct.acos(), j as f64 * dphi, wk * dphi))).collect()
}

/// The spherical-harmonic coefficients (real Y_lm up to `l_max`) of the ellipsoid of revolution about
/// `axis` (a unit vector) with half-length `a` along it and `b` across, centred on the expansion centre.
/// A starting surface for a common horizon, which is elongated along the line through the punctures.
pub fn ellipsoid_coefficients(axis: [f64; 3], a: f64, b: f64, l_max: usize, n_theta: usize) -> Vec<f64> {
    let nodes = quadrature_nodes(n_theta);
    let mut coef = vec![0.0; (l_max + 1) * (l_max + 1)];
    for &(th, ph, w) in &nodes {
        let n = [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()];
        let c = n[0] * axis[0] + n[1] * axis[1] + n[2] * axis[2];
        let r = 1.0 / ((c / a).powi(2) + (1.0 - c * c).max(0.0) / (b * b)).sqrt();
        let mut i = 0;
        for l in 0..=l_max {
            for m in -(l as i64)..=(l as i64) {
                coef[i] += w * r * real_ylm(l, m, th, ph);
                i += 1;
            }
        }
    }
    coef
}

/// Newton's method from the surface `coef` (real Y_lm coefficients up to `s.l_max`), without the flow
/// stage of [`find_horizon`].
pub fn find_horizon_from(g: &Z4cGrid, centre: [f64; 3], coef: Vec<f64>, s: &HorizonSettings) -> Option<Horizon> {
    let nodes = quadrature_nodes(s.n_theta);
    let (coef, max_theta, iterations) = newton_horizon(g, centre, coef, s, &nodes)?;
    // the resolved residual can converge on a surface the expansion does not vanish on (under-resolved,
    // e.g. a pinched surface on a coarse grid): that is no horizon
    if max_theta > MAX_EXPANSION {
        return None;
    }
    let (a, mean_radius) = area(g, centre, &coef, s.l_max, s.n_theta)?;
    Some(Horizon { centre, l_max: s.l_max, coefficients: coef, area: a, irreducible_mass: (a / (16.0 * std::f64::consts::PI)).sqrt(), mean_radius, max_expansion: max_theta, iterations })
}

/// The common horizon of several punctures (`punctures` in the grid's local coordinates, `mass` their
/// total mass): Newton's method from ellipsoids elongated along the line through the two punctures
/// farthest apart (no sphere: before a common horizon forms, the flow from a sphere would only cost
/// time). Near the critical separation the common horizon
/// is a strongly pinched peanut, which Newton does not reach from a sphere (for two equal Brill–Lindquist
/// holes at separation 0.7 M its waist is a quarter of its length); from an ellipsoid with half-length
/// about half the separation plus M/4 it converges in a few iterations.
pub fn find_common_horizon(g: &Z4cGrid, centre: [f64; 3], punctures: &[[f64; 3]], mass: f64, s: &HorizonSettings) -> Option<Horizon> {
    let rel: Vec<[f64; 3]> = punctures.iter().map(|p| [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]]).collect();
    let (mut best, mut axis) = (0.0, [0.0, 0.0, 1.0]);
    for i in 0..rel.len() {
        for j in i + 1..rel.len() {
            let d = [rel[i][0] - rel[j][0], rel[i][1] - rel[j][1], rel[i][2] - rel[j][2]];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if len > best {
                best = len;
                axis = [d[0] / len, d[1] / len, d[2] / len];
            }
        }
    }
    let ext = rel.iter().map(|p| (p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2]).abs()).fold(0.0, f64::max);
    // initial-data sizes first (a quarter of the mass beyond the punctures), then the larger coordinate
    // sizes of an evolution in the moving-puncture gauge (horizon radius ≈ M)
    for (da, b) in [(0.25, 0.25), (0.35, 0.4), (0.2, 0.15), (0.7, 0.8), (1.0, 1.1)] {
        let coef = ellipsoid_coefficients(axis, ext + da * mass, b * mass, s.l_max, s.n_theta);
        if let Some(h) = find_horizon_from(g, centre, coef, s) {
            return Some(h);
        }
    }
    None
}

/// The flow stage of [`find_horizon`].
fn find_horizon_flow(g: &Z4cGrid, centre: [f64; 3], r0: f64, s: &HorizonSettings) -> Option<Horizon> {
    assert!(s.n_theta > s.l_max);
    let nc = (s.l_max + 1) * (s.l_max + 1);
    let mut coef = vec![0.0; nc];
    coef[0] = r0 * (4.0 * std::f64::consts::PI).sqrt(); // Y_00 = 1/√(4π)
    let (mu, w) = gauss_legendre(s.n_theta);
    let n_phi = 2 * s.n_theta;
    let dphi = 2.0 * std::f64::consts::PI / n_phi as f64;
    let nodes: Vec<(f64, f64, f64)> = mu.iter().zip(&w).flat_map(|(&ct, &wk)| (0..n_phi).map(move |j| (ct.acos(), j as f64 * dphi, wk * dphi))).collect();
    let mut max_theta = f64::INFINITY;
    for it in 1..=s.max_iter {
        let vals: Option<Vec<f64>> = nodes.iter().map(|&(th, ph, _)| expansion(g, centre, &coef, s.l_max, th, ph)).collect();
        let Some(vals) = vals else {
            if std::env::var_os("NR_HORIZON_DEBUG").is_some() { eprintln!("horizon it {it}: surface left the grid"); }
            return None;
        };
        max_theta = vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let rbar = coef[0] / (4.0 * std::f64::consts::PI).sqrt();
        // the part of Θ the surface can represent: its projection on the harmonics up to l_max
        let mut projs = Vec::with_capacity(nc);
        for l in 0..=s.l_max {
            for m in -(l as i64)..=(l as i64) {
                projs.push(nodes.iter().zip(&vals).map(|(&(th, ph, wt), v)| wt * v * real_ylm(l, m, th, ph)).sum::<f64>());
            }
        }
        let resolved = projs.iter().map(|p| p * p).sum::<f64>().sqrt() / (4.0 * std::f64::consts::PI).sqrt();
        if std::env::var_os("NR_HORIZON_DEBUG").is_some() && (it < 10 || it % 100 == 0) {
            eprintln!("horizon it {it}: mean r {rbar:.6}, resolved Θ {resolved:.3e}, max |Θ| {max_theta:.3e}");
        }
        if resolved < s.tol {
            let (a, mean_radius) = area(g, centre, &coef, s.l_max, s.n_theta)?;
            return Some(Horizon {
                centre,
                l_max: s.l_max,
                coefficients: coef,
                area: a,
                irreducible_mass: (a / (16.0 * std::f64::consts::PI)).sqrt(),
                mean_radius,
                max_expansion: max_theta,
                iterations: it,
            });
        }
        let mut i = 0;
        for l in 0..=s.l_max {
            for _m in -(l as i64)..=(l as i64) {
                coef[i] -= s.step * rbar * rbar * projs[i] / (1.0 + (l * (l + 1)) as f64 / s.l_damp);
                i += 1;
            }
        }
        if !coef.iter().all(|c| c.is_finite()) || coef[0] <= 0.0 {
            return None;
        }
    }
    let _ = max_theta;
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::punctures::{brill_lindquist, InitialLapse, Puncture};
    use crate::z4c_grid::Z4cBoundary;

    /// Schwarzschild in isotropic coordinates (one Brill–Lindquist puncture, m = 1): the
    /// apparent horizon is the sphere r = m/2 and its irreducible mass is m. Found from a
    /// sphere twice as large; converges at 4th order in the grid spacing.
    /// The common horizon of two Brill–Lindquist holes close enough to have one (equal bare masses
    /// ½ + ½ at separation 1.2; a common horizon exists below about 1.53): found from outside, its
    /// irreducible mass between the sum of the bare masses' half and the total mass.
    /// Diagnostic: the mean expansion of spheres about the midpoint of two Brill–Lindquist holes
    /// (separation 0.8), against radius. Time-symmetric data: Θ > 0 outside the common horizon,
    /// Θ < 0 inside it (between it and the punctures).
    /// One puncture (m = 1) off the search centre: the horizon is the coordinate sphere of radius ½
    /// about the puncture, star-shaped about the centre; irreducible mass 1. Tests the expansion where
    /// the metric is not symmetric about the centre.
    #[test]
    #[ignore = "diagnostic"]
    fn off_centre_schwarzschild_horizon() {
        use crate::punctures::{brill_lindquist, InitialLapse, Puncture};
        let (n, h) = (81, 0.03);
        let off = 0.5 * h;
        for shift in [0.0, 0.1, 0.2] {
            let mut g = Z4cGrid::new(n, h, crate::z4c_grid::Z4cBoundary::Sommerfeld);
            g.fill_from_adm(brill_lindquist(vec![Puncture { mass: 1.0, position: [off, off, shift + off] }], InitialLapse::PreCollapsed));
            let s = HorizonSettings { l_max: 8, n_theta: 14, tol: 1e-6, step: 0.25, l_damp: 6.0, max_iter: 6000, ..Default::default() };
            let hz = find_horizon(&g, [off, off, off], 0.8, &s);
            println!("puncture at z = {shift}: {:?}", hz.as_ref().map(|h| (h.irreducible_mass, h.mean_radius, h.iterations)));
        }
    }

    #[test]
    #[ignore = "diagnostic"]
    fn brill_lindquist_expansion_of_spheres() {
        use crate::punctures::{brill_lindquist, InitialLapse, Puncture};
        let (n, h) = (97, 0.03);
        let off = 0.5 * h;
        let mut g = Z4cGrid::new(n, h, crate::z4c_grid::Z4cBoundary::Sommerfeld);
        g.fill_from_adm(brill_lindquist(vec![Puncture { mass: 0.5, position: [off, off, 0.4 + off] }, Puncture { mass: 0.5, position: [off, off, -0.4 + off] }], InitialLapse::PreCollapsed));
        let (mu, w) = gauss_legendre(12);
        for k in 0..12 {
            let r = 0.45 + 0.07 * k as f64;
            let coef = [r * (4.0 * std::f64::consts::PI).sqrt()];
            let mut sum = 0.0;
            let mut wsum = 0.0;
            let mut minmax = (f64::INFINITY, f64::NEG_INFINITY);
            for (&ct, &wk) in mu.iter().zip(&w) {
                for jph in 0..24 {
                    let ph = jph as f64 * std::f64::consts::PI / 12.0;
                    if let Some(v) = expansion(&g, [off, off, off], &coef, 0, ct.acos(), ph) {
                        sum += wk * v;
                        wsum += wk;
                        minmax = (minmax.0.min(v), minmax.1.max(v));
                    }
                }
            }
            println!("r = {r:.2}: mean Θ {:+.4}, range [{:+.4}, {:+.4}]", sum / wsum, minmax.0, minmax.1);
        }
    }

    #[test]
    #[ignore = "validation, a few minutes"]
    fn brill_lindquist_common_horizon() {
        use crate::punctures::{brill_lindquist, InitialLapse, Puncture};
        let (n, h) = (97, 0.03);
        let off = 0.5 * h; // keep the punctures off grid points
        // independent axisymmetric solutions (benchmarks/tools/bl_common_horizon.py: exact ψ, even
        // Legendre terms up to l = 8 as here, Newton) for r(pole), r(equator); none above ≈ 0.765
        // (= 1.532 in units of one hole's mass, as in the literature)
        let reference = [(0.25, 0.5764, 0.4452), (0.35, 0.5663, 0.1482), (0.38, 0.6189, 0.2213)];
        for (half_sep, pole, equator) in reference {
            let mut g = Z4cGrid::new(n, h, crate::z4c_grid::Z4cBoundary::Sommerfeld);
            let p = [[off, off, half_sep + off], [off, off, -half_sep + off]];
            g.fill_from_adm(brill_lindquist(p.iter().map(|&position| Puncture { mass: 0.5, position }).collect(), InitialLapse::PreCollapsed));
            let s = HorizonSettings { l_max: 8, n_theta: 20, tol: 1e-7, ..Default::default() };
            let t0 = std::time::Instant::now();
            let hz = find_common_horizon(&g, [off, off, off], &p, 1.0, &s).expect("common horizon");
            let (rp, re) = (shape(&hz.coefficients, hz.l_max, 0.0, 0.0), shape(&hz.coefficients, hz.l_max, std::f64::consts::FRAC_PI_2, 0.0));
            println!("separation {}: M_irr {:.4}, r(pole) {rp:.4} (independent {pole}), r(equator) {re:.4} ({equator}), max|Θ| {:.3e}, {} Newton iterations, {:.0} s", 2.0 * half_sep, hz.irreducible_mass, hz.max_expansion, hz.iterations, t0.elapsed().as_secs_f64());
            assert!((rp - pole).abs() < 2e-3 && (re - equator).abs() < 2e-3, "separation {}: {rp} {re}", 2.0 * half_sep);
        }
    }



    #[test]
    fn schwarzschild_horizon_mass() {
        let run = |n: usize| {
            let half = 2.0;
            let h = 2.0 * half / (n - 1) as f64;
            let c = [0.3 * h, 0.2 * h, 0.1 * h];
            let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            g.fill_from_adm(brill_lindquist(vec![Puncture { mass: 1.0, position: c }], InitialLapse::One));
            find_horizon(&g, c, 1.0, &HorizonSettings { l_max: 4, n_theta: 8, tol: 1e-7, ..Default::default() }).expect("horizon")
        };
        let (a, b) = (run(41), run(81));
        println!("Schwarzschild horizon: M_irr {:.6} → {:.6}, radius {:.5} → {:.5}, residual max|Θ| {:.1e} → {:.1e}, {} / {} iterations",
            a.irreducible_mass, b.irreducible_mass, a.mean_radius, b.mean_radius, a.max_expansion, b.max_expansion, a.iterations, b.iterations);
        assert!((b.irreducible_mass - 1.0).abs() < 1e-3, "M_irr {}", b.irreducible_mass);
        assert!((b.irreducible_mass - 1.0).abs() < (a.irreducible_mass - 1.0).abs());
        assert!((b.mean_radius - 0.5).abs() < 2e-3, "radius {}", b.mean_radius);
    }
}
