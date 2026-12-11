//! Interpolation from the grid onto spheres, sphere quadrature, and
//! spherical-harmonic projection.
//!
//! These are the building blocks of every surface diagnostic in the plan:
//! energy and angular-momentum fluxes, quasi-local angular momentum and
//! (with spin-weighted harmonics, later) Ψ₄ mode extraction.
//!
//! # Interpolation
//!
//! Tensor-product Lagrange interpolation with 4 points per axis (cubic,
//! error O(h⁴)), matching the 4th-order finite-difference stencils. Grid
//! fields use the flat layout of `AdmGrid` (legacy feature),
//! `data[((ix * n + iy) * n + iz) * stride + offset]`, and grid-centred
//! coordinates `x = (i − (n−1)/2)·h` ([`crate::boundary::coord`]).
//!
//! # Quadrature
//!
//! `n_θ` Gauss–Legendre nodes in cos θ times `n_φ = 2 n_θ` equally spaced
//! nodes in φ. This integrates every spherical harmonic of degree
//! `l ≤ 2 n_θ − 1` exactly (to round-off), so on smooth data the only error
//! left in a surface integral is the interpolation error from the grid.
//!
//! # Spherical harmonics
//!
//! Orthonormal complex Y_lm with the Condon–Shortley phase:
//! Y_lm = N_lm P_l^m(cos θ) e^{imφ}, Y_{l,−m} = (−1)^m conj(Y_lm).

use crate::pmath::Portable;
// ---------------------------------------------------------------------------
// Interpolation
// ---------------------------------------------------------------------------

/// Points per axis in the interpolation stencil.
const STENCIL: usize = 4;

/// Error returned when a point is too close to the grid edge for the
/// 4-point stencil.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutsideGrid {
    pub point: [f64; 3],
}

/// Cubic Lagrange weights for the 4 nodes at offsets −1, 0, 1, 2 (in units of
/// h) from the base node, at fractional position `t ∈ [0, 1)`.
#[inline]
fn lagrange4(t: f64) -> [f64; 4] {
    let (a, b, c, d) = (t + 1.0, t, t - 1.0, t - 2.0);
    [
        -b * c * d / 6.0,
        a * c * d / 2.0,
        -a * b * d / 2.0,
        a * b * c / 6.0,
    ]
}

/// Base index and weights along one axis for coordinate `x`.
/// Returns `None` if the stencil would leave the grid.
/// (Public as the reference for the GPU port.)
#[inline]
pub fn axis_stencil(x: f64, n: usize, h: f64) -> Option<(usize, [f64; 4])> {
    // Continuous index: x = (s − (n−1)/2)·h  ⇒  s = x/h + (n−1)/2.
    let s = x / h + 0.5 * (n as f64 - 1.0);
    let i0 = s.floor();
    // Stencil covers i0−1 .. i0+2.
    if !(i0 >= 1.0 && i0 + 2.0 <= (n - 1) as f64) {
        return None;
    }
    Some(((i0 as usize) - 1, lagrange4(s - i0)))
}

/// Interpolate one field (at `offset` within each point's `stride` values) to
/// the point `p` with 4th-order tensor-product Lagrange interpolation.
///
/// Exact for polynomials of degree ≤ 3 in each coordinate.
pub fn interpolate(
    state: &[f64],
    n: usize,
    h: f64,
    stride: usize,
    offset: usize,
    p: [f64; 3],
) -> Result<f64, OutsideGrid> {
    let (bx, wx) = axis_stencil(p[0], n, h).ok_or(OutsideGrid { point: p })?;
    let (by, wy) = axis_stencil(p[1], n, h).ok_or(OutsideGrid { point: p })?;
    let (bz, wz) = axis_stencil(p[2], n, h).ok_or(OutsideGrid { point: p })?;
    let mut sum = 0.0;
    for a in 0..STENCIL {
        let mut sy = 0.0;
        for b in 0..STENCIL {
            let row = ((bx + a) * n + by + b) * n + bz;
            let mut sz = 0.0;
            for c in 0..STENCIL {
                sz += wz[c] * state[(row + c) * stride + offset];
            }
            sy += wy[b] * sz;
        }
        sum += wx[a] * sy;
    }
    Ok(sum)
}

/// Largest radius whose sphere (centred on the grid centre) can be
/// interpolated on an `n`-point grid of spacing `h`.
///
/// The 4-point stencil uses nodes i₀−1 … i₀+2 around the base node
/// i₀ = ⌊x/h + (n−1)/2⌋, so every coordinate must satisfy
/// |x| < ((n−1)/2 − 1)·h; a sphere of radius R fits if R is below that.
pub fn max_sphere_radius(n: usize, h: f64) -> f64 {
    (0.5 * (n as f64 - 1.0) - 1.0) * h
}

// ---------------------------------------------------------------------------
// Gauss–Legendre nodes
// ---------------------------------------------------------------------------

/// Gauss–Legendre nodes `x_k ∈ (−1, 1)` and weights `w_k` on [−1, 1].
///
/// Exact for polynomials of degree ≤ 2n − 1. Nodes are found by Newton
/// iteration on P_n from the Chebyshev initial guess.
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(n >= 1);
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for k in 0..(n + 1) / 2 {
        let mut z = (std::f64::consts::PI * (k as f64 + 0.75) / (n as f64 + 0.5)).pcos();
        let mut dp = 0.0;
        for _ in 0..100 {
            // P_n(z) and P_n'(z) by the three-term recurrence.
            let (mut p0, mut p1) = (1.0, z);
            for j in 2..=n {
                let p2 = ((2 * j - 1) as f64 * z * p1 - (j - 1) as f64 * p0) / j as f64;
                p0 = p1;
                p1 = p2;
            }
            let pn = if n == 1 { z } else { p1 };
            let pnm1 = if n == 1 { 1.0 } else { p0 };
            dp = n as f64 * (z * pn - pnm1) / (z * z - 1.0);
            let dz = pn / dp;
            z -= dz;
            if dz.abs() < 1e-16 {
                break;
            }
        }
        let wk = 2.0 / ((1.0 - z * z) * dp * dp);
        x[k] = -z;
        x[n - 1 - k] = z;
        w[k] = wk;
        w[n - 1 - k] = wk;
    }
    (x, w)
}

// ---------------------------------------------------------------------------
// Sphere quadrature
// ---------------------------------------------------------------------------

/// One quadrature node on a sphere.
#[derive(Debug, Clone, Copy)]
pub struct SphereNode {
    pub theta: f64,
    pub phi: f64,
    /// Cartesian position (relative to the grid centre).
    pub x: [f64; 3],
    /// Weight for ∮ f dΩ (solid angle; multiply by R² for area).
    pub weight: f64,
}

/// Quadrature on a coordinate sphere of radius `radius` centred on the grid
/// centre: `n_theta` Gauss–Legendre nodes in cos θ × `2·n_theta` nodes in φ.
#[derive(Debug, Clone)]
pub struct SphereQuadrature {
    pub radius: f64,
    pub n_theta: usize,
    pub n_phi: usize,
    pub nodes: Vec<SphereNode>,
}

impl SphereQuadrature {
    pub fn new(radius: f64, n_theta: usize) -> Self {
        assert!(radius > 0.0 && n_theta >= 1);
        let n_phi = 2 * n_theta;
        let (mu, w) = gauss_legendre(n_theta);
        let dphi = 2.0 * std::f64::consts::PI / n_phi as f64;
        let mut nodes = Vec::with_capacity(n_theta * n_phi);
        for (k, &cos_t) in mu.iter().enumerate() {
            let theta = cos_t.pacos();
            let sin_t = (1.0 - cos_t * cos_t).sqrt();
            for j in 0..n_phi {
                let phi = j as f64 * dphi;
                nodes.push(SphereNode {
                    theta,
                    phi,
                    x: [radius * sin_t * phi.pcos(), radius * sin_t * phi.psin(), radius * cos_t],
                    weight: w[k] * dphi,
                });
            }
        }
        Self { radius, n_theta, n_phi, nodes }
    }

    /// The subset of whole rings with |cos θ| ≥ `cos_min`: two polar caps.
    /// Ring structure (n_φ nodes per ring, ring-major order) is preserved, so
    /// ring-wise operations still work. Weights are unchanged, so integrals
    /// over the subset are integrals over the caps.
    pub fn polar_caps(&self, cos_min: f64) -> Self {
        let nodes: Vec<SphereNode> = self.nodes.iter().copied().filter(|q| q.theta.pcos().abs() >= cos_min).collect();
        let n_theta = nodes.len() / self.n_phi;
        Self { radius: self.radius, n_theta, n_phi: self.n_phi, nodes }
    }

    /// Highest spherical-harmonic degree integrated exactly.
    pub fn max_exact_degree(&self) -> usize {
        2 * self.n_theta - 1
    }

    /// ∮ f(θ, φ) dΩ for an analytic integrand.
    pub fn integrate(&self, f: impl Fn(f64, f64) -> f64) -> f64 {
        self.nodes.iter().map(|q| q.weight * f(q.theta, q.phi)).sum()
    }

    /// Interpolate one grid field to every node, in node order.
    pub fn sample_field(
        &self,
        state: &[f64],
        n: usize,
        h: f64,
        stride: usize,
        offset: usize,
    ) -> Result<Vec<f64>, OutsideGrid> {
        self.nodes
            .iter()
            .map(|q| interpolate(state, n, h, stride, offset, q.x))
            .collect()
    }

    /// ∮ u dΩ for a grid field `u`, interpolated to the sphere.
    pub fn integrate_field(
        &self,
        state: &[f64],
        n: usize,
        h: f64,
        stride: usize,
        offset: usize,
    ) -> Result<f64, OutsideGrid> {
        let vals = self.sample_field(state, n, h, stride, offset)?;
        Ok(self.nodes.iter().zip(&vals).map(|(q, v)| q.weight * v).sum())
    }

    /// Mode coefficient c_lm = ∮ u conj(Y_lm) dΩ of samples `values` (one per
    /// node, e.g. from [`Self::sample_field`]). Returns (Re, Im).
    pub fn project(&self, values: &[f64], l: usize, m: i64) -> [f64; 2] {
        assert_eq!(values.len(), self.nodes.len());
        let mut re = 0.0;
        let mut im = 0.0;
        for (q, v) in self.nodes.iter().zip(values) {
            let [yr, yi] = ylm(l, m, q.theta, q.phi);
            re += q.weight * v * yr;
            im -= q.weight * v * yi;
        }
        [re, im]
    }
}

// ---------------------------------------------------------------------------
// Spherical harmonics
// ---------------------------------------------------------------------------

/// Associated Legendre function P_l^m(x) for m ≥ 0, with the Condon–Shortley
/// phase (−1)^m included.
fn assoc_legendre(l: usize, m: usize, x: f64) -> f64 {
    assert!(m <= l);
    // P_m^m = (−1)^m (2m−1)!! (1−x²)^{m/2}
    let mut pmm = 1.0;
    let s = (1.0 - x * x).max(0.0).sqrt();
    let mut fact = 1.0;
    for _ in 0..m {
        pmm *= -fact * s;
        fact += 2.0;
    }
    if l == m {
        return pmm;
    }
    // P_{m+1}^m = x (2m+1) P_m^m
    let mut pmm1 = x * (2 * m + 1) as f64 * pmm;
    if l == m + 1 {
        return pmm1;
    }
    let mut pll = 0.0;
    for ll in (m + 2)..=l {
        pll = (x * (2 * ll - 1) as f64 * pmm1 - (ll + m - 1) as f64 * pmm) / (ll - m) as f64;
        pmm = pmm1;
        pmm1 = pll;
    }
    pll
}

/// Orthonormal complex spherical harmonic Y_lm(θ, φ), returned as (Re, Im).
pub fn ylm(l: usize, m: i64, theta: f64, phi: f64) -> [f64; 2] {
    let am = m.unsigned_abs() as usize;
    assert!(am <= l, "|m| = {am} > l = {l}");
    // N = sqrt((2l+1)/(4π) · (l−|m|)!/(l+|m|)!)
    let mut ratio = 1.0;
    for k in (l - am + 1)..=(l + am) {
        ratio /= k as f64;
    }
    let norm = ((2 * l + 1) as f64 / (4.0 * std::f64::consts::PI) * ratio).sqrt();
    let p = norm * assoc_legendre(l, am, theta.pcos());
    let (s, c) = (am as f64 * phi).sin_cos();
    let (re, im) = (p * c, p * s);
    if m >= 0 {
        [re, im]
    } else {
        // Y_{l,−|m|} = (−1)^{|m|} conj(Y_{l,|m|})
        let sign = if am % 2 == 0 { 1.0 } else { -1.0 };
        [sign * re, -sign * im]
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::coord;
    use std::f64::consts::PI;

    const TOL: f64 = 1e-12;

    #[test]
    fn gauss_legendre_integrates_polynomials_exactly() {
        for n in [1usize, 2, 5, 12] {
            let (x, w) = gauss_legendre(n);
            for k in 0..=(2 * n - 1) {
                let num: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(k as i32)).sum();
                let exact = if k % 2 == 1 { 0.0 } else { 2.0 / (k as f64 + 1.0) };
                assert!((num - exact).abs() < TOL, "n={n} k={k}: {num} vs {exact}");
            }
        }
    }

    #[test]
    fn ylm_matches_closed_forms() {
        let (t, p) = (0.7, 1.9);
        let c = |l, m| ylm(l, m, t, p);
        let close = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < TOL && (a[1] - b[1]).abs() < TOL;
        assert!(close(c(0, 0), [0.5 / PI.sqrt(), 0.0]));
        assert!(close(c(1, 0), [(3.0 / (4.0 * PI)).sqrt() * t.cos(), 0.0]));
        let a11 = -(3.0 / (8.0 * PI)).sqrt() * t.sin();
        assert!(close(c(1, 1), [a11 * p.cos(), a11 * p.sin()]));
        assert!(close(c(1, -1), [-a11 * p.cos(), a11 * p.sin()]));
        assert!(close(c(2, 0), [(5.0 / (16.0 * PI)).sqrt() * (3.0 * t.cos().powi(2) - 1.0), 0.0]));
        let a22 = 0.25 * (15.0 / (2.0 * PI)).sqrt() * t.sin().powi(2);
        assert!(close(c(2, 2), [a22 * (2.0 * p).cos(), a22 * (2.0 * p).sin()]));
    }

    /// ∮ Y_lm conj(Y_l'm') dΩ = δ_ll' δ_mm' for all l, l' ≤ 6 with 8 θ-nodes
    /// (exact for degree ≤ 15 ≥ 12).
    #[test]
    fn quadrature_makes_ylm_orthonormal() {
        let q = SphereQuadrature::new(1.0, 8);
        assert!((q.integrate(|_, _| 1.0) - 4.0 * PI).abs() < TOL);
        for l in 0..=6usize {
            for m in -(l as i64)..=(l as i64) {
                let vals: Vec<[f64; 2]> = q.nodes.iter().map(|n| ylm(l, m, n.theta, n.phi)).collect();
                for l2 in 0..=6usize {
                    for m2 in -(l2 as i64)..=(l2 as i64) {
                        let mut re = 0.0;
                        let mut im = 0.0;
                        for (node, a) in q.nodes.iter().zip(&vals) {
                            let b = ylm(l2, m2, node.theta, node.phi);
                            // a · conj(b)
                            re += node.weight * (a[0] * b[0] + a[1] * b[1]);
                            im += node.weight * (a[1] * b[0] - a[0] * b[1]);
                        }
                        let expect = if l == l2 && m == m2 { 1.0 } else { 0.0 };
                        assert!(
                            (re - expect).abs() < 1e-11 && im.abs() < 1e-11,
                            "<{l}{m}|{l2}{m2}> = ({re}, {im})"
                        );
                    }
                }
            }
        }
    }

    /// Fill a 1-field grid (stride 1) with f(x, y, z).
    fn fill(n: usize, h: f64, f: impl Fn(f64, f64, f64) -> f64) -> Vec<f64> {
        let mut s = vec![0.0; n * n * n];
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    s[(ix * n + iy) * n + iz] = f(coord(ix, n, h), coord(iy, n, h), coord(iz, n, h));
                }
            }
        }
        s
    }

    #[test]
    fn interpolation_is_exact_for_cubics() {
        let (n, h) = (11, 0.3);
        let f = |x: f64, y: f64, z: f64| {
            1.0 + x - 2.0 * y + 0.5 * z + x * x * y - y * y * y + 0.3 * x * y * z + z * z * z * x * x * y * y
        };
        // Degree ≤ 3 per axis: z³x²y² qualifies.
        let s = fill(n, h, f);
        for p in [[0.1, -0.2, 0.33], [-0.95, 0.71, -0.4], [0.0, 0.0, 0.0], [0.89, 0.89, -0.89]] {
            let v = interpolate(&s, n, h, 1, 0, p).unwrap();
            assert!((v - f(p[0], p[1], p[2])).abs() < 1e-12, "at {p:?}: {v} vs {}", f(p[0], p[1], p[2]));
        }
    }

    #[test]
    fn interpolation_rejects_points_near_the_edge() {
        let (n, h) = (11, 0.3);
        let s = fill(n, h, |_, _, _| 1.0);
        let r = max_sphere_radius(n, h);
        assert!(interpolate(&s, n, h, 1, 0, [r - 1e-9, 0.0, 0.0]).is_ok());
        assert!(interpolate(&s, n, h, 1, 0, [r + 1e-9, 0.0, 0.0]).is_err());
        assert!(interpolate(&s, n, h, 1, 0, [0.0, -r - 1e-9, 0.0]).is_err());
    }

    #[test]
    fn interpolation_converges_at_fourth_order() {
        let f = |x: f64, y: f64, z: f64| (1.3 * x).sin() * (0.7 * y + 0.2).cos() * (0.9 * z).exp();
        let pts = [[0.137, -0.411, 0.29], [0.52, 0.03, -0.77], [-0.61, 0.66, 0.12]];
        let err = |n: usize| {
            let h = 4.0 / (n - 1) as f64;
            let s = fill(n, h, f);
            pts.iter()
                .map(|p| (interpolate(&s, n, h, 1, 0, *p).unwrap() - f(p[0], p[1], p[2])).abs())
                .fold(0.0, f64::max)
        };
        let (e1, e2) = (err(21), err(41));
        let order = (e1 / e2).log2();
        assert!(order > 3.6, "interpolation order {order:.2} ({e1:e} → {e2:e})");
    }

    /// Test G5 of the research plan: interpolate a smooth grid field onto a
    /// sphere and project it on Y_lm. The field
    ///   u = (x² − y²) e^{−r²/σ²} = r² e^{−r²/σ²} sin²θ cos 2φ
    ///     = r² e^{−r²/σ²} · 2√(2π/15) (Y_22 + Y_2,−2)
    /// has exactly two non-zero modes. The coefficients must converge to the
    /// exact value at 4th order and every other mode (l ≤ 6) must vanish to
    /// the interpolation error.
    ///
    /// The order is measured over a 4× change in h (n = 25 → 97). Between
    /// neighbouring resolutions it fluctuates (measured 2.7 … 5.4), because the
    /// interpolation error depends on where the sphere's nodes fall between
    /// grid points, which changes with h; over n = 25 → 129 the fitted order
    /// is 3.8.
    #[test]
    fn sphere_projection_recovers_ylm_modes() {
        let sigma = 1.5;
        let radius = 2.0;
        let u = |x: f64, y: f64, z: f64| (x * x - y * y) * (-(x * x + y * y + z * z) / (sigma * sigma)).exp();
        let exact22 = radius * radius * (-(radius * radius) / (sigma * sigma)).exp() * 2.0 * (2.0 * PI / 15.0).sqrt();

        let q = SphereQuadrature::new(radius, 12);
        let error = |n: usize| {
            let h = 6.0 / (n - 1) as f64;
            assert!(radius < max_sphere_radius(n, h));
            let s = fill(n, h, u);
            let vals = q.sample_field(&s, n, h, 1, 0).unwrap();
            let c22 = q.project(&vals, 2, 2);
            let c2m2 = q.project(&vals, 2, -2);
            let mut e = (c22[0] - exact22).abs().max(c22[1].abs()).max((c2m2[0] - exact22).abs()).max(c2m2[1].abs());
            for l in 0..=6usize {
                for m in -(l as i64)..=(l as i64) {
                    if !(l == 2 && m.abs() == 2) {
                        let c = q.project(&vals, l, m);
                        e = e.max(c[0].abs()).max(c[1].abs());
                    }
                }
            }
            e
        };
        let (coarse, fine) = (error(25), error(97));
        let order = (coarse / fine).log2() / 2.0; // h ratio 4 = 2²
        println!("G5: error {coarse:.3e} (n=25) → {fine:.3e} (n=97), order {order:.2}");
        assert!(fine < 2e-6 * exact22, "finest relative error {:e} too large", fine / exact22);
        assert!(order > 3.5, "convergence order {order:.2}");
    }

    /// Polar caps keep whole rings; ∮_caps cos²θ dΩ = 2π·(2/3)(1 − c³) for
    /// |cos θ| ≥ c, up to the ring discretisation (only rings with
    /// |cos θ_k| ≥ c are kept, so compare with the same node set).
    #[test]
    fn polar_caps_keep_whole_rings() {
        let q = SphereQuadrature::new(2.0, 16);
        let caps = q.polar_caps(0.5);
        assert_eq!(caps.nodes.len() % caps.n_phi, 0);
        assert!(caps.n_theta > 0 && caps.n_theta < q.n_theta);
        assert!(caps.nodes.iter().all(|n| n.theta.cos().abs() >= 0.5));
        let full = q.integrate(|t, _| t.cos().powi(2));
        let part = caps.integrate(|t, _| t.cos().powi(2));
        assert!(part > 0.0 && part < full);
    }

    /// Integrating an analytic integrand on the sphere is exact up to the
    /// quadrature degree: ∮ cos²θ dΩ = 4π/3.
    #[test]
    fn analytic_integral() {
        let q = SphereQuadrature::new(3.0, 4);
        assert!((q.integrate(|t, _| t.cos().powi(2)) - 4.0 * PI / 3.0).abs() < TOL);
        assert_eq!(q.nodes.len(), 4 * 8);
        assert_eq!(q.max_exact_degree(), 7);
    }
}
