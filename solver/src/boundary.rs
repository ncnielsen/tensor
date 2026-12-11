//! Outer boundary conditions for flat-storage grid fields.
//!
//! # Sommerfeld (radiative) condition
//!
//! Far from the sources every evolved field `u` is assumed to behave like an
//! outgoing spherical wave on top of its asymptotic value `u₀`:
//!
//! ```text
//!   u(t, r) ≈ u₀ + f(r − v t) / r
//! ```
//!
//! which is equivalent to the PDE
//!
//! ```text
//!   ∂_t u = −v [ (x^i / r) ∂_i u + (u − u₀) / r ]
//! ```
//!
//! This is the condition used by most numerical-relativity codes (e.g. the
//! Einstein Toolkit's `NewRad`). It is applied to the *right-hand side* at
//! every point of the boundary band, so it composes with any method-of-lines
//! time integrator: the integrator then updates boundary points like any other
//! point instead of leaving them frozen.
//!
//! The condition is exact for pure monopole outgoing waves `f(r − vt)/r`.
//! Higher multipoles and incoming waves are reflected at a level that
//! decreases with boundary radius and resolution.
//!
//! # Layout
//!
//! Fields are stored in the flat layout used by `AdmGrid` (legacy feature):
//! `data[((ix * n + iy) * n + iz) * stride + offset]`, with the coordinate
//! origin at the grid centre: `x = (ix − (n−1)/2) · h`.
//!
//! # Derivatives
//!
//! `∂_i u` uses 4th-order centred differences where `i ± 2` exist and 4th-order
//! one-sided / biased stencils (pointing inward) on the two outermost layers.
//! With 2nd-order stencils the reflected amplitude of a test pulse was ~10×
//! larger at the same resolution (see `outgoing_pulse_leaves_the_box`).

use crate::pmath::Portable;
use rayon::prelude::*;

/// One field to which the radiative condition is applied.
#[derive(Debug, Clone, Copy)]
pub struct RadiativeField {
    /// Offset of the field within one grid point's `stride` values.
    pub offset: usize,
    /// Asymptotic value `u₀` (e.g. 1 for α and γ_xx, 0 for K_ij and β^i).
    pub asymptotic: f64,
    /// Propagation speed `v` (1 for light-speed fields, √2 for 1+log α).
    pub speed: f64,
}

/// Cartesian coordinate of grid index `i` with the origin at the grid centre.
#[inline]
pub fn coord(i: usize, n: usize, h: f64) -> f64 {
    (i as f64 - 0.5 * (n as f64 - 1.0)) * h
}

/// `true` if (ix, iy, iz) lies in the `band`-cell boundary zone.
#[inline]
pub fn in_band(ix: usize, iy: usize, iz: usize, n: usize, band: usize) -> bool {
    let edge = |i: usize| i < band || i >= n - band;
    edge(ix) || edge(iy) || edge(iz)
}

/// 4th-order first derivative along one axis at index `i`, given an accessor
/// `u(j)` for the field at index `j` along that axis (others held fixed).
///
/// Centred 5-point stencil where `i ± 2` exist; on the two outermost layers,
/// 4th-order one-sided (i = 0, n−1) and biased (i = 1, n−2) stencils.
/// Requires `n ≥ 5`.
#[inline]
fn d1_axis(u: impl Fn(usize) -> f64, i: usize, n: usize, h: f64) -> f64 {
    let c = 1.0 / (12.0 * h);
    if i == 0 {
        c * (-25.0 * u(0) + 48.0 * u(1) - 36.0 * u(2) + 16.0 * u(3) - 3.0 * u(4))
    } else if i == 1 {
        c * (-3.0 * u(0) - 10.0 * u(1) + 18.0 * u(2) - 6.0 * u(3) + u(4))
    } else if i == n - 1 {
        -c * (-25.0 * u(n - 1) + 48.0 * u(n - 2) - 36.0 * u(n - 3) + 16.0 * u(n - 4) - 3.0 * u(n - 5))
    } else if i == n - 2 {
        -c * (-3.0 * u(n - 1) - 10.0 * u(n - 2) + 18.0 * u(n - 3) - 6.0 * u(n - 4) + u(n - 5))
    } else {
        c * (-u(i + 2) + 8.0 * u(i + 1) - 8.0 * u(i - 1) + u(i - 2))
    }
}

/// Overwrite `rhs` at every boundary-band point with the Sommerfeld RHS for
/// each field in `fields`. Interior points and fields not listed are left
/// untouched.
///
/// - `state`, `rhs`: flat arrays of length `n³ · stride`.
/// - `band`: boundary zone width in cells (must satisfy `2·band < n`).
///
/// Requires `n ≥ 5` (for the one-sided stencils) and that the grid centre is
/// not a boundary point (true whenever `2·band < n`), so `r > 0` everywhere
/// the condition is applied.
pub fn sommerfeld_rhs(
    state: &[f64],
    rhs: &mut [f64],
    n: usize,
    h: f64,
    stride: usize,
    band: usize,
    fields: &[RadiativeField],
) {
    assert!(2 * band < n, "boundary band {band} leaves no interior on n={n}");
    assert!(n >= 5, "4th-order boundary stencils need n ≥ 5, got {n}");
    assert_eq!(state.len(), n * n * n * stride);
    assert_eq!(rhs.len(), state.len());

    let at = |ix: usize, iy: usize, iz: usize, off: usize| {
        state[((ix * n + iy) * n + iz) * stride + off]
    };

    rhs.par_chunks_mut(n * n * stride)
        .enumerate()
        .for_each(|(ix, slab)| {
            let x = coord(ix, n, h);
            for iy in 0..n {
                let y = coord(iy, n, h);
                for iz in 0..n {
                    if !in_band(ix, iy, iz, n, band) {
                        continue;
                    }
                    let z = coord(iz, n, h);
                    let r = (x * x + y * y + z * z).sqrt();
                    let (nx, ny, nz) = (x / r, y / r, z / r);
                    let base = (iy * n + iz) * stride;

                    for f in fields {
                        let o = f.offset;
                        let u = at(ix, iy, iz, o);
                        let dx = d1_axis(|j| at(j, iy, iz, o), ix, n, h);
                        let dy = d1_axis(|j| at(ix, j, iz, o), iy, n, h);
                        let dz = d1_axis(|j| at(ix, iy, j, o), iz, n, h);
                        let radial = nx * dx + ny * dy + nz * dz;
                        slab[base + o] = -f.speed * (radial + (u - f.asymptotic) / r);
                    }
                }
            }
        });
}

/// [`sommerfeld_rhs`] with the "NewRad" correction for non-radiative parts
/// (as in the Einstein Toolkit's NewRad thorn, `radpower`): fields that are
/// not outgoing waves u(t−r)/r, such as the near-zone extrinsic curvature of a
/// moving source falling off faster than 1/r, make the plain condition
/// inconsistent with the interior evolution, and the mismatch travels
/// inward. At each band point the remainder
/// ```text
///   k = (true ∂_t f) − (Sommerfeld ∂_t f)
/// ```
/// is measured at the nearest interior point (the band point's indices
/// clamped to the interior) and added, scaled by (r_int/r)^power.
///
/// Requires `rhs` to hold the interior right-hand side already.
#[allow(clippy::too_many_arguments)]
pub fn sommerfeld_rhs_newrad(
    state: &[f64],
    rhs: &mut [f64],
    n: usize,
    h: f64,
    stride: usize,
    band: usize,
    fields: &[RadiativeField],
    power: f64,
) {
    assert!(2 * band < n, "boundary band {band} leaves no interior on n={n}");
    assert!(n >= 5, "4th-order boundary stencils need n ≥ 5, got {n}");
    assert_eq!(state.len(), n * n * n * stride);
    assert_eq!(rhs.len(), state.len());
    let at = |ix: usize, iy: usize, iz: usize, off: usize| state[((ix * n + iy) * n + iz) * stride + off];
    let somm = |ix: usize, iy: usize, iz: usize, f: &RadiativeField| {
        let (x, y, z) = (coord(ix, n, h), coord(iy, n, h), coord(iz, n, h));
        let r = (x * x + y * y + z * z).sqrt();
        let o = f.offset;
        let dx = d1_axis(|j| at(j, iy, iz, o), ix, n, h);
        let dy = d1_axis(|j| at(ix, j, iz, o), iy, n, h);
        let dz = d1_axis(|j| at(ix, iy, j, o), iz, n, h);
        (-f.speed * ((x * dx + y * dy + z * dz) / r + (at(ix, iy, iz, o) - f.asymptotic) / r), r)
    };
    let clamp = |i: usize| i.clamp(band, n - band - 1);
    // Pass 1 (reads the interior rhs): corrections per slab, in visiting order.
    let rhs_ro: &[f64] = rhs;
    let corr: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|ix| {
            let mut out = Vec::new();
            for iy in 0..n {
                for iz in 0..n {
                    if !in_band(ix, iy, iz, n, band) {
                        continue;
                    }
                    let (jx, jy, jz) = (clamp(ix), clamp(iy), clamp(iz));
                    let r = (coord(ix, n, h).powi(2) + coord(iy, n, h).powi(2) + coord(iz, n, h).powi(2)).sqrt();
                    for f in fields {
                        let (s_int, r_int) = somm(jx, jy, jz, f);
                        let k = rhs_ro[((jx * n + jy) * n + jz) * stride + f.offset] - s_int;
                        out.push(k * (r_int / r).ppowf(power));
                    }
                }
            }
            out
        })
        .collect();
    // Pass 2: Sommerfeld plus correction.
    rhs.par_chunks_mut(n * n * stride).zip(corr.par_iter()).enumerate().for_each(|(ix, (slab, c))| {
        let mut k = 0;
        for iy in 0..n {
            for iz in 0..n {
                if !in_band(ix, iy, iz, n, band) {
                    continue;
                }
                let base = (iy * n + iz) * stride;
                for f in fields {
                    slab[base + f.offset] = somm(ix, iy, iz, f).0 + c[k];
                    k += 1;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // Scalar wave equation in first-order form, (φ, Π = ∂_t φ):
    //   ∂_t φ = Π,   ∂_t Π = ∇²φ   (4th-order Laplacian, reach ±2)
    // stored with stride 2: φ at offset 0, Π at offset 1. The interior is
    // [BAND, n − BAND) with BAND = 3 to mirror the ADM grid.
    const STRIDE: usize = 2;
    const BAND: usize = 3;

    #[derive(Clone, Copy, PartialEq)]
    enum Bc {
        Frozen,
        Sommerfeld,
    }

    fn wave_rhs(state: &[f64], n: usize, h: f64, bc: Bc) -> Vec<f64> {
        let mut rhs = vec![0.0; state.len()];
        let at = |ix: usize, iy: usize, iz: usize, o: usize| state[((ix * n + iy) * n + iz) * STRIDE + o];
        let c = 1.0 / (12.0 * h * h);
        rhs.par_chunks_mut(n * n * STRIDE).enumerate().for_each(|(ix, slab)| {
            if ix < BAND || ix >= n - BAND {
                return;
            }
            for iy in BAND..n - BAND {
                for iz in BAND..n - BAND {
                    let f0 = at(ix, iy, iz, 0);
                    let d2 = |p2: f64, p1: f64, m1: f64, m2: f64| -p2 + 16.0 * p1 - 30.0 * f0 + 16.0 * m1 - m2;
                    let lap = c * (d2(at(ix + 2, iy, iz, 0), at(ix + 1, iy, iz, 0), at(ix - 1, iy, iz, 0), at(ix - 2, iy, iz, 0))
                        + d2(at(ix, iy + 2, iz, 0), at(ix, iy + 1, iz, 0), at(ix, iy - 1, iz, 0), at(ix, iy - 2, iz, 0))
                        + d2(at(ix, iy, iz + 2, 0), at(ix, iy, iz + 1, 0), at(ix, iy, iz - 1, 0), at(ix, iy, iz - 2, 0)));
                    let b = (iy * n + iz) * STRIDE;
                    slab[b] = at(ix, iy, iz, 1);
                    slab[b + 1] = lap;
                }
            }
        });
        if bc == Bc::Sommerfeld {
            let fields = [
                RadiativeField { offset: 0, asymptotic: 0.0, speed: 1.0 },
                RadiativeField { offset: 1, asymptotic: 0.0, speed: 1.0 },
            ];
            sommerfeld_rhs(state, &mut rhs, n, h, STRIDE, BAND, &fields);
        }
        rhs
    }

    fn rk4(state: &mut Vec<f64>, n: usize, h: f64, dt: f64, bc: Bc) {
        let axpy = |y: &[f64], a: f64, k: &[f64]| -> Vec<f64> {
            y.iter().zip(k).map(|(y, k)| y + a * k).collect()
        };
        let k1 = wave_rhs(state, n, h, bc);
        let k2 = wave_rhs(&axpy(state, 0.5 * dt, &k1), n, h, bc);
        let k3 = wave_rhs(&axpy(state, 0.5 * dt, &k2), n, h, bc);
        let k4 = wave_rhs(&axpy(state, dt, &k3), n, h, bc);
        for i in 0..state.len() {
            state[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }

    /// Gaussian profile g(r) = exp(−r²/σ²).
    fn g(r: f64, sigma: f64) -> f64 {
        (-(r * r) / (sigma * sigma)).exp()
    }

    /// End time for the reflection runs. At t = 8 the outgoing pulse (centre
    /// r = 8, half-width ≲ 2.5σ) has left the ball r ≤ 4, while anything the
    /// reference box (half-width 8) reflects cannot get back to r = 4 before
    /// t ≈ 8 + 8 − 4 − 2.5σ > 8 for σ ≤ 1.2.
    const T_END: f64 = 8.0;

    /// Evolve φ(0) = exp(−r²/σ²), Π(0) = 0 on [−half, half]³ to `T_END` and
    /// return φ on the ball r ≤ 4 (same points for any `half` at fixed spacing
    /// h = 8/(n_inner − 1)).
    fn evolve_inner(n_inner: usize, half: f64, bc: Bc, sigma: f64) -> Vec<f64> {
        let h = 8.0 / (n_inner - 1) as f64;
        let n = (2.0 * half / h).round() as usize + 1;
        let dt = 0.25 * h;
        let steps = (T_END / dt).round() as usize;

        let mut s = vec![0.0; n * n * n * STRIDE];
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let (x, y, z) = (coord(ix, n, h), coord(iy, n, h), coord(iz, n, h));
                    s[((ix * n + iy) * n + iz) * STRIDE] = g((x * x + y * y + z * z).sqrt(), sigma);
                }
            }
        }
        for _ in 0..steps {
            rk4(&mut s, n, h, dt, bc);
        }

        let off = (n - n_inner) / 2;
        let mut out = Vec::with_capacity(n_inner.pow(3));
        for ix in 0..n_inner {
            for iy in 0..n_inner {
                for iz in 0..n_inner {
                    let (x, y, z) = (coord(ix, n_inner, h), coord(iy, n_inner, h), coord(iz, n_inner, h));
                    if (x * x + y * y + z * z).sqrt() <= 4.0 + 1e-9 {
                        out.push(s[(((ix + off) * n + iy + off) * n + iz + off) * STRIDE]);
                    }
                }
            }
        }
        out
    }

    /// Boundary-induced error on the ball r ≤ 4 at `T_END`, after the pulse has left.
    ///
    /// Compares against a reference run at the *same* resolution in a box
    /// twice as large, which the pulse cannot reach and return from before
    /// t = 10. This cancels the interior truncation error (grid dispersion)
    /// and leaves only what the boundary sent back. Normalised by the peak
    /// amplitude of the outgoing pulse at the face r = 4: σ/√(2e) / (2·4).
    fn boundary_error(n_inner: usize, bc: Bc, sigma: f64) -> f64 {
        let reference = evolve_inner(n_inner, 8.0, Bc::Frozen, sigma);
        let test = evolve_inner(n_inner, 4.0, bc, sigma);
        let err = test
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let amp_at_face = sigma / (2.0 * std::f64::consts::E).sqrt() / 8.0;
        err / amp_at_face
    }

    #[test]
    fn coord_is_centred() {
        assert_eq!(coord(3, 7, 0.5), 0.0);
        assert_eq!(coord(0, 7, 0.5), -1.5);
        assert_eq!(coord(6, 7, 0.5), 1.5);
    }

    #[test]
    fn band_membership() {
        let n = 9;
        assert!(in_band(0, 4, 4, n, 3));
        assert!(in_band(4, 8, 4, n, 3));
        assert!(in_band(4, 4, 2, n, 3));
        assert!(!in_band(3, 4, 5, n, 3));
    }

    /// Asymptotic state gives zero boundary RHS; interior is untouched.
    #[test]
    fn asymptotic_state_is_stationary() {
        let n = 9;
        let h = 0.3;
        let mut state = vec![0.0; n * n * n * STRIDE];
        for p in 0..n * n * n {
            state[p * STRIDE] = 1.0;
        }
        let mut rhs = vec![7.0; state.len()];
        let fields = [
            RadiativeField { offset: 0, asymptotic: 1.0, speed: 1.0 },
            RadiativeField { offset: 1, asymptotic: 0.0, speed: 2.0 },
        ];
        sommerfeld_rhs(&state, &mut rhs, n, h, STRIDE, BAND, &fields);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let b = ((ix * n + iy) * n + iz) * STRIDE;
                    let expect = if in_band(ix, iy, iz, n, BAND) { 0.0 } else { 7.0 };
                    assert_eq!(rhs[b], expect);
                    assert_eq!(rhs[b + 1], expect);
                }
            }
        }
    }

    /// For an exact outgoing monopole u = u₀ + f(r − t)/r the boundary RHS
    /// equals the true ∂_t u up to the 4th-order derivative error.
    #[test]
    fn matches_outgoing_monopole_time_derivative() {
        let f = |s: f64| (-(s - 1.0) * (s - 1.0)).exp();
        let df = |s: f64| -2.0 * (s - 1.0) * f(s);
        let u0 = 0.5;
        let mut errs = Vec::new();
        for &n in &[21usize, 41] {
            let h = 8.0 / (n - 1) as f64;
            let mut state = vec![0.0; n * n * n * STRIDE];
            let mut exact_dt = vec![0.0; n * n * n];
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        let (x, y, z) = (coord(ix, n, h), coord(iy, n, h), coord(iz, n, h));
                        let r = (x * x + y * y + z * z).sqrt().max(1e-12);
                        let p = (ix * n + iy) * n + iz;
                        state[p * STRIDE] = u0 + f(r) / r; // t = 0
                        exact_dt[p] = -df(r) / r; // ∂_t f(r − t)/r at t = 0
                    }
                }
            }
            let mut rhs = vec![0.0; state.len()];
            let fields = [RadiativeField { offset: 0, asymptotic: u0, speed: 1.0 }];
            sommerfeld_rhs(&state, &mut rhs, n, h, STRIDE, BAND, &fields);
            let mut e: f64 = 0.0;
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        if in_band(ix, iy, iz, n, BAND) {
                            let p = (ix * n + iy) * n + iz;
                            e = e.max((rhs[p * STRIDE] - exact_dt[p]).abs());
                        }
                    }
                }
            }
            errs.push(e);
        }
        let order = (errs[0] / errs[1]).log2();
        assert!(order > 3.5, "boundary RHS convergence order {order:.2} (errs {errs:?})");
    }

    /// Test G4 of the research plan: an outgoing spherical pulse leaves the
    /// box. With frozen boundaries it reflects (O(1) of the amplitude at the
    /// face); with Sommerfeld the residual is below 1% at n = 33 and shrinks
    /// with resolution (measured: 7.5e-3 → 1.9e-3 for n = 33 → 49, frozen ≈ 5).
    #[test]
    fn outgoing_pulse_leaves_the_box() {
        const SIGMA: f64 = 1.2;
        let frozen = boundary_error(33, Bc::Frozen, SIGMA);
        let coarse = boundary_error(33, Bc::Sommerfeld, SIGMA);
        let fine = boundary_error(49, Bc::Sommerfeld, SIGMA);
        println!("reflection: frozen {frozen:.3e}, sommerfeld n=33 {coarse:.3e}, n=49 {fine:.3e}");
        assert!(frozen > 0.1, "frozen BC should reflect strongly, got {frozen:.3e}");
        assert!(coarse < 0.01, "Sommerfeld residual {coarse:.3e} ≥ 1% at n=33");
        assert!(fine < coarse / 2.0, "residual not decreasing: {coarse:.3e} → {fine:.3e}");
    }

    /// NewRad on a static non-radiative field u = 1/r³ (true ∂_t u = 0): the
    /// plain condition gives 2/r⁴ in the band; with power 4 the correction
    /// removes it up to finite-difference error, converging with h.
    #[test]
    fn newrad_removes_static_falloff_error() {
        let band_error = |n: usize, power: Option<f64>| {
            let h = 12.0 / (n - 1) as f64;
            let mut state = vec![0.0; n * n * n];
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        let (x, y, z) = (coord(ix, n, h), coord(iy, n, h), coord(iz, n, h));
                        let r = (x * x + y * y + z * z).sqrt().max(h);
                        state[(ix * n + iy) * n + iz] = 1.0 / (r * r * r);
                    }
                }
            }
            let mut rhs = vec![0.0; n * n * n];
            let fields = [RadiativeField { offset: 0, asymptotic: 0.0, speed: 1.0 }];
            match power {
                Some(p) => sommerfeld_rhs_newrad(&state, &mut rhs, n, h, 1, 3, &fields, p),
                None => sommerfeld_rhs(&state, &mut rhs, n, h, 1, 3, &fields),
            }
            // relative to the plain condition's 2/r⁴ at the face centre
            let face = 2.0 / 6f64.powi(4);
            rhs.iter().fold(0.0f64, |m, v| m.max(v.abs())) / face
        };
        let plain = band_error(37, None);
        let (c, f) = (band_error(37, Some(4.0)), band_error(73, Some(4.0)));
        println!("static 1/r³: plain {plain:.2e}; NewRad(4) {c:.2e} → {f:.2e}");
        assert!(plain > 0.5, "plain Sommerfeld should be wrong for 1/r³");
        assert!(c < 0.1 * plain && f < c / 4.0, "NewRad not removing the static error");
    }
}
