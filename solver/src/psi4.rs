//! Gravitational radiation in the nonlinear code: the Weyl scalar Ψ₄
//! (research plan, D3).
//!
//! From the 3+1 data, in vacuum, the electric and magnetic parts of the Weyl
//! tensor are
//! ```text
//!   E_ij = R_ij + K K_ij − K_ik K^k_j,
//!   B_ij = sym( ε_i^kl D_k K_lj ),     ε^ikl = [ikl]/√γ,
//! ```
//! and with the tetrad vector m̄ = (θ̂ − i φ̂)/√2 (flat-space orthonormal
//! vectors, adequate where the metric is close to flat, i.e. at extraction
//! radii)
//! ```text
//!   Ψ₄ = (E_ij − i B_ij) m̄^i m̄^j.
//! ```
//! For an outgoing wave the E and B parts contribute equally, so
//! |Ψ₄| = 2 |E_ij m̄^i m̄^j|. For an ingoing one they cancel. The test with the
//! Teukolsky wave checks this, and with it the sign convention of B.
//! Matter terms of E_ij are omitted: extraction happens outside the sources.

use crate::pmath::Portable;
use crate::z4c::{inverse, sym6};

/// E_ij and B_ij (6 components each, xx, xy, xz, yy, yz, zz) from the physical
/// metric γ, its first derivatives `dgamma[k]` = ∂_kγ, the Ricci tensor of γ,
/// the extrinsic curvature K and its first derivatives `dk[k]` = ∂_kK.
pub fn weyl_eb(gamma: &[f64; 6], dgamma: &[[f64; 6]; 3], ricci: &[f64; 6], k: &[f64; 6], dk: &[[f64; 6]; 3]) -> ([f64; 6], [f64; 6]) {
    let gi = inverse(gamma);
    let g = |i: usize, j: usize| gamma[sym6(i, j)];
    let gu = |i: usize, j: usize| gi[sym6(i, j)];
    let kk = |i: usize, j: usize| k[sym6(i, j)];
    let ktr: f64 = (0..3).map(|i| (0..3).map(|j| gu(i, j) * kk(i, j)).sum::<f64>()).sum();
    // Christoffel symbols Γ^m_kl
    let dg = |c: usize, i: usize, j: usize| dgamma[c][sym6(i, j)];
    let mut chr = [[[0.0; 3]; 3]; 3];
    for m in 0..3 {
        for a in 0..3 {
            for b in 0..3 {
                chr[m][a][b] = 0.5 * (0..3).map(|l| gu(m, l) * (dg(a, l, b) + dg(b, l, a) - dg(l, a, b))).sum::<f64>();
            }
        }
    }
    // D_k K_lj
    let dkk = |kk_: usize, l: usize, j: usize| {
        dk[kk_][sym6(l, j)] - (0..3).map(|m| chr[m][kk_][l] * kk(m, j) + chr[m][kk_][j] * kk(l, m)).sum::<f64>()
    };
    let sqrt_g = (crate::z4c::det(gamma)).sqrt();
    let levi = |a: usize, b: usize, c: usize| -> f64 {
        match (a, b, c) {
            (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
            (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
            _ => 0.0,
        }
    };
    let mut e = [0.0; 6];
    let mut bm = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            // ε_i^kl D_k K_lj = γ_im [mkl]/√γ D_k K_lj
            let mut s = 0.0;
            for m in 0..3 {
                for kx in 0..3 {
                    for l in 0..3 {
                        let lv = levi(m, kx, l);
                        if lv != 0.0 {
                            s += g(i, m) * lv * dkk(kx, l, j);
                        }
                    }
                }
            }
            bm[i][j] = s / sqrt_g;
        }
    }
    let mut b = [0.0; 6];
    for (c, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].into_iter().enumerate() {
        // K_ik K^k_j = K_ik γ^kl K_lj
        let kkj: f64 = (0..3).map(|a| (0..3).map(|l| kk(i, a) * gu(a, l) * kk(l, j)).sum::<f64>()).sum();
        e[c] = ricci[c] + ktr * kk(i, j) - kkj;
        b[c] = 0.5 * (bm[i][j] + bm[j][i]);
    }
    (e, b)
}

/// Ψ₄ = (E − iB)_ij m̄^i m̄^j at position `x` (relative to the centre), with
/// m̄ = (θ̂ − iφ̂)/√2. Returns (Re, Im).
pub fn psi4_from_eb(e: &[f64; 6], b: &[f64; 6], x: [f64; 3]) -> [f64; 2] {
    let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
    let rho = (x[0] * x[0] + x[1] * x[1]).sqrt();
    let (st, ct) = (rho / r, x[2] / r);
    let (cp, sp) = if rho > 0.0 { (x[0] / rho, x[1] / rho) } else { (1.0, 0.0) };
    let th = [ct * cp, ct * sp, -st];
    let ph = [-sp, cp, 0.0];
    let contract = |t: &[f64; 6], u: &[f64; 3], v: &[f64; 3]| -> f64 {
        let mut s = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                s += t[sym6(i, j)] * u[i] * v[j];
            }
        }
        s
    };
    // X m̄m̄ = ½(X_θθ − X_φφ) − i X_θφ
    let q = |t: &[f64; 6]| 0.5 * (contract(t, &th, &th) - contract(t, &ph, &ph));
    let p = |t: &[f64; 6]| contract(t, &th, &ph);
    // (E − iB) m̄m̄ = (q(E) − i p(E)) − i (q(B) − i p(B))
    [q(e) - p(b), -p(e) - q(b)]
}

/// E_ij m̄^i m̄^j (Re, Im), the electric part of Ψ₄ alone.
pub fn electric_part(e: &[f64; 6], x: [f64; 3]) -> [f64; 2] {
    psi4_from_eb(e, &[0.0; 6], x)
}

// ---------------------------------------------------------------------------
// Modes and radiated energy and angular momentum
// ---------------------------------------------------------------------------

fn factorial(n: i64) -> f64 {
    (1..=n).map(|k| k as f64).product()
}

/// Spin-weighted spherical harmonic ₛY_lm(θ, φ) (Goldberg et al. 1967, the
/// convention of numerical relativity, e.g. ₋₂Y₂₀ = ¼√(15/2π) sin²θ).
/// Returns (Re, Im).
pub fn spin_weighted_ylm(s: i64, l: i64, m: i64, theta: f64, phi: f64) -> [f64; 2] {
    assert!(l >= s.abs() && m.abs() <= l);
    // Goldberg et al. (1967), as numerical relativity uses it:
    // ₛY_lm = (−1)^m √((l+m)!(l−m)!(2l+1) / (4π (l+s)!(l−s)!)) sin^{2l}(θ/2)
    //         Σ_r C(l−s, r) C(l+s, r+s−m) (−1)^{l−r−s} cot^{2r+s−m}(θ/2) e^{imφ},
    // written with sin^{2l−p}(θ/2) cos^p(θ/2), p = 2r+s−m ≥ 0, so the poles are regular.
    // (Review B8: the earlier Wigner-d form had the wrong sign for odd m.)
    let binom = |n: i64, k: i64| -> f64 { if k < 0 || k > n { 0.0 } else { factorial(n) as f64 / (factorial(k) * factorial(n - k)) as f64 } };
    let (c, sn) = ((0.5 * theta).pcos(), (0.5 * theta).psin());
    let norm = ((factorial(l + m) * factorial(l - m)) as f64 * (2 * l + 1) as f64 / (4.0 * std::f64::consts::PI * (factorial(l + s) * factorial(l - s)) as f64)).sqrt();
    let mut sum = 0.0;
    for r in 0..=(l - s) {
        let b = binom(l - s, r) * binom(l + s, r + s - m);
        if b == 0.0 {
            continue;
        }
        let p = 2 * r + s - m;
        if p < 0 || p > 2 * l {
            continue;
        }
        let sign = if (l - r - s).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        sum += sign * b * sn.powi((2 * l - p) as i32) * c.powi(p as i32);
    }
    let sgn_m = if m.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    let a = sgn_m * norm * sum;
    [a * (m as f64 * phi).pcos(), a * (m as f64 * phi).psin()]
}

/// Mode coefficient ∮ Ψ₄ conj(₋₂Y_lm) dΩ of values at the nodes of `sphere`.
pub fn psi4_mode(sphere: &crate::sphere::SphereQuadrature, psi4: &[[f64; 2]], l: i64, m: i64) -> [f64; 2] {
    let mut c = [0.0; 2];
    for (q, p) in sphere.nodes.iter().zip(psi4) {
        let y = spin_weighted_ylm(-2, l, m, q.theta, q.phi);
        // p · conj(y)
        c[0] += q.weight * (p[0] * y[0] + p[1] * y[1]);
        c[1] += q.weight * (p[1] * y[0] - p[0] * y[1]);
    }
    c
}

/// Radiated energy and angular momentum through a sphere from Ψ₄ sampled in
/// time (Ruiz et al. 2008):
/// ```text
///   dE/dt   =  (r²/16π) ∮ |∫Ψ₄ dt|² dΩ,
///   dJ_z/dt = −(r²/16π) Re ∮ conj(∫Ψ₄ dt) ∂_φ(∬Ψ₄ dt dt′) dΩ.
/// ```
/// The time integrals start at zero, so Ψ₄ must start at zero (the wave must
/// not yet have reached the sphere). Trapezoidal rule in time; ∂_φ spectral
/// along each ring of the quadrature.
#[derive(Debug, Clone)]
pub struct Psi4Flux {
    pub sphere: crate::sphere::SphereQuadrature,
    prev: Option<Vec<[f64; 2]>>,
    int1: Vec<[f64; 2]>,
    int2: Vec<[f64; 2]>,
    last: (f64, f64),
    /// Radiated energy and angular momentum so far.
    pub energy: f64,
    pub angular_momentum: f64,
}

impl Psi4Flux {
    /// The accumulator state as a flat list (for run checkpoints): has-prev
    /// flag, prev, ∫Ψ₄, ∬Ψ₄ (2 per node each), last (power, torque), E, J.
    pub fn checkpoint_state(&self) -> Vec<f64> {
        let mut v = vec![self.prev.is_some() as u8 as f64];
        if let Some(p) = &self.prev {
            v.extend(p.iter().flatten());
        }
        v.extend(self.int1.iter().flatten());
        v.extend(self.int2.iter().flatten());
        v.extend([self.last.0, self.last.1, self.energy, self.angular_momentum]);
        v
    }

    /// Restore what [`Self::checkpoint_state`] wrote.
    pub fn restore_state(&mut self, v: &[f64]) {
        let n = self.int1.len();
        let pairs = |s: &[f64]| -> Vec<[f64; 2]> { s.chunks(2).map(|c| [c[0], c[1]]).collect() };
        let mut o = 1;
        self.prev = if v[0] != 0.0 {
            o += 2 * n;
            Some(pairs(&v[1..1 + 2 * n]))
        } else {
            None
        };
        self.int1 = pairs(&v[o..o + 2 * n]);
        self.int2 = pairs(&v[o + 2 * n..o + 4 * n]);
        let t = &v[o + 4 * n..];
        assert_eq!(t.len(), 4, "Psi4Flux checkpoint length");
        self.last = (t[0], t[1]);
        self.energy = t[2];
        self.angular_momentum = t[3];
    }

    pub fn new(sphere: crate::sphere::SphereQuadrature) -> Self {
        let n = sphere.nodes.len();
        Self { sphere, prev: None, int1: vec![[0.0; 2]; n], int2: vec![[0.0; 2]; n], last: (0.0, 0.0), energy: 0.0, angular_momentum: 0.0 }
    }

    /// Add the next sample (Ψ₄ at every node, a time `dt` after the previous
    /// one; `dt` is ignored for the first sample). Returns (dE/dt, dJ_z/dt).
    pub fn add(&mut self, psi4: &[[f64; 2]], dt: f64) -> (f64, f64) {
        assert_eq!(psi4.len(), self.int1.len());
        if let Some(prev) = &self.prev {
            for i in 0..psi4.len() {
                let old1 = self.int1[i];
                for c in 0..2 {
                    self.int1[i][c] += 0.5 * dt * (prev[i][c] + psi4[i][c]);
                    self.int2[i][c] += 0.5 * dt * (old1[c] + self.int1[i][c]);
                }
            }
        }
        let (power, torque) = flux_from_integrals(&self.sphere, &self.int1, &self.int2);
        if self.prev.is_some() {
            self.energy += 0.5 * dt * (self.last.0 + power);
            self.angular_momentum += 0.5 * dt * (self.last.1 + torque);
        }
        self.last = (power, torque);
        self.prev = Some(psi4.to_vec());
        (power, torque)
    }
}

/// Power and torque (dE/dt, dJ_z/dt) from ∫Ψ₄ and ∬Ψ₄ at the nodes of a
/// sphere (see [`Psi4Flux`]).
pub fn flux_from_integrals(sphere: &crate::sphere::SphereQuadrature, int1: &[[f64; 2]], int2: &[[f64; 2]]) -> (f64, f64) {
    let r2 = sphere.radius * sphere.radius;
    let nphi = sphere.n_phi;
    let mut p = 0.0;
    let mut tq = 0.0;
    for ring in 0..sphere.n_theta {
        let base = ring * nphi;
        let re: Vec<f64> = (0..nphi).map(|k| int2[base + k][0]).collect();
        let im: Vec<f64> = (0..nphi).map(|k| int2[base + k][1]).collect();
        let (dre, dim) = (crate::flux::ring_derivative(&re), crate::flux::ring_derivative(&im));
        for k in 0..nphi {
            let q = &sphere.nodes[base + k];
            let a = int1[base + k];
            p += q.weight * (a[0] * a[0] + a[1] * a[1]);
            // Re(conj(a) · d) = a_re d_re + a_im d_im
            tq += q.weight * (a[0] * dre[k] + a[1] * dim[k]);
        }
    }
    let power = r2 / (16.0 * std::f64::consts::PI) * p;
    let torque = -r2 / (16.0 * std::f64::consts::PI) * tq;
    (power, torque)
}

/// Fixed-frequency integration (Reisswig & Pollney, CQG 28, 195015, 2011) of
/// a complex time series sampled every `dt`: with Ψ(t) = Σ c_k e^{iω_k t},
/// ```text
///   ∫Ψ = Σ c_k/(iω'_k) e^{iω_k t},   ∬Ψ = −Σ c_k/ω'_k² e^{iω_k t},
///   ω'_k = ω_k if |ω_k| ≥ ω₀, else ±ω₀ (+ω₀ for ω_k = 0).
/// ```
/// Frequencies below ω₀ are not amplified, so slow non-radiative offsets do
/// not grow into drifts. Direct DFT (O(N²)); the series is treated as
/// periodic, so it should start and end near zero.
pub fn ffi_integrals(series: &[[f64; 2]], dt: f64, omega0: f64) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = series.len();
    let tw: Vec<(f64, f64)> = (0..n).map(|m| {
        let a = 2.0 * std::f64::consts::PI * m as f64 / n as f64;
        (a.pcos(), a.psin())
    }).collect();
    // forward: c_k = (1/N) Σ_j x_j e^{−2πi jk/N}
    let coef: Vec<[f64; 2]> = (0..n).map(|k| {
        let (mut re, mut im) = (0.0, 0.0);
        for (j, x) in series.iter().enumerate() {
            let (c, s) = tw[(j * k) % n];
            re += x[0] * c + x[1] * s;
            im += x[1] * c - x[0] * s;
        }
        [re / n as f64, im / n as f64]
    }).collect();
    let mut c1 = vec![[0.0; 2]; n];
    let mut c2 = vec![[0.0; 2]; n];
    for k in 0..n {
        let kk = if k <= n / 2 { k as f64 } else { k as f64 - n as f64 };
        let w = 2.0 * std::f64::consts::PI * kk / (n as f64 * dt);
        let wp = if w.abs() >= omega0 { w } else if w < 0.0 { -omega0 } else { omega0 };
        let c = coef[k];
        // c/(iω') = −i c/ω'
        c1[k] = [c[1] / wp, -c[0] / wp];
        c2[k] = [-c[0] / (wp * wp), -c[1] / (wp * wp)];
    }
    let inverse = |cs: &[[f64; 2]]| -> Vec<[f64; 2]> {
        (0..n).map(|j| {
            let (mut re, mut im) = (0.0, 0.0);
            for (k, c) in cs.iter().enumerate() {
                let (co, si) = tw[(j * k) % n];
                re += c[0] * co - c[1] * si;
                im += c[0] * si + c[1] * co;
            }
            [re, im]
        }).collect()
    };
    (inverse(&c1), inverse(&c2))
}

/// Radiated energy and J_z, with the power and torque at every sample, from
/// a stored Ψ₄ time series on a sphere (`series[t][node]`, every `dt`), the
/// time integrals by fixed-frequency integration with cut-off ω₀.
#[derive(Debug, Clone)]
pub struct FfiFlux {
    pub energy: f64,
    pub angular_momentum: f64,
    pub power: Vec<f64>,
    pub torque: Vec<f64>,
}

pub fn ffi_flux(sphere: &crate::sphere::SphereQuadrature, series: &[Vec<[f64; 2]>], dt: f64, omega0: f64) -> FfiFlux {
    use rayon::prelude::*;
    let nodes = sphere.nodes.len();
    let per_node: Vec<(Vec<[f64; 2]>, Vec<[f64; 2]>)> = (0..nodes)
        .into_par_iter()
        .map(|i| {
            let s: Vec<[f64; 2]> = series.iter().map(|row| row[i]).collect();
            ffi_integrals(&s, dt, omega0)
        })
        .collect();
    let (mut power, mut torque) = (Vec::with_capacity(series.len()), Vec::with_capacity(series.len()));
    for t in 0..series.len() {
        let int1: Vec<[f64; 2]> = per_node.iter().map(|(a, _)| a[t]).collect();
        let int2: Vec<[f64; 2]> = per_node.iter().map(|(_, b)| b[t]).collect();
        let (p, tq) = flux_from_integrals(sphere, &int1, &int2);
        power.push(p);
        torque.push(tq);
    }
    let trap = |v: &[f64]| v.windows(2).map(|w| 0.5 * dt * (w[0] + w[1])).sum::<f64>();
    FfiFlux { energy: trap(&power), angular_momentum: trap(&torque), power, torque }
}

#[cfg(test)]
mod tests {
    use super::spin_weighted_ylm as swy;

    /// ₋₂Y₂m against their closed forms (the convention of numerical relativity), every m,
    /// so a sign error for odd m (review B8) is caught.
    #[test]
    fn spin_weighted_harmonics_l2_match_closed_forms() {
        let pi = std::f64::consts::PI;
        let (th, ph): (f64, f64) = (0.7, 0.3);
        let (st, ct) = (th.sin(), th.cos());
        let exact: [(i64, f64); 5] = [
            (2, (5.0 / (64.0 * pi)).sqrt() * (1.0 + ct).powi(2)),
            (1, (5.0 / (16.0 * pi)).sqrt() * st * (1.0 + ct)),
            (0, (15.0 / (32.0 * pi)).sqrt() * st * st),
            (-1, (5.0 / (16.0 * pi)).sqrt() * st * (1.0 - ct)),
            (-2, (5.0 / (64.0 * pi)).sqrt() * (1.0 - ct).powi(2)),
        ];
        for (m, a) in exact {
            let y = swy(-2, 2, m, th, ph);
            let (re, im) = (a * (m as f64 * ph).cos(), a * (m as f64 * ph).sin());
            assert!((y[0] - re).abs() < 1e-14 && (y[1] - im).abs() < 1e-14, "m = {m}: {y:?} vs ({re}, {im})");
        }
    }

    use super::*;
    use crate::sphere::SphereQuadrature;
    use std::f64::consts::PI;

    /// Orthonormality of ₋₂Y_lm under the sphere quadrature, and the known
    /// closed forms ₋₂Y₂₀ = ¼√(15/2π) sin²θ, ₋₂Y₂₂ = ½√(5/π) cos⁴(θ/2) e^{2iφ}.
    #[test]
    fn spin_weighted_harmonics() {
        let (th, ph): (f64, f64) = (0.7, 0.3);
        let y20 = spin_weighted_ylm(-2, 2, 0, th, ph);
        assert!((y20[0] - 0.25 * (15.0 / (2.0 * PI)).sqrt() * th.sin().powi(2)).abs() < 1e-14);
        let y22 = spin_weighted_ylm(-2, 2, 2, th, ph);
        let a = 0.5 * (5.0 / PI).sqrt() * (0.5 * th).cos().powi(4);
        assert!((y22[0] - a * (2.0 * ph).cos()).abs() < 1e-14 && (y22[1] - a * (2.0 * ph).sin()).abs() < 1e-14);
        let sphere = SphereQuadrature::new(1.0, 10);
        let modes: Vec<(i64, i64)> = (2..=4).flat_map(|l| (-l..=l).map(move |m| (l, m))).collect();
        for &(l1, m1) in &modes {
            let vals: Vec<[f64; 2]> = sphere.nodes.iter().map(|q| spin_weighted_ylm(-2, l1, m1, q.theta, q.phi)).collect();
            for &(l2, m2) in &modes {
                let c = psi4_mode(&sphere, &vals, l2, m2);
                let want = if (l1, m1) == (l2, m2) { 1.0 } else { 0.0 };
                assert!((c[0] - want).abs() < 1e-12 && c[1].abs() < 1e-12, "({l1},{m1})·({l2},{m2}) = {c:?}");
            }
        }
    }

    /// A circular binary in the quadrupole approximation, I_ij = μa² n_i n_j,
    /// n = (cos ωt, sin ωt, 0), counter-clockwise: far away
    /// Ψ₄ = −ḧ_ij m̄^i m̄^j = −(2/r) I⁽⁴⁾_ij(t − r) m̄^i m̄^j (as for the outgoing
    /// Teukolsky wave of the D3 test, Ψ₄ = 2E m̄m̄ with E = −½ḧ). The amplitude
    /// is switched on smoothly so that Ψ₄ starts from zero. In the steady state
    /// P = (32/5) μ²a⁴ω⁶ and dJ_z/dt = P/ω > 0. Also checks that Ψ₄ is
    /// carried by the ℓ = 2, m = ±2 modes.
    #[test]
    fn circular_binary_energy_and_angular_momentum() {
        let (mu, a, w, radius, tau) = (1.0, 1.0, 0.5, 100.0, 20.0);
        let sphere = SphereQuadrature::new(radius, 12);
        // envelope: the C⁴ smoothstep e(x) = x⁵(126 − 420x + 540x² − 315x³ + 70x⁴),
        // x = u/τ, so that Ψ₄ ∝ (e I)⁽⁴⁾ has no delta functions at the ends of the ramp.
        let coef = [0.0, 0.0, 0.0, 0.0, 0.0, 126.0, -420.0, 540.0, -315.0, 70.0];
        let env = |u: f64, k: usize| -> f64 {
            if u <= 0.0 {
                return 0.0;
            }
            if u >= tau {
                return if k == 0 { 1.0 } else { 0.0 };
            }
            let x = u / tau;
            let mut v = 0.0;
            for (p, c) in coef.iter().enumerate() {
                if p >= k {
                    let fall: f64 = (0..k).map(|j| (p - j) as f64).product();
                    v += c * fall * x.powi((p - k) as i32);
                }
            }
            v / tau.powi(k as i32)
        };
        // I_xx = ½μa²(1 + cos 2ωu), I_yy = ½μa²(1 − cos 2ωu), I_xy = ½μa² sin 2ωu
        let i_der = |u: f64, k: usize| -> [f64; 6] {
            let x = 2.0 * w * u;
            let f = (2.0 * w).powi(k as i32);
            let (cs, sn) = match k % 4 {
                0 => (x.cos(), x.sin()),
                1 => (-x.sin(), x.cos()),
                2 => (-x.cos(), -x.sin()),
                _ => (x.sin(), -x.cos()),
            };
            let c0 = if k == 0 { 1.0 } else { 0.0 };
            let s = 0.5 * mu * a * a;
            [s * (c0 + f * cs), s * f * sn, 0.0, s * (c0 - f * cs), 0.0, 0.0]
        };
        let binom = [1.0, 4.0, 6.0, 4.0, 1.0];
        let i4 = |u: f64| -> [f64; 6] {
            let mut out = [0.0; 6];
            for k in 0..=4 {
                let ik = i_der(u, 4 - k);
                for c in 0..6 {
                    out[c] += binom[k] * env(u, k) * ik[c];
                }
            }
            out
        };
        let mut flux = Psi4Flux::new(sphere.clone());
        let dt = 0.02;
        let t_end = radius + tau + 4.0 * PI / w;
        let mut t = radius - 1.0;
        let (mut p_sum, mut j_sum, mut cnt) = (0.0, 0.0, 0);
        let mut last_psi = Vec::new();
        let mut first = true;
        while t <= t_end + 1e-9 {
            let u = t - radius;
            let d4 = i4(u);
            let psi: Vec<[f64; 2]> = sphere
                .nodes
                .iter()
                .map(|q| {
                    let e = d4.map(|v| -0.5 * (2.0 / radius) * v); // E = −½ḧ, ḧ = (2/r) I⁽⁴⁾
                    let pe = electric_part(&e, q.x);
                    [2.0 * pe[0], 2.0 * pe[1]]
                })
                .collect();
            let (p, tq) = flux.add(&psi, if first { 0.0 } else { dt });
            first = false;
            if u > tau + 1.0 {
                p_sum += p;
                j_sum += tq;
                cnt += 1;
            }
            last_psi = psi;
            t += dt;
        }
        let p_exact = 32.0 / 5.0 * mu * mu * a.powi(4) * w.powi(6);
        let (p, tq) = (p_sum / cnt as f64, j_sum / cnt as f64);
        let total: f64 = (2..=4).flat_map(|l| (-l..=l).map(move |m| (l, m))).map(|(l, m)| {
            let c = psi4_mode(&sphere, &last_psi, l, m);
            c[0] * c[0] + c[1] * c[1]
        }).sum();
        let c22 = psi4_mode(&sphere, &last_psi, 2, 2);
        let c2m2 = psi4_mode(&sphere, &last_psi, 2, -2);
        let frac22 = (c22[0].powi(2) + c22[1].powi(2) + c2m2[0].powi(2) + c2m2[1].powi(2)) / total;
        println!("Ψ₄ flux, circular binary: P/P_exact = {:.6}, (dJ/dt)·ω/P = {:.6}, ℓ=2,|m|=2 fraction {frac22:.6}, E = {:.4e}, J = {:.4e}",
            p / p_exact, tq * w / p, flux.energy, flux.angular_momentum);
        assert!((p / p_exact - 1.0).abs() < 1e-3, "power");
        assert!((tq * w / p - 1.0).abs() < 1e-3, "dJ/dt = P/ω");
        assert!(frac22 > 1.0 - 1e-10, "not a pure ℓ = 2, |m| = 2 signal");
    }

    /// Fixed-frequency integration against the time-domain [`Psi4Flux`] on a
    /// steady circular binary Ψ₄ switched on and off by smooth ramps (which
    /// leave integration constants that spoil time-domain integration), plus a
    /// slow non-radiative bump (as a junk offset at an extraction sphere).
    /// FFI must give the analytic plateau power and dJ/dt = P/ω, and its
    /// totals must barely change when the bump is added.
    #[test]
    fn fixed_frequency_integration() {
        let (mu, a, w, radius) = (1.0, 1.0, 0.5, 50.0);
        let sphere = SphereQuadrature::new(radius, 12);
        let (dt, t_end, ramp) = (0.1, 120.0, 20.0);
        let n = (t_end / dt) as usize;
        let smooth = |x: f64| if x <= 0.0 { 0.0 } else if x >= 1.0 { 1.0 } else { x * x * x * (10.0 - 15.0 * x + 6.0 * x * x) };
        let window = |t: f64| smooth(t / ramp) * smooth((t_end - t) / ramp);
        // steady I⁽⁴⁾ of the binary: (2ω)⁴ · ½μa² (cos, sin, −cos) 2ωt
        let i4 = |t: f64| -> [f64; 6] {
            let (x, f, s) = (2.0 * w * t, (2.0 * w).powi(4), 0.5 * mu * a * a);
            [s * f * x.cos(), s * f * x.sin(), 0.0, -s * f * x.cos(), 0.0, 0.0]
        };
        let peak = 2.0 * (2.0 / radius) * 0.5 * mu * a * a * (2.0 * w).powi(4);
        let make = |bump: f64| -> Vec<Vec<[f64; 2]>> {
            (0..n).map(|j| {
                let t = j as f64 * dt;
                let d4 = i4(t);
                let b = bump * peak * (-((t - 50.0) / 12.0).powi(2)).exp();
                sphere.nodes.iter().map(|q| {
                    let e = d4.map(|v| -0.5 * (2.0 / radius) * v);
                    let pe = electric_part(&e, q.x);
                    // a slowly rotating m = 1 bump, b e^{iΩt} (x + iy)/r with Ω = 0.2
                    // below the cut-off, so that it carries angular momentum too
                    let (c, sn) = ((0.2 * t).cos(), (0.2 * t).sin());
                    let (xr, yr) = (q.x[0] / radius, q.x[1] / radius);
                    let bb = [b * (c * xr - sn * yr), b * (sn * xr + c * yr)];
                    [window(t) * 2.0 * pe[0] + bb[0], window(t) * 2.0 * pe[1] + bb[1]]
                }).collect()
            }).collect()
        };
        let time_domain = |series: &[Vec<[f64; 2]>]| {
            let mut f = Psi4Flux::new(sphere.clone());
            let mut out = Vec::new();
            for (j, row) in series.iter().enumerate() {
                out.push(f.add(row, if j == 0 { 0.0 } else { dt }));
            }
            (f.energy, f.angular_momentum, out)
        };
        let p_exact = 32.0 / 5.0 * mu * mu * a.powi(4) * w.powi(6);
        let plateau = |v: &[f64]| {
            let r: Vec<f64> = (0..n).filter(|&j| (40.0..80.0).contains(&(j as f64 * dt))).map(|j| v[j]).collect();
            r.iter().sum::<f64>() / r.len() as f64
        };
        let omega0 = 0.5 * 2.0 * w;
        let clean = make(0.0);
        let bumped = make(0.01);
        let f0 = ffi_flux(&sphere, &clean, dt, omega0);
        let f1 = ffi_flux(&sphere, &bumped, dt, omega0);
        let (e_td0, j_td0, _) = time_domain(&clean);
        let (e_td1, j_td1, _) = time_domain(&bumped);
        let (pp, tq) = (plateau(&f0.power), plateau(&f0.torque));
        println!(
            "FFI: plateau P/P_exact = {:.5}, (dJ/dt)ω/P = {:.5}; E, J {:.4e}, {:.4e}; with a 1% slow bump: FFI ΔE/E = {:.1e}, ΔJ/J = {:.1e}; time domain ΔE/E = {:.1e}, ΔJ/J = {:.1e}",
            pp / p_exact, tq * w / pp, f0.energy, f0.angular_momentum,
            f1.energy / f0.energy - 1.0, f1.angular_momentum / f0.angular_momentum - 1.0,
            e_td1 / e_td0 - 1.0, j_td1 / j_td0 - 1.0
        );
        assert!((pp / p_exact - 1.0).abs() < 2e-3, "plateau power");
        assert!((tq * w / pp - 1.0).abs() < 2e-3, "dJ/dt = P/ω");
        assert!((f1.energy / f0.energy - 1.0).abs() < 1e-2 && (f1.angular_momentum / f0.angular_momentum - 1.0).abs() < 1e-2, "FFI sensitive to the slow bump");
        assert!((e_td1 / e_td0 - 1.0).abs() > 10.0 * (f1.energy / f0.energy - 1.0).abs(), "time domain should suffer from the bump");
        assert!((j_td1 / j_td0 - 1.0).abs() > 10.0 * (f1.angular_momentum / f0.angular_momentum - 1.0).abs().max(1e-4), "time-domain J should suffer from the bump");
    }
}

/// Ψ₄ at the nodes of `sphere` from Weyl fields `w` (point-major, 12 per point, as
/// [`crate::z4c_grid::Z4cGrid::weyl_fields`]) by 4×4×4 Lagrange interpolation.
pub fn sample_psi4(w: &[f64], n: usize, h: f64, sphere: &crate::sphere::SphereQuadrature) -> Vec<[f64; 2]> {
    sphere
        .nodes
        .iter()
        .map(|q| {
            let v: Vec<f64> = (0..12).map(|c| crate::sphere::interpolate(w, n, h, 12, c, q.x).expect("sphere outside the grid")).collect();
            psi4_from_eb(&v[0..6].try_into().unwrap(), &v[6..12].try_into().unwrap(), q.x)
        })
        .collect()
}
