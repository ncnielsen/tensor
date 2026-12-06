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
