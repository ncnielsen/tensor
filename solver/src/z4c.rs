//! Z4c variables, conversion from and to ADM, and upwind stencils
//! (research plan, M5a).
//!
//! Z4c (Bernuzzi & Hilditch 2010) evolves the conformal decomposition of the
//! ADM variables plus the constraint-damping scalar Θ:
//! ```text
//!   χ    = (det γ)^{−1/3}            conformal factor
//!   γ̃_ij = χ γ_ij                    conformal metric, det γ̃ = 1
//!   K̂    = K − 2Θ                    trace of K, shifted by Θ
//!   Ã_ij = χ (K_ij − ⅓ γ_ij K)       trace-free extrinsic curvature
//!   Θ                                 Z4 constraint variable
//!   Γ̃^i  = γ̃^jk Γ̃^i_jk = −∂_j γ̃^ij  conformal connection functions
//! ```
//! (the last equality uses det γ̃ = 1). The gauge variables α, β^i (and the
//! Gamma-driver's B^i) are carried unchanged. The inverse map is
//! γ_ij = γ̃_ij/χ, K = K̂ + 2Θ, K_ij = Ã_ij/χ + ⅓ γ_ij K.
//!
//! Symmetric 3×3 tensors are stored as 6 components in the order
//! xx, xy, xz, yy, yz, zz ([`SYM6`]).
//!
//! The shift advection terms β^k ∂_k u of the Z4c equations are taken with
//! 4th-order *upwind* (lopsided) stencils, shifted one point in the direction
//! the information comes from, which is what keeps moving-shift evolutions
//! stable; see [`advect_upwind4`].

use crate::pmath::Portable;
/// Index pairs of the 6 stored components of a symmetric 3×3 tensor.
pub const SYM6: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Position of (i, j) in the 6-component storage.
pub const fn sym6(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    match (a, b) {
        (0, 0) => 0,
        (0, 1) => 1,
        (0, 2) => 2,
        (1, 1) => 3,
        (1, 2) => 4,
        _ => 5,
    }
}

/// Expand 6 components to a full row-major 3×3 matrix.
pub fn full(s: &[f64; 6]) -> [f64; 9] {
    let mut m = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            m[i * 3 + j] = s[sym6(i, j)];
        }
    }
    m
}

/// Pack the symmetric part of a row-major 3×3 matrix into 6 components.
pub fn pack(m: &[f64; 9]) -> [f64; 6] {
    let mut s = [0.0; 6];
    for (k, &(i, j)) in SYM6.iter().enumerate() {
        s[k] = 0.5 * (m[i * 3 + j] + m[j * 3 + i]);
    }
    s
}

/// Determinant of a symmetric 3×3 tensor (6 components).
pub fn det(s: &[f64; 6]) -> f64 {
    let (xx, xy, xz, yy, yz, zz) = (s[0], s[1], s[2], s[3], s[4], s[5]);
    xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz)
}

/// Inverse of a symmetric 3×3 tensor (6 components), via the adjugate.
pub fn inverse(s: &[f64; 6]) -> [f64; 6] {
    let (xx, xy, xz, yy, yz, zz) = (s[0], s[1], s[2], s[3], s[4], s[5]);
    let d = det(s);
    [
        (yy * zz - yz * yz) / d,
        (xz * yz - xy * zz) / d,
        (xy * yz - xz * yy) / d,
        (xx * zz - xz * xz) / d,
        (xy * xz - xx * yz) / d,
        (xx * yy - xy * xy) / d,
    ]
}

/// The pointwise Z4c variables (everything except Γ̃^i, which needs
/// derivatives, and the gauge, which is unchanged).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Z4cPoint {
    pub chi: f64,
    pub gamma_t: [f64; 6],
    pub k_hat: f64,
    pub a_t: [f64; 6],
    pub theta: f64,
}

/// ADM (γ_ij, K_ij) → Z4c, with Θ = 0 (initial data satisfying the Z4
/// constraint Θ = 0).
pub fn from_adm(gamma: &[f64; 6], k: &[f64; 6]) -> Z4cPoint {
    let chi = det(gamma).ppowf(-1.0 / 3.0);
    let ginv = inverse(gamma);
    let ktr: f64 = (0..3).map(|i| (0..3).map(|j| ginv[sym6(i, j)] * k[sym6(i, j)]).sum::<f64>()).sum();
    let mut gamma_t = [0.0; 6];
    let mut a_t = [0.0; 6];
    for c in 0..6 {
        gamma_t[c] = chi * gamma[c];
        a_t[c] = chi * (k[c] - gamma[c] * ktr / 3.0);
    }
    Z4cPoint { chi, gamma_t, k_hat: ktr, a_t, theta: 0.0 }
}

/// Z4c → ADM (γ_ij, K_ij).
pub fn to_adm(z: &Z4cPoint) -> ([f64; 6], [f64; 6]) {
    let ktr = z.k_hat + 2.0 * z.theta;
    let mut gamma = [0.0; 6];
    let mut k = [0.0; 6];
    for c in 0..6 {
        gamma[c] = z.gamma_t[c] / z.chi;
        k[c] = z.a_t[c] / z.chi + gamma[c] * ktr / 3.0;
    }
    (gamma, k)
}

/// Γ̃^i = −∂_j γ̃^ij on an n³ grid of conformal metrics (6 components per
/// point, `gamma_t[p]`), with 4th-order central differences; zero on the two
/// outermost layers where the stencil does not fit.
pub fn conformal_connection(gamma_t: &[[f64; 6]], n: usize, h: f64) -> Vec<[f64; 3]> {
    assert_eq!(gamma_t.len(), n * n * n);
    let inv: Vec<[f64; 6]> = gamma_t.iter().map(inverse).collect();
    let idx = |x: usize, y: usize, z: usize| (x * n + y) * n + z;
    let mut out = vec![[0.0; 3]; n * n * n];
    for ix in 2..n - 2 {
        for iy in 2..n - 2 {
            for iz in 2..n - 2 {
                let mut g = [0.0; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        let c = sym6(i, j);
                        let at = |k: isize| {
                            let (x, y, z) = match j {
                                0 => ((ix as isize + k) as usize, iy, iz),
                                1 => (ix, (iy as isize + k) as usize, iz),
                                _ => (ix, iy, (iz as isize + k) as usize),
                            };
                            inv[idx(x, y, z)][c]
                        };
                        g[i] -= (-at(2) + 8.0 * at(1) - 8.0 * at(-1) + at(-2)) / (12.0 * h);
                    }
                }
                out[idx(ix, iy, iz)] = g;
            }
        }
    }
    out
}

/// 4th-order upwind ("lopsided") advection derivative β ∂u along one axis.
///
/// `u(k)` returns the field k points away along the axis. For β > 0 the
/// stencil (−3u₋₁ − 10u₀ + 18u₁ − 6u₂ + u₃)/12h leans in the +direction;
/// for β < 0 it is mirrored. Exact for polynomials of degree ≤ 4; reach 3.
pub fn advect_upwind4(u: impl Fn(isize) -> f64, beta: f64, h: f64) -> f64 {
    let d = if beta >= 0.0 {
        (-3.0 * u(-1) - 10.0 * u(0) + 18.0 * u(1) - 6.0 * u(2) + u(3)) / (12.0 * h)
    } else {
        -(-3.0 * u(1) - 10.0 * u(0) + 18.0 * u(-1) - 6.0 * u(-2) + u(-3)) / (12.0 * h)
    };
    beta * d
}

/// Ricci tensor R_ij of γ_ij = γ̃_ij/χ from the conformal variables:
/// R_ij = R̃_ij + R^χ_ij with
/// ```text
///   R̃_ij = −½ γ̃^lm ∂_l∂_m γ̃_ij + γ̃_k(i ∂_j) Γ̃^k + Γ̃^k Γ̃_(ij)k
///          + γ̃^lm (2 Γ̃^k_l(i Γ̃_j)km + Γ̃^k_im Γ̃_klj),
///   R^χ_ij = (1/2χ)(D̃_iD̃_jχ + γ̃_ij D̃^lD̃_lχ) − (1/4χ²)(∂_iχ ∂_jχ + 3 γ̃_ij γ̃^lm ∂_lχ ∂_mχ),
/// ```
/// where Γ̃_kij = γ̃_kl Γ̃^l_ij and D̃ is the covariant derivative of γ̃.
/// The second form follows from the conformal-transformation identity with
/// ψ⁴ = 1/χ. `gam` is the evolved Γ̃^i, used in the 2nd and 3rd terms; when
/// the constraint Γ̃^i = γ̃^jk Γ̃^i_jk holds the result is the Ricci tensor of γ.
///
/// Arguments: `dchi[k]` = ∂_kχ, `ddchi[k*3+l]` = ∂_k∂_lχ, `dgt[k]` = ∂_k γ̃
/// (6 components), `ddgt[k*3+l]` = ∂_k∂_l γ̃, `dgam[j][i]` = ∂_j Γ̃^i.
#[allow(clippy::too_many_arguments)]
pub fn ricci_conformal(
    chi: f64,
    dchi: &[f64; 3],
    ddchi: &[f64; 9],
    gt: &[f64; 6],
    dgt: &[[f64; 6]; 3],
    ddgt: &[[f64; 6]; 9],
    gam: &[f64; 3],
    dgam: &[[f64; 3]; 3],
) -> [f64; 6] {
    let gi = inverse(gt);
    // Full 3×3 copies: the closures then index arrays instead of branching
    // through sym6 in the inner loops (same values, same arithmetic).
    let (gm, gim) = (full(gt), full(&gi));
    let dgm = [full(&dgt[0]), full(&dgt[1]), full(&dgt[2])];
    let g = |i: usize, j: usize| gm[3 * i + j];
    let ginv = |i: usize, j: usize| gim[3 * i + j];
    let dg = |k: usize, i: usize, j: usize| dgm[k][3 * i + j];
    // Γ̃_kij (first index lowered) and Γ̃^k_ij
    let mut c_low = [[[0.0; 3]; 3]; 3];
    for k in 0..3 {
        for i in 0..3 {
            for j in 0..3 {
                c_low[k][i][j] = 0.5 * (dg(i, k, j) + dg(j, k, i) - dg(k, i, j));
            }
        }
    }
    let mut c_up = [[[0.0; 3]; 3]; 3];
    for k in 0..3 {
        for i in 0..3 {
            for j in 0..3 {
                c_up[k][i][j] = (0..3).map(|l| ginv(k, l) * c_low[l][i][j]).sum();
            }
        }
    }
    // Conformal covariant second derivative of χ
    let mut dd_chi = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            dd_chi[i][j] = ddchi[i * 3 + j] - (0..3).map(|k| c_up[k][i][j] * dchi[k]).sum::<f64>();
        }
    }
    let lap_chi: f64 = (0..3).map(|l| (0..3).map(|m| ginv(l, m) * dd_chi[l][m]).sum::<f64>()).sum();
    let grad2: f64 = (0..3).map(|l| (0..3).map(|m| ginv(l, m) * dchi[l] * dchi[m]).sum::<f64>()).sum();

    let mut out = [0.0; 6];
    for (c, &(i, j)) in SYM6.iter().enumerate() {
        let mut r = 0.0;
        for l in 0..3 {
            for m in 0..3 {
                r -= 0.5 * ginv(l, m) * ddgt[l * 3 + m][c];
            }
        }
        for k in 0..3 {
            r += 0.5 * (g(k, i) * dgam[j][k] + g(k, j) * dgam[i][k]);
            r += gam[k] * 0.5 * (c_low[i][j][k] + c_low[j][i][k]);
        }
        for l in 0..3 {
            for m in 0..3 {
                let mut s = 0.0;
                for k in 0..3 {
                    s += c_up[k][l][i] * c_low[j][k][m] + c_up[k][l][j] * c_low[i][k][m];
                    s += c_up[k][i][m] * c_low[k][l][j];
                }
                r += ginv(l, m) * s;
            }
        }
        let r_chi = (dd_chi[i][j] + g(i, j) * lap_chi) / (2.0 * chi)
            - (dchi[i] * dchi[j] + 3.0 * g(i, j) * grad2) / (4.0 * chi * chi);
        out[c] = r + r_chi;
    }
    out
}

// ---------------------------------------------------------------------------
// Z4c right-hand side (pointwise)
// ---------------------------------------------------------------------------

/// Number of evolved Z4c fields per point.
/// Smallest χ the right-hand side uses ([`z4c_rhs`]): χ = ψ⁻⁴ vanishes at a black-hole
/// puncture. Above it the right-hand side is unchanged; the GPU kernel uses the same value.
pub const CHI_FLOOR: f64 = 1e-6;

pub const Z4C_FIELDS: usize = 22;
/// Field offsets: χ, γ̃ (6), K̂, Ã (6), Θ, Γ̃ (3), α, β (3).
pub const Z_CHI: usize = 0;
pub const Z_GT: usize = 1;
pub const Z_KHAT: usize = 7;
pub const Z_AT: usize = 8;
pub const Z_THETA: usize = 14;
pub const Z_GAM: usize = 15;
pub const Z_ALPHA: usize = 18;
pub const Z_BETA: usize = 19;

/// The formulation of the Einstein equations (roadmap 1g; design note `02_design/ccz4_option.md`).
/// All three evolve the same variables (χ, γ̃, K̂ = K − 2Θ, Ã, Θ, Γ̂, α, β) and agree wherever the Z4
/// constraints Θ = 0, Γ̂ = Γ̃ hold; they differ in the constraint terms they keep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Scheme {
    /// Z4c (Bernuzzi & Hilditch 2010; Hilditch et al. 2013), [`z4c_rhs`]. The default.
    #[default]
    Z4c,
    /// CCZ4 (Alic et al. 2012): the covariant conformal Z4 system, (s, c) = (0, 1) in the
    /// notation of Daverio, Dirian & Mitsou 2018, [`z4_sc_rhs`].
    Ccz4,
    /// Z4cc (Daverio, Dirian & Mitsou 2018): Z4c variables with the covariant terms, (s, c) = (1, 1).
    Z4cc,
}

/// Parameters of the Z4c system and gauge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Z4cParams {
    /// Constraint damping κ₁ (≥ 0).
    pub kappa1: f64,
    /// Constraint damping κ₂.
    pub kappa2: f64,
    /// Gamma-driver damping η.
    pub eta: f64,
    /// Evolve α (1+log slicing unless `harmonic`; else α frozen).
    pub evolve_lapse: bool,
    /// Harmonic slicing ∂_t α = −α² K̂ instead of 1+log ∂_t α = −2α K̂
    /// (the standard gauge-wave test problem needs it).
    pub harmonic: bool,
    /// Evolve β with the Gamma-driver (else β frozen).
    pub evolve_shift: bool,
    /// With `evolve_shift`: the harmonic shift condition (harmonic coordinates together with
    /// `harmonic` slicing) instead of the Gamma driver.
    pub harmonic_shift: bool,
    /// Gamma driver with the coefficient 1 instead of ¾: ∂_t β^i = Γ̃^i − ηβ^i (in the notation of
    /// Cao & Hilditch 2012, ∂_t β^i = μ_S α² Γ̃^i − ηβ^i with μ_S = 1/α²).
    pub driver_unit: bool,
    /// The formulation: Z4c (default), CCZ4 or Z4cc.
    pub scheme: Scheme,
}

impl Default for Z4cParams {
    fn default() -> Self {
        Self { kappa1: 0.02, kappa2: 0.0, eta: 2.0, evolve_lapse: true, harmonic: false, evolve_shift: true, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c }
    }
}

/// Matter terms (ADM projections ρ, S_i, S_ij, S = γ^ij S_ij).
#[derive(Debug, Clone, Copy, Default)]
pub struct Z4cMatter {
    pub rho: f64,
    pub s_i: [f64; 3],
    pub s_ij: [f64; 6],
    pub s: f64,
}

/// Spatial derivatives needed by the Z4c right-hand side at one point.
/// Conventions: `d*[k]` = ∂_k, `dd*[k*3+l]` = ∂_k∂_l, `dgam[j][i]` = ∂_j Γ̃^i,
/// `dbeta[j][i]` = ∂_j β^i, `ddbeta[j*3+k][i]` = ∂_j∂_k β^i.
#[derive(Debug, Clone, Copy, Default)]
pub struct Z4cDerivs {
    pub dchi: [f64; 3],
    pub ddchi: [f64; 9],
    pub dgt: [[f64; 6]; 3],
    pub ddgt: [[f64; 6]; 9],
    pub dkhat: [f64; 3],
    pub dtheta: [f64; 3],
    pub dgam: [[f64; 3]; 3],
    pub dalpha: [f64; 3],
    pub ddalpha: [f64; 9],
    pub dbeta: [[f64; 3]; 3],
    pub ddbeta: [[f64; 3]; 9],
}

/// Z4c right-hand side at one point (Bernuzzi & Hilditch 2010), with 1+log
/// slicing ∂_t α = −2αK̂ and the integrated Gamma-driver
/// ∂_t β^i = ¾ Γ̃^i − η β^i. `u` holds the 22 fields; `adv[f]` is the shift
/// advection β^k ∂_k u_f (computed by the caller, normally with
/// [`advect_upwind4`]). With K = K̂ + 2Θ:
/// ```text
///  ∂_t χ    = ⅔ χ (α K − ∂_k β^k)
///  ∂_t γ̃_ij = −2α Ã_ij + γ̃_ik ∂_j β^k + γ̃_jk ∂_i β^k − ⅔ γ̃_ij ∂_k β^k
///  ∂_t K̂    = −D^iD_iα + α(Ã_ij Ã^ij + ⅓K²) + κ₁(1−κ₂)αΘ + 4πα(S + ρ)
///  ∂_t Ã_ij = χ[−D_iD_jα + α(R_ij − 8πS_ij)]^TF + α(K Ã_ij − 2Ã_ik Ã^k_j)
///             + Ã_ik ∂_j β^k + Ã_jk ∂_i β^k − ⅔ Ã_ij ∂_k β^k
///  ∂_t Θ    = ½α[R − Ã_ij Ã^ij + ⅔K² − 2κ₁(2+κ₂)Θ − 16πρ]
///  ∂_t Γ̃^i  = −2Ã^ij ∂_jα + 2α[Γ̃^i_jk Ã^jk − (3/2)Ã^ij ∂_jχ/χ − ⅓γ̃^ij ∂_j(2K̂ + Θ)
///             − 8π γ̃^ij S_j] + γ̃^jk ∂_j∂_kβ^i + ⅓γ̃^ij ∂_j∂_kβ^k
///             + ⅔Γ̃^i_d ∂_kβ^k − Γ̃^k_d ∂_kβ^i − 2ακ₁(Γ̃^i − Γ̃^i_d)
/// ```
/// plus advection on every field. Γ̃^i_d = γ̃^jk Γ̃^i_jk; R_ij from
/// [`ricci_conformal`] with the evolved Γ̃^i; R = χ γ̃^ij R_ij.
pub fn z4c_rhs(u: &[f64; Z4C_FIELDS], d: &Z4cDerivs, adv: &[f64; Z4C_FIELDS], m: &Z4cMatter, p: &Z4cParams) -> [f64; Z4C_FIELDS] {
    if p.scheme != Scheme::Z4c {
        return z4_sc_rhs(u, d, adv, m, p);
    }
    use std::f64::consts::PI;
    // the floor matters only next to a black-hole puncture, where χ = ψ⁻⁴ → 0 (and a
    // finite-difference undershoot could make it negative); above it nothing changes
    let chi = u[Z_CHI].max(CHI_FLOOR);
    let mut gt = [0.0; 6];
    let mut at = [0.0; 6];
    gt.copy_from_slice(&u[Z_GT..Z_GT + 6]);
    at.copy_from_slice(&u[Z_AT..Z_AT + 6]);
    let (khat, theta, alpha) = (u[Z_KHAT], u[Z_THETA], u[Z_ALPHA]);
    let gam = [u[Z_GAM], u[Z_GAM + 1], u[Z_GAM + 2]];
    let beta = [u[Z_BETA], u[Z_BETA + 1], u[Z_BETA + 2]];
    let ktr = khat + 2.0 * theta;
    let gi = inverse(&gt);
    // Full 3×3 copies (see ricci_conformal).
    let (gm, gim, am) = (full(&gt), full(&gi), full(&at));
    let dgm = [full(&d.dgt[0]), full(&d.dgt[1]), full(&d.dgt[2])];
    let g = |i: usize, j: usize| gm[3 * i + j];
    let ginv = |i: usize, j: usize| gim[3 * i + j];
    let a = |i: usize, j: usize| am[3 * i + j];
    let dg = |k: usize, i: usize, j: usize| dgm[k][3 * i + j];

    // Conformal Christoffels Γ̃^k_ij and Γ̃^i_d
    let mut cu = [[[0.0; 3]; 3]; 3];
    for k in 0..3 {
        for i in 0..3 {
            for j in 0..3 {
                cu[k][i][j] = (0..3).map(|l| 0.5 * ginv(k, l) * (dg(i, l, j) + dg(j, l, i) - dg(l, i, j))).sum();
            }
        }
    }
    let mut gam_d = [0.0; 3];
    for i in 0..3 {
        gam_d[i] = (0..3).map(|j| (0..3).map(|k| ginv(j, k) * cu[i][j][k]).sum::<f64>()).sum();
    }
    // Physical Christoffels Γ^k_ij = Γ̃^k_ij − (1/2χ)(δ^k_i ∂_jχ + δ^k_j ∂_iχ − γ̃_ij γ̃^kl ∂_lχ)
    let dchi = d.dchi;
    let mut cphys = [[[0.0; 3]; 3]; 3];
    for k in 0..3 {
        let up: f64 = (0..3).map(|l| ginv(k, l) * dchi[l]).sum();
        for i in 0..3 {
            for j in 0..3 {
                let del = |x: usize, y: usize| if x == y { 1.0 } else { 0.0 };
                cphys[k][i][j] = cu[k][i][j] - (del(k, i) * dchi[j] + del(k, j) * dchi[i] - g(i, j) * up) / (2.0 * chi);
            }
        }
    }
    // D_iD_jα and its trace with γ^ij = χ γ̃^ij
    let mut ddal = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            ddal[i][j] = d.ddalpha[i * 3 + j] - (0..3).map(|k| cphys[k][i][j] * d.dalpha[k]).sum::<f64>();
        }
    }
    let lap_alpha: f64 = chi * (0..3).map(|i| (0..3).map(|j| ginv(i, j) * ddal[i][j]).sum::<f64>()).sum::<f64>();
    // Ã^ij, Ã^k_j, Ã_ij Ã^ij
    let mut a_up = [[0.0; 3]; 3];
    let mut a_mix = [[0.0; 3]; 3]; // Ã^k_j
    for i in 0..3 {
        for j in 0..3 {
            a_mix[i][j] = (0..3).map(|k| ginv(i, k) * a(k, j)).sum();
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            a_up[i][j] = (0..3).map(|k| a_mix[i][k] * ginv(k, j)).sum();
        }
    }
    let aa: f64 = (0..3).map(|i| (0..3).map(|j| a(i, j) * a_up[i][j]).sum::<f64>()).sum();
    // Ricci
    let ric = ricci_conformal(chi, &dchi, &d.ddchi, &gt, &d.dgt, &d.ddgt, &gam, &d.dgam);
    let rscalar: f64 = chi * (0..3).map(|i| (0..3).map(|j| ginv(i, j) * ric[sym6(i, j)]).sum::<f64>()).sum::<f64>();
    let div_beta = d.dbeta[0][0] + d.dbeta[1][1] + d.dbeta[2][2];

    let mut r = [0.0; Z4C_FIELDS];
    r[Z_CHI] = 2.0 / 3.0 * chi * (alpha * ktr - div_beta);
    // Trace-free part of X_ij = −D_iD_jα + α(R_ij − 8πS_ij)
    let mut x = [0.0; 6];
    for (c, &(i, j)) in SYM6.iter().enumerate() {
        x[c] = -ddal[i][j] + alpha * (ric[c] - 8.0 * PI * m.s_ij[c]);
    }
    let x_tr: f64 = (0..3).map(|i| (0..3).map(|j| ginv(i, j) * x[sym6(i, j)]).sum::<f64>()).sum();
    for (c, &(i, j)) in SYM6.iter().enumerate() {
        let lie_g: f64 = (0..3).map(|k| g(i, k) * d.dbeta[j][k] + g(j, k) * d.dbeta[i][k]).sum();
        r[Z_GT + c] = -2.0 * alpha * a(i, j) + lie_g - 2.0 / 3.0 * g(i, j) * div_beta;
        let aak: f64 = (0..3).map(|k| a(i, k) * a_mix[k][j]).sum();
        let lie_a: f64 = (0..3).map(|k| a(i, k) * d.dbeta[j][k] + a(j, k) * d.dbeta[i][k]).sum();
        r[Z_AT + c] = chi * (x[c] - g(i, j) * x_tr / 3.0) + alpha * (ktr * a(i, j) - 2.0 * aak) + lie_a
            - 2.0 / 3.0 * a(i, j) * div_beta;
    }
    r[Z_KHAT] = -lap_alpha + alpha * (aa + ktr * ktr / 3.0) + p.kappa1 * (1.0 - p.kappa2) * alpha * theta
        + 4.0 * PI * alpha * (m.s + m.rho);
    r[Z_THETA] = 0.5 * alpha * (rscalar - aa + 2.0 / 3.0 * ktr * ktr - 2.0 * p.kappa1 * (2.0 + p.kappa2) * theta - 16.0 * PI * m.rho);
    for i in 0..3 {
        let mut v = 0.0;
        for j in 0..3 {
            v -= 2.0 * a_up[i][j] * d.dalpha[j];
            v += 2.0 * alpha * (-1.5 * a_up[i][j] * dchi[j] / chi - ginv(i, j) * (2.0 * d.dkhat[j] + d.dtheta[j]) / 3.0
                - 8.0 * PI * ginv(i, j) * m.s_i[j]);
            for k in 0..3 {
                v += 2.0 * alpha * cu[i][j][k] * a_up[j][k];
                v += ginv(j, k) * d.ddbeta[j * 3 + k][i] + ginv(i, j) * d.ddbeta[j * 3 + k][k] / 3.0;
            }
        }
        v += 2.0 / 3.0 * gam_d[i] * div_beta;
        v -= (0..3).map(|k| gam_d[k] * d.dbeta[k][i]).sum::<f64>();
        v -= 2.0 * alpha * p.kappa1 * (gam[i] - gam_d[i]);
        r[Z_GAM + i] = v;
    }
    if p.evolve_lapse {
        r[Z_ALPHA] = if p.harmonic { -alpha * alpha * khat } else { -2.0 * alpha * khat };
    }
    if p.evolve_shift && p.harmonic_shift {
        // harmonic shift: ∂_t β^i = β^j∂_jβ^i − α γ^ij ∂_jα + α² Γ^i, with γ^ij = χγ̃^ij and
        // Γ^i = γ^jk Γ^i_jk = χΓ̃^i + ½γ̃^ij ∂_jχ (advection added below); same order as z4c.cu
        for i in 0..3 {
            let (mut ga, mut gc) = (0.0, 0.0);
            for j in 0..3 {
                ga += ginv(i, j) * d.dalpha[j];
                gc += ginv(i, j) * d.dchi[j];
            }
            r[Z_BETA + i] = -alpha * chi * ga + alpha * alpha * (chi * gam[i] + 0.5 * gc);
        }
    } else if p.evolve_shift && p.driver_unit {
        for i in 0..3 {
            r[Z_BETA + i] = gam[i] - p.eta * beta[i];
        }
    } else if p.evolve_shift {
        for i in 0..3 {
            r[Z_BETA + i] = 0.75 * gam[i] - p.eta * beta[i];
        }
    }
    for f in 0..Z4C_FIELDS {
        let frozen = (f == Z_ALPHA && !p.evolve_lapse) || (f >= Z_BETA && !p.evolve_shift);
        if !frozen {
            r[f] += adv[f];
        }
    }
    r
}

/// The CCZ4 / Z4cc right-hand side at one point (roadmap 1g), from the (s, c) system of Daverio,
/// Dirian & Mitsou 2018 (sec. 2; CCZ4 = (0, 1), Z4cc = (1, 1)), in our variables: the paper's K is
/// K̂ for s = 1 and K = K̂ + 2Θ for s = 0, and for s = 0 this returns ∂_t K̂ = ∂_t K − 2∂_t Θ. Damping as
/// Alic et al. 2012: −κ₁(2 + κ₂)αΘ in Θ, −3κ₁(1 + κ₂)αΘ in K (s = 0) or +κ₁(1 − κ₂)αΘ in K̂ (s = 1, as
/// in Z4c), −2ακ₁Z̃^i in Γ̂^i (the paper's single κ is κ₁ with κ₂ = 0, except that its Θ equation
/// reads −κΘ). Gauge and advection as in [`z4c_rhs`]. Matter as Alic et al. (equivalently, our Z4c
/// through K̂ = K − 2Θ): −8παρ in Θ, 4πα(S − 3ρ) in K (s = 0) or 4πα(S + ρ) in K̂ (s = 1),
/// −8πα χ S_ij (trace-free) in Ã_ij, −16πα γ̃^ij S_j in Γ̂^i.
///
/// With Θ = 0 and Γ̂ = Γ̃ (the Z4 constraints) it equals [`z4c_rhs`] for every scheme; the unit test
/// `schemes_agree_where_the_z4_constraints_hold` checks that at a generic point.
pub fn z4_sc_rhs(u: &[f64; Z4C_FIELDS], d: &Z4cDerivs, adv: &[f64; Z4C_FIELDS], m: &Z4cMatter, p: &Z4cParams) -> [f64; Z4C_FIELDS] {
    let (s, c) = match p.scheme {
        Scheme::Ccz4 => (0.0, 1.0),
        Scheme::Z4cc => (1.0, 1.0),
        Scheme::Z4c => (1.0, 0.0),
    };
    z4_sc_rhs_with(u, d, adv, m, p, s, c)
}

#[allow(clippy::needless_range_loop)]
fn z4_sc_rhs_with(u: &[f64; Z4C_FIELDS], d: &Z4cDerivs, adv: &[f64; Z4C_FIELDS], m: &Z4cMatter, p: &Z4cParams, s: f64, c: f64) -> [f64; Z4C_FIELDS] {
    use std::f64::consts::PI;
    let chi = u[Z_CHI].max(CHI_FLOOR);
    let mut gt = [0.0; 6];
    let mut at = [0.0; 6];
    gt.copy_from_slice(&u[Z_GT..Z_GT + 6]);
    at.copy_from_slice(&u[Z_AT..Z_AT + 6]);
    let (khat, theta, alpha) = (u[Z_KHAT], u[Z_THETA], u[Z_ALPHA]);
    let ghat = [u[Z_GAM], u[Z_GAM + 1], u[Z_GAM + 2]];
    let beta = [u[Z_BETA], u[Z_BETA + 1], u[Z_BETA + 2]];
    // the paper's K and its gradient
    let kd = khat + 2.0 * (1.0 - s) * theta;
    let dkd: [f64; 3] = std::array::from_fn(|j| d.dkhat[j] + 2.0 * (1.0 - s) * d.dtheta[j]);
    let gi = inverse(&gt);
    let (gm, gim, am) = (full(&gt), full(&gi), full(&at));
    let g = |i: usize, j: usize| gm[3 * i + j];
    let ginv = |i: usize, j: usize| gim[3 * i + j];
    let a = |i: usize, j: usize| am[3 * i + j];
    let dgm = [full(&d.dgt[0]), full(&d.dgt[1]), full(&d.dgt[2])];
    let dg = |k: usize, i: usize, j: usize| dgm[k][3 * i + j];
    let ddg = |k: usize, l: usize, i: usize, j: usize| d.ddgt[k * 3 + l][sym6(i, j)];
    let (dchi, dal) = (d.dchi, d.dalpha);
    let ddchi = |i: usize, j: usize| d.ddchi[i * 3 + j];
    let ddal = |i: usize, j: usize| d.ddalpha[i * 3 + j];
    // Γ̃_kij = ½(∂_i γ̃_jk + ∂_j γ̃_ik − ∂_k γ̃_ij) (first index lowered), Γ̃^k_ij, Γ̃^i = γ̃^jk Γ̃^i_jk
    let mut cl = [[[0.0; 3]; 3]; 3];
    for k in 0..3 {
        for i in 0..3 {
            for j in 0..3 {
                cl[k][i][j] = 0.5 * (dg(i, j, k) + dg(j, i, k) - dg(k, i, j));
            }
        }
    }
    let mut cu = [[[0.0; 3]; 3]; 3];
    for k in 0..3 {
        for i in 0..3 {
            for j in 0..3 {
                cu[k][i][j] = (0..3).map(|l| ginv(k, l) * cl[l][i][j]).sum();
            }
        }
    }
    let gtd: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| (0..3).map(|k| ginv(j, k) * cu[i][j][k]).sum::<f64>()).sum());
    let zt: [f64; 3] = std::array::from_fn(|i| 0.5 * (ghat[i] - gtd[i]));
    let gq = |q: f64| -> [f64; 3] { std::array::from_fn(|i| q * ghat[i] + (1.0 - q) * gtd[i]) };
    let (ghat_c, ghat_sc) = (gq(c), gq(s * c));
    // R̂_ij = χ R_ij + (Z terms), the paper's eq. for R̂
    let lap_chi_part: f64 = (0..3).map(|k| (0..3).map(|l| ginv(k, l) * (ddchi(k, l) - 1.5 * dchi[k] * dchi[l] / chi)).sum::<f64>()).sum();
    let gc_dchi: f64 = (0..3).map(|k| ghat_c[k] * dchi[k]).sum();
    let mut rhat = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut conf = 0.0;
            for k in 0..3 {
                for l in 0..3 {
                    conf -= 0.5 * ginv(k, l) * ddg(k, l, i, j);
                }
                conf += 0.5 * (g(k, i) * d.dgam[j][k] + g(k, j) * d.dgam[i][k]);
                conf += 0.5 * (cl[i][j][k] + cl[j][i][k]) * ghat_c[k];
            }
            for k in 0..3 {
                for l in 0..3 {
                    let mut t = 0.0;
                    for mm in 0..3 {
                        t += cu[mm][k][i] * cl[mm][l][j] + cu[mm][k][i] * cl[j][mm][l] + cu[mm][k][j] * cl[i][mm][l];
                    }
                    conf += ginv(k, l) * t;
                }
            }
            let chi_part = 0.5
                * (ddchi(i, j) - 0.5 * dchi[i] * dchi[j] / chi + g(i, j) * lap_chi_part
                    - (0..3).map(|k| cu[k][i][j] * dchi[k]).sum::<f64>()
                    - g(i, j) * gc_dchi);
            rhat[i][j] = chi * conf + chi_part;
        }
    }
    let tr_rhat: f64 = (0..3).map(|i| (0..3).map(|j| ginv(i, j) * rhat[i][j]).sum::<f64>()).sum();
    // Ã^k_j, Ã^ij, Ã_ij Ã^ij
    let mut a_mix = [[0.0; 3]; 3];
    let mut a_up = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a_mix[i][j] = (0..3).map(|k| ginv(i, k) * a(k, j)).sum();
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            a_up[i][j] = (0..3).map(|k| a_mix[i][k] * ginv(k, j)).sum();
        }
    }
    let aa: f64 = (0..3).map(|i| (0..3).map(|j| a(i, j) * a_up[i][j]).sum::<f64>()).sum();
    let div_beta = d.dbeta[0][0] + d.dbeta[1][1] + d.dbeta[2][2];
    let (k1, k2) = (p.kappa1, p.kappa2);

    let mut r = [0.0; Z4C_FIELDS];
    r[Z_CHI] = 2.0 / 3.0 * chi * (alpha * (kd + 2.0 * s * theta) - div_beta);
    // Θ
    let zt_term: f64 = (0..3).map(|i| zt[i] * (alpha * dchi[i] - chi * dal[i])).sum();
    let dtheta = alpha
        * (kd * kd / 3.0 - (1.0 - 4.0 / 3.0 * s) * kd * theta - k1 * (2.0 + k2) * theta - 2.0 / 3.0 * s * theta * theta - 0.5 * aa + 0.5 * tr_rhat)
        + zt_term
        - 8.0 * PI * alpha * m.rho;
    // the paper's K
    let damp_k = if s == 0.0 { -3.0 * k1 * (1.0 + k2) } else { k1 * (1.0 - k2) };
    let zt_dchi: f64 = (0..3).map(|i| zt[i] * dchi[i]).sum();
    let mut lap = 0.0;
    for i in 0..3 {
        lap += chi * ghat_sc[i] * dal[i];
        for j in 0..3 {
            lap += ginv(i, j) * (-chi * ddal(i, j) + 0.5 * dchi[i] * dal[j] + alpha * (1.0 - s) * rhat[i][j]);
        }
    }
    let dk = alpha
        * ((1.0 - 2.0 / 3.0 * s) * kd * kd - 2.0 * (1.0 - 5.0 / 3.0 * s) * kd * theta + damp_k * theta + 4.0 / 3.0 * s * theta * theta + s * aa
            + 2.0 * (1.0 - s) * c * zt_dchi)
        + lap
        + 4.0 * PI * alpha * (m.s + m.rho - 4.0 * (1.0 - s) * m.rho);
    r[Z_THETA] = dtheta;
    r[Z_KHAT] = dk - 2.0 * (1.0 - s) * dtheta;
    // γ̃ and Ã
    let mut x = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let zc: f64 = (0..3).map(|k| zt[k] * (g(k, i) * dchi[j] + g(k, j) * dchi[i])).sum();
            x[i][j] = chi * (-ddal(i, j) + (0..3).map(|k| cu[k][i][j] * dal[k]).sum::<f64>()) - 0.5 * (dchi[i] * dal[j] + dchi[j] * dal[i])
                + c * alpha * zc
                + alpha * rhat[i][j]
                - 8.0 * PI * alpha * chi * m.s_ij[sym6(i, j)];
        }
    }
    let x_tr: f64 = (0..3).map(|i| (0..3).map(|j| ginv(i, j) * x[i][j]).sum::<f64>()).sum();
    for (cc, &(i, j)) in SYM6.iter().enumerate() {
        let lie_g: f64 = (0..3).map(|k| g(i, k) * d.dbeta[j][k] + g(j, k) * d.dbeta[i][k]).sum();
        r[Z_GT + cc] = -2.0 * alpha * a(i, j) + lie_g - 2.0 / 3.0 * g(i, j) * div_beta;
        let aak: f64 = (0..3).map(|k| a(i, k) * a_mix[k][j]).sum();
        let lie_a: f64 = (0..3).map(|k| a(i, k) * d.dbeta[j][k] + a(j, k) * d.dbeta[i][k]).sum();
        r[Z_AT + cc] = alpha * (-2.0 * aak + (kd - 2.0 * (1.0 - s) * theta) * a(i, j)) + lie_a - 2.0 / 3.0 * a(i, j) * div_beta
            + (x[i][j] - g(i, j) * x_tr / 3.0);
    }
    // Γ̂
    for i in 0..3 {
        let mut v = 0.0;
        for j in 0..3 {
            for k in 0..3 {
                v += 2.0 * alpha * cu[i][j][k] * a_up[j][k];
                v += ginv(j, k) * d.ddbeta[j * 3 + k][i] + ginv(i, j) * d.ddbeta[j * 3 + k][k] / 3.0;
            }
            v += 2.0 * alpha * (-1.5 * a_up[i][j] * dchi[j] / chi + ginv(i, j) * ((1.0 - 4.0 / 3.0 * s) * d.dtheta[j] - 2.0 / 3.0 * dkd[j]));
            v -= 2.0 * c * theta * ginv(i, j) * dal[j] + 2.0 * a_up[i][j] * dal[j];
            v -= ghat_c[j] * d.dbeta[j][i];
        }
        v -= 2.0 * alpha * c * (2.0 / 3.0 * kd + 4.0 / 3.0 * s * theta + k1) * zt[i];
        v -= (0..3).map(|j| 16.0 * PI * alpha * ginv(i, j) * m.s_i[j]).sum::<f64>();
        v += 2.0 / 3.0 * ghat_c[i] * div_beta;
        r[Z_GAM + i] = v;
    }
    // gauge: as in z4c_rhs (the slicing uses K − 2(1 − s)Θ = K̂ in both cases)
    if p.evolve_lapse {
        r[Z_ALPHA] = if p.harmonic { -alpha * alpha * khat } else { -2.0 * alpha * khat };
    }
    if p.evolve_shift && p.harmonic_shift {
        for i in 0..3 {
            let (mut ga, mut gc) = (0.0, 0.0);
            for j in 0..3 {
                ga += ginv(i, j) * dal[j];
                gc += ginv(i, j) * dchi[j];
            }
            r[Z_BETA + i] = -alpha * chi * ga + alpha * alpha * (chi * ghat[i] + 0.5 * gc);
        }
    } else if p.evolve_shift && p.driver_unit {
        for i in 0..3 {
            r[Z_BETA + i] = ghat[i] - p.eta * beta[i];
        }
    } else if p.evolve_shift {
        for i in 0..3 {
            r[Z_BETA + i] = 0.75 * ghat[i] - p.eta * beta[i];
        }
    }
    for f in 0..Z4C_FIELDS {
        let frozen = (f == Z_ALPHA && !p.evolve_lapse) || (f >= Z_BETA && !p.evolve_shift);
        if !frozen {
            r[f] += adv[f];
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth, non-conformally-flat metric and extrinsic curvature.
    fn metric(x: [f64; 3]) -> ([f64; 6], [f64; 6]) {
        let f = (0.7 * x[0]).sin() * (0.4 * x[1]).cos() + 0.3 * (0.5 * x[2]).sin();
        let g = [1.0 + 0.2 * f, 0.05 * x[0].cos(), 0.03 * f, 1.1 - 0.1 * f, 0.04 * x[1].sin(), 0.9 + 0.15 * f * f];
        let k = [0.1 * f, -0.02, 0.03 * x[2].cos(), 0.05, 0.01 * f, -0.07 * f];
        (g, k)
    }

    /// The Z4c fields of a smooth, generic spacetime point at x (Θ = 0, Γ̂ not yet set).
    fn generic_fields(x: [f64; 3]) -> [f64; Z4C_FIELDS] {
        let (g, k) = metric(x);
        let z = from_adm(&g, &k);
        let mut u = [0.0; Z4C_FIELDS];
        u[Z_CHI] = z.chi;
        u[Z_GT..Z_GT + 6].copy_from_slice(&z.gamma_t);
        u[Z_KHAT] = z.k_hat;
        u[Z_AT..Z_AT + 6].copy_from_slice(&z.a_t);
        u[Z_ALPHA] = 1.0 + 0.1 * (0.6 * x[0] + 0.2 * x[2]).sin();
        u[Z_BETA] = 0.05 * (0.3 * x[1]).cos();
        u[Z_BETA + 1] = 0.02 * x[0] * x[2];
        u[Z_BETA + 2] = -0.03 * (0.5 * x[0]).sin();
        u
    }

    /// At a point where the Z4 constraints hold (Θ = 0, Γ̂^i = γ̃^jk Γ̃^i_jk), CCZ4, Z4cc and the
    /// paper's Z4c (the general (s, c) right-hand side) all equal our Z4c right-hand side: every
    /// geometric term, including the independently written Ricci tensor, agrees. Derivatives are
    /// central differences of a smooth field, so identities such as ∂ det γ̃ = 0 hold to ~1e-8.
    #[test]
    fn schemes_agree_where_the_z4_constraints_hold() {
        let x0 = [0.3, -0.2, 0.5];
        let (h1, h2) = (1e-4, 1e-3);
        let at = |dx: [f64; 3]| generic_fields([x0[0] + dx[0], x0[1] + dx[1], x0[2] + dx[2]]);
        let e = |k: usize, s: f64| -> [f64; 3] { std::array::from_fn(|i| if i == k { s } else { 0.0 }) };
        let add = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] { std::array::from_fn(|i| a[i] + b[i]) };
        let d1 = |f: usize, k: usize| (at(e(k, h1))[f] - at(e(k, -h1))[f]) / (2.0 * h1);
        let d2 = |f: usize, k: usize, l: usize| {
            if k == l {
                (at(e(k, h2))[f] - 2.0 * at([0.0; 3])[f] + at(e(k, -h2))[f]) / (h2 * h2)
            } else {
                (at(add(e(k, h2), e(l, h2)))[f] - at(add(e(k, h2), e(l, -h2)))[f] - at(add(e(k, -h2), e(l, h2)))[f] + at(add(e(k, -h2), e(l, -h2)))[f]) / (4.0 * h2 * h2)
            }
        };
        let mut u = at([0.0; 3]);
        let mut d = Z4cDerivs::default();
        for k in 0..3 {
            d.dchi[k] = d1(Z_CHI, k);
            d.dkhat[k] = d1(Z_KHAT, k);
            d.dalpha[k] = d1(Z_ALPHA, k);
            for c in 0..6 {
                d.dgt[k][c] = d1(Z_GT + c, k);
            }
            for i in 0..3 {
                d.dbeta[k][i] = d1(Z_BETA + i, k);
            }
            for l in 0..3 {
                d.ddchi[k * 3 + l] = d2(Z_CHI, k, l);
                d.ddalpha[k * 3 + l] = d2(Z_ALPHA, k, l);
                for c in 0..6 {
                    d.ddgt[k * 3 + l][c] = d2(Z_GT + c, k, l);
                }
                for i in 0..3 {
                    d.ddbeta[k * 3 + l][i] = d2(Z_BETA + i, k, l);
                }
            }
        }
        // Γ̂ = Γ̃ = γ̃^jk Γ̃^i_jk at x0, and its gradient from the same formula at neighbouring points
        let gtd = |dx: [f64; 3]| -> [f64; 3] {
            let uu = at(dx);
            let mut gt = [0.0; 6];
            gt.copy_from_slice(&uu[Z_GT..Z_GT + 6]);
            let gi = inverse(&gt);
            let dgt: [[f64; 6]; 3] = std::array::from_fn(|k| std::array::from_fn(|c| (at(add(dx, e(k, h1)))[Z_GT + c] - at(add(dx, e(k, -h1)))[Z_GT + c]) / (2.0 * h1)));
            std::array::from_fn(|i| {
                let mut v = 0.0;
                for j in 0..3 {
                    for k in 0..3 {
                        for l in 0..3 {
                            v += gi[sym6(j, k)] * gi[sym6(i, l)] * 0.5 * (dgt[j][sym6(l, k)] + dgt[k][sym6(l, j)] - dgt[l][sym6(j, k)]);
                        }
                    }
                }
                v
            })
        };
        let g0 = gtd([0.0; 3]);
        u[Z_GAM..Z_GAM + 3].copy_from_slice(&g0);
        for k in 0..3 {
            let (gp, gm) = (gtd(e(k, h2)), gtd(e(k, -h2)));
            for i in 0..3 {
                d.dgam[k][i] = (gp[i] - gm[i]) / (2.0 * h2);
            }
        }
        let adv = [0.0; Z4C_FIELDS];
        let vacuum = Z4cMatter::default();
        let fluid = Z4cMatter { rho: 0.03, s_i: [0.004, -0.002, 0.001], s_ij: [0.01, 0.001, -0.002, 0.012, 0.0005, 0.009], s: 0.031 };
        for (m, base) in [
            (vacuum, Z4cParams::default()),
            (vacuum, Z4cParams { harmonic: true, harmonic_shift: true, kappa1: 0.3, kappa2: 0.1, ..Z4cParams::default() }),
            (fluid, Z4cParams::default()),
            (fluid, Z4cParams { harmonic: true, kappa1: 0.3, kappa2: 0.1, ..Z4cParams::default() }),
        ] {
            let reference = z4c_rhs(&u, &d, &adv, &m, &base);
            let scale = reference.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            for (name, scheme) in [("CCZ4", Scheme::Ccz4), ("Z4cc", Scheme::Z4cc)] {
                let r = z4c_rhs(&u, &d, &adv, &m, &Z4cParams { scheme, ..base });
                let diff = r.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                println!("{name} vs Z4c where the Z4 constraints hold (ρ = {}): max |Δ| = {diff:.2e} (scale {scale:.2e})", m.rho);
                assert!(diff < 1e-6 * scale, "{name}: {diff:e} (scale {scale:e}); field-wise {:?}", r.iter().zip(&reference).map(|(a, b)| a - b).collect::<Vec<_>>());
            }
            let r = z4_sc_rhs_with(&u, &d, &adv, &m, &base, 1.0, 0.0);
            let diff = r.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(diff < 1e-6 * scale, "(s, c) = (1, 0): {diff:e}");
            // away from the constraints the schemes must differ (the constraint terms are active)
            let mut v = u;
            v[Z_THETA] = 0.05;
            v[Z_GAM] += 0.01;
            let (z, cc) = (z4c_rhs(&v, &d, &adv, &m, &base), z4c_rhs(&v, &d, &adv, &m, &Z4cParams { scheme: Scheme::Ccz4, ..base }));
            assert!(z.iter().zip(&cc).any(|(a, b)| (a - b).abs() > 1e-6), "CCZ4 terms inactive");
        }
    }

    /// Constraint damping against the damped Z4 equations (Gundlach et al. 2005): flat space at rest
    /// (frozen gauge) with a small constant Θ and Z_i is a solution of the Z4 system whose linear
    /// evolution is ∂_t Θ = −κ₁(2 + κ₂)Θ, ∂_t Z_i = −κ₁ Z_i (so ∂_t Γ̂^i = −2κ₁ Z̃^i) and
    /// ∂_t K = −3κ₁(1 + κ₂)Θ. CCZ4 and Z4cc must give exactly these rates.
    #[test]
    fn ccz4_damps_the_z4_constraints_at_the_z4_rates() {
        let (th, z) = (1e-6, [2e-6, -1e-6, 3e-6]);
        let (k1, k2) = (0.7, 0.3);
        let d = Z4cDerivs::default();
        let adv = [0.0; Z4C_FIELDS];
        let m = Z4cMatter::default();
        for scheme in [Scheme::Ccz4, Scheme::Z4cc] {
            let p = Z4cParams { kappa1: k1, kappa2: k2, evolve_lapse: false, evolve_shift: false, scheme, ..Z4cParams::default() };
            let mut u = [0.0; Z4C_FIELDS];
            u[Z_CHI] = 1.0;
            u[Z_GT..Z_GT + 6].copy_from_slice(&[1.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
            u[Z_ALPHA] = 1.0;
            u[Z_THETA] = th;
            u[Z_KHAT] = -2.0 * th; // K = K̂ + 2Θ = 0: the slice is flat and at rest
            for i in 0..3 {
                u[Z_GAM + i] = 2.0 * z[i]; // Γ̂ = Γ̃ + 2Z̃ with Γ̃ = 0
            }
            let r = z4c_rhs(&u, &d, &adv, &m, &p);
            let dk = r[Z_KHAT] + 2.0 * r[Z_THETA];
            // linear in the perturbation: compare up to its square
            let tol = 1e-11;
            assert!((r[Z_THETA] + k1 * (2.0 + k2) * th).abs() < tol, "{scheme:?}: dΘ = {:e}", r[Z_THETA]);
            assert!((dk + 3.0 * k1 * (1.0 + k2) * th).abs() < tol, "{scheme:?}: dK = {dk:e}");
            for i in 0..3 {
                assert!((r[Z_GAM + i] + 2.0 * k1 * z[i]).abs() < tol, "{scheme:?}: dΓ̂ = {:e}", r[Z_GAM + i]);
            }
            assert!(r[Z_CHI].abs() < tol && r[Z_GT..Z_GT + 6].iter().chain(&r[Z_AT..Z_AT + 6]).all(|v| v.abs() < tol));
            println!("{scheme:?}: dΘ/Θ = {:.6}, dK/Θ = {:.6}, dZ/Z = {:.6} (Z4: {:.6}, {:.6}, {:.6})",
                r[Z_THETA] / th, dk / th, r[Z_GAM] / (2.0 * z[0]), -k1 * (2.0 + k2), -3.0 * k1 * (1.0 + k2), -k1);
        }
    }

    #[test]
    fn round_trip_is_exact_and_invariants_hold() {
        for x in [[0.1, 0.2, 0.3], [-1.0, 0.5, 2.0], [0.7, -0.4, -0.9]] {
            let (g, k) = metric(x);
            let z = from_adm(&g, &k);
            assert!((det(&z.gamma_t) - 1.0).abs() < 1e-13, "det γ̃ = {}", det(&z.gamma_t));
            let gi = inverse(&z.gamma_t);
            let tr: f64 = (0..3).map(|i| (0..3).map(|j| gi[sym6(i, j)] * z.a_t[sym6(i, j)]).sum::<f64>()).sum();
            assert!(tr.abs() < 1e-14, "tr Ã = {tr}");
            let (g2, k2) = to_adm(&z);
            for c in 0..6 {
                assert!((g2[c] - g[c]).abs() < 1e-14 && (k2[c] - k[c]).abs() < 1e-14);
            }
            // With Θ ≠ 0 the round trip still recovers K (K = K̂ + 2Θ).
            let mut zt = z;
            zt.theta = 0.3;
            zt.k_hat -= 0.6;
            let (_, k3) = to_adm(&zt);
            for c in 0..6 {
                assert!((k3[c] - k[c]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn inverse_and_pack_helpers() {
        let (g, _) = metric([0.3, -0.2, 0.8]);
        let gi = inverse(&g);
        let (a, b) = (full(&g), full(&gi));
        for i in 0..3 {
            for j in 0..3 {
                let s: f64 = (0..3).map(|k| a[i * 3 + k] * b[k * 3 + j]).sum();
                assert!((s - if i == j { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
        assert_eq!(pack(&full(&g)), g);
    }

    /// Γ̃^i = −∂_j γ̃^ij on the grid converges at 4th order to the reference
    /// computed from the analytic metric with a tiny central-difference step.
    #[test]
    fn conformal_connection_converges() {
        let gt_at = |x: [f64; 3]| {
            let (g, k) = metric(x);
            from_adm(&g, &k).gamma_t
        };
        let reference = |x: [f64; 3]| {
            let e = 1e-4;
            let mut g = [0.0; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let mut xp = x;
                    let mut xm = x;
                    xp[j] += e;
                    xm[j] -= e;
                    g[i] -= (inverse(&gt_at(xp))[sym6(i, j)] - inverse(&gt_at(xm))[sym6(i, j)]) / (2.0 * e);
                }
            }
            g
        };
        let error = |n: usize| {
            let h = 4.0 / (n - 1) as f64;
            let c = |i: usize| (i as f64 - 0.5 * (n as f64 - 1.0)) * h;
            let mut grid = Vec::with_capacity(n * n * n);
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        grid.push(gt_at([c(ix), c(iy), c(iz)]));
                    }
                }
            }
            let gam = conformal_connection(&grid, n, h);
            let mid = (n - 1) / 2;
            let mut e: f64 = 0.0;
            for (ix, iy, iz) in [(mid, mid, mid), (mid + 2, mid - 3, mid + 1), (3, mid, n - 4)] {
                let r = reference([c(ix), c(iy), c(iz)]);
                let g = gam[(ix * n + iy) * n + iz];
                for i in 0..3 {
                    e = e.max((g[i] - r[i]).abs());
                }
            }
            e
        };
        let (e1, e2) = (error(17), error(33));
        let order = (e1 / e2).log2();
        println!("Γ̃: {e1:.2e} → {e2:.2e}, order {order:.2}");
        assert!(order > 3.5, "order {order:.2}");
    }

    /// The upwind stencil is exact for quartics, converges at 4th order for
    /// both signs of β, and leans the right way (uses u₃ for β > 0 only).
    #[test]
    fn upwind_stencil() {
        let quartic = |x: f64| 1.0 + 2.0 * x - x * x + 0.5 * x.powi(3) - 0.25 * x.powi(4);
        let dq = |x: f64| 2.0 - 2.0 * x + 1.5 * x * x - x.powi(3);
        let (x0, h) = (0.3, 0.1);
        for beta in [0.7, -1.3] {
            let v = advect_upwind4(|k| quartic(x0 + k as f64 * h), beta, h);
            assert!((v - beta * dq(x0)).abs() < 1e-12, "not exact for quartic (β = {beta})");
        }
        let f = |x: f64| (1.3 * x).sin();
        for beta in [1.0, -1.0] {
            let err = |h: f64| (advect_upwind4(|k| f(x0 + k as f64 * h), beta, h) - beta * 1.3 * (1.3 * x0).cos()).abs();
            let order = (err(0.1) / err(0.05)).log2();
            assert!(order > 3.8, "β = {beta}: order {order:.2}");
        }
        // Direction: perturbing u(3) affects β > 0 only; u(−3) affects β < 0 only.
        let spike = |at: isize| move |k: isize| if k == at { 1.0 } else { 0.0 };
        assert!(advect_upwind4(spike(3), 1.0, 1.0) != 0.0 && advect_upwind4(spike(3), -1.0, 1.0) == 0.0);
        assert!(advect_upwind4(spike(-3), -1.0, 1.0) != 0.0 && advect_upwind4(spike(-3), 1.0, 1.0) == 0.0);
    }

    /// The conformal Ricci tensor equals the Ricci tensor of the full metric
    /// γ = γ̃/χ, computed independently from its Christoffel symbols. All
    /// derivatives are central differences of the analytic fields (step e for
    /// first derivatives, nested for second), accurate to ~1e-7.
    #[test]
    fn conformal_ricci_matches_direct_ricci() {
        let e = 1e-3;
        let gamma = |x: [f64; 3]| metric(x).0;
        let z = |x: [f64; 3]| from_adm(&gamma(x), &metric(x).1);
        let shift = |x: [f64; 3], k: usize, d: f64| {
            let mut y = x;
            y[k] += d;
            y
        };
        // ∂_k of a vector-valued function, 4th-order central
        let d1 = |f: &dyn Fn([f64; 3]) -> Vec<f64>, x: [f64; 3], k: usize| -> Vec<f64> {
            let (p2, p1, m1, m2) = (f(shift(x, k, 2.0 * e)), f(shift(x, k, e)), f(shift(x, k, -e)), f(shift(x, k, -2.0 * e)));
            (0..p1.len()).map(|c| (-p2[c] + 8.0 * p1[c] - 8.0 * m1[c] + m2[c]) / (12.0 * e)).collect()
        };
        // Direct: Γ^k_ij of γ, then R_ij = ∂_kΓ^k_ij − ∂_jΓ^k_ik + Γ^k_kl Γ^l_ij − Γ^k_jl Γ^l_ik
        let christoffel = |x: [f64; 3]| -> Vec<f64> {
            let g = gamma(x);
            let gi = inverse(&g);
            let dg: Vec<Vec<f64>> = (0..3).map(|k| d1(&|y| gamma(y).to_vec(), x, k)).collect();
            let mut out = vec![0.0; 27];
            for k in 0..3 {
                for i in 0..3 {
                    for j in 0..3 {
                        let mut s = 0.0;
                        for l in 0..3 {
                            s += gi[sym6(k, l)] * (dg[i][sym6(l, j)] + dg[j][sym6(l, i)] - dg[l][sym6(i, j)]);
                        }
                        out[k * 9 + i * 3 + j] = 0.5 * s;
                    }
                }
            }
            out
        };
        for x in [[0.2, -0.3, 0.5], [1.1, 0.4, -0.7]] {
            let ch = christoffel(x);
            let dch: Vec<Vec<f64>> = (0..3).map(|k| d1(&christoffel, x, k)).collect();
            let c = |k: usize, i: usize, j: usize| ch[k * 9 + i * 3 + j];
            let mut direct = [0.0; 6];
            for (n, &(i, j)) in SYM6.iter().enumerate() {
                let mut r = 0.0;
                for k in 0..3 {
                    r += dch[k][k * 9 + i * 3 + j] - dch[j][k * 9 + i * 3 + k];
                    for l in 0..3 {
                        r += c(k, k, l) * c(l, i, j) - c(k, j, l) * c(l, i, k);
                    }
                }
                direct[n] = r;
            }
            // Conformal: derivatives of χ, γ̃, Γ̃ (Γ̃^i = −∂_j γ̃^ij, so the
            // constraint holds exactly).
            let chi_f = |y: [f64; 3]| vec![z(y).chi];
            let gt_f = |y: [f64; 3]| z(y).gamma_t.to_vec();
            let gam_f = |y: [f64; 3]| -> Vec<f64> {
                let mut g = vec![0.0; 3];
                for j in 0..3 {
                    let dinv = d1(&|w| inverse(&z(w).gamma_t).to_vec(), y, j);
                    for i in 0..3 {
                        g[i] -= dinv[sym6(i, j)];
                    }
                }
                g
            };
            let zc = z(x);
            let dchi_v: Vec<f64> = (0..3).map(|k| d1(&chi_f, x, k)[0]).collect();
            let mut ddchi = [0.0; 9];
            for k in 0..3 {
                for l in 0..3 {
                    ddchi[k * 3 + l] = d1(&|y| vec![d1(&chi_f, y, l)[0]], x, k)[0];
                }
            }
            let mut dgt = [[0.0; 6]; 3];
            let mut ddgt = [[0.0; 6]; 9];
            for k in 0..3 {
                let v = d1(&gt_f, x, k);
                dgt[k].copy_from_slice(&v);
                for l in 0..3 {
                    let w = d1(&|y| d1(&gt_f, y, l), x, k);
                    ddgt[k * 3 + l].copy_from_slice(&w);
                }
            }
            let gam_v = gam_f(x);
            let gam = [gam_v[0], gam_v[1], gam_v[2]];
            let mut dgam = [[0.0; 3]; 3];
            for j in 0..3 {
                let v = d1(&gam_f, x, j);
                dgam[j] = [v[0], v[1], v[2]];
            }
            let dchi = [dchi_v[0], dchi_v[1], dchi_v[2]];
            let conformal = ricci_conformal(zc.chi, &dchi, &ddchi, &zc.gamma_t, &dgt, &ddgt, &gam, &dgam);
            let scale = direct.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for c in 0..6 {
                println!("R[{c}]: direct {:+.9} conformal {:+.9}", direct[c], conformal[c]);
                assert!((direct[c] - conformal[c]).abs() < 1e-6 * scale.max(1.0), "component {c}");
            }
        }
    }

    /// Smooth lapse and shift for the consistency test.
    fn gauge(x: [f64; 3]) -> (f64, [f64; 3]) {
        (1.0 + 0.1 * (0.6 * x[0]).cos() * (0.3 * x[2]).sin(), [0.05 * x[1].sin(), -0.04 * (0.5 * x[0]).cos(), 0.03 * (0.7 * x[2] + x[1]).sin()])
    }

    /// Exact identity check of [`z4c_rhs`] against ADM at an instant where
    /// Θ = 0 and Γ̃^i = Γ̃^i_d (Z = 0), with κ₁ = 0, frozen gauge rates
    /// ignored, vacuum. The test fields violate the constraints, so every
    /// term is exercised:
    /// - χ̇, γ̃̇_ij, Ã̇_ij equal the chain-rule ADM rates;
    /// - K̂̇ + 2Θ̇ equals K̇ = γ^ij K̇_ij − K^ij γ̇_ij;
    /// - Θ̇ = ½ α H with H = R + K² − K_ij K^ij;
    /// - Γ̃̇^i = −∂_j(γ̃̇^ij) + 2α γ̃^ij M_j, M_j = D_k K^k_j − ∂_j K.
    #[test]
    fn z4c_rhs_consistent_with_adm() {
        let e = 1e-3;
        let shift = |x: [f64; 3], k: usize, dd: f64| {
            let mut y = x;
            y[k] += dd;
            y
        };
        let d1 = |f: &dyn Fn([f64; 3]) -> Vec<f64>, x: [f64; 3], k: usize| -> Vec<f64> {
            let (p2, p1, m1, m2) = (f(shift(x, k, 2.0 * e)), f(shift(x, k, e)), f(shift(x, k, -e)), f(shift(x, k, -2.0 * e)));
            (0..p1.len()).map(|c| (-p2[c] + 8.0 * p1[c] - 8.0 * m1[c] + m2[c]) / (12.0 * e)).collect()
        };
        let gamma = |x: [f64; 3]| metric(x).0;
        let kij = |x: [f64; 3]| metric(x).1;

        // ---------- ADM side ----------
        let christoffel = |x: [f64; 3]| -> Vec<f64> {
            let gi = inverse(&gamma(x));
            let dg: Vec<Vec<f64>> = (0..3).map(|k| d1(&|y| gamma(y).to_vec(), x, k)).collect();
            let mut out = vec![0.0; 27];
            for k in 0..3 {
                for i in 0..3 {
                    for j in 0..3 {
                        out[k * 9 + i * 3 + j] =
                            0.5 * (0..3).map(|l| gi[sym6(k, l)] * (dg[i][sym6(l, j)] + dg[j][sym6(l, i)] - dg[l][sym6(i, j)])).sum::<f64>();
                    }
                }
            }
            out
        };
        // ADM rates (γ̇, K̇) at x, vacuum, frozen gauge
        let adm_rates = |x: [f64; 3]| -> ([f64; 6], [f64; 6]) {
            let (g, k) = (gamma(x), kij(x));
            let gi = inverse(&g);
            let (alpha, beta) = gauge(x);
            let ch = christoffel(x);
            let dch: Vec<Vec<f64>> = (0..3).map(|kk| d1(&christoffel, x, kk)).collect();
            let c = |a: usize, i: usize, j: usize| ch[a * 9 + i * 3 + j];
            let dg: Vec<Vec<f64>> = (0..3).map(|kk| d1(&|y| gamma(y).to_vec(), x, kk)).collect();
            let dk: Vec<Vec<f64>> = (0..3).map(|kk| d1(&|y| kij(y).to_vec(), x, kk)).collect();
            let dal: Vec<f64> = (0..3).map(|kk| d1(&|y| vec![gauge(y).0], x, kk)[0]).collect();
            let mut ddal = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    ddal[i][j] = d1(&|y| vec![d1(&|w| vec![gauge(w).0], y, j)[0]], x, i)[0];
                }
            }
            let db: Vec<Vec<f64>> = (0..3).map(|kk| d1(&|y| gauge(y).1.to_vec(), x, kk)).collect(); // db[j][i] = ∂_j β^i
            let ktr: f64 = (0..3).map(|i| (0..3).map(|j| gi[sym6(i, j)] * k[sym6(i, j)]).sum::<f64>()).sum();
            let mut kmix = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    kmix[a][b] = (0..3).map(|l| gi[sym6(a, l)] * k[sym6(l, b)]).sum();
                }
            }
            let mut gdot = [0.0; 6];
            let mut kdot = [0.0; 6];
            for (n, &(i, j)) in SYM6.iter().enumerate() {
                let adv_g: f64 = (0..3).map(|l| beta[l] * dg[l][n]).sum();
                let adv_k: f64 = (0..3).map(|l| beta[l] * dk[l][n]).sum();
                let lie_g: f64 = (0..3).map(|l| g[sym6(i, l)] * db[j][l] + g[sym6(j, l)] * db[i][l]).sum();
                let lie_k: f64 = (0..3).map(|l| k[sym6(i, l)] * db[j][l] + k[sym6(l, j)] * db[i][l]).sum();
                gdot[n] = -2.0 * alpha * k[n] + adv_g + lie_g;
                let mut ric = 0.0;
                for a in 0..3 {
                    ric += dch[a][a * 9 + i * 3 + j] - dch[j][a * 9 + i * 3 + a];
                    for l in 0..3 {
                        ric += c(a, a, l) * c(l, i, j) - c(a, j, l) * c(l, i, a);
                    }
                }
                let dd = ddal[i][j] - (0..3).map(|a| c(a, i, j) * dal[a]).sum::<f64>();
                let kk: f64 = (0..3).map(|a| k[sym6(i, a)] * kmix[a][j]).sum();
                kdot[n] = -dd + alpha * (ric + ktr * k[n] - 2.0 * kk) + adv_k + lie_k;
            }
            (gdot, kdot)
        };

        // Chain rule: ADM rates → Z4c rates of (χ, γ̃, K, Ã)
        let z4c_from_adm_rates = |x: [f64; 3]| -> (f64, [f64; 6], f64, [f64; 6]) {
            let (g, k) = (gamma(x), kij(x));
            let gi = inverse(&g);
            let (gdot, kdot) = adm_rates(x);
            let z = from_adm(&g, &k);
            let tr = |a: &[f64; 6], b: &[f64; 6]| -> f64 { (0..3).map(|i| (0..3).map(|j| a[sym6(i, j)] * b[sym6(i, j)]).sum::<f64>()).sum() };
            let chidot = -z.chi / 3.0 * tr(&gi, &gdot);
            let mut kup = [0.0; 6];
            for (n, &(i, j)) in SYM6.iter().enumerate() {
                kup[n] = (0..3).map(|a| (0..3).map(|b| gi[sym6(i, a)] * k[sym6(a, b)] * gi[sym6(b, j)]).sum::<f64>()).sum();
            }
            let ktr = tr(&gi, &k);
            let ktrdot = tr(&gi, &kdot) - tr(&kup, &gdot);
            let mut gtdot = [0.0; 6];
            let mut atdot = [0.0; 6];
            for n in 0..6 {
                gtdot[n] = chidot * g[n] + z.chi * gdot[n];
                atdot[n] = chidot * (k[n] - g[n] * ktr / 3.0) + z.chi * (kdot[n] - gdot[n] * ktr / 3.0 - g[n] * ktrdot / 3.0);
            }
            (chidot, gtdot, ktrdot, atdot)
        };

        // ---------- Z4c side ----------
        let zfields = |x: [f64; 3]| -> Vec<f64> {
            let z = from_adm(&gamma(x), &kij(x));
            let (alpha, beta) = gauge(x);
            let mut u = vec![0.0; Z4C_FIELDS];
            u[Z_CHI] = z.chi;
            u[Z_GT..Z_GT + 6].copy_from_slice(&z.gamma_t);
            u[Z_KHAT] = z.k_hat;
            u[Z_AT..Z_AT + 6].copy_from_slice(&z.a_t);
            u[Z_THETA] = 0.0;
            // Γ̃^i = −∂_j γ̃^ij (constraint satisfied)
            for j in 0..3 {
                let dinv = d1(&|w| inverse(&from_adm(&gamma(w), &kij(w)).gamma_t).to_vec(), x, j);
                for i in 0..3 {
                    u[Z_GAM + i] -= dinv[sym6(i, j)];
                }
            }
            u[Z_ALPHA] = alpha;
            u[Z_BETA..Z_BETA + 3].copy_from_slice(&beta);
            u
        };
        let x = [0.4, -0.2, 0.6];
        let uv = zfields(x);
        let mut u = [0.0; Z4C_FIELDS];
        u.copy_from_slice(&uv);
        let du: Vec<Vec<f64>> = (0..3).map(|k| d1(&zfields, x, k)).collect(); // du[k][f] = ∂_k u_f
        let mut ddu = vec![vec![0.0; Z4C_FIELDS]; 9];
        for k in 0..3 {
            for l in 0..3 {
                ddu[k * 3 + l] = d1(&|y| d1(&zfields, y, l), x, k);
            }
        }
        let mut dv = Z4cDerivs::default();
        for k in 0..3 {
            dv.dchi[k] = du[k][Z_CHI];
            dv.dkhat[k] = du[k][Z_KHAT];
            dv.dtheta[k] = du[k][Z_THETA];
            dv.dalpha[k] = du[k][Z_ALPHA];
            for c in 0..6 {
                dv.dgt[k][c] = du[k][Z_GT + c];
            }
            for i in 0..3 {
                dv.dgam[k][i] = du[k][Z_GAM + i];
                dv.dbeta[k][i] = du[k][Z_BETA + i];
            }
            for l in 0..3 {
                dv.ddchi[k * 3 + l] = ddu[k * 3 + l][Z_CHI];
                dv.ddalpha[k * 3 + l] = ddu[k * 3 + l][Z_ALPHA];
                for c in 0..6 {
                    dv.ddgt[k * 3 + l][c] = ddu[k * 3 + l][Z_GT + c];
                }
                for i in 0..3 {
                    dv.ddbeta[k * 3 + l][i] = ddu[k * 3 + l][Z_BETA + i];
                }
            }
        }
        let mut adv = [0.0; Z4C_FIELDS];
        for f in 0..Z4C_FIELDS {
            adv[f] = (0..3).map(|k| u[Z_BETA + k] * du[k][f]).sum();
        }
        let params = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: false, harmonic: false, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
        let rz = z4c_rhs(&u, &dv, &adv, &Z4cMatter::default(), &params);

        let (chidot, gtdot, ktrdot, atdot) = z4c_from_adm_rates(x);
        let close = |a: f64, b: f64, what: &str| {
            println!("{what}: Z4c {a:+.9}  ADM {b:+.9}");
            assert!((a - b).abs() < 1e-6 * (1.0 + b.abs()), "{what}");
        };
        close(rz[Z_CHI], chidot, "χ̇");
        for c in 0..6 {
            close(rz[Z_GT + c], gtdot[c], "γ̃̇");
            close(rz[Z_AT + c], atdot[c], "Ã̇");
        }
        close(rz[Z_KHAT] + 2.0 * rz[Z_THETA], ktrdot, "K̂̇ + 2Θ̇");

        // Θ̇ = ½ α H
        let (g, k) = (gamma(x), kij(x));
        let gi = inverse(&g);
        let ch = christoffel(x);
        let dch: Vec<Vec<f64>> = (0..3).map(|kk| d1(&christoffel, x, kk)).collect();
        let c = |a: usize, i: usize, j: usize| ch[a * 9 + i * 3 + j];
        let mut rs = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                let mut ric = 0.0;
                for a in 0..3 {
                    ric += dch[a][a * 9 + i * 3 + j] - dch[j][a * 9 + i * 3 + a];
                    for l in 0..3 {
                        ric += c(a, a, l) * c(l, i, j) - c(a, j, l) * c(l, i, a);
                    }
                }
                rs += gi[sym6(i, j)] * ric;
            }
        }
        let ktr: f64 = (0..3).map(|i| (0..3).map(|j| gi[sym6(i, j)] * k[sym6(i, j)]).sum::<f64>()).sum();
        let kk: f64 = (0..3)
            .map(|i| (0..3).map(|j| (0..3).map(|a| (0..3).map(|b| gi[sym6(i, a)] * gi[sym6(j, b)] * k[sym6(a, b)] * k[sym6(i, j)]).sum::<f64>()).sum::<f64>()).sum::<f64>())
            .sum();
        let alpha = gauge(x).0;
        close(rz[Z_THETA], 0.5 * alpha * (rs + ktr * ktr - kk), "Θ̇ = αH/2");

        // Γ̃̇^i = −∂_j(γ̃̇^ij) + 2α γ̃^ij M_j
        let gt_up_dot = |y: [f64; 3]| -> Vec<f64> {
            let gti = inverse(&from_adm(&gamma(y), &kij(y)).gamma_t);
            let (_, gtd, _, _) = z4c_from_adm_rates(y);
            let mut out = vec![0.0; 6];
            for (n, &(i, j)) in SYM6.iter().enumerate() {
                out[n] = -(0..3).map(|a| (0..3).map(|b| gti[sym6(i, a)] * gtd[sym6(a, b)] * gti[sym6(b, j)]).sum::<f64>()).sum::<f64>();
            }
            out
        };
        let dgud: Vec<Vec<f64>> = (0..3).map(|j| d1(&gt_up_dot, x, j)).collect();
        // M_j = ∂_k K^k_j + Γ^k_kl K^l_j − Γ^l_kj K^k_l − ∂_j K
        let kmix_f = |y: [f64; 3]| -> Vec<f64> {
            let (gg, kk2) = (gamma(y), kij(y));
            let gii = inverse(&gg);
            (0..9).map(|n| { let (a, b) = (n / 3, n % 3); (0..3).map(|l| gii[sym6(a, l)] * kk2[sym6(l, b)]).sum::<f64>() }).collect()
        };
        let km = kmix_f(x);
        let dkm: Vec<Vec<f64>> = (0..3).map(|kk2| d1(&kmix_f, x, kk2)).collect();
        let dktr: Vec<f64> = (0..3).map(|j| dkm[j][0] + dkm[j][4] + dkm[j][8]).collect();
        let mut mom = [0.0; 3];
        for j in 0..3 {
            let mut v = 0.0;
            for a in 0..3 {
                v += dkm[a][a * 3 + j];
                for l in 0..3 {
                    v += c(a, a, l) * km[l * 3 + j] - c(l, a, j) * km[a * 3 + l];
                }
            }
            mom[j] = v - dktr[j];
        }
        let gti = inverse(&from_adm(&g, &k).gamma_t);
        for i in 0..3 {
            let div: f64 = (0..3).map(|j| dgud[j][sym6(i, j)]).sum();
            let expected = -div + 2.0 * alpha * (0..3).map(|j| gti[sym6(i, j)] * mom[j]).sum::<f64>();
            close(rz[Z_GAM + i], expected, "Γ̃̇");
        }
    }
}
