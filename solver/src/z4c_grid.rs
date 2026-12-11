//! Z4c on the grid (research plan, M5b).
//!
//! 22 fields per point (layout of [`crate::z4c`]: χ, γ̃, K̂, Ã, Θ, Γ̃, α, β),
//! 4th-order central derivatives, 4th-order upwind advection along β,
//! 6th-order Kreiss–Oliger dissipation, classical RK4. Two boundary modes:
//! periodic (for the standard test problems) or a 3-cell Sommerfeld band
//! (χ, γ̃ → flat values, α → 1 at speed √2, everything else → 0).

use crate::boundary::{coord, sommerfeld_rhs, sommerfeld_rhs_newrad, RadiativeField};
use crate::z4c::{
    advect_upwind4, from_adm, inverse, sym6, z4c_rhs, Z4cDerivs, Z4cMatter, Z4cParams, Z4C_FIELDS, Z_ALPHA, Z_BETA,
    Z_AT, Z_CHI, Z_GAM, Z_GT, Z_KHAT, Z_THETA,
};
use rayon::prelude::*;

const BAND: usize = 3;
const F: usize = Z4C_FIELDS;

/// Constraint norms over a whole periodic grid ([`Z4cGrid::periodic_constraints`]).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PeriodicConstraints {
    pub hamiltonian_linf: f64,
    pub hamiltonian_l2: f64,
    pub momentum_linf: f64,
    pub momentum_l2: f64,
}

/// Constraint violation inside a sphere ([`Z4cGrid::constraints`]).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ConstraintReport {
    /// RMS of the Hamiltonian constraint H.
    pub hamiltonian_rms: f64,
    /// RMS of |M| = √(γ^ij M_i M_j).
    pub momentum_rms: f64,
    /// (1/8π)∫√γ φ^i M_i d³x with φ = ∂_φ: the residual of J_K = L_z + S_V + residual.
    pub phi_momentum: f64,
    /// Grid points used.
    pub points: usize,
}

/// Boundary treatment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Z4cBoundary {
    Periodic,
    Sommerfeld,
}

/// Offset of the electric field E^i when the grid carries Maxwell fields
/// (B^i follows at +3).
pub const Z_E: usize = Z4C_FIELDS;
pub const Z_B: usize = Z4C_FIELDS + 3;

/// n³ grid of Z4c fields, optionally with the electromagnetic field
/// (Einstein–Maxwell: 28 fields per point).
#[derive(Clone)]
pub struct Z4cGrid {
    n: usize,
    /// Points along x, y, z: (n, n, n) except for periodic boxes made by [`Z4cGrid::new_box`].
    dims: [usize; 3],
    h: f64,
    boundary: Z4cBoundary,
    /// Fields per point: 22, or 28 with Maxwell.
    stride: usize,
    data: Vec<f64>,
    /// NewRad correction power for the Sommerfeld band (None: plain condition).
    radpower: Option<f64>,
    /// The boundary band is set from outside (a refined level filled from its parent):
    /// its right-hand side is zero instead of the Sommerfeld condition.
    prescribed: bool,
    /// Matter coupled to gravity; its fields follow the Z4c fields at every point.
    matter: Option<std::sync::Arc<dyn crate::matter::Matter>>,
    /// Stress-energy from outside, one value per point (point index `(ix·ny + iy)·nz + iz`),
    /// added to that of `matter`: for matter evolved by its own scheme, such as the fluid of
    /// the fluid module (feature `unstable-fluids`). None: no extra source (the code path is the one
    /// without it).
    source: Option<std::sync::Arc<Vec<Z4cMatter>>>,
}

impl Z4cGrid {
    pub fn new(n: usize, h: f64, boundary: Z4cBoundary) -> Self {
        assert!(n > 2 * BAND);
        Self { n, dims: [n; 3], h, boundary, stride: F, data: vec![0.0; n * n * n * F], radpower: None, prescribed: false, matter: None, source: None }
    }

    /// A periodic box of `dims` = (nx, ny, nz) points with spacing `h`, for problems that vary
    /// along fewer than three axes, such as the standard "Apples with Apples" tests (a channel
    /// of 50ρ × 3 × 3 points). Evolution, initial data and [`Self::periodic_constraints`] work
    /// on such boxes; the measurements on spheres need a cube and refuse them.
    pub fn new_box(dims: [usize; 3], h: f64) -> Self {
        assert!(dims.iter().all(|&d| d >= 1));
        let npts = dims[0] * dims[1] * dims[2];
        Self { n: dims[0], dims, h, boundary: Z4cBoundary::Periodic, stride: F, data: vec![0.0; npts * F], radpower: None, prescribed: false, matter: None, source: None }
    }

    /// Points along x, y and z.
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// The side length of a cubic grid; panics for a non-cubic box, so that code written for
    /// cubes (spheres, outer boundary, GPU) never silently misreads one.
    fn cube(&self) -> usize {
        assert!(self.dims == [self.n; 3], "this operation needs a cubic grid; the grid is {:?}", self.dims);
        self.n
    }

    /// Einstein–Maxwell grid: the Z4c fields plus E^i, B^i at [`Z_E`], [`Z_B`].
    pub fn new_with_maxwell(n: usize, h: f64, boundary: Z4cBoundary) -> Self {
        Self::new_with_matter(n, h, boundary, std::sync::Arc::new(crate::matter::Maxwell))
    }

    /// Z4c coupled to `matter`, whose fields follow the 22 Z4c fields at every point.
    pub fn new_with_matter(n: usize, h: f64, boundary: Z4cBoundary, matter: std::sync::Arc<dyn crate::matter::Matter>) -> Self {
        assert!(n > 2 * BAND);
        let nm = matter.field_names().len();
        assert!(nm <= crate::matter::MAX_MATTER_FIELDS, "at most {} matter fields", crate::matter::MAX_MATTER_FIELDS);
        let stride = F + nm;
        Self { n, dims: [n; 3], h, boundary, stride, data: vec![0.0; n * n * n * stride], radpower: None, prescribed: false, matter: Some(matter), source: None }
    }

    /// The matter model, if any.
    pub fn matter(&self) -> Option<&dyn crate::matter::Matter> {
        self.matter.as_deref()
    }

    /// Use the NewRad-corrected Sommerfeld condition
    /// ([`crate::boundary::sommerfeld_rhs_newrad`]) with the given fall-off
    /// power; None restores the plain condition.
    pub fn set_radpower(&mut self, power: Option<f64>) {
        self.radpower = power;
    }

    /// Hamiltonian and momentum constraints inside |x| ≤ `radius` (review A6), from the
    /// physical metric and extrinsic curvature by 4th-order differences:
    /// H = R + K² − K_ij K^ij − 16πρ, M_i = D_j K^j_i − D_i K − 8πS_i (ρ, S_i from the
    /// matter, if any). Also (1/8π)∫√γ φ^i M_i d³x, φ = ∂_φ, the residual term of
    /// J_K = L_z + S_V + residual. Points closer than 4 cells to the edge are skipped.
    pub fn constraints(&self, radius: f64) -> ConstraintReport {
        let (n, h) = (self.cube(), self.h);
        let (mut h2, mut m2, mut phim, mut count) = (0.0, 0.0, 0.0, 0usize);
        self.constraint_sweep([4..n - 4, 4..n - 4, 4..n - 4], |x| x[0] * x[0] + x[1] * x[1] + x[2] * x[2] <= radius * radius, |x, ham, mom, mm, sqrtg| {
            h2 += ham * ham;
            m2 += mm;
            phim += sqrtg * (-x[1] * mom[0] + x[0] * mom[1]) * h * h * h / (8.0 * std::f64::consts::PI);
            count += 1;
        });
        let c = count.max(1) as f64;
        ConstraintReport { hamiltonian_rms: (h2 / c).sqrt(), momentum_rms: (m2 / c).sqrt(), phi_momentum: phim, points: count }
    }

    /// [`Self::constraints`] restricted to the shell `r_in` < |x − centre| ≤ `r_out`, e.g. around
    /// a black-hole puncture, where H is infinite by construction.
    pub fn constraints_in_shell(&self, centre: [f64; 3], r_in: f64, r_out: f64) -> ConstraintReport {
        let n = self.cube();
        let (mut h2, mut m2, mut count) = (0.0, 0.0, 0usize);
        self.constraint_sweep([4..n - 4, 4..n - 4, 4..n - 4], |x| {
            let r2 = (x[0] - centre[0]).powi(2) + (x[1] - centre[1]).powi(2) + (x[2] - centre[2]).powi(2);
            r2 > r_in * r_in && r2 <= r_out * r_out
        }, |_, ham, _, mm, _| {
            h2 += ham * ham;
            m2 += mm;
            count += 1;
        });
        let c = count.max(1) as f64;
        ConstraintReport { hamiltonian_rms: (h2 / c).sqrt(), momentum_rms: (m2 / c).sqrt(), phi_momentum: 0.0, points: count }
    }

    /// Hamiltonian and momentum constraints at every point of a periodic grid (a cube or a
    /// box from [`Self::new_box`]), with derivatives wrapping across the identified faces:
    /// the norms the "Apples with Apples" tests report. L2 is the RMS over the points;
    /// |M| = (γ^ij M_i M_j)^½.
    pub fn periodic_constraints(&self) -> PeriodicConstraints {
        assert_eq!(self.boundary, Z4cBoundary::Periodic, "periodic_constraints needs a periodic grid");
        let [nx, ny, nz] = self.dims;
        let (mut hl, mut h2, mut ml, mut m2, mut count) = (0.0f64, 0.0, 0.0f64, 0.0, 0usize);
        self.constraint_sweep([0..nx, 0..ny, 0..nz], |_| true, |_, ham, _, mm, _| {
            hl = hl.max(ham.abs());
            h2 += ham * ham;
            ml = ml.max(mm.sqrt());
            m2 += mm;
            count += 1;
        });
        let c = count.max(1) as f64;
        PeriodicConstraints { hamiltonian_linf: hl, hamiltonian_l2: (h2 / c).sqrt(), momentum_linf: ml, momentum_l2: (m2 / c).sqrt() }
    }

    /// H and M_i at every point of `ranges` whose coordinates pass `keep`, in index order:
    /// `visit(x, H, M_i, γ^ij M_i M_j, √γ)`. Neighbours wrap on a periodic grid.
    fn constraint_sweep(
        &self,
        ranges: [std::ops::Range<usize>; 3],
        keep: impl Fn([f64; 3]) -> bool,
        mut visit: impl FnMut([f64; 3], f64, [f64; 3], f64, f64),
    ) {
        let h = self.h;
        let [nx, ny, nz] = self.dims;
        let periodic = self.boundary == Z4cBoundary::Periodic;
        // physical γ_ij and K_ij everywhere (12 per point)
        let mut gk = vec![0.0; 12 * nx * ny * nz];
        gk.par_chunks_mut(12 * ny * nz).enumerate().for_each(|(ix, slab)| {
            for iy in 0..ny {
                for iz in 0..nz {
                    let (g, _, k, _, _) = self.adm_point(ix, iy, iz);
                    let o = 12 * (iy * nz + iz);
                    slab[o..o + 6].copy_from_slice(&g);
                    slab[o + 6..o + 12].copy_from_slice(&k);
                }
            }
        });
        let wrap = |i: isize, d: usize| if periodic { i.rem_euclid(d as isize) as usize } else { i as usize };
        let at_q = |q: [isize; 3], c: usize| gk[12 * ((wrap(q[0], nx) * ny + wrap(q[1], ny)) * nz + wrap(q[2], nz)) + c];
        let d1 = |ix: usize, iy: usize, iz: usize, a: usize, c: usize| {
            let s = |o: isize| {
                let mut q = [ix as isize, iy as isize, iz as isize];
                q[a] += o;
                at_q(q, c)
            };
            (-s(2) + 8.0 * s(1) - 8.0 * s(-1) + s(-2)) / (12.0 * h)
        };
        let d2 = |ix: usize, iy: usize, iz: usize, a: usize, b: usize, c: usize| {
            if a == b {
                let s = |o: isize| {
                    let mut q = [ix as isize, iy as isize, iz as isize];
                    q[a] += o;
                    at_q(q, c)
                };
                (-s(2) + 16.0 * s(1) - 30.0 * s(0) + 16.0 * s(-1) - s(-2)) / (12.0 * h * h)
            } else {
                let s = |oa: isize, ob: isize| {
                    let mut q = [ix as isize, iy as isize, iz as isize];
                    q[a] += oa;
                    q[b] += ob;
                    at_q(q, c)
                };
                let w = [(-2isize, 1.0), (-1, -8.0), (1, 8.0), (2, -1.0)];
                let mut v = 0.0;
                for (oa, wa) in w {
                    for (ob, wb) in w {
                        v += wa * wb * s(oa, ob);
                    }
                }
                v / (144.0 * h * h)
            }
        };
        let sym = |i: usize, j: usize| [[0, 1, 2], [1, 3, 4], [2, 4, 5]][i][j];
        for ix in ranges[0].clone() {
            for iy in ranges[1].clone() {
                for iz in ranges[2].clone() {
                    let x = [self.coord(ix), self.coord(iy), self.coord(iz)];
                    if !keep(x) {
                        continue;
                    }
                    let (g, gi, k, ktr, sqrtg) = self.adm_point(ix, iy, iz);
                    let gl = |i: usize, j: usize| g[sym(i, j)];
                    let gu = |i: usize, j: usize| gi[sym(i, j)];
                    let kl = |i: usize, j: usize| k[sym(i, j)];
                    let mut dg = [[0.0; 6]; 3];
                    let mut dk = [[0.0; 6]; 3];
                    let mut ddg = [[[0.0; 6]; 3]; 3];
                    for a in 0..3 {
                        for c in 0..6 {
                            dg[a][c] = d1(ix, iy, iz, a, c);
                            dk[a][c] = d1(ix, iy, iz, a, 6 + c);
                            for b in a..3 {
                                let v = d2(ix, iy, iz, a, b, c);
                                ddg[a][b][c] = v;
                                ddg[b][a][c] = v;
                            }
                        }
                    }
                    // Γ_kij (lowered), Γ^k_ij, ∂_l Γ^k_ij
                    let mut gl3 = [[[0.0; 3]; 3]; 3];
                    let mut dgl3 = [[[[0.0; 3]; 3]; 3]; 3];
                    for kk in 0..3 {
                        for i in 0..3 {
                            for j in 0..3 {
                                gl3[kk][i][j] = 0.5 * (dg[i][sym(kk, j)] + dg[j][sym(kk, i)] - dg[kk][sym(i, j)]);
                                for l in 0..3 {
                                    dgl3[l][kk][i][j] = 0.5 * (ddg[l][i][sym(kk, j)] + ddg[l][j][sym(kk, i)] - ddg[l][kk][sym(i, j)]);
                                }
                            }
                        }
                    }
                    let mut gam = [[[0.0; 3]; 3]; 3];
                    let mut dgam = [[[[0.0; 3]; 3]; 3]; 3];
                    for kk in 0..3 {
                        for i in 0..3 {
                            for j in 0..3 {
                                let mut v = 0.0;
                                for m in 0..3 {
                                    v += gu(kk, m) * gl3[m][i][j];
                                }
                                gam[kk][i][j] = v;
                                for l in 0..3 {
                                    let mut w = 0.0;
                                    for m in 0..3 {
                                        // ∂_l γ^km = −γ^ka γ^mb ∂_l γ_ab
                                        let mut dgu = 0.0;
                                        for a in 0..3 {
                                            for b in 0..3 {
                                                dgu -= gu(kk, a) * gu(m, b) * dg[l][sym(a, b)];
                                            }
                                        }
                                        w += dgu * gl3[m][i][j] + gu(kk, m) * dgl3[l][m][i][j];
                                    }
                                    dgam[l][kk][i][j] = w;
                                }
                            }
                        }
                    }
                    // R_ij = ∂_k Γ^k_ij − ∂_j Γ^k_ik + Γ^k_kl Γ^l_ij − Γ^k_jl Γ^l_ik
                    let mut rs = 0.0;
                    for i in 0..3 {
                        for j in 0..3 {
                            let mut r = 0.0;
                            for kk in 0..3 {
                                r += dgam[kk][kk][i][j] - dgam[j][kk][i][kk];
                                for l in 0..3 {
                                    r += gam[kk][kk][l] * gam[l][i][j] - gam[kk][j][l] * gam[l][i][kk];
                                }
                            }
                            rs += gu(i, j) * r;
                        }
                    }
                    let mut kk2 = 0.0;
                    for i in 0..3 {
                        for j in 0..3 {
                            for a in 0..3 {
                                for b in 0..3 {
                                    kk2 += gu(i, a) * gu(j, b) * kl(i, j) * kl(a, b);
                                }
                            }
                        }
                    }
                    let (rho, s_i) = match self.matter.as_deref() {
                        Some(m) => {
                            let b = self.base(ix, iy, iz);
                            let u = &self.data[b..b + F];
                            let p = crate::matter::MatterPoint {
                                fields: &self.data[b + F..b + self.stride],
                                gamma: g,
                                alpha: u[Z_ALPHA],
                                beta: [u[Z_BETA], u[Z_BETA + 1], u[Z_BETA + 2]],
                                ktr,
                                x,
                            };
                            let se = m.stress_energy(&p);
                            (se.rho, se.s_i)
                        }
                        None => (0.0, [0.0; 3]),
                    };
                    let ham = rs + ktr * ktr - kk2 - 16.0 * std::f64::consts::PI * rho;
                    // M_i = γ^jk (∂_k K_ji − Γ^m_kj K_mi − Γ^m_ki K_jm) − ∂_i K − 8π S_i
                    let mut mom = [0.0; 3];
                    for i in 0..3 {
                        let mut v = 0.0;
                        for j in 0..3 {
                            for kk in 0..3 {
                                let mut t = dk[kk][sym(j, i)];
                                for m in 0..3 {
                                    t -= gam[m][kk][j] * kl(m, i) + gam[m][kk][i] * kl(j, m);
                                }
                                v += gu(j, kk) * t;
                            }
                        }
                        // ∂_i K = ∂_i γ^jk K_jk + γ^jk ∂_i K_jk
                        let mut dtr = 0.0;
                        for j in 0..3 {
                            for kk in 0..3 {
                                let mut dgu = 0.0;
                                for a in 0..3 {
                                    for b in 0..3 {
                                        dgu -= gu(j, a) * gu(kk, b) * dg[i][sym(a, b)];
                                    }
                                }
                                dtr += dgu * kl(j, kk) + gu(j, kk) * dk[i][sym(j, kk)];
                            }
                        }
                        mom[i] = v - dtr - 8.0 * std::f64::consts::PI * s_i[i];
                    }
                    let mut mm = 0.0;
                    for i in 0..3 {
                        for j in 0..3 {
                            mm += gu(i, j) * mom[i] * mom[j];
                        }
                    }
                    let _ = gl;
                    visit(x, ham, mom, mm, sqrtg);
                }
            }
        }
    }

    /// Leave the boundary band of a Sommerfeld grid to be set from outside (its right-hand
    /// side becomes zero), as for a refined level whose band is filled from its parent
    /// ([`crate::refinement`]).
    pub fn set_prescribed_boundary(&mut self, on: bool) {
        assert_eq!(self.boundary, Z4cBoundary::Sommerfeld, "only a Sommerfeld grid has a band to prescribe");
        self.prescribed = on;
    }

    /// The NewRad power of the outer boundary (None: plain Sommerfeld).
    pub fn radpower(&self) -> Option<f64> {
        self.radpower
    }

    pub fn has_maxwell(&self) -> bool {
        self.matter.as_ref().is_some_and(|m| m.name() == "maxwell")
    }

    /// Set the electromagnetic field everywhere from `em(x) = (E^i, B^i)`.
    pub fn fill_em(&mut self, em: impl Fn([f64; 3]) -> ([f64; 3], [f64; 3]) + Sync) {
        assert!(self.has_maxwell());
        let (n, st) = (self.cube(), self.stride);
        let pts: Vec<f64> = (0..n).map(|i| self.coord(i)).collect();
        self.data.par_chunks_mut(st).enumerate().for_each(|(p, row)| {
            let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
            let (e, b) = em([pts[ix], pts[iy], pts[iz]]);
            row[Z_E..Z_E + 3].copy_from_slice(&e);
            row[Z_B..Z_B + 3].copy_from_slice(&b);
        });
    }

    /// Points per side of a cubic grid (for a box: along x; see [`Self::dims`]).
    pub fn n(&self) -> usize { self.n }
    pub fn h(&self) -> f64 { self.h }
    pub fn raw(&self) -> &[f64] { &self.data }
    pub fn raw_mut(&mut self) -> &mut [f64] { &mut self.data }

    /// Coordinate of index i: x = i·h (periodic, period n·h) or grid-centred.
    pub fn coord(&self, i: usize) -> f64 {
        match self.boundary {
            Z4cBoundary::Periodic => i as f64 * self.h,
            Z4cBoundary::Sommerfeld => coord(i, self.n, self.h),
        }
    }

    pub fn point(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        [self.coord(ix), self.coord(iy), self.coord(iz)]
    }

    #[inline]
    fn base(&self, ix: usize, iy: usize, iz: usize) -> usize {
        ((ix * self.dims[1] + iy) * self.dims[2] + iz) * self.stride
    }

    pub fn get(&self, ix: usize, iy: usize, iz: usize, f: usize) -> f64 {
        self.data[self.base(ix, iy, iz) + f]
    }

    /// Initialise from ADM data `adm(x) = (γ_ij, K_ij, α, β^i)` with Θ = 0;
    /// Γ̃^i = −∂_j γ̃^ij by 4th-order differences (on the outer two layers of
    /// a Sommerfeld grid it is left at 0).
    pub fn fill_from_adm(&mut self, adm: impl Fn([f64; 3]) -> ([f64; 6], [f64; 6], f64, [f64; 3]) + Sync) {
        let [nx, ny, nz] = self.dims;
        let pts: Vec<f64> = (0..nx.max(ny).max(nz)).map(|i| self.coord(i)).collect();
        let st = self.stride;
        self.data.par_chunks_mut(st).enumerate().for_each(|(p, row)| {
            let (ix, iy, iz) = (p / (ny * nz), (p / nz) % ny, p % nz);
            let (g, k, alpha, beta) = adm([pts[ix], pts[iy], pts[iz]]);
            let z = from_adm(&g, &k);
            row[Z_CHI] = z.chi;
            row[Z_GT..Z_GT + 6].copy_from_slice(&z.gamma_t);
            row[Z_KHAT] = z.k_hat;
            row[crate::z4c::Z_AT..crate::z4c::Z_AT + 6].copy_from_slice(&z.a_t);
            row[Z_THETA] = 0.0;
            row[Z_GAM..Z_GAM + 3].fill(0.0);
            row[Z_ALPHA] = alpha;
            row[Z_BETA..Z_BETA + 3].copy_from_slice(&beta);
        });
        let inv: Vec<[f64; 6]> = (0..nx * ny * nz)
            .map(|p| {
                let mut g = [0.0; 6];
                g.copy_from_slice(&self.data[p * st + Z_GT..p * st + Z_GT + 6]);
                inverse(&g)
            })
            .collect();
        for ix in self.deriv_range(0) {
            for iy in self.deriv_range(1) {
                for iz in self.deriv_range(2) {
                    let mut gam = [0.0; 3];
                    for i in 0..3 {
                        for j in 0..3 {
                            let at = |k: isize| {
                                let (x, y, z) = self.shifted(ix, iy, iz, j, k);
                                inv[(x * ny + y) * nz + z][sym6(i, j)]
                            };
                            gam[i] -= (-at(2) + 8.0 * at(1) - 8.0 * at(-1) + at(-2)) / (12.0 * self.h);
                        }
                    }
                    let b = self.base(ix, iy, iz);
                    self.data[b + Z_GAM..b + Z_GAM + 3].copy_from_slice(&gam);
                }
            }
        }
    }

    /// Indices where 4th-order central derivatives exist.
    fn deriv_range(&self, axis: usize) -> std::ops::Range<usize> {
        match self.boundary {
            Z4cBoundary::Periodic => 0..self.dims[axis],
            Z4cBoundary::Sommerfeld => 2..self.n - 2,
        }
    }

    /// Evolved (non-boundary) indices.
    fn interior(&self) -> std::ops::Range<usize> {
        match self.boundary {
            Z4cBoundary::Periodic => 0..self.cube(),
            Z4cBoundary::Sommerfeld => BAND..self.n - BAND,
        }
    }

    /// Evolved indices along one axis (a box is periodic, so all of them).
    fn interior_axis(&self, axis: usize) -> std::ops::Range<usize> {
        match self.boundary {
            Z4cBoundary::Periodic => 0..self.dims[axis],
            Z4cBoundary::Sommerfeld => BAND..self.n - BAND,
        }
    }

    #[inline]
    fn shifted(&self, ix: usize, iy: usize, iz: usize, axis: usize, k: isize) -> (usize, usize, usize) {
        let w = |i: usize| match self.boundary {
            Z4cBoundary::Periodic => (i as isize + k).rem_euclid(self.dims[axis] as isize) as usize,
            Z4cBoundary::Sommerfeld => (i as isize + k) as usize,
        };
        match axis {
            0 => (w(ix), iy, iz),
            1 => (ix, w(iy), iz),
            _ => (ix, iy, w(iz)),
        }
    }

    /// Distance in `data` between neighbours along `axis`.
    #[inline]
    fn axis_stride(&self, axis: usize) -> usize {
        match axis {
            0 => self.dims[1] * self.dims[2] * self.stride,
            1 => self.dims[2] * self.stride,
            _ => self.stride,
        }
    }

    #[inline]
    fn at(&self, ix: usize, iy: usize, iz: usize, axis: usize, k: isize, f: usize) -> f64 {
        if self.boundary == Z4cBoundary::Sommerfeld {
            // Interior stencils never leave the grid: a plain offset.
            let i = self.base(ix, iy, iz) as isize + k * self.axis_stride(axis) as isize;
            return self.data[i as usize + f];
        }
        let (x, y, z) = self.shifted(ix, iy, iz, axis, k);
        self.data[self.base(x, y, z) + f]
    }

    #[inline]
    fn d1(&self, ix: usize, iy: usize, iz: usize, a: usize, f: usize) -> f64 {
        let u = |k| self.at(ix, iy, iz, a, k, f);
        (-u(2) + 8.0 * u(1) - 8.0 * u(-1) + u(-2)) / (12.0 * self.h)
    }

    /// ∂_a∂_b u_f (4th order; mixed derivatives as products of 1D stencils).
    fn d2(&self, ix: usize, iy: usize, iz: usize, a: usize, b: usize, f: usize) -> f64 {
        let h2 = self.h * self.h;
        if a == b {
            let u = |k| self.at(ix, iy, iz, a, k, f);
            (-u(2) + 16.0 * u(1) - 30.0 * u(0) + 16.0 * u(-1) - u(-2)) / (12.0 * h2)
        } else {
            let w = [1.0, -8.0, 0.0, 8.0, -1.0];
            let mut s = 0.0;
            if self.boundary == Z4cBoundary::Sommerfeld {
                let b0 = self.base(ix, iy, iz) as isize + f as isize;
                let (sa, sb) = (self.axis_stride(a) as isize, self.axis_stride(b) as isize);
                for (i, wi) in w.iter().enumerate() {
                    if *wi == 0.0 {
                        continue;
                    }
                    let bi = b0 + (i as isize - 2) * sa;
                    for (j, wj) in w.iter().enumerate() {
                        if *wj == 0.0 {
                            continue;
                        }
                        s += wi * wj * self.data[(bi + (j as isize - 2) * sb) as usize];
                    }
                }
                return s / (144.0 * h2);
            }
            for (i, wi) in w.iter().enumerate() {
                if *wi == 0.0 {
                    continue;
                }
                let (x, y, z) = self.shifted(ix, iy, iz, a, i as isize - 2);
                for (j, wj) in w.iter().enumerate() {
                    if *wj == 0.0 {
                        continue;
                    }
                    let (x2, y2, z2) = self.shifted(x, y, z, b, j as isize - 2);
                    s += wi * wj * self.data[self.base(x2, y2, z2) + f];
                }
            }
            s / (144.0 * h2)
        }
    }

    /// The right-hand side of the evolution (point-major, like the data);
    /// public as the reference for the GPU port.
    pub fn rhs(&self, params: &Z4cParams, eps_ko: f64) -> Vec<f64> {
        let n = self.n;
        let [_, ny, nz] = self.dims;
        let ranges = [self.interior_axis(0), self.interior_axis(1), self.interior_axis(2)];
        let st = self.stride;
        let mut rhs = vec![0.0; self.data.len()];
        rhs.par_chunks_mut(ny * nz * st).enumerate().for_each(|(ix, slab)| {
            if !ranges[0].contains(&ix) {
                return;
            }
            for iy in ranges[1].clone() {
                for iz in ranges[2].clone() {
                    let b = self.base(ix, iy, iz);
                    let mut u = [0.0; F];
                    u.copy_from_slice(&self.data[b..b + F]);
                    let mut d = Z4cDerivs::default();
                    for k in 0..3 {
                        d.dchi[k] = self.d1(ix, iy, iz, k, Z_CHI);
                        d.dkhat[k] = self.d1(ix, iy, iz, k, Z_KHAT);
                        d.dtheta[k] = self.d1(ix, iy, iz, k, Z_THETA);
                        d.dalpha[k] = self.d1(ix, iy, iz, k, Z_ALPHA);
                        for c in 0..6 {
                            d.dgt[k][c] = self.d1(ix, iy, iz, k, Z_GT + c);
                        }
                        for i in 0..3 {
                            d.dgam[k][i] = self.d1(ix, iy, iz, k, Z_GAM + i);
                            d.dbeta[k][i] = self.d1(ix, iy, iz, k, Z_BETA + i);
                        }
                        for l in k..3 {
                            let set = |arr: &mut [f64; 9], v: f64| {
                                arr[k * 3 + l] = v;
                                arr[l * 3 + k] = v;
                            };
                            set(&mut d.ddchi, self.d2(ix, iy, iz, k, l, Z_CHI));
                            set(&mut d.ddalpha, self.d2(ix, iy, iz, k, l, Z_ALPHA));
                            for c in 0..6 {
                                let v = self.d2(ix, iy, iz, k, l, Z_GT + c);
                                d.ddgt[k * 3 + l][c] = v;
                                d.ddgt[l * 3 + k][c] = v;
                            }
                            for i in 0..3 {
                                let v = self.d2(ix, iy, iz, k, l, Z_BETA + i);
                                d.ddbeta[k * 3 + l][i] = v;
                                d.ddbeta[l * 3 + k][i] = v;
                            }
                        }
                    }
                    let beta = [u[Z_BETA], u[Z_BETA + 1], u[Z_BETA + 2]];
                    let mut adv = [0.0; F];
                    if beta.iter().any(|v| *v != 0.0) {
                        for (f, a) in adv.iter_mut().enumerate() {
                            *a = (0..3).map(|k| advect_upwind4(|s| self.at(ix, iy, iz, k, s, f), beta[k], self.h)).sum();
                        }
                    }
                    let row = &mut slab[(iy * nz + iz) * st..(iy * nz + iz + 1) * st];
                    let mut matter = Z4cMatter::default();
                    if let Some(m) = self.matter.as_deref() {
                        // Physical metric and its derivatives from the conformal variables:
                        // γ_ij = γ̃_ij/χ, ∂_kγ_ij = ∂_kγ̃_ij/χ − γ̃_ij ∂_kχ/χ².
                        let chi = u[Z_CHI];
                        let mut gamma = [0.0; 6];
                        for c in 0..6 {
                            gamma[c] = u[Z_GT + c] / chi;
                        }
                        let nm = st - F;
                        let mut dfields = [[0.0; 3]; crate::matter::MAX_MATTER_FIELDS];
                        for (f, df) in dfields.iter_mut().take(nm).enumerate() {
                            for (k, v) in df.iter_mut().enumerate() {
                                *v = self.d1(ix, iy, iz, k, F + f);
                            }
                        }
                        let mut md = crate::matter::MatterDerivs { dgamma: [[0.0; 6]; 3], dalpha: d.dalpha, dbeta: d.dbeta, dfields: &dfields[..nm] };
                        for k in 0..3 {
                            for c in 0..6 {
                                md.dgamma[k][c] = d.dgt[k][c] / chi - u[Z_GT + c] * d.dchi[k] / (chi * chi);
                            }
                        }
                        let ktr = u[Z_KHAT] + 2.0 * u[crate::z4c::Z_THETA];
                        let p = crate::matter::MatterPoint { fields: &self.data[b + F..b + st], gamma, alpha: u[Z_ALPHA], beta, ktr, x: [self.coord(ix), self.coord(iy), self.coord(iz)] };
                        matter = m.stress_energy(&p);
                        m.rhs(&p, &md, &mut row[F..st]);
                    }
                    if let Some(src) = self.source.as_deref() {
                        let e = &src[(ix * ny + iy) * nz + iz];
                        matter.rho += e.rho;
                        matter.s += e.s;
                        for i in 0..3 {
                            matter.s_i[i] += e.s_i[i];
                        }
                        for c in 0..6 {
                            matter.s_ij[c] += e.s_ij[c];
                        }
                    }
                    let r = z4c_rhs(&u, &d, &adv, &matter, params);
                    row[..F].copy_from_slice(&r);
                    if eps_ko != 0.0 {
                        // σ h⁵ (D₊D₋)³ / 64 = σ/(64 h) × stencil sum.
                        let scale = eps_ko / (64.0 * self.h);
                        for (f, rv) in row.iter_mut().enumerate() {
                            let mut s = 0.0;
                            for a in 0..3 {
                                let v = |k| self.at(ix, iy, iz, a, k, f);
                                s += v(3) - 6.0 * v(2) + 15.0 * v(1) - 20.0 * v(0) + 15.0 * v(-1) - 6.0 * v(-2) + v(-3);
                            }
                            *rv += scale * s;
                        }
                    }
                }
            }
        });
        if self.boundary == Z4cBoundary::Sommerfeld && !self.prescribed {
            let fields: Vec<RadiativeField> = (0..st)
                .map(|f| {
                    let (flat, speed) = if f >= F {
                        self.matter.as_ref().map_or((0.0, 1.0), |m| m.radiative(f - F))
                    } else {
                        let flat = if f == Z_CHI || f == Z_ALPHA { 1.0 } else if (Z_GT..Z_GT + 6).contains(&f) && [0, 3, 5].contains(&(f - Z_GT)) { 1.0 } else { 0.0 };
                        let speed = if f == Z_ALPHA { std::f64::consts::SQRT_2 } else { 1.0 };
                        (flat, speed)
                    };
                    RadiativeField { offset: f, asymptotic: flat, speed }
                })
                .collect();
            match self.radpower {
                Some(p) => sommerfeld_rhs_newrad(&self.data, &mut rhs, n, self.h, st, BAND, &fields, p),
                None => sommerfeld_rhs(&self.data, &mut rhs, n, self.h, st, BAND, &fields),
            }
        }
        rhs
    }

    /// Electric and magnetic Weyl parts E_ij, B_ij ([`crate::psi4::weyl_eb`],
    /// vacuum form) at every interior point: 12 values per point (E then B,
    /// each xx, xy, xz, yy, yz, zz), zero within two cells of the interior's
    /// edge, where ∂K would need points outside it.
    pub fn weyl_fields(&self) -> Vec<f64> {
        let n = self.cube();
        let h = self.h;
        // physical K_ij everywhere
        let kphys: Vec<[f64; 6]> = (0..n * n * n)
            .into_par_iter()
            .map(|p| {
                let b = p * self.stride;
                let u = &self.data[b..b + F];
                let chi = u[Z_CHI];
                let ktr = u[Z_KHAT] + 2.0 * u[Z_THETA];
                std::array::from_fn(|c| u[Z_AT + c] / chi + u[Z_GT + c] / chi * ktr / 3.0)
            })
            .collect();
        let inner = self.interior();
        let (lo, hi) = (inner.start + 2, inner.end - 2);
        let mut out = vec![0.0; n * n * n * 12];
        out.par_chunks_mut(n * n * 12).enumerate().for_each(|(ix, slab)| {
            if ix < lo || ix >= hi {
                return;
            }
            for iy in lo..hi {
                for iz in lo..hi {
                    let b = self.base(ix, iy, iz);
                    let u = &self.data[b..b + F];
                    let chi = u[Z_CHI];
                    let gt: [f64; 6] = std::array::from_fn(|c| u[Z_GT + c]);
                    let gam = [u[Z_GAM], u[Z_GAM + 1], u[Z_GAM + 2]];
                    let mut dchi = [0.0; 3];
                    let mut ddchi = [0.0; 9];
                    let mut dgt = [[0.0; 6]; 3];
                    let mut ddgt = [[0.0; 6]; 9];
                    let mut dgam = [[0.0; 3]; 3];
                    let mut dk = [[0.0; 6]; 3];
                    for k in 0..3 {
                        dchi[k] = self.d1(ix, iy, iz, k, Z_CHI);
                        for c in 0..6 {
                            dgt[k][c] = self.d1(ix, iy, iz, k, Z_GT + c);
                        }
                        for i in 0..3 {
                            dgam[k][i] = self.d1(ix, iy, iz, k, Z_GAM + i);
                        }
                        for l in 0..3 {
                            ddchi[k * 3 + l] = self.d2(ix, iy, iz, k, l, Z_CHI);
                            for c in 0..6 {
                                ddgt[k * 3 + l][c] = self.d2(ix, iy, iz, k, l, Z_GT + c);
                            }
                        }
                        let kat = |s: isize| {
                            let (x, y, z) = self.shifted(ix, iy, iz, k, s);
                            kphys[(x * n + y) * n + z]
                        };
                        let (m2, m1, p1, p2) = (kat(-2), kat(-1), kat(1), kat(2));
                        for c in 0..6 {
                            dk[k][c] = (-p2[c] + 8.0 * p1[c] - 8.0 * m1[c] + m2[c]) / (12.0 * h);
                        }
                    }
                    let ricci = crate::z4c::ricci_conformal(chi, &dchi, &ddchi, &gt, &dgt, &ddgt, &gam, &dgam);
                    let gamma: [f64; 6] = std::array::from_fn(|c| gt[c] / chi);
                    let mut dgamma = [[0.0; 6]; 3];
                    for k in 0..3 {
                        for c in 0..6 {
                            dgamma[k][c] = dgt[k][c] / chi - gt[c] * dchi[k] / (chi * chi);
                        }
                    }
                    let (e, bw) = crate::psi4::weyl_eb(&gamma, &dgamma, &ricci, &kphys[(ix * n + iy) * n + iz], &dk);
                    let o = (iy * n + iz) * 12;
                    slab[o..o + 6].copy_from_slice(&e);
                    slab[o + 6..o + 12].copy_from_slice(&bw);
                }
            }
        });
        out
    }

    /// ADM mass from the surface integral on a coordinate sphere of radius
    /// `radius` (Cartesian, asymptotically flat coordinates):
    /// M = (1/16π) ∮ (∂_jγ_ij − ∂_iγ_jj) n^i dS, with ∂γ from 4th-order
    /// differences of γ = γ̃/χ, interpolated to `n_theta` Gauss–Legendre rings.
    /// It is exact only as R → ∞; at finite R the error is O(M/R).
    pub fn adm_mass(&self, radius: f64, n_theta: usize) -> f64 {
        let n = self.cube();
        let inner = self.interior();
        let (lo, hi) = (inner.start, inner.end);
        let mut v = vec![0.0; n * n * n * 3];
        v.par_chunks_mut(n * n * 3).enumerate().for_each(|(ix, slab)| {
            if ix < lo || ix >= hi {
                return;
            }
            for iy in lo..hi {
                for iz in lo..hi {
                    let b = self.base(ix, iy, iz);
                    let chi = self.data[b + Z_CHI];
                    // ∂_kγ_ij = ∂_kγ̃_ij/χ − γ̃_ij ∂_kχ/χ²
                    let mut dg = [[0.0; 6]; 3];
                    for k in 0..3 {
                        let dchi = self.d1(ix, iy, iz, k, Z_CHI);
                        for c in 0..6 {
                            dg[k][c] = self.d1(ix, iy, iz, k, Z_GT + c) / chi - self.data[b + Z_GT + c] * dchi / (chi * chi);
                        }
                    }
                    let o = (iy * n + iz) * 3;
                    for i in 0..3 {
                        let mut s = 0.0;
                        for j in 0..3 {
                            s += dg[j][sym6(i, j)] - dg[i][sym6(j, j)];
                        }
                        slab[o + i] = s;
                    }
                }
            }
        });
        let sphere = crate::sphere::SphereQuadrature::new(radius, n_theta);
        let mut m = 0.0;
        for q in &sphere.nodes {
            let mut flux = 0.0;
            for i in 0..3 {
                let vi = crate::sphere::interpolate(&v, n, self.h, 3, i, q.x).expect("sphere outside the grid");
                flux += vi * q.x[i] / radius;
            }
            m += q.weight * flux;
        }
        m * radius * radius / (16.0 * std::f64::consts::PI)
    }

    /// ADM angular momentum about the z axis from the surface integral
    /// J_z = (1/8π) ∮ (K_ij − K γ_ij) φ^i n^j dS, φ = (−y, x, 0), on a
    /// coordinate sphere of radius `radius` (`n_theta` Gauss–Legendre rings).
    pub fn adm_angular_momentum_z(&self, radius: f64, n_theta: usize) -> f64 {
        let n = self.cube();
        let pts: Vec<f64> = (0..n).map(|i| self.coord(i)).collect();
        let f: Vec<f64> = (0..n * n * n)
            .into_par_iter()
            .map(|p| {
                let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
                let x = [pts[ix], pts[iy], pts[iz]];
                let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                if r == 0.0 {
                    return 0.0;
                }
                let b = p * self.stride;
                let u = &self.data[b..b + F];
                let chi = u[Z_CHI];
                let ktr = u[Z_KHAT] + 2.0 * u[Z_THETA];
                let phi = [-x[1], x[0], 0.0];
                let mut s = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        let c = sym6(i, j);
                        let gamma = u[Z_GT + c] / chi;
                        let k = u[Z_AT + c] / chi + gamma * ktr / 3.0;
                        s += (k - ktr * gamma) * phi[i] * x[j] / r;
                    }
                }
                s
            })
            .collect();
        let sphere = crate::sphere::SphereQuadrature::new(radius, n_theta);
        let integral = sphere.integrate_field(&f, n, self.h, 1, 0).expect("sphere outside the grid");
        integral * radius * radius / (8.0 * std::f64::consts::PI)
    }

    /// Physical γ_ij, γ^ij, K_ij (lower), K and √γ at one point.
    /// Lapse, its gradient, shift and its gradient (`dbeta[j][i]` = ∂_j β^i) at an interior grid
    /// point, by 4th-order differences (e.g. for the source terms of a fluid).
    pub fn gauge_with_derivatives(&self, ix: usize, iy: usize, iz: usize) -> (f64, [f64; 3], [f64; 3], [[f64; 3]; 3]) {
        let alpha = self.get(ix, iy, iz, Z_ALPHA);
        let beta = [self.get(ix, iy, iz, Z_BETA), self.get(ix, iy, iz, Z_BETA + 1), self.get(ix, iy, iz, Z_BETA + 2)];
        let dalpha = std::array::from_fn(|a| self.d1(ix, iy, iz, a, Z_ALPHA));
        let dbeta = std::array::from_fn(|j| std::array::from_fn(|i| self.d1(ix, iy, iz, j, Z_BETA + i)));
        (alpha, dalpha, beta, dbeta)
    }

    /// Set (or clear) the stress-energy added from outside, one value per point (see the field
    /// `source`).
    pub fn set_source(&mut self, source: Option<std::sync::Arc<Vec<Z4cMatter>>>) {
        if let Some(s) = &source {
            assert_eq!(s.len(), self.dims.iter().product::<usize>(), "one source value per point");
        }
        self.source = source;
    }

    /// Physical γ_ij, K_ij and ∂_k γ_ij (4th-order differences of γ = γ̃/χ) at an interior
    /// grid point of a cubic grid, e.g. for horizon finding ([`crate::horizon`]).
    pub fn adm_with_derivatives(&self, ix: usize, iy: usize, iz: usize) -> ([f64; 6], [f64; 6], [[f64; 6]; 3]) {
        let (g, _, k, _, _) = self.adm_point(ix, iy, iz);
        let chi = self.get(ix, iy, iz, Z_CHI);
        let mut dg = [[0.0; 6]; 3];
        for (a, row) in dg.iter_mut().enumerate() {
            let dchi = self.d1(ix, iy, iz, a, Z_CHI);
            for (c, v) in row.iter_mut().enumerate() {
                *v = self.d1(ix, iy, iz, a, Z_GT + c) / chi - self.get(ix, iy, iz, Z_GT + c) * dchi / (chi * chi);
            }
        }
        (g, k, dg)
    }

    fn adm_point(&self, ix: usize, iy: usize, iz: usize) -> ([f64; 6], [f64; 6], [f64; 6], f64, f64) {
        let u = &self.data[self.base(ix, iy, iz)..self.base(ix, iy, iz) + F];
        let chi = u[Z_CHI];
        let ktr = u[Z_KHAT] + 2.0 * u[Z_THETA];
        let gamma: [f64; 6] = std::array::from_fn(|c| u[Z_GT + c] / chi);
        let k: [f64; 6] = std::array::from_fn(|c| u[Z_AT + c] / chi + gamma[c] * ktr / 3.0);
        let ginv = crate::z4c::inverse(&gamma);
        (gamma, ginv, k, ktr, crate::z4c::det(&gamma).sqrt())
    }

    /// Komar angular momentum about z on the coordinate sphere `radius`:
    /// J_K = (1/8π) ∮ K_ij φ^i s^j dA, with s the unit normal and dA the area
    /// element of the curved 3-metric, φ = (−y, x, 0) tangent to the slice. On a
    /// coordinate sphere s^j dA = √γ γ^jk n_k dA_flat (n the flat unit normal),
    /// so the integrand is √γ K_i^k φ^i n_k; the trace term of the ADM form
    /// drops out because φ^i n_i = 0. With an exact axial Killing vector J_K
    /// would equal the matter angular momentum inside the sphere (no
    /// gravitational storage possible); without one, J_K − L_z(r) is
    /// [`Self::killing_defect_storage`] up to the momentum-constraint residual.
    /// Differs from [`Self::adm_angular_momentum_z`] (flat measure, flat normal,
    /// trace term) at second order in ε, the order of the storage itself.
    pub fn komar_angular_momentum_z(&self, radius: f64, n_theta: usize) -> f64 {
        let n = self.cube();
        let pts: Vec<f64> = (0..n).map(|i| self.coord(i)).collect();
        let shell = 4.0 * self.h;
        let f: Vec<f64> = (0..n * n * n)
            .into_par_iter()
            .map(|p| {
                let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
                let x = [pts[ix], pts[iy], pts[iz]];
                let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                if r == 0.0 || (r - radius).abs() > shell {
                    return 0.0;
                }
                let (_, ginv, k, _, sqrtg) = self.adm_point(ix, iy, iz);
                let phi = [-x[1], x[0], 0.0];
                let mut s = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        for l in 0..3 {
                            s += k[sym6(i, j)] * ginv[sym6(j, l)] * phi[i] * x[l] / r;
                        }
                    }
                }
                sqrtg * s
            })
            .collect();
        let sphere = crate::sphere::SphereQuadrature::new(radius, n_theta);
        let integral = sphere.integrate_field(&f, n, self.h, 1, 0).expect("sphere outside the grid");
        integral * radius * radius / (8.0 * std::f64::consts::PI)
    }

    /// Storage as a volume integral of the non-axisymmetry of the 3-metric,
    /// inside each radius (same sharp cut-off as the EM L_z):
    /// S_V(r) = (1/16π) ∫_{|x|<r} √γ (K^ij − K γ^ij) (L_φ γ)_ij d³x,
    /// (L_φ γ)_ij = φ^k ∂_k γ_ij + γ_kj ∂_i φ^k + γ_ik ∂_j φ^k. From the
    /// momentum constraint D_j(K^j_i − δ^j_i K) = 8π S_i, Gauss' theorem gives
    /// J_K(r) = L_z(r) + S_V(r) + (constraint residual): gravity can hold
    /// angular momentum only where the geometry is not axisymmetric, and S_V
    /// says where. Derivatives 4th order; points within two cells of the
    /// boundary are skipped (the radii lie well inside the box).
    pub fn killing_defect_storage(&self, radii: &[f64]) -> Vec<f64> {
        let rmax = radii.iter().cloned().fold(0.0, f64::max);
        self.cube();
        let (lo, hi) = (self.deriv_range(0).start, self.deriv_range(0).end);
        let idx: Vec<(usize, usize, usize)> = (lo..hi)
            .flat_map(|a| (lo..hi).flat_map(move |b| (lo..hi).map(move |c| (a, b, c))))
            .filter(|&(a, b, c)| {
                let x = self.point(a, b, c);
                x[0] * x[0] + x[1] * x[1] + x[2] * x[2] <= rmax * rmax
            })
            .collect();
        let dphi = |i: usize, k: usize| -> f64 {
            // ∂_i φ^k for φ = (−y, x, 0)
            match (i, k) {
                (1, 0) => -1.0,
                (0, 1) => 1.0,
                _ => 0.0,
            }
        };
        let h3 = self.h * self.h * self.h;
        idx.par_iter()
            .map(|&(ix, iy, iz)| {
                let x = self.point(ix, iy, iz);
                let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                let (gamma, ginv, k, ktr, sqrtg) = self.adm_point(ix, iy, iz);
                let chi = self.get(ix, iy, iz, Z_CHI);
                let phi = [-x[1], x[0], 0.0];
                // ∂_a γ_ij = ∂_a γ̃_ij / χ − γ_ij ∂_a χ / χ
                let dchi: [f64; 3] = std::array::from_fn(|a| self.d1(ix, iy, iz, a, Z_CHI));
                let mut lie = [0.0; 6];
                for c in 0..6 {
                    for a in 0..3 {
                        let dg = self.d1(ix, iy, iz, a, Z_GT + c) / chi - gamma[c] * dchi[a] / chi;
                        lie[c] += phi[a] * dg;
                    }
                }
                let pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
                for (c, &(i, j)) in pairs.iter().enumerate() {
                    for kk in 0..3 {
                        lie[c] += gamma[sym6(kk, j)] * dphi(i, kk) + gamma[sym6(i, kk)] * dphi(j, kk);
                    }
                }
                // K^ij = γ^ia γ^jb K_ab; contract (K^ij − K γ^ij) with (L_φγ)_ij
                let mut kup = [0.0; 6];
                for (c, &(i, j)) in pairs.iter().enumerate() {
                    for a in 0..3 {
                        for b in 0..3 {
                            kup[c] += ginv[sym6(i, a)] * ginv[sym6(j, b)] * k[sym6(a, b)];
                        }
                    }
                }
                let mut s = 0.0;
                for (c, &(i, j)) in pairs.iter().enumerate() {
                    let w = if i == j { 1.0 } else { 2.0 };
                    s += w * (kup[c] - ktr * ginv[c]) * lie[c];
                }
                let dv = sqrtg * s * h3 / (16.0 * std::f64::consts::PI);
                radii.iter().map(|r| if r2 <= r * r { dv } else { 0.0 }).collect::<Vec<f64>>()
            })
            .reduce(|| vec![0.0; radii.len()], |a, b| a.iter().zip(&b).map(|(x, y)| x + y).collect())
    }

    /// The right-hand side of every field (no dissipation), e.g. to read
    /// off constraint residuals of initial data: with Θ = 0, ∂_tΘ is ½α times
    /// the Hamiltonian-constraint residual.
    pub fn rhs_at_t0(&self, params: &Z4cParams) -> Vec<f64> {
        self.rhs(params, 0.0)
    }

    /// Storage index of point (ix, iy, iz); add a field offset.
    pub fn index(&self, ix: usize, iy: usize, iz: usize) -> usize {
        self.base(ix, iy, iz)
    }

    /// RMS over |x| ≤ `radius` of the covariant divergence D_iV^i of a vector
    /// field stored at `off` (e.g. [`Z_E`] or [`Z_B`]):
    /// D_iV^i = (1/√γ) ∂_i(√γ V^i) with √γ = χ^{−3/2} (det γ̃ = 1).
    pub fn divergence_in_ball(&self, off: usize, radius: f64) -> f64 {
        let n = self.cube();
        let range = self.deriv_range(0);
        let (mut sum, mut count) = (0.0, 0usize);
        for ix in range.clone() {
            for iy in range.clone() {
                for iz in range.clone() {
                    let x = self.point(ix, iy, iz);
                    if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > radius * radius {
                        continue;
                    }
                    let mut div = 0.0;
                    for i in 0..3 {
                        let f = |k: isize| {
                            let (a, b, c) = self.shifted(ix, iy, iz, i, k);
                            let base = self.base(a, b, c);
                            self.data[base + Z_CHI].powf(-1.5) * self.data[base + off + i]
                        };
                        div += (-f(2) + 8.0 * f(1) - 8.0 * f(-1) + f(-2)) / (12.0 * self.h);
                    }
                    div *= self.get(ix, iy, iz, Z_CHI).powf(1.5);
                    sum += div * div;
                    count += 1;
                }
            }
        }
        let _ = n;
        if count == 0 { 0.0 } else { (sum / count as f64).sqrt() }
    }

    /// One RK4 step.
    pub fn step_rk4(&mut self, dt: f64, params: &Z4cParams, eps_ko: f64) {
        let mut acc = self.rhs(params, eps_ko);
        let mut stage = self.clone();
        stage.data.iter_mut().zip(&self.data).zip(&acc).for_each(|((s, y), k)| *s = y + 0.5 * dt * k);
        let k2 = stage.rhs(params, eps_ko);
        acc.iter_mut().zip(&k2).for_each(|(a, k)| *a += 2.0 * k);
        stage.data.iter_mut().zip(&self.data).zip(&k2).for_each(|((s, y), k)| *s = y + 0.5 * dt * k);
        let k3 = stage.rhs(params, eps_ko);
        acc.iter_mut().zip(&k3).for_each(|(a, k)| *a += 2.0 * k);
        stage.data.iter_mut().zip(&self.data).zip(&k3).for_each(|((s, y), k)| *s = y + dt * k);
        let k4 = stage.rhs(params, eps_ko);
        acc.iter_mut().zip(&k4).for_each(|(a, k)| *a += k);
        self.data.iter_mut().zip(&acc).for_each(|(v, a)| *v += dt / 6.0 * a);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn flat(_: [f64; 3]) -> ([f64; 6], [f64; 6], f64, [f64; 3]) {
        ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], 1.0, [0.0; 3])
    }

    /// Flat space is an exact stationary solution in both boundary modes.
    #[test]
    fn flat_space_stays_flat() {
        for bc in [Z4cBoundary::Periodic, Z4cBoundary::Sommerfeld] {
            let mut g = Z4cGrid::new(9, 0.2, bc);
            g.fill_from_adm(flat);
            let before = g.raw().to_vec();
            for _ in 0..5 {
                g.step_rk4(0.05, &Z4cParams::default(), 0.1);
            }
            let drift = g.raw().iter().zip(&before).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(drift < 1e-14, "{bc:?}: drift {drift:e}");
        }
    }

    /// Gauge wave (Alcubierre et al. 2004): ds² = −H dt² + H dx² + dy² + dz²,
    /// H = 1 − A sin(2π(x − t)/d), an exact solution of flat space in
    /// harmonic slicing with zero shift: γ_xx = H, α = √H,
    /// K_xx = −πA cos(2π(x − t)/d)/(d √H).
    fn gauge_wave(amp: f64, t: f64) -> impl Fn([f64; 3]) -> ([f64; 6], [f64; 6], f64, [f64; 3]) + Sync {
        move |x: [f64; 3]| {
            let ph = 2.0 * PI * (x[0] - t);
            let hh = 1.0 - amp * ph.sin();
            ([hh, 0.0, 0.0, 1.0, 0.0, 1.0], [-PI * amp * ph.cos() / hh.sqrt(), 0.0, 0.0, 0.0, 0.0, 0.0], hh.sqrt(), [0.0; 3])
        }
    }

    fn gauge_wave_error(n: usize, t_end: f64) -> f64 {
        let amp = 0.01;
        let h = 1.0 / n as f64;
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Periodic);
        g.fill_from_adm(gauge_wave(amp, 0.0));
        let params = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: true, harmonic: true, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
        let dt = 0.25 * h;
        let steps = (t_end / dt).round() as usize;
        for _ in 0..steps {
            g.step_rk4(dt, &params, 0.0);
        }
        let t = steps as f64 * dt;
        let exact = gauge_wave(amp, t);
        let mut err: f64 = 0.0;
        for ix in 0..n {
            let x = g.point(ix, 0, 0);
            let (ge, _, ae, _) = exact(x);
            // γ_xx = γ̃_xx/χ
            let gxx = g.get(ix, 0, 0, Z_GT) / g.get(ix, 0, 0, Z_CHI);
            err = err.max((gxx - ge[0]).abs()).max((g.get(ix, 0, 0, Z_ALPHA) - ae).abs());
        }
        err
    }

    /// Test Z3: the gauge wave converges to the exact solution at 4th order.
    #[test]
    fn gauge_wave_converges() {
        let (e1, e2) = (gauge_wave_error(10, 1.0), gauge_wave_error(20, 1.0));
        let order = (e1 / e2).log2();
        println!("Z3 gauge wave (A = 0.01, t = 1): error {e1:.2e} → {e2:.2e}, order {order:.2}");
        assert!(order > 3.5, "order {order:.2}");
        assert!(e2 < 5e-5, "error {e2:e} at n = 20 (relative to A = 0.01)");
    }

    /// A periodic channel (nx × 3 × 3), and a line one point wide (nx × 1 × 1), evolve exactly
    /// like the matching line of a full cube when the data vary along x only: the y and z
    /// stencils see identical values in all three.
    #[test]
    fn channel_box_equals_cube_bit_for_bit() {
        let (n, h) = (12, 1.0 / 12.0);
        let params = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: true, harmonic: true, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
        let mut cube = Z4cGrid::new(n, h, Z4cBoundary::Periodic);
        let mut chan = Z4cGrid::new_box([n, 3, 3], h);
        cube.fill_from_adm(gauge_wave(0.1, 0.0));
        chan.fill_from_adm(gauge_wave(0.1, 0.0));
        for _ in 0..20 {
            cube.step_rk4(0.25 * h, &params, 0.01);
            chan.step_rk4(0.25 * h, &params, 0.01);
        }
        let mut diff = 0usize;
        for ix in 0..n {
            for f in 0..F {
                if cube.get(ix, 5, 7, f).to_bits() != chan.get(ix, 1, 2, f).to_bits() {
                    diff += 1;
                }
            }
        }
        assert_eq!(diff, 0, "{diff} values differ between channel and cube");
        // a line one point wide (what the benchmark runner uses) is the same again
        let mut line = Z4cGrid::new_box([n, 1, 1], h);
        line.fill_from_adm(gauge_wave(0.1, 0.0));
        for _ in 0..20 {
            line.step_rk4(0.25 * h, &params, 0.01);
        }
        let d1 = (0..n).flat_map(|ix| (0..F).map(move |f| (ix, f))).filter(|&(ix, f)| line.get(ix, 0, 0, f).to_bits() != chan.get(ix, 1, 2, f).to_bits()).count();
        assert_eq!(d1, 0, "{d1} values differ between the 1-wide line and the 3-wide channel");
        let (pc, pb) = (cube.periodic_constraints(), chan.periodic_constraints());
        println!("channel vs cube: H∞ {:e} / {:e}, H2 {:e} / {:e}", pc.hamiltonian_linf, pb.hamiltonian_linf, pc.hamiltonian_l2, pb.hamiltonian_l2);
        // the maximum is the same set of point values; the RMS sums them in another order
        assert_eq!(pc.hamiltonian_linf.to_bits(), pb.hamiltonian_linf.to_bits());
        assert!((pc.hamiltonian_l2 / pb.hamiltonian_l2 - 1.0).abs() < 1e-12);
    }

    /// The whole-box constraint monitor converges to zero at 4th order on a genuinely 3D
    /// metric with zero curvature: flat space in warped periodic coordinates,
    /// γ_ij = Σ_a J^a_i J^a_j with J^a_i = δ^a_i + ∂_i f^a, f = ε (sin 2πy, sin 2πz, sin 2πx).
    /// (The gauge wave is no test here: its slices are flat in one dimension, H is round-off.)
    #[test]
    fn periodic_constraints_converge_on_warped_flat_space() {
        let eps = 0.03;
        let warped = move |x: [f64; 3]| {
            let w = 2.0 * PI * eps;
            let mut j = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            j[0][1] += w * (2.0 * PI * x[1]).cos();
            j[1][2] += w * (2.0 * PI * x[2]).cos();
            j[2][0] += w * (2.0 * PI * x[0]).cos();
            let g = |a: usize, b: usize| (0..3).map(|c| j[c][a] * j[c][b]).sum::<f64>();
            ([g(0, 0), g(0, 1), g(0, 2), g(1, 1), g(1, 2), g(2, 2)], [0.0; 6], 1.0, [0.0; 3])
        };
        let h_of = |n: usize| {
            let mut g = Z4cGrid::new_box([n, n, n], 1.0 / n as f64);
            g.fill_from_adm(warped);
            g.periodic_constraints()
        };
        let (a, b) = (h_of(16), h_of(32));
        let order = (a.hamiltonian_linf / b.hamiltonian_linf).log2();
        let order2 = (a.hamiltonian_l2 / b.hamiltonian_l2).log2();
        println!("warped flat space: H∞ {:.2e} → {:.2e} (order {order:.2}), H2 order {order2:.2}, M∞ {:.1e}", a.hamiltonian_linf, b.hamiltonian_linf, b.momentum_linf);
        assert!(order > 3.7 && order2 > 3.7, "orders {order:.2}, {order2:.2}");
        assert!(b.momentum_linf == 0.0, "K = 0 gives M = 0 exactly");
    }

    /// Measurements on spheres need a cube and refuse a channel outright.
    #[test]
    #[should_panic(expected = "needs a cubic grid")]
    fn channel_box_refuses_sphere_measurements() {
        let mut g = Z4cGrid::new_box([20, 3, 3], 0.05);
        g.fill_from_adm(flat);
        let _ = g.adm_mass(0.3, 8);
    }

    /// Test Z1 (short form): flat space plus random noise of amplitude 1e-10
    /// in every field, periodic box, harmonic slicing, zero shift, κ₁ = 0.02.
    ///
    /// Criterion: no exponential growth. Within the first crossing time the
    /// deviation jumps to ~1e-8: the curvature's direct response to grid-scale
    /// noise (second derivatives amplify it by ~1/h²), not growth. After that,
    /// measured over 20 crossing times (`diagnose_noise_growth`): K̂, Ã, Θ
    /// decay (damping), while Γ̃, χ, γ̃ grow *linearly* by ~1e-9 per crossing
    /// time, the known zero-speed modes of a frozen-shift formulation. So the
    /// test compares t = 10 with t = 1 and allows less than a factor 5.
    #[test]
    fn robust_stability_noise_does_not_grow() {
        let n = 12;
        let h = 1.0 / n as f64;
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Periodic);
        g.fill_from_adm(flat);
        let mut state: u64 = 0x2545F4914F6CDD1D;
        let flat_vals = g.raw().to_vec();
        for (i, v) in g.raw_mut().iter_mut().enumerate() {
            if i % F >= Z_BETA {
                continue; // keep β = 0 (frozen shift)
            }
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
            *v += 1e-10 * r;
        }
        let dev = |g: &Z4cGrid| g.raw().iter().zip(&flat_vals).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let params = Z4cParams { kappa1: 0.02, kappa2: 0.0, eta: 0.0, evolve_lapse: true, harmonic: true, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
        let dt = 0.25 * h;
        let per = (1.0 / dt).round() as usize;
        let mut d1 = 0.0;
        for c in 1..=10 {
            for _ in 0..per {
                g.step_rk4(dt, &params, 0.1);
            }
            if c == 1 {
                d1 = dev(&g);
            }
        }
        let d10 = dev(&g);
        println!("Z1 robust stability: max deviation {d1:.2e} at t = 1 → {d10:.2e} at t = 10");
        assert!(d10 < 5.0 * d1, "exponential-looking growth: {d1:e} → {d10:e}");
    }

    /// Linear wave (Alcubierre et al. 2004): γ = δ + b with
    /// b_yy = −b_zz = A sin(2π(x − t)), α = 1, β = 0, K_ij = −½ ∂_t b_ij.
    /// With A = 1e-8 the nonlinear terms are below round-off, so this is an
    /// exact solution of the evolved equations.
    fn linear_wave(amp: f64, t: f64) -> impl Fn([f64; 3]) -> ([f64; 6], [f64; 6], f64, [f64; 3]) + Sync {
        move |x: [f64; 3]| {
            let ph = 2.0 * PI * (x[0] - t);
            let b = amp * ph.sin();
            let kb = PI * amp * ph.cos(); // −½ ∂_t b = π A cos
            ([1.0, 0.0, 0.0, 1.0 + b, 0.0, 1.0 - b], [0.0, 0.0, 0.0, kb, 0.0, -kb], 1.0, [0.0; 3])
        }
    }

    fn linear_wave_error(n: usize) -> f64 {
        let amp = 1e-8;
        let h = 1.0 / n as f64;
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Periodic);
        g.fill_from_adm(linear_wave(amp, 0.0));
        let params = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: true, harmonic: true, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
        let dt = 0.25 * h;
        let steps = (1.0 / dt).round() as usize;
        for _ in 0..steps {
            g.step_rk4(dt, &params, 0.0);
        }
        let exact = linear_wave(amp, steps as f64 * dt);
        let mut err: f64 = 0.0;
        for ix in 0..n {
            let (ge, _, _, _) = exact(g.point(ix, 0, 0));
            let gyy = g.get(ix, 0, 0, Z_GT + 3) / g.get(ix, 0, 0, Z_CHI);
            err = err.max((gyy - ge[3]).abs());
        }
        err / amp
    }

    /// Test Z2: the linear wave converges at 4th order (error relative to A).
    #[test]
    fn linear_wave_converges() {
        let (e1, e2) = (linear_wave_error(10), linear_wave_error(20));
        let order = (e1 / e2).log2();
        println!("Z2 linear wave (A = 1e-8, t = 1): relative error {e1:.2e} → {e2:.2e}, order {order:.2}");
        assert!(order > 3.5, "order {order:.2}");
    }


    /// n-th derivative of F(x) = x e^{−x²}: with g = e^{−x²},
    /// g^(k) = (−1)^k H_k(x) g (Hermite polynomials) and (x g)^(n) = x g^(n) + n g^(n−1).
    fn teukolsky_f(x: f64, n: usize) -> f64 {
        let hermite = |k: usize| {
            let (mut h0, mut h1) = (1.0, 2.0 * x);
            if k == 0 {
                return h0;
            }
            for i in 1..k {
                (h0, h1) = (h1, 2.0 * x * h1 - 2.0 * i as f64 * h0);
            }
            h1
        };
        let g = |k: usize| if k % 2 == 0 { 1.0 } else { -1.0 } * hermite(k) * (-x * x).exp();
        x * g(n) + if n > 0 { n as f64 * g(n - 1) } else { 0.0 }
    }

    /// Teukolsky (1982) even-parity ℓ = 2, m = 0 linearized wave in TT gauge
    /// (α = 1, β = 0), regular at the origin: F^(n) = F^(n)(t − r) −
    /// (−1)^n F^(n)(t + r). Returns h_ij at (t, x); with `dt_order` = 1 it
    /// returns ∂_t h_ij (each derivative raised by one, signs kept). Checked numerically
    /// to be traceless, transverse and a solution of □h = 0.
    fn teukolsky_h(amp: f64, t: f64, x: [f64; 3], dt_order: usize) -> [f64; 6] {
        let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        let f: Vec<f64> = (0..5)
            .map(|k| {
                // ∂_t of F^(k)(t − r) − (−1)^k F^(k)(t + r): the sign stays (−1)^k
                let n = k + dt_order;
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                amp * (teukolsky_f(t - r, n) - sign * teukolsky_f(t + r, n))
            })
            .collect();
        let (r2, r3, r4, r5) = (r * r, r * r * r, r.powi(4), r.powi(5));
        let a = 3.0 * (f[2] / r3 + 3.0 * f[1] / r4 + 3.0 * f[0] / r5);
        let b = -(f[3] / r2 + 3.0 * f[2] / r3 + 6.0 * f[1] / r4 + 6.0 * f[0] / r5);
        let c = 0.25 * (f[4] / r + 2.0 * f[3] / r2 + 9.0 * f[2] / r3 + 21.0 * f[1] / r4 + 21.0 * f[0] / r5);
        let rho = (x[0] * x[0] + x[1] * x[1]).sqrt();
        let (st, ct) = (rho / r, x[2] / r);
        let (cp, sp) = if rho > 0.0 { (x[0] / rho, x[1] / rho) } else { (1.0, 0.0) };
        // orthonormal basis and components
        let er = [x[0] / r, x[1] / r, x[2] / r];
        let et = [ct * cp, ct * sp, -st];
        let ep = [-sp, cp, 0.0];
        let hrr = a * (2.0 - 3.0 * st * st);
        let hrt = b * (-3.0 * st * ct);
        let htt = 3.0 * c * st * st - a;
        let hpp = -3.0 * c * st * st + a * (3.0 * st * st - 1.0);
        let comp = |i: usize, j: usize| {
            hrr * er[i] * er[j] + hrt * (er[i] * et[j] + et[i] * er[j]) + htt * et[i] * et[j] + hpp * ep[i] * ep[j]
        };
        [comp(0, 0), comp(0, 1), comp(0, 2), comp(1, 1), comp(1, 2), comp(2, 2)]
    }

    /// Test Z4: the Teukolsky quadrupole wave (amplitude 1e-8, so linear to
    /// round-off) evolved with frozen lapse and shift, the gauge in which it
    /// is exact. The metric in |x| ≤ 1.5 at t = 0.5 (out of reach of the
    /// boundary) converges to the analytic solution at 4th order. Even n keeps
    /// grid points off the origin and the z axis, where the formula is 0/0.
    #[test]
    fn teukolsky_wave_converges() {
        let (amp, half, t_end) = (1e-8, 3.0, 0.5);
        let data = move |t: f64| {
            move |x: [f64; 3]| {
                let hij = teukolsky_h(amp, t, x, 0);
                let hd = teukolsky_h(amp, t, x, 1);
                let g = [1.0 + hij[0], hij[1], hij[2], 1.0 + hij[3], hij[4], 1.0 + hij[5]];
                let k = hd.map(|v| -0.5 * v);
                (g, k, 1.0, [0.0; 3])
            }
        };
        let err = |n: usize| {
            let h = 2.0 * half / (n - 1) as f64;
            let mut z = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            z.fill_from_adm(data(0.0));
            let params = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: false, harmonic: false, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
            let dt = 0.25 * h;
            let steps = (t_end / dt).round() as usize;
            for _ in 0..steps {
                z.step_rk4(dt, &params, 0.0);
            }
            let exact = data(steps as f64 * dt);
            let (mut e, mut scale): (f64, f64) = (0.0, 0.0);
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        let x = z.point(ix, iy, iz);
                        if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > 1.5 * 1.5 {
                            continue;
                        }
                        let (ge, _, _, _) = exact(x);
                        let chi = z.get(ix, iy, iz, Z_CHI);
                        for c in 0..6 {
                            let g = z.get(ix, iy, iz, Z_GT + c) / chi;
                            e = e.max((g - ge[c]).abs());
                            let flat = if c == 0 || c == 3 || c == 5 { 1.0 } else { 0.0 };
                            scale = scale.max((ge[c] - flat).abs());
                        }
                    }
                }
            }
            e / scale
        };
        let (e1, e2) = (err(30), err(60));
        let order = (e1 / e2).log2();
        println!("Z4 Teukolsky wave (A = 1e-8, t = 0.5): relative metric error {e1:.2e} → {e2:.2e}, order {order:.2}");
        assert!(order > 3.5, "order {order:.2}");
        assert!(e2 < 1e-2, "relative error {e2:e}");
    }

    /// Test D4: the ADM mass of Schwarzschild data in isotropic coordinates,
    /// γ = ψ⁴δ with ψ = 1 + M/2r. For conformally flat data the integrand is
    /// −8ψ³∂_rψ/16π, so the surface integral at radius R is exactly
    /// M ψ(R)³ (→ M as R → ∞). The grid value converges to it at 4th order,
    /// and the 1/R correction is the expected one at two radii.
    #[test]
    fn adm_mass_of_schwarzschild() {
        let (mass, half) = (0.1, 8.0);
        let psi = move |r: f64| 1.0 + mass / (2.0 * r);
        let data = move |x: [f64; 3]| {
            let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            let p4 = psi(r).powi(4);
            ([p4, 0.0, 0.0, p4, 0.0, p4], [0.0; 6], 1.0, [0.0; 3])
        };
        let measure = |n: usize, radius: f64| {
            let h = 2.0 * half / (n - 1) as f64;
            let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            g.fill_from_adm(data);
            g.adm_mass(radius, 12)
        };
        let exact = |radius: f64| mass * psi(radius).powi(3);
        let (r1, r2) = (5.0, 6.5);
        let (e32, e64) = ((measure(32, r1) - exact(r1)).abs(), (measure(64, r1) - exact(r1)).abs());
        let order = (e32 / e64).ln() / (63.0f64 / 31.0).ln();
        let (m1, m2) = (measure(64, r1), measure(64, r2));
        println!("D4 ADM mass (M = {mass}): R = {r1}: {m1:.8} (exact {:.8}), R = {r2}: {m2:.8} (exact {:.8}); error {e32:.2e} → {e64:.2e}, order {order:.2}",
            exact(r1), exact(r2));
        assert!(order > 3.5, "order {order:.2}");
        assert!(e64 / mass < 1e-4, "relative error {:.2e}", e64 / mass);
        assert!(((m1 - m2) / (exact(r1) - exact(r2)) - 1.0).abs() < 0.01, "1/R correction");
    }

    /// Test D5: Bowen–York spinning data, γ = δ, K_ij = (3/r³)(ε_kil S^l n^k n_j
    /// + ε_kjl S^l n^k n_i) (traceless, divergence-free). Its angular-momentum
    /// integral equals S_z exactly on every sphere, and the x and y spin
    /// components must not leak into J_z.
    #[test]
    fn komar_angular_momentum_of_conformal_bowen_york_spin() {
        // γ = ψ⁴δ with a spherical ψ (φ = ∂_φ is Killing), K_ij = ψ⁻² K̃_ij of
        // Bowen–York spin: the Komar integrand √γ K_i^k φ^i n_k is ψ-free, so
        // J_K = S_z on every sphere, and L_φγ = 0 so the Killing-defect
        // storage vanishes. The flat-measure ADM form is off by ψ⁻² ≈ 6%.
        let spin = [0.05, -0.03, 0.2];
        let levi = |a: usize, b: usize, c: usize| -> f64 {
            match (a, b, c) {
                (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
                (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
                _ => 0.0,
            }
        };
        let psi = |r: f64| 1.0 + 0.3 * (-r * r / 4.0).exp();
        let data = move |x: [f64; 3]| {
            let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            let nv = [x[0] / r, x[1] / r, x[2] / r];
            let p4 = psi(r).powi(4);
            let mut k = [0.0; 6];
            for (c, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].into_iter().enumerate() {
                let mut v = 0.0;
                for kk in 0..3 {
                    for l in 0..3 {
                        v += levi(kk, i, l) * spin[l] * nv[kk] * nv[j] + levi(kk, j, l) * spin[l] * nv[kk] * nv[i];
                    }
                }
                k[c] = 3.0 / (r * r * r) * v / (psi(r) * psi(r));
            }
            ([p4, 0.0, 0.0, p4, 0.0, p4], k, 1.0, [0.0; 3])
        };
        let (half, n) = (6.0, 64);
        let h = 2.0 * half / (n - 1) as f64;
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
        g.fill_from_adm(data);
        let (k2, k3) = (g.komar_angular_momentum_z(2.0, 12), g.komar_angular_momentum_z(3.0, 12));
        let a3 = g.adm_angular_momentum_z(3.0, 12);
        let sv = g.killing_defect_storage(&[2.0, 3.0]);
        println!("Komar J_z of conformal Bowen–York spin S_z = {}: r = 2: {k2:.8}, r = 3: {k3:.8}; flat-measure ADM r = 3: {a3:.6}; S_V = {sv:?}", spin[2]);
        for j in [k2, k3] {
            assert!((j / spin[2] - 1.0).abs() < 1e-3, "Komar J_z = {j}");
        }
        assert!((a3 / spin[2] - 1.0).abs() > 0.03, "the flat-measure form should miss the conformal factor");
        // S_V sums the 1/r³ field of the puncture; L_φγ = 0 up to truncation
        for v in sv {
            assert!(v.abs() < 1e-3 * spin[2], "Killing-defect storage {v}");
        }
    }

    #[test]
    fn killing_defect_storage_of_manufactured_trace_data() {
        // A non-zero check of S_V (review F1, 10 Dec). γ = ψ⁴δ with an off-axis ψ and
        // K_ij = γ_ij K/3 with a chosen K(x). Then L_φγ = 4(φ·∂ln ψ)γ and
        // (K^ij − Kγ^ij)(L_φγ)_ij = −8K φ·∂ln ψ, so S_V = −(1/2π)∫ψ⁶ K φ·∂ln ψ d³x,
        // summed here with analytic derivatives over the same lattice points.
        let c = [1.0, 0.0, 0.0];
        let psi = move |x: [f64; 3]| {
            let d2 = (x[0] - c[0]).powi(2) + (x[1] - c[1]).powi(2) + (x[2] - c[2]).powi(2);
            1.0 + 0.3 * (-d2 / 2.0).exp()
        };
        let grad_psi = move |x: [f64; 3]| {
            let d2 = (x[0] - c[0]).powi(2) + (x[1] - c[1]).powi(2) + (x[2] - c[2]).powi(2);
            let e = 0.3 * (-d2 / 2.0).exp();
            [-e * (x[0] - c[0]), -e * (x[1] - c[1]), -e * (x[2] - c[2])]
        };
        let ktr = |x: [f64; 3]| 0.1 * (-(x[0] * x[0] + (x[1] - 1.0).powi(2) + x[2] * x[2])).exp();
        let data = move |x: [f64; 3]| {
            let p4 = psi(x).powi(4);
            let k = p4 * ktr(x) / 3.0;
            ([p4, 0.0, 0.0, p4, 0.0, p4], [k, 0.0, 0.0, k, 0.0, k], 1.0, [0.0; 3])
        };
        let (half, n) = (5.0, 72);
        let h = 2.0 * half / (n - 1) as f64;
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
        g.fill_from_adm(data);
        let radii = [2.0, 3.0];
        let sv = g.killing_defect_storage(&radii);
        let range = g.deriv_range(0);
        for (r, v) in radii.iter().zip(&sv) {
            let mut exact = 0.0;
            for ix in range.clone() {
                for iy in range.clone() {
                    for iz in range.clone() {
                        let x = [g.coord(ix), g.coord(iy), g.coord(iz)];
                        if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > r * r {
                            continue;
                        }
                        let (p, dp) = (psi(x), grad_psi(x));
                        let phi_dlnpsi = (-x[1] * dp[0] + x[0] * dp[1]) / p;
                        exact += -p.powi(6) * ktr(x) * phi_dlnpsi * h * h * h / (2.0 * PI);
                    }
                }
            }
            println!("S_V manufactured, r = {r}: grid {v:.10e}, closed form {exact:.10e}");
            assert!(exact.abs() > 1e-4, "the test needs a non-zero S_V");
            assert!((v / exact - 1.0).abs() < 1e-4, "S_V = {v}, expected {exact}");
        }
    }

    #[test]
    fn killing_defect_storage_closes_the_momentum_constraint() {
        // Review F1, physics check of S_V's sign and factor: Bowen–York spin (vacuum away
        // from its puncture) written in stretched coordinates x = (x'/s, y', z'), so
        // φ' = (−y', x', 0) is not Killing, with the puncture OUTSIDE the sphere. In vacuum the
        // momentum constraint then gives J_K(r) = S_V(r) (L_z = 0, no residual).
        let spin = [0.0, 0.0, 0.2];
        let s = 1.3;
        let cp = [0.0, 4.6, 0.0]; // puncture position in x (and x'), outside r = 3
        let levi = |a: usize, b: usize, c: usize| -> f64 {
            match (a, b, c) {
                (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
                (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
                _ => 0.0,
            }
        };
        let jac = [1.0 / s, 1.0, 1.0]; // ∂x^a/∂x'^i, diagonal
        let data = move |xp: [f64; 3]| {
            let x = [xp[0] / s - cp[0], xp[1] - cp[1], xp[2] - cp[2]];
            let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt().max(0.3);
            let nv = [x[0] / r, x[1] / r, x[2] / r];
            let mut k = [0.0; 6];
            for (cc, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].into_iter().enumerate() {
                let mut v = 0.0;
                for kk in 0..3 {
                    for l in 0..3 {
                        v += levi(kk, i, l) * spin[l] * nv[kk] * nv[j] + levi(kk, j, l) * spin[l] * nv[kk] * nv[i];
                    }
                }
                k[cc] = 3.0 / (r * r * r) * v * jac[i] * jac[j];
            }
            ([jac[0] * jac[0], 0.0, 0.0, 1.0, 0.0, 1.0], k, 1.0, [0.0; 3])
        };
        let mut res = vec![];
        for n in [64, 96, 128] {
            let half = 6.0;
            let h = 2.0 * half / (n - 1) as f64;
            let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            g.fill_from_adm(data);
            let r = 3.0;
            let jk = g.komar_angular_momentum_z(r, 24);
            let sv = g.killing_defect_storage(&[r])[0];
            println!("puncture outside r = {r}, n = {n}: J_K = {jk:.6e}, S_V = {sv:.6e}, ratio {:.5}", sv / jk);
            res.push((jk, sv));
        }
        let (jk, sv) = res[2];
        assert!(jk.abs() > 1e-3 * spin[2], "the stretched data must hold angular momentum inside r: J_K = {jk}");
        assert!((sv / jk - 1.0).abs() < 0.02, "S_V = {sv}, J_K = {jk}");
    }

    /// Constraint monitor (review A6): on data satisfying the constraints exactly, H and M
    /// fall with resolution at about 4th order; a rescaled K (which breaks H) is detected.
    #[test]
    fn constraint_monitor_converges_on_exact_data() {
        // Schwarzschild, isotropic, time-symmetric, puncture at c (outside the measured ball):
        // ψ = 1 + M/(2|x − c|), γ = ψ⁴δ, K = 0  →  H = 0, M = 0.
        let c = [0.0, 0.0, 4.5];
        let schw = move |x: [f64; 3]| {
            let r = ((x[0] - c[0]).powi(2) + (x[1] - c[1]).powi(2) + (x[2] - c[2]).powi(2)).sqrt();
            let p4 = (1.0 + 0.5 / (2.0 * r)).powi(4);
            ([p4, 0.0, 0.0, p4, 0.0, p4], [0.0; 6], 1.0, [0.0; 3])
        };
        // Bowen–York spin in flat space (momentum constraint satisfied, H = −K_ij K^ij ≠ 0),
        // puncture at c as well
        let levi = |a: usize, b: usize, cc: usize| -> f64 {
            match (a, b, cc) {
                (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
                (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
                _ => 0.0,
            }
        };
        let by = move |scale: f64| {
            move |x: [f64; 3]| {
                let y = [x[0] - c[0], x[1] - c[1], x[2] - c[2]];
                let r = (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]).sqrt();
                let nv = [y[0] / r, y[1] / r, y[2] / r];
                let spin = [0.0, 0.0, 0.3];
                let mut k = [0.0; 6];
                for (cc, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].into_iter().enumerate() {
                    let mut v = 0.0;
                    for kk in 0..3 {
                        for l in 0..3 {
                            v += levi(kk, i, l) * spin[l] * nv[kk] * nv[j] + levi(kk, j, l) * spin[l] * nv[kk] * nv[i];
                        }
                    }
                    k[cc] = scale * 3.0 / (r * r * r) * v;
                }
                ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], k, 1.0, [0.0; 3])
            }
        };
        let mut hs = Vec::new();
        let mut ms = Vec::new();
        for n in [41, 61] {
            let half = 5.0;
            let h = 2.0 * half / (n - 1) as f64;
            let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            g.fill_from_adm(schw);
            let a = g.constraints(2.5);
            let mut bg = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            bg.fill_from_adm(by(1.0));
            let m = bg.constraints(2.5);
            println!("constraints, n = {n}: Schwarzschild H_rms {:.3e} M_rms {:.3e}; Bowen–York M_rms {:.3e} (H_rms {:.3e}), ∫φ·M/8π {:.3e}, {} points", a.hamiltonian_rms, a.momentum_rms, m.momentum_rms, m.hamiltonian_rms, m.phi_momentum, a.points);
            hs.push(a.hamiltonian_rms);
            ms.push(m.momentum_rms);
            assert!(a.momentum_rms < 1e-12, "K = 0 has no momentum constraint violation");
        }
        let ord = |e: &[f64]| (e[0] / e[1]).ln() / (60.0f64 / 40.0).ln();
        println!("constraints: order H {:.2}, order M {:.2}", ord(&hs), ord(&ms));
        assert!(ord(&hs) > 3.0 && ord(&ms) > 3.0);
        // detection: flat Bowen–York data violate H = −K_ij K^ij ≠ 0 (no conformal factor
        // solved); the monitor must report it, at a level that does not fall with resolution
        let mut hb = Vec::new();
        for n in [41, 61] {
            let h = 10.0 / (n - 1) as f64;
            let mut b = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            b.fill_from_adm(by(1.0));
            hb.push(b.constraints(2.5).hamiltonian_rms);
        }
        println!("constraints, Bowen–York without conformal factor: H_rms {:.3e}, {:.3e} (a real violation stays)", hb[0], hb[1]);
        assert!(hb[1] > 1e-5 && (hb[0] / hb[1] - 1.0).abs() < 0.05);
    }

    #[test]
    fn adm_angular_momentum_of_bowen_york_spin() {
        let spin = [0.05, -0.03, 0.2];
        let levi = |a: usize, b: usize, c: usize| -> f64 {
            match (a, b, c) {
                (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
                (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
                _ => 0.0,
            }
        };
        let data = move |x: [f64; 3]| {
            let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            let nv = [x[0] / r, x[1] / r, x[2] / r];
            let mut k = [0.0; 6];
            for (c, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].into_iter().enumerate() {
                let mut v = 0.0;
                for kk in 0..3 {
                    for l in 0..3 {
                        v += levi(kk, i, l) * spin[l] * nv[kk] * nv[j] + levi(kk, j, l) * spin[l] * nv[kk] * nv[i];
                    }
                }
                k[c] = 3.0 / (r * r * r) * v;
            }
            ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], k, 1.0, [0.0; 3])
        };
        let (half, n) = (6.0, 48);
        let h = 2.0 * half / (n - 1) as f64;
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
        g.fill_from_adm(data);
        let (j3, j5) = (g.adm_angular_momentum_z(3.0, 12), g.adm_angular_momentum_z(4.5, 12));
        println!("D5 ADM J_z of Bowen–York spin S_z = {}: R = 3: {j3:.8}, R = 4.5: {j5:.8}", spin[2]);
        for j in [j3, j5] {
            assert!((j / spin[2] - 1.0).abs() < 1e-4, "J_z = {j}");
        }
    }

    /// Analytic E_ij, B_ij of the linear Teukolsky wave in TT gauge:
    /// E_ij = −½ ∂_t²h_ij (R_ij = −½∇²h_ij = −½ḧ_ij in vacuum),
    /// B_ij = ε_ikl ∂_k K_lj = −½ ε_ikl ∂_k ḣ_lj (∂_k by 4th-order differences
    /// of the analytic ḣ with a small step), symmetrised.
    fn teukolsky_eb(amp: f64, t: f64, x: [f64; 3]) -> ([f64; 6], [f64; 6]) {
        use crate::z4c::sym6;
        let e = teukolsky_h(amp, t, x, 2).map(|v| -0.5 * v);
        let eps = 1e-3;
        let mut dhd = [[0.0; 6]; 3];
        for k in 0..3 {
            let at = |s: f64| {
                let mut y = x;
                y[k] += s * eps;
                teukolsky_h(amp, t, y, 1)
            };
            let (m2, m1, p1, p2) = (at(-2.0), at(-1.0), at(1.0), at(2.0));
            for c in 0..6 {
                dhd[k][c] = (-p2[c] + 8.0 * p1[c] - 8.0 * m1[c] + m2[c]) / (12.0 * eps);
            }
        }
        let levi = |a: usize, b: usize, c: usize| -> f64 {
            match (a, b, c) {
                (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
                (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
                _ => 0.0,
            }
        };
        let mut bm = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        bm[i][j] += levi(i, k, l) * (-0.5) * dhd[k][sym6(l, j)];
                    }
                }
            }
        }
        let b = std::array::from_fn(|c| {
            let (i, j) = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)][c];
            0.5 * (bm[i][j] + bm[j][i])
        });
        (e, b)
    }

    /// Test D3 (and the Ψ₄ part of Z4): Ψ₄ extracted from the evolved
    /// Teukolsky wave on a sphere of radius 2 at t = 1.5 converges to the
    /// analytic Ψ₄ at 4th order. There the wave is purely outgoing (the
    /// ingoing part F(t + r) is ~e^{−12}), so the magnetic part must double the
    /// electric one, |Ψ₄| = 2|E m̄m̄|: this fixes the sign convention of B.
    #[test]
    fn psi4_of_teukolsky_wave() {
        use crate::psi4::{electric_part, psi4_from_eb};
        use crate::sphere::SphereQuadrature;
        let (amp, half, t_end, radius) = (1e-8, 4.0, 1.5, 2.0);
        let sphere = SphereQuadrature::new(radius, 8);
        let data = move |t: f64| {
            move |x: [f64; 3]| {
                let hij = teukolsky_h(amp, t, x, 0);
                let hd = teukolsky_h(amp, t, x, 1);
                let g = [1.0 + hij[0], hij[1], hij[2], 1.0 + hij[3], hij[4], 1.0 + hij[5]];
                (g, hd.map(|v| -0.5 * v), 1.0, [0.0; 3])
            }
        };
        // analytic Ψ₄ on the sphere at time t, and the outgoing-wave check
        let analytic = |t: f64| {
            let mut exact = Vec::new();
            let (mut ratio_num, mut ratio_den) = (0.0, 0.0);
            for q in &sphere.nodes {
                let (e, b) = teukolsky_eb(amp, t, q.x);
                let p = psi4_from_eb(&e, &b, q.x);
                let pe = electric_part(&e, q.x);
                ratio_num += q.weight * (p[0] * p[0] + p[1] * p[1]);
                ratio_den += q.weight * 4.0 * (pe[0] * pe[0] + pe[1] * pe[1]);
                exact.push(p);
            }
            (exact, (ratio_num / ratio_den).sqrt())
        };
        let (_, outgoing) = analytic(t_end);
        // Even n keeps grid points off the origin and the z axis (0/0 in the data).
        let err = |n: usize| {
            let h = 2.0 * half / (n - 1) as f64;
            let mut z = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            z.fill_from_adm(data(0.0));
            let params = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: false, harmonic: false, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
            let dt = 0.25 * h;
            let steps = (t_end / dt).round() as usize;
            for _ in 0..steps {
                z.step_rk4(dt, &params, 0.0);
            }
            let (exact, _) = analytic(steps as f64 * dt);
            let scale = exact.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
            let w = z.weyl_fields();
            let mut e: f64 = 0.0;
            for (q, ex) in sphere.nodes.iter().zip(&exact) {
                let v: Vec<f64> = (0..12).map(|c| crate::sphere::interpolate(&w, n, h, 12, c, q.x).unwrap()).collect();
                let p = psi4_from_eb(&v[0..6].try_into().unwrap(), &v[6..12].try_into().unwrap(), q.x);
                let d = (p[0] - ex[0]).hypot(p[1] - ex[1]);
                assert!(d.is_finite(), "non-finite Ψ₄ at {:?}: {p:?} vs {ex:?}, E,B = {v:?}", q.x);
                e = e.max(d);
            }
            e / scale
        };
        let (e1, e2) = (err(32), err(64));
        let order = (e1 / e2).ln() / (63.0f64 / 31.0).ln();
        println!("D3 Ψ₄ of the Teukolsky wave (R = 2, t = 1.5): outgoing check |Ψ₄|/2|E m̄m̄| = {outgoing:.5}; relative error {e1:.2e} → {e2:.2e}, order {order:.2}");
        assert!((outgoing - 1.0).abs() < 1e-2, "outgoing wave must have |Ψ₄| = 2|E m̄m̄|: {outgoing}");
        assert!(order > 3.5, "order {order:.2}");
    }

    /// Coupling wiring: a uniform static E field (B = 0) on flat data is a
    /// solution of Maxwell's equations, and its stress–energy gives exact
    /// right-hand sides: K̂̇ = 4πα(S + ρ) = E², Θ̇ = −8πρ = −E²,
    /// Ã̇_ij = −8π S_ij^TF = 2E_iE_j − ⅔δ_ij E², and Ė = Ḃ = χ̇ = Γ̃̇ = 0.
    #[test]
    fn maxwell_coupling_wiring() {
        let ev = [0.3, 0.1, -0.2];
        let mut g = Z4cGrid::new_with_maxwell(9, 0.25, Z4cBoundary::Periodic);
        g.fill_from_adm(flat);
        g.fill_em(|_| (ev, [0.0; 3]));
        let params = Z4cParams { kappa1: 0.0, kappa2: 0.0, eta: 0.0, evolve_lapse: true, harmonic: false, evolve_shift: true, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
        let r = g.rhs(&params, 0.0);
        let p = g.base(4, 4, 4);
        let e2: f64 = ev.iter().map(|v| v * v).sum();
        assert!((r[p + Z_KHAT] - e2).abs() < 1e-14, "K̂̇ = {}", r[p + Z_KHAT]);
        assert!((r[p + Z_THETA] + e2).abs() < 1e-14, "Θ̇ = {}", r[p + Z_THETA]);
        for (c, &(i, j)) in crate::z4c::SYM6.iter().enumerate() {
            let expect = 2.0 * ev[i] * ev[j] - if i == j { 2.0 / 3.0 * e2 } else { 0.0 };
            assert!((r[p + crate::z4c::Z_AT + c] - expect).abs() < 1e-14, "Ã̇[{c}]");
        }
        for f in [Z_CHI, Z_GAM, Z_GAM + 1, Z_GAM + 2, Z_E, Z_E + 1, Z_E + 2, Z_B, Z_B + 1, Z_B + 2] {
            assert!(r[p + f].abs() < 1e-14, "field {f}: {}", r[p + f]);
        }
    }

    /// Test E1: a weak EM plane wave (A = 1e-6) on the coupled
    /// Einstein–Maxwell grid converges to the exact wave at 4th order; its
    /// gravitational effect is O(A²) and leaves the metric flat to 1e-10.
    #[test]
    fn maxwell_plane_wave_on_z4c_grid() {
        let amp = 1e-6;
        let run = |n: usize| {
            let h = 1.0 / n as f64;
            let mut g = Z4cGrid::new_with_maxwell(n, h, Z4cBoundary::Periodic);
            g.fill_from_adm(flat);
            g.fill_em(|x| {
                let c = (2.0 * PI * x[0]).cos();
                ([0.0, 0.0, amp * c], [0.0, -amp * c, 0.0])
            });
            let params = Z4cParams { kappa1: 0.02, kappa2: 0.0, eta: 0.0, evolve_lapse: true, harmonic: true, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
            let dt = 0.25 * h;
            let steps = (1.0 / dt).round() as usize;
            for _ in 0..steps {
                g.step_rk4(dt, &params, 0.0);
            }
            let t = steps as f64 * dt;
            let (mut err, mut metric): (f64, f64) = (0.0, 0.0);
            for ix in 0..n {
                let x = g.point(ix, 0, 0);
                let c = (2.0 * PI * (x[0] - t)).cos();
                err = err.max((g.get(ix, 0, 0, Z_E + 2) - amp * c).abs()).max((g.get(ix, 0, 0, Z_B + 1) + amp * c).abs());
                metric = metric.max((g.get(ix, 0, 0, Z_GT) / g.get(ix, 0, 0, Z_CHI) - 1.0).abs());
            }
            (err / amp, metric)
        };
        let ((e1, m1), (e2, m2)) = (run(10), run(20));
        let order = (e1 / e2).log2();
        println!("E1 EM wave on Z4c grid: relative error {e1:.2e} → {e2:.2e}, order {order:.2}; |γ_xx − 1| ≤ {:.1e}", m1.max(m2));
        assert!(order > 3.5, "order {order:.2}");
        assert!(m1.max(m2) < 1e-10, "metric disturbed by more than O(A²)");
    }

    /// Test E2: Einstein–Maxwell evolution of constraint-satisfying data for
    /// a moving EM pulse (M7b), with 1+log slicing, Gamma-driver shift and
    /// damping. The Maxwell constraints D_iE^i = 0 and D_iB^i = 0 on the
    /// evolving slice stay at truncation level and converge with resolution.
    #[test]
    fn maxwell_constraints_on_evolving_slice() {
        use crate::initial_data::solve_with_momentum;
        let (half, s, amp, t_end) = (6.0, 1.0, 0.3, 1.0);
        let em = move |x: [f64; 3]| {
            let g = amp * (-(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) / (s * s)).exp();
            let k = -2.0 / (s * s) * g;
            ([k * x[1], -k * x[0], 0.0], [0.0, k * x[2], -k * x[1]])
        };
        let run = |n: usize| {
            let h = 2.0 * half / (n - 1) as f64;
            let d = solve_with_momentum(n, h, em, 1e-13, 100);
            let idx = |x: [f64; 3]| {
                let i = |c: f64| ((c / h) + 0.5 * (n as f64 - 1.0)).round() as usize;
                (i(x[0]) * n + i(x[1])) * n + i(x[2])
            };
            let (psi, a_bar) = (d.psi.clone(), d.a_bar.clone());
            let mut g = Z4cGrid::new_with_maxwell(n, h, Z4cBoundary::Sommerfeld);
            g.fill_from_adm(|x| {
                let p = idx(x);
                let p4 = psi[p].powi(4);
                let k: Vec<f64> = a_bar[p].iter().map(|a| a / (psi[p] * psi[p])).collect();
                ([p4, 0.0, 0.0, p4, 0.0, p4], [k[0], k[1], k[2], k[3], k[4], k[5]], 1.0, [0.0; 3])
            });
            g.fill_em(|x| {
                let p6 = psi[idx(x)].powi(6);
                let (e, b) = em(x);
                ([e[0] / p6, e[1] / p6, e[2] / p6], [b[0] / p6, b[1] / p6, b[2] / p6])
            });
            let params = Z4cParams::default();
            let dt = 0.25 * h;
            for _ in 0..(t_end / dt).round() as usize {
                g.step_rk4(dt, &params, 0.1);
            }
            assert!(g.raw().iter().all(|v| v.is_finite()));
            (g.divergence_in_ball(Z_E, 2.0), g.divergence_in_ball(Z_B, 2.0))
        };
        let ((e1, b1), (e2, b2)) = (run(25), run(49));
        println!(
            "E2 at t = 1: div E {e1:.2e} → {e2:.2e} (order {:.2}), div B {b1:.2e} → {b2:.2e} (order {:.2})",
            (e1 / e2).log2(),
            (b1 / b2).log2()
        );
        assert!((e1 / e2).log2() > 2.5 && (b1 / b2).log2() > 2.5, "Maxwell constraints not converging");
    }

    #[test]
    #[ignore]
    fn diagnose_noise_growth() {
        let n = 12;
        let h = 1.0 / n as f64;
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Periodic);
        g.fill_from_adm(flat);
        let mut state: u64 = 0x2545F4914F6CDD1D;
        let flat_vals = g.raw().to_vec();
        for (i, v) in g.raw_mut().iter_mut().enumerate() {
            if i % F >= Z_BETA { continue; }
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
            *v += 1e-10 * r;
        }
        let groups = [("chi", 0, 1), ("gt", 1, 7), ("khat", 7, 8), ("at", 8, 14), ("theta", 14, 15), ("gam", 15, 18), ("alpha", 18, 19)];
        let params = Z4cParams { kappa1: 0.02, kappa2: 0.0, eta: 0.0, evolve_lapse: true, harmonic: true, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c };
        let dt = 0.25 * h;
        let per = (1.0 / dt).round() as usize;
        for c in 0..=20 {
            let mut line = format!("t={c:2}");
            for (name, a, b) in groups {
                let m = g.raw().chunks(F).zip(flat_vals.chunks(F)).map(|(r, f)| (a..b).map(|k| (r[k] - f[k]).abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
                line += &format!(" {name}={m:.1e}");
            }
            println!("{line}");
            for _ in 0..per { g.step_rk4(dt, &params, 0.1); }
        }
    }
}
