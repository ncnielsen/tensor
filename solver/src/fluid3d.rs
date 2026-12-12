//! Relativistic perfect fluid in 3D on a curved slice (roadmap 5b-2, first part): the Valencia
//! formulation on a *fixed* spacetime (Cowling approximation), and TOV stars as initial data.
//!
//! Conserved variables, densitized by √γ: D = √γ ρW, S_j = √γ ρhW² v_j, τ = √γ (ρhW² − p) − D, with
//! v^i the Eulerian velocity, W = 1/√(1 − v_i v^i), h = 1 + ε + p/ρ, p = (Γ − 1)ρε. Fluxes in direction a:
//! F^a = (D, S_j, τ)(αv^a − β^a) + √γ α p (0, δ^a_j, v^a); sources
//! S_{S_i} = √γ [−(τ + D)/√γ ∂_iα + (S_k/√γ) ∂_iβ^k + ½ α S^{jk} ∂_iγ_jk],
//! S_τ = √γ [α S^{jk} K_jk − (S^j/√γ) ∂_jα], with S^{jk} = ρhW² v^j v^k + p γ^{jk}.
//! Numerics as in [`crate::fluid`]: PLM reconstruction with the MC limiter of (ρ, v^i, p) along each
//! axis, the metric averaged to the faces, HLLE with the curved-space characteristic speeds, TVD RK3.
//! Outside the star an atmosphere: ρ ≥ ρ_atm, and cells at the floor are at rest.

#![allow(clippy::needless_range_loop)] // index loops follow the tensor notation

use crate::fluid::GammaLaw;
use crate::z4c_grid::Z4cGrid;

/// The metric at one point, fixed in time (Cowling).
#[derive(Clone, Copy, Debug)]
struct Metric {
    g: [f64; 6],
    gi: [f64; 6],
    sqrtg: f64,
    k: [f64; 6],
    alpha: f64,
    beta: [f64; 3],
    dalpha: [f64; 3],
    dbeta: [[f64; 3]; 3],
    dg: [[f64; 6]; 3],
}

const SYM: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

/// Primitive variables (ρ, v^1, v^2, v^3, p) and conserved (D, S_1, S_2, S_3, τ).
pub type Prim5 = [f64; 5];
pub type Cons5 = [f64; 5];

/// A fluid on the points of a cubic grid, on the fixed metric of that grid.
pub struct Fluid3d {
    pub eos: GammaLaw,
    pub n: usize,
    pub h: f64,
    pub rho_atm: f64,
    metric: Vec<Metric>,
    pub u: Vec<Cons5>,
    pub q: Vec<Prim5>,
}

fn lower(g: &[f64; 6], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| g[SYM[i][j]] * v[j]).sum())
}

impl Fluid3d {
    /// The fluid on the metric of `grid` (interior points; the outer 3 layers are left at the
    /// atmosphere), with primitives from `prim(x)`.
    pub fn new(eos: GammaLaw, grid: &Z4cGrid, rho_atm: f64, prim: impl Fn([f64; 3]) -> Prim5) -> Self {
        let (n, h) = (grid.n(), grid.h());
        let metric = Self::metric_from(grid);
        let mut f = Self { eos, n, h, rho_atm, metric, u: vec![[0.0; 5]; n * n * n], q: vec![[0.0; 5]; n * n * n] };
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let p = (ix * n + iy) * n + iz;
                    let mut q = prim(grid.point(ix, iy, iz));
                    if q[0] < rho_atm {
                        q = [rho_atm, 0.0, 0.0, 0.0, f.atm_pressure()];
                    }
                    f.q[p] = q;
                    f.u[p] = f.to_cons(&f.metric[p], &q);
                }
            }
        }
        f
    }

    /// The metric quantities the fluid needs at every point of `grid` (flat in the outer two
    /// layers, where the derivatives are not defined; the fluid there is atmosphere).
    fn metric_from(grid: &Z4cGrid) -> Vec<Metric> {
        let n = grid.n();
        let mut metric = Vec::with_capacity(n * n * n);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let inner = |i: usize| i >= 2 && i + 2 < n;
                    let (g, k, dg) = if inner(ix) && inner(iy) && inner(iz) { grid.adm_with_derivatives(ix, iy, iz) } else { ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], [[0.0; 6]; 3]) };
                    let (alpha, dalpha, beta, dbeta) = if inner(ix) && inner(iy) && inner(iz) { grid.gauge_with_derivatives(ix, iy, iz) } else { (1.0, [0.0; 3], [0.0; 3], [[0.0; 3]; 3]) };
                    let gi = crate::z4c::inverse(&g);
                    let sqrtg = crate::z4c::det(&g).sqrt();
                    metric.push(Metric { g, gi, sqrtg, k, alpha, beta, dalpha, dbeta, dg });
                }
            }
        }
        metric
    }

    /// Take the metric from `grid` (its current state): for a spacetime that evolves with the fluid.
    pub fn refresh_metric(&mut self, grid: &Z4cGrid) {
        assert_eq!(grid.n(), self.n);
        self.metric = Self::metric_from(grid);
    }

    /// The fluid's stress-energy as seen by the Eulerian observer, at every point, from the current
    /// primitives: ρ = ρ₀hW² − p, S_i = ρ₀hW² v_i, S_ij = ρ₀hW² v_i v_j + p γ_ij, S = γ^ij S_ij.
    pub fn stress_energy(&self) -> Vec<crate::z4c::Z4cMatter> {
        self.q
            .iter()
            .zip(&self.metric)
            .map(|(q, m)| {
                let v = [q[1], q[2], q[3]];
                let vl = lower(&m.g, v);
                let v2: f64 = (0..3).map(|i| v[i] * vl[i]).sum();
                let h = 1.0 + self.eos.gamma / (self.eos.gamma - 1.0) * q[4] / q[0];
                let e = q[0] * h / (1.0 - v2);
                let s_ij: [f64; 6] = std::array::from_fn(|c| {
                    let (i, j) = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)][c];
                    e * vl[i] * vl[j] + q[4] * m.g[c]
                });
                crate::z4c::Z4cMatter { rho: e - q[4], s_i: [e * vl[0], e * vl[1], e * vl[2]], s_ij, s: e * v2 + 3.0 * q[4] }
            })
            .collect()
    }

    fn atm_pressure(&self) -> f64 {
        // a cold atmosphere: the polytropic pressure of the floor density with K = 100 would be
        // arbitrary; use a tiny fixed specific internal energy instead
        (self.eos.gamma - 1.0) * self.rho_atm * 1e-6
    }

    fn to_cons(&self, m: &Metric, q: &Prim5) -> Cons5 {
        let v = [q[1], q[2], q[3]];
        let vl = lower(&m.g, v);
        let v2: f64 = (0..3).map(|i| v[i] * vl[i]).sum();
        let w2 = 1.0 / (1.0 - v2);
        let h = 1.0 + self.eos.gamma / (self.eos.gamma - 1.0) * q[4] / q[0];
        let rhw2 = q[0] * h * w2;
        let d = q[0] * w2.sqrt();
        [m.sqrtg * d, m.sqrtg * rhw2 * vl[0], m.sqrtg * rhw2 * vl[1], m.sqrtg * rhw2 * vl[2], m.sqrtg * (rhw2 - q[4] - d)]
    }

    /// Primitives from conserved variables (undensitized and reduced to the 1D problem: the
    /// magnitude of S fixes |v|, its direction v_i). Below the floor: atmosphere.
    fn to_prim(&self, m: &Metric, u: &Cons5, guess: &Prim5) -> Result<Prim5, String> {
        let s = [u[1] / m.sqrtg, u[2] / m.sqrtg, u[3] / m.sqrtg];
        let (d, tau) = (u[0] / m.sqrtg, u[4] / m.sqrtg);
        // cells near the floor are atmosphere (a factor 100 of margin keeps the recovery away from
        // the round-off regime τ ≪ D)
        if d <= 100.0 * self.rho_atm || tau <= 0.0 {
            return Ok([self.rho_atm, 0.0, 0.0, 0.0, self.atm_pressure()]);
        }
        let su: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| m.gi[SYM[i][j]] * s[j]).sum());
        let smag = (0..3).map(|i| s[i] * su[i]).sum::<f64>().sqrt();
        // a state whose momentum exceeds its energy (|S| ≥ τ + D: faster than light, from truncation
        // error at a violent surface) has no primitives: cap |S| just below the limit, keeping its direction
        let lim = (1.0 - 1e-10) * (tau + d);
        let (smag, su) = if smag > lim {
            let f = lim / smag;
            (lim, [su[0] * f, su[1] * f, su[2] * f])
        } else {
            (smag, su)
        };
        let q1 = match self.eos.to_prim(&crate::fluid::Cons { d, s: smag, tau }, guess[4]) {
            Ok(q) => q,
            // at low density (the star's surface layer) a failed recovery is reset to atmosphere;
            // inside the matter it is an error
            Err(_) if d < 1e4 * self.rho_atm => return Ok([self.rho_atm, 0.0, 0.0, 0.0, self.atm_pressure()]),
            // a thin surface layer (up to 10⁶ ρ_atm) can be left by truncation error with less energy
            // than its motion needs (negative internal energy): no pressure fits. Cold recovery: the
            // atmosphere's specific internal energy, density and velocity from D and S
            Err(_) if d < 1e6 * self.rho_atm => {
                let p = (self.eos.gamma - 1.0) * d * 1e-6;
                let e = tau + d + p;
                let v = (smag / e).min(1.0 - 1e-10);
                crate::fluid::Prim { rho: d * (1.0 - v * v).sqrt(), v, p }
            }
            Err(e) => return Err(format!("con2prim at D = {d:e}: {e}")),
        };
        if q1.rho < self.rho_atm {
            return Ok([self.rho_atm, 0.0, 0.0, 0.0, self.atm_pressure()]);
        }
        // v^i = S^i / (τ + D + p)
        let e = tau + d + q1.p;
        Ok([q1.rho, su[0] / e, su[1] / e, su[2] / e, q1.p])
    }

    fn mean(a: &Metric, b: &Metric) -> Metric {
        let av = |x: f64, y: f64| 0.5 * (x + y);
        let g: [f64; 6] = std::array::from_fn(|c| av(a.g[c], b.g[c]));
        Metric {
            g,
            gi: crate::z4c::inverse(&g),
            sqrtg: crate::z4c::det(&g).sqrt(),
            k: std::array::from_fn(|c| av(a.k[c], b.k[c])),
            alpha: av(a.alpha, b.alpha),
            beta: std::array::from_fn(|i| av(a.beta[i], b.beta[i])),
            dalpha: [0.0; 3],
            dbeta: [[0.0; 3]; 3],
            dg: [[0.0; 6]; 3],
        }
    }

    /// Flux of the conserved variables through a face normal to axis `a`, and the speeds.
    fn flux(&self, m: &Metric, q: &Prim5, a: usize) -> (Cons5, f64, f64) {
        let u = self.to_cons(m, q);
        let v = [q[1], q[2], q[3]];
        let vt = m.alpha * v[a] - m.beta[a];
        let mut f = [u[0] * vt, u[1] * vt, u[2] * vt, u[3] * vt, u[4] * vt];
        f[1 + a] += m.sqrtg * m.alpha * q[4];
        f[4] += m.sqrtg * m.alpha * q[4] * v[a];
        // characteristic speeds (Font et al.)
        let vl = lower(&m.g, v);
        let v2: f64 = (0..3).map(|i| v[i] * vl[i]).sum::<f64>().min(1.0 - 1e-15);
        let h = 1.0 + self.eos.gamma / (self.eos.gamma - 1.0) * q[4] / q[0];
        let c2 = (self.eos.gamma * q[4] / (q[0] * h)).min(1.0);
        let gaa = m.gi[SYM[a][a]];
        let root = (c2 * (1.0 - v2) * (gaa * (1.0 - v2 * c2) - v[a] * v[a] * (1.0 - c2))).max(0.0).sqrt();
        let den = 1.0 - v2 * c2;
        let lm = m.alpha / den * (v[a] * (1.0 - c2) - root) - m.beta[a];
        let lp = m.alpha / den * (v[a] * (1.0 - c2) + root) - m.beta[a];
        (f, lm, lp)
    }

    /// Geometric source terms at a point.
    fn source(&self, m: &Metric, q: &Prim5, u: &Cons5) -> Cons5 {
        let v = [q[1], q[2], q[3]];
        let vl = lower(&m.g, v);
        let v2: f64 = (0..3).map(|i| v[i] * vl[i]).sum();
        let w2 = 1.0 / (1.0 - v2);
        let h = 1.0 + self.eos.gamma / (self.eos.gamma - 1.0) * q[4] / q[0];
        let rhw2 = q[0] * h * w2;
        let sup = |j: usize, k: usize| rhw2 * v[j] * v[k] + q[4] * m.gi[SYM[j][k]];
        let (d, tau) = (u[0] / m.sqrtg, u[4] / m.sqrtg);
        let s = [u[1] / m.sqrtg, u[2] / m.sqrtg, u[3] / m.sqrtg];
        let mut out = [0.0; 5];
        for i in 0..3 {
            let mut v = -(tau + d) * m.dalpha[i];
            for k in 0..3 {
                v += s[k] * m.dbeta[i][k];
            }
            for j in 0..3 {
                for k in 0..3 {
                    v += 0.5 * m.alpha * sup(j, k) * m.dg[i][SYM[j][k]];
                }
            }
            out[1 + i] = m.sqrtg * v;
        }
        let mut st = 0.0;
        for j in 0..3 {
            for k in 0..3 {
                st += m.alpha * sup(j, k) * m.k[SYM[j][k]];
            }
            let sj: f64 = (0..3).map(|k| m.gi[SYM[j][k]] * s[k]).sum();
            st -= sj * m.dalpha[j];
        }
        out[4] = m.sqrtg * st;
        out
    }

    fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (ix * self.n + iy) * self.n + iz
    }

    /// d u/dt for the state `u` (interior points from 3 to n − 3; the rest stays fixed).
    fn rhs(&mut self, u: &[Cons5]) -> Result<Vec<Cons5>, String> {
        let n = self.n;
        let total = n * n * n;
        let mut q = self.q.clone();
        for p in 0..total {
            q[p] = self.to_prim(&self.metric[p], &u[p], &self.q[p])?;
        }
        self.q.clone_from(&q);
        let mc = |a: f64, b: f64, c: f64| {
            let (dl, dr) = (b - a, c - b);
            if dl * dr <= 0.0 { 0.0 } else { dl.signum() * (2.0 * dl.abs()).min(2.0 * dr.abs()).min(0.5 * (dl + dr).abs()) }
        };
        let mut out = vec![[0.0; 5]; total];
        let (lo, hi) = (3, n - 3);
        for axis in 0..3 {
            let step = |ix: usize, iy: usize, iz: usize, k: isize| -> usize {
                let mut c = [ix as isize, iy as isize, iz as isize];
                c[axis] += k;
                (c[0] as usize * n + c[1] as usize) * n + c[2] as usize
            };
            for ix in lo..hi {
                for iy in lo..hi {
                    for iz in lo..hi {
                        let p = self.idx(ix, iy, iz);
                        // fluxes through the faces at −½ and +½ along `axis`
                        let mut face = [[0.0; 5]; 2];
                        for (fi, off) in [(0usize, 0isize), (1, 1)] {
                            let (a, b, c, d) = (step(ix, iy, iz, off - 2), step(ix, iy, iz, off - 1), step(ix, iy, iz, off), step(ix, iy, iz, off + 1));
                            let l: Prim5 = std::array::from_fn(|v| q[b][v] + 0.5 * mc(q[a][v], q[b][v], q[c][v]));
                            let r: Prim5 = std::array::from_fn(|v| q[c][v] - 0.5 * mc(q[b][v], q[c][v], q[d][v]));
                            let l = if l[0] > 0.0 && l[4] > 0.0 { l } else { q[b] };
                            let r = if r[0] > 0.0 && r[4] > 0.0 { r } else { q[c] };
                            let mf = Self::mean(&self.metric[b], &self.metric[c]);
                            let (fl, lml, lpl) = self.flux(&mf, &l, axis);
                            let (fr, lmr, lpr) = self.flux(&mf, &r, axis);
                            let (sl, sr) = (lml.min(lmr).min(0.0), lpl.max(lpr).max(0.0));
                            let (ul, ur) = (self.to_cons(&mf, &l), self.to_cons(&mf, &r));
                            face[fi] = std::array::from_fn(|v| if sr - sl > 0.0 { (sr * fl[v] - sl * fr[v] + sl * sr * (ur[v] - ul[v])) / (sr - sl) } else { 0.0 });
                        }
                        for v in 0..5 {
                            out[p][v] -= (face[1][v] - face[0][v]) / self.h;
                        }
                    }
                }
            }
        }
        for ix in lo..hi {
            for iy in lo..hi {
                for iz in lo..hi {
                    let p = self.idx(ix, iy, iz);
                    let s = self.source(&self.metric[p], &q[p], &u[p]);
                    for v in 0..5 {
                        out[p][v] += s[v];
                    }
                }
            }
        }
        Ok(out)
    }

    /// One TVD RK3 step.
    pub fn step(&mut self, dt: f64) -> Result<(), String> {
        let lin = |a: &[Cons5], ca: f64, b: &[Cons5], cb: f64, k: &[Cons5], ck: f64| -> Vec<Cons5> {
            a.iter().zip(b).zip(k).map(|((a, b), k)| std::array::from_fn(|v| ca * a[v] + cb * b[v] + ck * k[v])).collect()
        };
        let u0 = self.u.clone();
        let k0 = self.rhs(&u0)?;
        let u1 = lin(&u0, 1.0, &u0, 0.0, &k0, dt);
        let k1 = self.rhs(&u1)?;
        let u2 = lin(&u0, 0.75, &u1, 0.25, &k1, 0.25 * dt);
        let k2 = self.rhs(&u2)?;
        self.u = lin(&u0, 1.0 / 3.0, &u2, 2.0 / 3.0, &k2, 2.0 / 3.0 * dt);
        self.update_primitives()
    }

    /// Primitives from the conserved variables; atmosphere cells made consistent.
    fn update_primitives(&mut self) -> Result<(), String> {
        for p in 0..self.u.len() {
            self.q[p] = self.to_prim(&self.metric[p], &self.u[p], &self.q[p])?;
            // keep atmosphere cells consistent
            if self.q[p][0] <= self.rho_atm && self.q[p][1..4].iter().all(|v| *v == 0.0) {
                self.u[p] = self.to_cons(&self.metric[p], &self.q[p]);
            }
        }
        Ok(())
    }

    /// Total rest mass ∫ D d³x (D densitized).
    pub fn rest_mass(&self) -> f64 {
        self.u.iter().map(|u| u[0]).sum::<f64>() * self.h.powi(3)
    }

    /// Central rest-mass density (the grid point nearest the origin).
    pub fn central_density(&self) -> f64 {
        let c = (self.n - 1) / 2;
        self.q[self.idx(c, c, c)][0]
    }
}

/// The fluid and Z4c evolved together (roadmap 5b-2): at every stage the fluid takes the metric
/// of the current Z4c state and Z4c takes the fluid's stress-energy as its source; both advance
/// with the same TVD RK3 step.
pub struct FluidZ4c {
    pub grid: Z4cGrid,
    pub fluid: Fluid3d,
    pub params: crate::z4c::Z4cParams,
    pub eps_ko: f64,
}

impl FluidZ4c {
    fn rates(&mut self) -> Result<(Vec<f64>, Vec<Cons5>), String> {
        self.fluid.refresh_metric(&self.grid);
        let u = self.fluid.u.clone();
        let kf = self.fluid.rhs(&u)?;
        self.grid.set_source(Some(std::sync::Arc::new(self.fluid.stress_energy())));
        let kz = self.grid.rhs(&self.params, self.eps_ko);
        Ok((kz, kf))
    }

    /// One TVD RK3 step of both.
    pub fn step(&mut self, dt: f64) -> Result<(), String> {
        let (z0, u0) = (self.grid.raw().to_vec(), self.fluid.u.clone());
        let comb = |a: f64, x: &[f64], b: f64, y: &[f64], c: f64, k: &[f64], out: &mut [f64]| {
            for i in 0..out.len() {
                out[i] = a * x[i] + b * y[i] + c * k[i];
            }
        };
        let combf = |a: f64, x: &[Cons5], b: f64, y: &[Cons5], c: f64, k: &[Cons5]| -> Vec<Cons5> {
            x.iter().zip(y).zip(k).map(|((x, y), k)| std::array::from_fn(|v| a * x[v] + b * y[v] + c * k[v])).collect()
        };
        let (kz, kf) = self.rates()?;
        comb(1.0, &z0, 0.0, &z0, dt, &kz, self.grid.raw_mut());
        self.fluid.u = combf(1.0, &u0, 0.0, &u0, dt, &kf);
        let (z1, u1) = (self.grid.raw().to_vec(), self.fluid.u.clone());
        let (kz, kf) = self.rates()?;
        comb(0.75, &z0, 0.25, &z1, 0.25 * dt, &kz, self.grid.raw_mut());
        self.fluid.u = combf(0.75, &u0, 0.25, &u1, 0.25 * dt, &kf);
        let (z2, u2) = (self.grid.raw().to_vec(), self.fluid.u.clone());
        let (kz, kf) = self.rates()?;
        comb(1.0 / 3.0, &z0, 2.0 / 3.0, &z2, 2.0 / 3.0 * dt, &kz, self.grid.raw_mut());
        self.fluid.u = combf(1.0 / 3.0, &u0, 2.0 / 3.0, &u2, 2.0 / 3.0 * dt, &kf);
        self.fluid.refresh_metric(&self.grid);
        self.fluid.update_primitives()
    }
}

/// A TOV star with a polytropic equation of state p = K ρ^Γ, in isotropic coordinates.
pub struct Tov {
    pub k: f64,
    pub gamma: f64,
    /// Areal radius, mass, potential ν (α = e^ν), pressure; on a fine radial grid to the surface.
    r: Vec<f64>,
    rbar: Vec<f64>,
    nu: Vec<f64>,
    p: Vec<f64>,
    pub mass: f64,
    pub radius: f64,
    pub radius_isotropic: f64,
    /// Rest (baryon) mass ∫ ρ √γ u^t α d³x = ∫ 4π r² ρ / √(1 − 2m/r) dr.
    pub rest_mass: f64,
}

impl Tov {
    /// Integrate the TOV equations from the centre with density `rho_c` (RK4 in areal radius),
    /// then the isotropic radius r̄: d ln r̄ / dr = 1/(r √(1 − 2m/r)), matched to Schwarzschild outside.
    pub fn solve(k: f64, gamma: f64, rho_c: f64) -> Self {
        let eps_of = |p: f64| {
            let rho = (p / k).powf(1.0 / gamma);
            rho + p / (gamma - 1.0) // total energy density e = ρ(1 + ε)
        };
        let dr = 1e-4;
        let rhs = |r: f64, y: [f64; 5]| -> [f64; 5] {
            // y = (m, p, ν, ln r̄, rest mass)
            let (m, p) = (y[0], y[1].max(0.0));
            let e = eos_e(p, k, gamma);
            let dm = 4.0 * std::f64::consts::PI * r * r * e;
            let dnu = (m + 4.0 * std::f64::consts::PI * r * r * r * p) / (r * (r - 2.0 * m));
            let dp = -(e + p) * dnu;
            let dln = 1.0 / (r * (1.0 - 2.0 * m / r).sqrt());
            // rest mass: ∫ 4π r² ρ / √(1 − 2m/r) dr (each component integrates independently)
            let dm0 = 4.0 * std::f64::consts::PI * r * r * (p / k).powf(1.0 / gamma) / (1.0 - 2.0 * m / r).sqrt();
            [dm, dp, dnu, dln, dm0]
        };
        fn eos_e(p: f64, k: f64, gamma: f64) -> f64 {
            let rho = (p / k).powf(1.0 / gamma);
            rho + p / (gamma - 1.0)
        }
        let _ = eps_of;
        let p_c = k * rho_c.powf(gamma);
        // start a little off the centre with the series m ≈ 4π e_c r³/3
        let r0 = dr;
        let e_c = eos_e(p_c, k, gamma);
        let mut y = [4.0 / 3.0 * std::f64::consts::PI * e_c * r0 * r0 * r0, p_c, 0.0, r0.ln(), 4.0 / 3.0 * std::f64::consts::PI * rho_c * r0 * r0 * r0];
        let mut r = r0;
        let (mut rs, mut rbs, mut nus, mut ps) = (vec![0.0], vec![0.0], vec![0.0], vec![p_c]);
        while y[1] > 1e-14 * p_c {
            let k1 = rhs(r, y);
            let y2: [f64; 5] = std::array::from_fn(|i| y[i] + 0.5 * dr * k1[i]);
            let k2 = rhs(r + 0.5 * dr, y2);
            let y3: [f64; 5] = std::array::from_fn(|i| y[i] + 0.5 * dr * k2[i]);
            let k3 = rhs(r + 0.5 * dr, y3);
            let y4: [f64; 5] = std::array::from_fn(|i| y[i] + dr * k3[i]);
            let k4 = rhs(r + dr, y4);
            let next: [f64; 5] = std::array::from_fn(|i| y[i] + dr / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
            if next[1] <= 0.0 {
                break;
            }
            y = next;
            r += dr;
            rs.push(r);
            rbs.push(y[3]);
            nus.push(y[2]);
            ps.push(y[1]);
        }
        let (mass, radius) = (y[0], r);
        // match: outside, r̄ = (r − M + √(r² − 2Mr))/2 and e^{2ν} = 1 − 2M/r
        let rbar_s = 0.5 * (radius - mass + (radius * radius - 2.0 * mass * radius).sqrt());
        let shift_ln = rbar_s.ln() - y[3];
        let shift_nu = 0.5 * (1.0 - 2.0 * mass / radius).ln() - y[2];
        let rbar: Vec<f64> = rbs.iter().enumerate().map(|(i, l)| if i == 0 { 0.0 } else { (l + shift_ln).exp() }).collect();
        let nu: Vec<f64> = nus.iter().map(|v| v + shift_nu).collect();
        Self { k, gamma, r: rs, rbar, nu, p: ps, mass, radius, radius_isotropic: rbar_s, rest_mass: y[4] }
    }

    /// ADM data (γ_ij, K_ij = 0, α, β = 0) and the primitives at isotropic position x.
    pub fn at(&self, x: [f64; 3]) -> (([f64; 6], [f64; 6], f64, [f64; 3]), Prim5) {
        let rb = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        let (r, nu, p) = if rb >= self.radius_isotropic {
            // Schwarzschild in isotropic coordinates
            let psi = 1.0 + self.mass / (2.0 * rb);
            let r = rb * psi * psi;
            (r, 0.5 * (1.0 - 2.0 * self.mass / r).ln(), 0.0)
        } else {
            // interpolate the interior tables in r̄ (linear; the radial grid is fine)
            let i = self.rbar.partition_point(|&v| v < rb).clamp(1, self.rbar.len() - 1);
            let w = (rb - self.rbar[i - 1]) / (self.rbar[i] - self.rbar[i - 1]).max(1e-300);
            let lerp = |a: &[f64]| a[i - 1] + w * (a[i] - a[i - 1]);
            (lerp(&self.r), lerp(&self.nu), lerp(&self.p).max(0.0))
        };
        let psi4 = if rb > 0.0 { (r / rb).powi(2) } else { (self.r[1] / self.rbar[1]).powi(2) };
        let rho = (p / self.k).powf(1.0 / self.gamma);
        (([psi4, 0.0, 0.0, psi4, 0.0, psi4], [0.0; 6], nu.exp(), [0.0; 3]), [rho, 0.0, 0.0, 0.0, p])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::z4c_grid::Z4cBoundary;

    /// The classic test star (K = 100, Γ = 2, ρ_c = 1.28e-3): gravitational mass ≈ 1.400 and areal
    /// radius ≈ 9.59 (in units G = c = M_sun = 1).
    #[test]
    fn tov_mass_and_radius() {
        let t = Tov::solve(100.0, 2.0, 1.28e-3);
        println!("TOV: M = {:.4}, R = {:.4} (areal), {:.4} (isotropic)", t.mass, t.radius, t.radius_isotropic);
        assert!((t.mass - 1.400).abs() < 0.005, "M = {}", t.mass);
        assert!((t.radius - 9.59).abs() < 0.05, "R = {}", t.radius);
    }

    /// The star on its own fixed spacetime (Cowling): it stays in equilibrium (central density within a
    /// few per cent at this coarse resolution) and the rest mass is conserved while no matter leaves.
    #[test]
    #[ignore = "a few minutes; run with --ignored"]
    fn tov_star_stays_in_equilibrium_in_cowling() {
        let tov = Tov::solve(100.0, 2.0, 1.28e-3);
        let (n, h) = (49, 0.5);
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
        g.fill_from_adm(|x| tov.at(x).0);
        let eos = GammaLaw { gamma: 2.0 };
        let mut f = Fluid3d::new(eos, &g, 1e-10, |x| tov.at(x).1);
        let (rho0, m0) = (f.central_density(), f.rest_mass());
        // the published rest mass of this star is 1.506 (Font et al. 2002); 1% at this coarse grid
        assert!((m0 / 1.506 - 1.0).abs() < 0.01, "rest mass {m0}");
        let dt = 0.25 * h;
        let mut maxdev = 0.0f64;
        for s in 1..=(20.0 / dt) as usize {
            f.step(dt).unwrap();
            if s % 8 == 0 {
                maxdev = maxdev.max((f.central_density() / rho0 - 1.0).abs());
            }
        }
        let m1 = f.rest_mass();
        println!("TOV Cowling to t = 20: max |ρ_c/ρ_c(0) − 1| = {maxdev:.3e}, rest mass {m0:.5} → {m1:.5}");
        assert!(maxdev < 0.05, "central density drifts by {maxdev}");
        assert!((m1 / m0 - 1.0).abs() < 1e-3, "rest mass {m0} → {m1}");
    }

    /// The star with its spacetime evolving (fluid and Z4c coupled): it stays in equilibrium, the
    /// lapse at the centre holds its TOV value, and the rest mass is conserved.
    #[test]
    #[ignore = "a few minutes; run with --ignored"]
    fn tov_star_stays_in_equilibrium_with_z4c() {
        let tov = Tov::solve(100.0, 2.0, 1.28e-3);
        // the grid can be refined from outside for the convergence check: NR_TOV_N, NR_TOV_H
        let n: usize = std::env::var("NR_TOV_N").ok().and_then(|v| v.parse().ok()).unwrap_or(49);
        let h: f64 = std::env::var("NR_TOV_H").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
        g.fill_from_adm(|x| tov.at(x).0);
        let eos = GammaLaw { gamma: 2.0 };
        let fluid = Fluid3d::new(eos, &g, 1e-10, |x| tov.at(x).1);
        let c = (n - 1) / 2;
        let alpha0 = g.get(c, c, c, crate::z4c::Z_ALPHA);
        let mut fz = FluidZ4c { grid: g, fluid, params: crate::z4c::Z4cParams::default(), eps_ko: 0.1 };
        let (rho0, m0) = (fz.fluid.central_density(), fz.fluid.rest_mass());
        let dt = 0.25 * h;
        let (mut maxdev, mut maxda) = (0.0f64, 0.0f64);
        for s in 1..=(20.0 / dt) as usize {
            fz.step(dt).unwrap();
            if s % 8 == 0 {
                maxdev = maxdev.max((fz.fluid.central_density() / rho0 - 1.0).abs());
                maxda = maxda.max((fz.grid.get(c, c, c, crate::z4c::Z_ALPHA) / alpha0 - 1.0).abs());
            }
        }
        let m1 = fz.fluid.rest_mass();
        println!("TOV with Z4c (n = {n}, h = {h}) to t = 20: max |ρ_c/ρ_c(0) − 1| = {maxdev:.3e}, max |α_c/α_c(0) − 1| = {maxda:.3e} (α_c(0) = {alpha0:.4}), rest mass {m0:.5} → {m1:.5}");
        assert!(maxdev < 0.05, "central density drifts by {maxdev}");
        assert!(maxda < 0.05, "central lapse drifts by {maxda}");
        assert!((m1 / m0 - 1.0).abs() < 1e-3, "rest mass {m0} → {m1}");
    }

    /// On flat space a 3D shock tube along x agrees with the 1D solver.
    #[test]
    fn flat_shock_tube_matches_one_dimension() {
        let (n, h) = (41, 0.025);
        let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
        g.fill_from_adm(|_| ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], 1.0, [0.0; 3]));
        let eos = GammaLaw { gamma: 5.0 / 3.0 };
        let left = |x: [f64; 3]| if x[0] < 0.0 { [10.0, 0.0, 0.0, 0.0, 13.33] } else { [1.0, 0.0, 0.0, 0.0, 1e-6] };
        let mut f = Fluid3d::new(eos, &g, 1e-12, left);
        let dt = 0.25 * h;
        for _ in 0..40 {
            f.step(dt).unwrap();
        }
        let c = (n - 1) / 2;
        let mut one = crate::fluid::Fluid1d::new(eos, h, false, (0..n).map(|i| { let q = left(g.point(i, c, c)); crate::fluid::Prim { rho: q[0], v: q[1], p: q[4] } }).collect());
        for _ in 0..40 {
            one.step(dt).unwrap();
        }
        let mut diff = 0.0f64;
        for i in 8..n - 8 {
            diff = diff.max((f.q[f.idx(i, c, c)][0] - one.q[i].rho).abs() / 10.0);
        }
        println!("3D vs 1D shock tube: max relative density difference {diff:.2e}");
        assert!(diff < 1e-6, "{diff}");
    }
}
