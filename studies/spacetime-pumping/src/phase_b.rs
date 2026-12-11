//! Phase B infrastructure: the linear pump experiment (research plan, M4).
//!
//! # Design decisions (recorded in the plan)
//!
//! 1. **Emitters inject packets during the run.** Maxwell's equations are
//!    linear, so a packet can be added to the grid at the moment it leaves its
//!    emitter. The box then only has to contain the ring, independent of the
//!    number of cycles and the firing interval. (Placing the whole train in
//!    the initial data needs a box that grows with the train's duration.)
//! 2. **One electromagnetic field per emitter, gravity from the interaction.**
//!    Each emitter's packets are evolved as a separate EM field E_g, B_g.
//!    Packets of the same emitter never overlap, so each group's
//!    stress–energy is the sum of its packets' own. Gravity is driven by the
//!    *interaction* stress–energy
//!    ```text
//!      T_int = T(Σ_g E_g, Σ_g B_g) − Σ_g T(E_g, B_g),
//!    ```
//!    which is conserved (a difference of conserved tensors of vacuum
//!    Maxwell fields) and non-zero only where packets of different emitters
//!    overlap. The excluded part is each free packet's own field, which moves
//!    with it; the collective field the hypotheses are about comes from
//!    T_int. Because T_int(0) = 0, zero gravitational initial data is exactly
//!    consistent (no "junk" radiation), and packets crossing an extraction
//!    sphere do not contaminate the gravitational fluxes.
//!
//! # Grid
//!
//! n³ points, grid-centred coordinates, stride 6G + 20:
//! `[E_0, B_0, …, E_{G−1}, B_{G−1}, h̄ (10), Π (10)]`. 4th-order stencils,
//! RK4, optional Kreiss–Oliger dissipation, Sommerfeld boundaries on every
//! field (3-cell band).

use crate::pump::{PumpProtocol, WavePacket};
use crate::spectral::{one_way_magnetic_field, C};
use rayon::prelude::*;
use numerical_relativity::boundary::{coord, sommerfeld_rhs, RadiativeField};
use numerical_relativity::flux::{sphere_fluxes_raw, FieldLayout, Fluxes};
use numerical_relativity::linear::{em_stress_energy, sym_index};
use numerical_relativity::sphere::SphereQuadrature;
use std::f64::consts::PI;

const BAND: usize = 3;

/// Grid with G electromagnetic groups and the linear gravitational field.
#[derive(Clone)]
pub struct GroupGrid {
    n: usize,
    h: f64,
    groups: usize,
    stride: usize,
    data: Vec<f64>,
}

impl GroupGrid {
    pub fn new(n: usize, h: f64, groups: usize) -> Self {
        assert!(n > 2 * BAND && groups >= 1);
        let stride = 6 * groups + 20;
        Self { n, h, groups, stride, data: vec![0.0; n * n * n * stride] }
    }

    pub fn n(&self) -> usize { self.n }
    pub fn h(&self) -> f64 { self.h }
    pub fn groups(&self) -> usize { self.groups }
    pub fn stride(&self) -> usize { self.stride }
    pub fn raw(&self) -> &[f64] { &self.data }

    /// Offset of group g's E (B follows at +3).
    pub fn off_em(&self, g: usize) -> usize { 6 * g }
    pub fn off_h(&self) -> usize { 6 * self.groups }
    pub fn off_p(&self) -> usize { 6 * self.groups + 10 }

    pub fn layout(&self) -> FieldLayout {
        FieldLayout { stride: self.stride, e: None, b: None, hbar: self.off_h(), pi: self.off_p() }
    }

    #[inline]
    fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        ((ix * self.n + iy) * self.n + iz) * self.stride
    }

    pub fn get(&self, ix: usize, iy: usize, iz: usize, f: usize) -> f64 {
        self.data[self.idx(ix, iy, iz) + f]
    }

    pub fn set(&mut self, ix: usize, iy: usize, iz: usize, f: usize, v: f64) {
        let i = self.idx(ix, iy, iz);
        self.data[i + f] = v;
    }

    pub fn point(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        [coord(ix, self.n, self.h), coord(iy, self.n, self.h), coord(iz, self.n, self.h)]
    }

    /// Total E and B (sum over groups) at a point.
    fn total_em(&self, base: usize) -> ([f64; 3], [f64; 3]) {
        let mut e = [0.0; 3];
        let mut b = [0.0; 3];
        for g in 0..self.groups {
            let o = base + 6 * g;
            for k in 0..3 {
                e[k] += self.data[o + k];
                b[k] += self.data[o + 3 + k];
            }
        }
        (e, b)
    }

    /// Interaction stress–energy T_int = T(ΣE, ΣB) − Σ T(E_g, B_g).
    fn interaction_stress(&self, base: usize) -> [f64; 10] {
        let (e, b) = self.total_em(base);
        let mut t = em_stress_energy(e, b);
        for g in 0..self.groups {
            let o = base + 6 * g;
            let tg = em_stress_energy(
                [self.data[o], self.data[o + 1], self.data[o + 2]],
                [self.data[o + 3], self.data[o + 4], self.data[o + 5]],
            );
            for a in 0..10 {
                t[a] -= tg[a];
            }
        }
        t
    }

    /// Add a one-way wave packet to group `g`. The packet's complex field is
    /// built on a sub-cube around its centre (half-width 4σ + λ, clamped to
    /// the grid) and B is obtained spectrally there; the Gaussian tail outside
    /// the sub-cube is below e^{−16}.
    pub fn inject(&mut self, g: usize, packet: &WavePacket) {
        let n = self.n;
        let lambda = 2.0 * PI / packet.wavenumber();
        let half = 4.0 * packet.sigma + lambda;
        let m = ((2.0 * half / self.h).ceil() as usize + 1).min(n);
        let start = |c: f64| -> usize {
            let s = (c - half) / self.h + 0.5 * (n as f64 - 1.0);
            (s.round().max(0.0) as usize).min(n - m)
        };
        let (sx, sy, sz) = (start(packet.centre[0]), start(packet.centre[1]), start(packet.centre[2]));
        let npts = m * m * m;
        let mut e_c = [vec![C::default(); npts], vec![C::default(); npts], vec![C::default(); npts]];
        for p in 0..npts {
            let (a, b, c) = (p / (m * m), (p / m) % m, p % m);
            let e = packet.complex_e(self.point(sx + a, sy + b, sz + c));
            for k in 0..3 {
                e_c[k][p] = e[k];
            }
        }
        let b_c = one_way_magnetic_field(&e_c, m, self.h);
        let off = self.off_em(g);
        for p in 0..npts {
            let (a, b, c) = (p / (m * m), (p / m) % m, p % m);
            let i = self.idx(sx + a, sy + b, sz + c) + off;
            for k in 0..3 {
                self.data[i + k] += e_c[k][p].re;
                self.data[i + 3 + k] += b_c[k][p].re;
            }
        }
    }

    // ----- finite differences (4th order) -----

    #[inline]
    fn at(&self, ix: usize, iy: usize, iz: usize, axis: usize, k: isize, f: usize) -> f64 {
        let (x, y, z) = match axis {
            0 => ((ix as isize + k) as usize, iy, iz),
            1 => (ix, (iy as isize + k) as usize, iz),
            _ => (ix, iy, (iz as isize + k) as usize),
        };
        self.data[self.idx(x, y, z) + f]
    }

    #[inline]
    fn d1(&self, ix: usize, iy: usize, iz: usize, axis: usize, f: usize) -> f64 {
        let u = |k| self.at(ix, iy, iz, axis, k, f);
        (-u(2) + 8.0 * u(1) - 8.0 * u(-1) + u(-2)) / (12.0 * self.h)
    }

    /// Time derivative of every field.
    ///
    /// Hot loop: neighbours are addressed with precomputed strides (one
    /// multiply-free offset per access). Kreiss–Oliger dissipation is applied
    /// to the gravitational fields only; the EM fields are smooth solutions of
    /// a linear equation and need none (the Maxwell tests run without it).
    fn rhs(&self, eps_ko: f64) -> Vec<f64> {
        let (n, st) = (self.n, self.stride);
        let (oh, op) = (self.off_h(), self.off_p());
        let strides = [n * n * st, n * st, st];
        let inv12h = 1.0 / (12.0 * self.h);
        let inv12h2 = 1.0 / (12.0 * self.h * self.h);
        // σ h⁵ (D₊D₋)³ / 64 = σ/(64 h) × stencil sum.
        let ko_scale = eps_ko / (64.0 * self.h);
        let u = &self.data;
        let mut rhs = vec![0.0; u.len()];
        rhs.par_chunks_mut(n * n * st).enumerate().for_each(|(ix, slab)| {
            if !(BAND..n - BAND).contains(&ix) {
                return;
            }
            for iy in BAND..n - BAND {
                for iz in BAND..n - BAND {
                    let p = ((ix * n + iy) * n + iz) * st;
                    let row = &mut slab[(iy * n + iz) * st..(iy * n + iz + 1) * st];
                    let d = |axis: usize, f: usize| {
                        let s = strides[axis];
                        let q = p + f;
                        (-u[q + 2 * s] + 8.0 * u[q + s] - 8.0 * u[q - s] + u[q - 2 * s]) * inv12h
                    };
                    for g in 0..self.groups {
                        let (oe, ob) = (6 * g, 6 * g + 3);
                        row[oe] = d(1, ob + 2) - d(2, ob + 1);
                        row[oe + 1] = d(2, ob) - d(0, ob + 2);
                        row[oe + 2] = d(0, ob + 1) - d(1, ob);
                        row[ob] = d(2, oe + 1) - d(1, oe + 2);
                        row[ob + 1] = d(0, oe + 2) - d(2, oe);
                        row[ob + 2] = d(1, oe) - d(0, oe + 1);
                    }
                    let t = self.interaction_stress(p);
                    for a in 0..10 {
                        let q = p + oh + a;
                        let mut lap = 0.0;
                        let mut ko = 0.0;
                        for s in strides {
                            lap += -u[q + 2 * s] + 16.0 * u[q + s] - 30.0 * u[q] + 16.0 * u[q - s] - u[q - 2 * s];
                        }
                        row[oh + a] = u[p + op + a];
                        row[op + a] = lap * inv12h2 + 16.0 * PI * t[a];
                        if eps_ko != 0.0 {
                            for f in [oh + a, op + a] {
                                let q = p + f;
                                for s in strides {
                                    ko += u[q + 3 * s] - 6.0 * u[q + 2 * s] + 15.0 * u[q + s] - 20.0 * u[q]
                                        + 15.0 * u[q - s] - 6.0 * u[q - 2 * s] + u[q - 3 * s];
                                }
                                row[f] += ko_scale * ko;
                                ko = 0.0;
                            }
                        }
                    }
                }
            }
        });
        let fields: Vec<RadiativeField> = (0..st).map(|offset| RadiativeField { offset, asymptotic: 0.0, speed: 1.0 }).collect();
        sommerfeld_rhs(&self.data, &mut rhs, n, self.h, st, BAND, &fields);
        rhs
    }

    /// One classical RK4 step (the equations are autonomous; injections
    /// happen between steps). Memory: four copies of the state (state,
    /// stage, current k, running sum) instead of six.
    pub fn step_rk4(&mut self, dt: f64, eps_ko: f64) {
        let mut acc = self.rhs(eps_ko); // k1, weight 1
        let mut stage = self.clone();
        // k1 is in acc; each stage overwrites `stage` from y and the last k.
        stage.data.par_iter_mut().zip(&self.data).zip(&acc).for_each(|((s, y), k)| *s = y + 0.5 * dt * k);
        let k2 = stage.rhs(eps_ko);
        acc.par_iter_mut().zip(&k2).for_each(|(a, k)| *a += 2.0 * k);
        stage.data.par_iter_mut().zip(&self.data).zip(&k2).for_each(|((s, y), k)| *s = y + 0.5 * dt * k);
        drop(k2);
        let k3 = stage.rhs(eps_ko);
        acc.par_iter_mut().zip(&k3).for_each(|(a, k)| *a += 2.0 * k);
        stage.data.par_iter_mut().zip(&self.data).zip(&k3).for_each(|((s, y), k)| *s = y + dt * k);
        drop(k3);
        let k4 = stage.rhs(eps_ko);
        acc.par_iter_mut().zip(&k4).for_each(|(a, k)| *a += k);
        drop(k4);
        drop(stage);
        self.data.par_iter_mut().zip(&acc).for_each(|(v, a)| *v += dt / 6.0 * a);
    }

    // ----- diagnostics -----

    /// EM energy ∫ (E² + B²)/8π of the total field inside |x| ≤ radius.
    pub fn em_energy_in_ball(&self, radius: f64) -> f64 {
        let n = self.n;
        let h3 = self.h.powi(3);
        (0..n)
            .into_par_iter()
            .map(|ix| {
                let mut s = 0.0;
                for iy in 0..n {
                    for iz in 0..n {
                        let x = self.point(ix, iy, iz);
                        if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] <= radius * radius {
                            let (e, b) = self.total_em(self.idx(ix, iy, iz));
                            s += (e.iter().map(|v| v * v).sum::<f64>() + b.iter().map(|v| v * v).sum::<f64>()) / (8.0 * PI);
                        }
                    }
                }
                s * h3
            })
            .sum()
    }

    /// Frame-dragging angular velocity at the grid centre,
    /// ω = −½ (∇ × h)_z with h_i = h̄_0i. For the Lense–Thirring field of
    /// angular momentum J ẑ, h_0i = 2J(y, −x, 0)/r³, this gives +2J/r³ on
    /// the axis: positive means co-rotating with +z.
    pub fn frame_dragging_centre(&self) -> f64 {
        let c = (self.n - 1) / 2;
        let oh = self.off_h();
        let dx_hy = self.d1(c, c, c, 0, oh + sym_index(0, 2));
        let dy_hx = self.d1(c, c, c, 1, oh + sym_index(0, 1));
        -0.5 * (dx_hy - dy_hx)
    }

    /// Quasi-static frame dragging at the centre sourced by the *total* EM
    /// momentum density g = E × B/4π (all groups):
    /// ```text
    ///   ω_qs = 2 ∫ (x g_y − y g_x) / r³ d³x = 2 ∫ ℓ_z / r³ d³x,
    /// ```
    /// from h_0i = −16π ∇⁻² T_0i (T_0i = −g_i) and ω = −½(∂_x h_0y − ∂_y h_0x)
    /// at the origin; for a compact ring of angular momentum J it is 2J/r³.
    /// Retardation is ignored. This is the observable of prediction P4.
    pub fn frame_dragging_quasistatic(&self) -> f64 {
        let n = self.n;
        let h3 = self.h.powi(3);
        (0..n)
            .into_par_iter()
            .map(|ix| {
                let mut s = 0.0;
                for iy in 0..n {
                    for iz in 0..n {
                        let x = self.point(ix, iy, iz);
                        let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                        if r2 == 0.0 {
                            continue;
                        }
                        let (e, b) = self.total_em(self.idx(ix, iy, iz));
                        let gx = (e[1] * b[2] - e[2] * b[1]) / (4.0 * PI);
                        let gy = (e[2] * b[0] - e[0] * b[2]) / (4.0 * PI);
                        s += (x[0] * gy - x[1] * gx) / (r2 * r2.sqrt());
                    }
                }
                2.0 * s * h3
            })
            .sum()
    }

    /// RMS of the Lorenz condition C_ν = −Π_0ν + ∂_i h̄_iν inside |x| ≤ radius.
    pub fn lorenz_violation_in_ball(&self, radius: f64) -> f64 {
        let (oh, op) = (self.off_h(), self.off_p());
        let (mut sum, mut count) = (0.0, 0usize);
        for ix in 2..self.n - 2 {
            for iy in 2..self.n - 2 {
                for iz in 2..self.n - 2 {
                    let x = self.point(ix, iy, iz);
                    if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > radius * radius {
                        continue;
                    }
                    for nu in 0..4 {
                        let mut c = -self.get(ix, iy, iz, op + sym_index(0, nu));
                        for i in 1..4 {
                            c += self.d1(ix, iy, iz, i - 1, oh + sym_index(i, nu));
                        }
                        sum += c * c;
                    }
                    count += 1;
                }
            }
        }
        if count == 0 { 0.0 } else { (sum / count as f64).sqrt() }
    }

    /// Points where the interaction stress is non-negligible, with their
    /// spatial T_ij (xx, xy, xz, yy, yz, zz): |T_int| > `rel` × max |T_int|.
    pub fn interaction_sources(&self, rel: f64) -> Vec<([f64; 3], [f64; 6])> {
        let n = self.n;
        let all: Vec<([f64; 3], [f64; 6], f64)> = (0..n * n * n)
            .into_par_iter()
            .filter_map(|p| {
                let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
                let t = self.interaction_stress(p * self.stride);
                let tij = [t[sym_index(1, 1)], t[sym_index(1, 2)], t[sym_index(1, 3)], t[sym_index(2, 2)], t[sym_index(2, 3)], t[sym_index(3, 3)]];
                let m = tij.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                if m == 0.0 { None } else { Some((self.point(ix, iy, iz), tij, m)) }
            })
            .collect();
        let max = all.iter().fold(0.0f64, |a, v| a.max(v.2));
        all.into_iter().filter(|v| v.2 > rel * max).map(|v| (v.0, v.1)).collect()
    }

    /// Largest |h̄_μν| anywhere (a size check).
    pub fn max_hbar(&self) -> f64 {
        let oh = self.off_h();
        self.data.par_chunks(self.stride).map(|r| r[oh..oh + 10].iter().fold(0.0f64, |m, v| m.max(v.abs()))).reduce(|| 0.0, f64::max)
    }
}

// ---------------------------------------------------------------------------
// Running a protocol
// ---------------------------------------------------------------------------

/// Settings of one Phase B run.
#[derive(Debug, Clone)]
pub struct PhaseBConfig {
    pub protocol: PumpProtocol,
    /// Grid spacing.
    pub h: f64,
    /// Box half-width (rounded to a whole number of cells; n is always odd).
    pub half: f64,
    /// Kreiss–Oliger strength.
    pub eps_ko: f64,
    /// Packets are injected this far before their emitter (and this much
    /// earlier than their fire time).
    pub inject_lead: f64,
    /// Radii of the extraction spheres.
    pub extraction: Vec<f64>,
    /// Polar caps used for clean fluxes: |cos θ| ≥ this.
    pub cap_cos: f64,
    /// Radius of the ball for the EM-energy and gauge monitors.
    pub ball: f64,
    /// Time after the last fire time at which the run stops.
    pub tail: f64,
    /// Record a sample every this many steps.
    pub sample_every: usize,
}

impl PhaseBConfig {
    /// Defaults for a protocol, following the Gate A requirements
    /// (h ≤ λ/10, box containing the ring plus injection region and spheres).
    pub fn for_protocol(protocol: PumpProtocol) -> Self {
        let lambda = protocol.wavelength;
        let r = protocol.ring_radius;
        Self {
            protocol,
            h: lambda / 10.0,
            half: r + 7.0,
            eps_ko: 0.05,
            inject_lead: 2.5 * protocol.width,
            extraction: vec![r + 2.0, r + 4.0],
            cap_cos: 0.5,
            ball: r + 1.0,
            tail: 2.0 * r + 8.0,
            sample_every: 2,
        }
    }
}

/// One recorded instant.
#[derive(Debug, Clone)]
pub struct Sample {
    pub t: f64,
    /// EM energy in the ball |x| ≤ `ball`.
    pub em_ball: f64,
    /// Frame dragging at the centre (interaction field).
    pub omega_centre: f64,
    /// Quasi-static frame dragging at the centre from the total EM momentum (P4).
    pub omega_qs: f64,
    /// Full-sphere fluxes at each extraction radius (GW only).
    pub sphere: Vec<Fluxes>,
    /// Polar-cap fluxes at each extraction radius (GW only).
    pub caps: Vec<Fluxes>,
    /// Lorenz violation in the ball.
    pub lorenz_ball: f64,
    pub max_hbar: f64,
}

/// Result of a run.
#[derive(Debug, Clone)]
pub struct PhaseBResult {
    pub samples: Vec<Sample>,
    /// Wave-zone radiation from the source integral of T_int (exact in linear
    /// theory, free of near-zone contamination): energy, z-angular momentum,
    /// and the power series P(u) over the complete retarded-time range.
    pub rad_energy: f64,
    pub rad_angular_momentum: f64,
    pub rad_power: Vec<(f64, f64)>,
    /// The same from sources inside |x| < ring radius + 3 only (excludes any
    /// spurious interaction near the box boundary).
    pub rad_energy_inner: f64,
    pub rad_angular_momentum_inner: f64,
    /// Total EM energy injected (closed-form packet energies).
    pub injected_energy: f64,
    pub n: usize,
    pub steps: usize,
}

impl PhaseBResult {
    /// ∫ f(sample) dt by the trapezoid rule over the recorded samples.
    pub fn integrate(&self, f: impl Fn(&Sample) -> f64) -> f64 {
        self.samples.windows(2).map(|w| 0.5 * (f(&w[0]) + f(&w[1])) * (w[1].t - w[0].t)).sum()
    }
}

/// Execute a protocol. `log` is called with a progress line now and then.
pub fn run(cfg: &PhaseBConfig, mut log: impl FnMut(&str)) -> PhaseBResult {
    let p = &cfg.protocol;
    // Odd n, so that a grid point sits exactly at the origin (the
    // frame-dragging probe is evaluated there).
    let n = 2 * (cfg.half / cfg.h).round() as usize + 1;
    let mut grid = GroupGrid::new(n, cfg.h, p.emitters);
    let shots = p.shots();
    let dt = 0.25 * cfg.h;
    let t0 = -cfg.inject_lead;
    let t_last_fire = shots.last().map(|s| s.fire_time).unwrap_or(0.0);
    let t_end = t_last_fire + cfg.tail;
    let steps = ((t_end - t0) / dt).ceil() as usize;
    let spheres: Vec<SphereQuadrature> = cfg.extraction.iter().map(|&r| SphereQuadrature::new(r, 16)).collect();
    let caps: Vec<SphereQuadrature> = spheres.iter().map(|q| q.polar_caps(cfg.cap_cos)).collect();
    let r_box = cfg.half * 3f64.sqrt();
    let u0 = t0 - r_box - 2.0 * dt;
    let nbins = ((t_end - u0 + r_box) / dt).ceil() as usize + 4;
    let mut rad = numerical_relativity::radiation::RadiationIntegral::new(8, u0, dt, nbins);
    let mut rad_inner = numerical_relativity::radiation::RadiationIntegral::new(8, u0, dt, nbins);
    let r_inner = p.ring_radius + 3.0;
    let mut next_shot = 0;
    let mut injected_energy = 0.0;
    let mut samples = Vec::new();
    log(&format!("n = {n}, dt = {dt:.4}, steps = {steps}, shots = {}", shots.len()));

    for step in 0..=steps {
        let t = t0 + step as f64 * dt;
        // Inject every shot whose injection time has come, at its current
        // position on its straight path.
        while next_shot < shots.len() && shots[next_shot].fire_time - cfg.inject_lead <= t + 1e-12 {
            let s = shots[next_shot];
            let d = s.packet.direction();
            let mut pk = s.packet;
            pk.centre = [s.packet.centre[0] + d[0] * t, s.packet.centre[1] + d[1] * t, s.packet.centre[2] + d[2] * t];
            grid.inject(s.emitter, &pk);
            injected_energy += pk.energy();
            next_shot += 1;
        }
        if step % cfg.sample_every == 0 || step == steps {
            let flux = |qs: &[SphereQuadrature]| -> Vec<Fluxes> {
                qs.iter().map(|q| sphere_fluxes_raw(grid.raw(), n, cfg.h, grid.layout(), q).expect("sphere inside grid")).collect()
            };
            samples.push(Sample {
                t,
                em_ball: grid.em_energy_in_ball(cfg.ball),
                omega_centre: grid.frame_dragging_centre(),
                omega_qs: grid.frame_dragging_quasistatic(),
                sphere: flux(&spheres),
                caps: flux(&caps),
                lorenz_ball: grid.lorenz_violation_in_ball(cfg.ball),
                max_hbar: grid.max_hbar(),
            });
        }
        // Threshold 1e-6 of the step's maximum: the energy goes as T², so the
        // neglected part is ~1e-12 relative.
        let sources = grid.interaction_sources(1e-6);
        rad.deposit_many(t, &sources, cfg.h.powi(3), 1.0);
        let inner: Vec<_> = sources.into_iter().filter(|(x, _)| x[0] * x[0] + x[1] * x[1] + x[2] * x[2] < r_inner * r_inner).collect();
        rad_inner.deposit_many(t, &inner, cfg.h.powi(3), 1.0);
        if step < steps {
            grid.step_rk4(dt, cfg.eps_ko);
        }
        if step % 100 == 0 {
            log(&format!("step {step}/{steps}, t = {t:.2}"));
        }
    }
    // The pulses overlap only briefly, well inside the run, so the whole
    // retarded-time range is used (the strict "complete range" would be empty:
    // tiny interaction tails reach the box corners).
    let (rad_energy, rad_angular_momentum) = rad.energy_and_angular_momentum_all();
    let (rad_energy_inner, rad_angular_momentum_inner) = rad_inner.energy_and_angular_momentum_all();
    PhaseBResult {
        samples,
        rad_energy,
        rad_angular_momentum,
        rad_power: rad.power_series_all(),
        rad_energy_inner,
        rad_angular_momentum_inner,
        injected_energy,
        n,
        steps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pump::Polarisation;

    /// A single packet in one group: its energy is injected exactly, and
    /// with no partner the interaction stress vanishes, so gravity stays
    /// identically zero.
    #[test]
    fn lone_packet_has_no_interaction_gravity() {
        let mut g = GroupGrid::new(61, 0.15, 2);
        let pk = WavePacket::new([0.5, 0.0, 0.0], [1.0, 0.3, 0.0], 1.5, 0.8, 1.0, Polarisation::Linear);
        g.inject(0, &pk);
        let u = g.em_energy_in_ball(100.0);
        println!("injected U / closed form = {:.5}", u / pk.energy());
        assert!((u / pk.energy() - 1.0).abs() < 2e-3);
        for _ in 0..10 {
            g.step_rk4(0.0375, 0.05);
        }
        assert_eq!(g.max_hbar(), 0.0, "lone packet produced gravity");
    }

    /// The frame-dragging probe: for h_0i = f(r) (y, −x, 0) with smooth f,
    /// ω = −½(∂_x h_y − ∂_y h_x) = f(0) at the centre.
    #[test]
    fn frame_dragging_probe_sign_and_value() {
        let mut g = GroupGrid::new(41, 0.1, 1);
        let f0 = 0.37;
        let n = g.n();
        let oh = g.off_h();
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = g.point(ix, iy, iz);
                    let f = f0 * (-(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])).exp();
                    g.set(ix, iy, iz, oh + sym_index(0, 1), f * x[1]);
                    g.set(ix, iy, iz, oh + sym_index(0, 2), -f * x[0]);
                }
            }
        }
        let w = g.frame_dragging_centre();
        // 4th-order stencil at h = 0.1 on a unit-width Gaussian: ~2e-4 relative.
        assert!((w / f0 - 1.0).abs() < 1e-3, "ω = {w}, expected {f0}");
    }

    /// P4 probe: a packet passing the axis counter-clockwise (positive L_z)
    /// drags frames positively; the mirror-image packet negatively.
    #[test]
    fn quasistatic_frame_dragging_sign() {
        let probe = |b: f64| {
            let mut g = GroupGrid::new(61, 0.15, 1);
            // centre at (0, −b, 0) moving along +x: L_z = (x × p)_z = +b p
            g.inject(0, &WavePacket::new([0.0, -b, 0.0], [1.0, 0.0, 0.0], 1.5, 0.8, 1.0, Polarisation::Linear));
            g.frame_dragging_quasistatic()
        };
        let (wp, wm) = (probe(1.0), probe(-1.0));
        println!("ω_qs: b = +1 → {wp:.4e}, b = −1 → {wm:.4e}");
        assert!(wp > 0.0 && wm < 0.0);
        assert!((wp + wm).abs() < 1e-3 * wp.abs(), "not antisymmetric in b");
    }

    /// Two packets from different emitters cross: gravity is produced, its
    /// Lorenz violation stays truncation-sized and converges, and the field
    /// is quadratic in the amplitude.
    #[test]
    fn crossing_packets_source_conserved_gravity() {
        let run_once = |h: f64, amp: f64| {
            let n = (2.0 * 5.0 / h).round() as usize + 1;
            let mut g = GroupGrid::new(n, h, 2);
            g.inject(0, &WavePacket::new([-2.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.5, 0.8, amp, Polarisation::Linear));
            g.inject(1, &WavePacket::new([0.0, -2.0, 0.0], [0.0, 1.0, 0.0], 1.5, 0.8, amp, Polarisation::Linear));
            let dt = 0.25 * h;
            for _ in 0..(2.5 / dt).round() as usize {
                g.step_rk4(dt, 0.0);
            }
            (g.lorenz_violation_in_ball(2.5), g.max_hbar())
        };
        let (c1, hmax1) = run_once(0.2, 1.0);
        let (c2, hmax2) = run_once(0.1, 1.0);
        let (_, hmax_a2) = run_once(0.2, 2.0);
        let order = (c1 / c2).log2();
        println!("crossing: max h̄ {hmax1:.3e}/{hmax2:.3e}; Lorenz {c1:.2e} → {c2:.2e} (order {order:.2}); amplitude ×2 → h̄ ×{:.4}", hmax_a2 / hmax1);
        assert!(hmax1 > 0.0);
        assert!(c2 < 0.05 * hmax2 / 2.5, "gauge violation not small");
        assert!(order > 2.5, "Lorenz violation order {order:.2}");
        assert!((hmax_a2 / hmax1 - 4.0).abs() < 1e-9, "h̄ not quadratic in amplitude (P2)");
    }

    /// End-to-end smoke test of `run` on a tiny protocol: injections happen,
    /// the EM energy enters and then leaves the ball, and samples are taken.
    #[test]
    fn run_smoke() {
        let p = PumpProtocol { emitters: 2, cycles: 1, interval: 0.5, ring_radius: 2.0, ..PumpProtocol::default() };
        let mut cfg = PhaseBConfig::for_protocol(p);
        cfg.h = 0.2;
        cfg.half = 7.0;
        cfg.extraction = vec![4.0, 5.0];
        cfg.tail = 9.0;
        cfg.sample_every = 4;
        let r = run(&cfg, |_| {});
        let peak = r.samples.iter().map(|s| s.em_ball).fold(0.0, f64::max);
        let last = r.samples.last().unwrap();
        println!("smoke: injected {:.3}, peak EM in ball {:.3}, final {:.2e}, max h̄ {:.2e}", r.injected_energy, peak, last.em_ball, last.max_hbar);
        assert!(peak > 0.5 * r.injected_energy);
        // Coarse grid (7.5 points per wavelength): the slow dispersive tail
        // leaves ~0.5% behind; the P1 measurement uses h ≤ λ/10.
        assert!(last.em_ball < 1e-2 * peak, "EM energy stayed in the ball");
        println!("smoke: wave-zone radiation E_rad = {:.3e}, J_rad = {:.3e}", r.rad_energy, r.rad_angular_momentum);
        assert!(r.rad_energy > 0.0, "no wave-zone radiation recorded");
    }
}

