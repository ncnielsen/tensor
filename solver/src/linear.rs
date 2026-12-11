//! Flat-space Maxwell equations and linearized gravity (research plan, M2).
//!
//! This is the Phase B *linear baseline*: it is exactly linear in the
//! gravitational field, works at any amplitude (including physical ones), and
//! is the reference every nonlinear result is compared against.
//!
//! # Equations (geometric units G = c = 1, Gaussian units for EM)
//!
//! Source-free Maxwell in flat space:
//! ```text
//!   ∂_t E = ∇ × B,      ∂_t B = −∇ × E
//! ```
//! Linearized gravity, g = η + h, trace-reversed h̄_μν = h_μν − ½ η_μν h, in
//! Lorenz gauge (∂^μ h̄_μν = 0):
//! ```text
//!   □ h̄_μν = −16π T_μν   ⇔   ∂_t h̄_μν = Π_μν,   ∂_t Π_μν = ∇² h̄_μν + 16π T_μν
//! ```
//! T_μν (lower indices, signature −+++) is either the stress–energy of the
//! evolved electromagnetic field, or a prescribed source T(t, x).
//!
//! # Gauge condition
//!
//! The Lorenz condition C_ν = ∂^μ h̄_μν = −Π_0ν + ∂_i h̄_iν is not imposed; it
//! is preserved by the evolution if and only if the source is conserved,
//! ∂^μ T_μν = 0 (then □C = 0), and the initial data has C = ∂_t C = 0.
//! `lorenz_constraint_l2` monitors it (test L5).
//!
//! # Grid
//!
//! Uniform n³ grid, 26 fields per point, flat layout
//! `data[((ix * n + iy) * n + iz) * LIN_FIELDS + field]`:
//!
//! | offset | field |
//! |---|---|
//! | 0..3   | E^i |
//! | 3..6   | B^i |
//! | 6..16  | h̄_μν, 10 components (μ ≤ ν, see [`sym_index`]) |
//! | 16..26 | Π_μν = ∂_t h̄_μν |
//!
//! Two boundary modes:
//! - [`LinearBoundary::Periodic`]: every point is evolved, stencils wrap
//!   around; coordinates x = i·h on [0, n·h). For exact-solution tests.
//! - [`LinearBoundary::Sommerfeld`]: a 3-cell band evolved with the radiative
//!   condition of [`crate::boundary`]; coordinates centred on the grid. For
//!   physical runs.
//!
//! Spatial derivatives are 4th-order central differences; time stepping is
//! classical RK4. Optional 6th-order Kreiss–Oliger dissipation.

use crate::pmath::Portable;
use crate::boundary::{coord, sommerfeld_rhs, sommerfeld_rhs_newrad, RadiativeField};
use rayon::prelude::*;
use std::f64::consts::PI;

/// Fields per grid point.
pub const LIN_FIELDS: usize = 26;
/// Offset of E^i.
pub const OFF_E: usize = 0;
/// Offset of B^i.
pub const OFF_B: usize = 3;
/// Offset of h̄_μν (10 symmetric components).
pub const OFF_H: usize = 6;
/// Offset of Π_μν = ∂_t h̄_μν.
pub const OFF_P: usize = 16;

/// Width of the boundary band in Sommerfeld mode (matches the ADM grid).
const BAND: usize = 3;

/// Index 0..10 of the symmetric pair (μ, ν):
/// 00, 01, 02, 03, 11, 12, 13, 22, 23, 33.
pub const fn sym_index(mu: usize, nu: usize) -> usize {
    let (a, b) = if mu <= nu { (mu, nu) } else { (nu, mu) };
    match (a, b) {
        (0, 0) => 0,
        (0, 1) => 1,
        (0, 2) => 2,
        (0, 3) => 3,
        (1, 1) => 4,
        (1, 2) => 5,
        (1, 3) => 6,
        (2, 2) => 7,
        (2, 3) => 8,
        _ => 9,
    }
}

/// Outer boundary treatment of the linear grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearBoundary {
    Periodic,
    Sommerfeld,
}

/// Source of the gravitational field.
#[derive(Clone, Copy)]
pub enum GravitySource<'a> {
    /// T_μν = 0: free gravitational waves.
    None,
    /// T_μν of the evolved electromagnetic field.
    Electromagnetic,
    /// A prescribed T_μν(t, x), lower indices, in [`sym_index`] order.
    Prescribed(&'a (dyn Fn(f64, [f64; 3]) -> [f64; 10] + Sync)),
}

/// Settings for one evolution.
#[derive(Clone, Copy)]
pub struct LinearConfig<'a> {
    pub source: GravitySource<'a>,
    /// Prescribed electric current density J(t, x); enters as ∂_t E = ∇×B − 4πJ.
    /// The charge density is implied by continuity, ∂_t ρ = −∇·J, so ∇·E = 4πρ
    /// is preserved if it holds initially (e.g. J switched on from zero).
    pub current: Option<&'a (dyn Fn(f64, [f64; 3]) -> [f64; 3] + Sync)>,
    /// Kreiss–Oliger dissipation strength (0 disables it).
    pub eps_ko: f64,
}

impl Default for LinearConfig<'_> {
    fn default() -> Self {
        Self { source: GravitySource::None, current: None, eps_ko: 0.0 }
    }
}

/// n³ grid of linear-theory fields.
#[derive(Clone)]
pub struct LinearGrid {
    n: usize,
    h: f64,
    boundary: LinearBoundary,
    data: Vec<f64>,
    /// NewRad correction power for the Sommerfeld band (None: plain condition).
    radpower: Option<f64>,
}

impl LinearGrid {
    pub fn new(n: usize, h: f64, boundary: LinearBoundary) -> Self {
        match boundary {
            LinearBoundary::Periodic => assert!(n >= 7, "periodic grid needs n ≥ 7 (KO reach 3)"),
            LinearBoundary::Sommerfeld => assert!(n > 2 * BAND, "need n > {} for the boundary band", 2 * BAND),
        }
        Self { n, h, boundary, data: vec![0.0; n * n * n * LIN_FIELDS], radpower: None }
    }

    /// Use the NewRad-corrected Sommerfeld condition
    /// ([`crate::boundary::sommerfeld_rhs_newrad`]) with the given fall-off
    /// power; None restores the plain condition.
    pub fn set_radpower(&mut self, power: Option<f64>) {
        self.radpower = power;
    }

    pub fn n(&self) -> usize { self.n }
    pub fn h(&self) -> f64 { self.h }
    pub fn boundary(&self) -> LinearBoundary { self.boundary }
    pub fn raw(&self) -> &[f64] { &self.data }
    pub fn raw_mut(&mut self) -> &mut [f64] { &mut self.data }

    /// Coordinate of index `i` along any axis.
    pub fn coord(&self, i: usize) -> f64 {
        match self.boundary {
            LinearBoundary::Periodic => i as f64 * self.h,
            LinearBoundary::Sommerfeld => coord(i, self.n, self.h),
        }
    }

    pub fn point(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        [self.coord(ix), self.coord(iy), self.coord(iz)]
    }

    #[inline]
    fn base(&self, ix: usize, iy: usize, iz: usize) -> usize {
        ((ix * self.n + iy) * self.n + iz) * LIN_FIELDS
    }

    pub fn get(&self, ix: usize, iy: usize, iz: usize, field: usize) -> f64 {
        self.data[self.base(ix, iy, iz) + field]
    }

    pub fn set(&mut self, ix: usize, iy: usize, iz: usize, field: usize, v: f64) {
        let b = self.base(ix, iy, iz);
        self.data[b + field] = v;
    }

    /// Set every point from `f(x) -> all 26 fields`.
    pub fn fill(&mut self, f: impl Fn([f64; 3]) -> [f64; LIN_FIELDS] + Sync) {
        let n = self.n;
        let pts: Vec<f64> = (0..n).map(|i| self.coord(i)).collect();
        self.data.par_chunks_mut(LIN_FIELDS).enumerate().for_each(|(p, row)| {
            let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
            row.copy_from_slice(&f([pts[ix], pts[iy], pts[iz]]));
        });
    }

    /// Range of evolved (non-boundary) indices along each axis.
    pub fn interior(&self) -> std::ops::Range<usize> {
        match self.boundary {
            LinearBoundary::Periodic => 0..self.n,
            LinearBoundary::Sommerfeld => BAND..self.n - BAND,
        }
    }

    /// Index of `i + k` along an axis (wrapping in periodic mode).
    #[inline]
    fn nb(&self, i: usize, k: isize) -> usize {
        match self.boundary {
            LinearBoundary::Periodic => (i as isize + k).rem_euclid(self.n as isize) as usize,
            LinearBoundary::Sommerfeld => (i as isize + k) as usize,
        }
    }

    /// Value of `field` at the point displaced by `k` along `axis`.
    #[inline]
    fn at_offset(&self, ix: usize, iy: usize, iz: usize, axis: usize, k: isize, field: usize) -> f64 {
        let (x, y, z) = match axis {
            0 => (self.nb(ix, k), iy, iz),
            1 => (ix, self.nb(iy, k), iz),
            _ => (ix, iy, self.nb(iz, k)),
        };
        self.data[self.base(x, y, z) + field]
    }

    /// 4th-order ∂_axis of `field`.
    #[inline]
    fn d1(&self, ix: usize, iy: usize, iz: usize, axis: usize, field: usize) -> f64 {
        let f = |k| self.at_offset(ix, iy, iz, axis, k, field);
        (-f(2) + 8.0 * f(1) - 8.0 * f(-1) + f(-2)) / (12.0 * self.h)
    }

    /// 4th-order Laplacian of `field`.
    #[inline]
    fn laplacian(&self, ix: usize, iy: usize, iz: usize, field: usize) -> f64 {
        let u0 = self.data[self.base(ix, iy, iz) + field];
        let mut s = 0.0;
        for axis in 0..3 {
            let f = |k| self.at_offset(ix, iy, iz, axis, k, field);
            s += -f(2) + 16.0 * f(1) - 30.0 * u0 + 16.0 * f(-1) - f(-2);
        }
        s / (12.0 * self.h * self.h)
    }

    /// 6th-order Kreiss–Oliger dissipation (ε/64) h⁵ Σ_axes (D₊D₋)³ u; the
    /// grid-scale mode is damped at rate ε/h per axis.
    #[inline]
    fn ko(&self, ix: usize, iy: usize, iz: usize, field: usize, eps: f64) -> f64 {
        let mut s = 0.0;
        for axis in 0..3 {
            let f = |k| self.at_offset(ix, iy, iz, axis, k, field);
            s += f(3) - 6.0 * f(2) + 15.0 * f(1) - 20.0 * f(0) + 15.0 * f(-1) - 6.0 * f(-2) + f(-3);
        }
        // σ h⁵ (D₊D₋)³ / 64 with (D₊D₋)³ = stencil/h⁶  ⇒  σ/(64 h) × stencil.
        eps / (64.0 * self.h) * s
    }

    fn e(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        let b = self.base(ix, iy, iz) + OFF_E;
        [self.data[b], self.data[b + 1], self.data[b + 2]]
    }

    fn b(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        let b = self.base(ix, iy, iz) + OFF_B;
        [self.data[b], self.data[b + 1], self.data[b + 2]]
    }
}

// ---------------------------------------------------------------------------
// Electromagnetic stress–energy
// ---------------------------------------------------------------------------

/// T_μν of an electromagnetic field in flat space, lower indices, in
/// [`sym_index`] order:
/// T_00 = (E² + B²)/8π,  T_0i = −(E × B)_i/4π,
/// T_ij = [−E_i E_j − B_i B_j + ½ δ_ij (E² + B²)]/4π.
pub fn em_stress_energy(e: [f64; 3], b: [f64; 3]) -> [f64; 10] {
    let e2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
    let b2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
    let s = [
        e[1] * b[2] - e[2] * b[1],
        e[2] * b[0] - e[0] * b[2],
        e[0] * b[1] - e[1] * b[0],
    ];
    let mut t = [0.0; 10];
    t[sym_index(0, 0)] = (e2 + b2) / (8.0 * PI);
    for i in 0..3 {
        t[sym_index(0, i + 1)] = -s[i] / (4.0 * PI);
        for j in i..3 {
            let delta = if i == j { 0.5 * (e2 + b2) } else { 0.0 };
            t[sym_index(i + 1, j + 1)] = (-e[i] * e[j] - b[i] * b[j] + delta) / (4.0 * PI);
        }
    }
    t
}

// ---------------------------------------------------------------------------
// Right-hand side and time stepping
// ---------------------------------------------------------------------------

/// Time derivative of every field at time `t`.
pub fn linear_rhs(grid: &LinearGrid, t: f64, cfg: &LinearConfig) -> Vec<f64> {
    let n = grid.n;
    let interior = grid.interior();
    let mut rhs = vec![0.0; grid.data.len()];

    rhs.par_chunks_mut(n * n * LIN_FIELDS).enumerate().for_each(|(ix, slab)| {
        if !interior.contains(&ix) {
            return;
        }
        for iy in interior.clone() {
            for iz in interior.clone() {
                let row = &mut slab[(iy * n + iz) * LIN_FIELDS..(iy * n + iz + 1) * LIN_FIELDS];
                let d = |axis, f| grid.d1(ix, iy, iz, axis, f);

                // Maxwell: ∂_t E = ∇×B, ∂_t B = −∇×E
                let curl = |off: usize| {
                    [
                        d(1, off + 2) - d(2, off + 1),
                        d(2, off) - d(0, off + 2),
                        d(0, off + 1) - d(1, off),
                    ]
                };
                let cb = curl(OFF_B);
                let ce = curl(OFF_E);
                let j = match cfg.current {
                    Some(f) => f(t, grid.point(ix, iy, iz)),
                    None => [0.0; 3],
                };
                for i in 0..3 {
                    row[OFF_E + i] = cb[i] - 4.0 * PI * j[i];
                    row[OFF_B + i] = -ce[i];
                }

                // Gravity source T_μν
                let source = match cfg.source {
                    GravitySource::None => [0.0; 10],
                    GravitySource::Electromagnetic => em_stress_energy(grid.e(ix, iy, iz), grid.b(ix, iy, iz)),
                    GravitySource::Prescribed(f) => f(t, grid.point(ix, iy, iz)),
                };

                // ∂_t h̄ = Π,  ∂_t Π = ∇²h̄ + 16π T
                for a in 0..10 {
                    row[OFF_H + a] = grid.get(ix, iy, iz, OFF_P + a);
                    row[OFF_P + a] = grid.laplacian(ix, iy, iz, OFF_H + a) + 16.0 * PI * source[a];
                }

                if cfg.eps_ko != 0.0 {
                    for (f, r) in row.iter_mut().enumerate() {
                        *r += grid.ko(ix, iy, iz, f, cfg.eps_ko);
                    }
                }
            }
        }
    });

    if grid.boundary == LinearBoundary::Sommerfeld {
        let fields: Vec<RadiativeField> = (0..LIN_FIELDS)
            .map(|offset| RadiativeField { offset, asymptotic: 0.0, speed: 1.0 })
            .collect();
        match grid.radpower {
            Some(p) => sommerfeld_rhs_newrad(&grid.data, &mut rhs, n, grid.h, LIN_FIELDS, BAND, &fields, p),
            None => sommerfeld_rhs(&grid.data, &mut rhs, n, grid.h, LIN_FIELDS, BAND, &fields),
        }
    }
    rhs
}

/// Advance the grid from time `t` to `t + dt` with classical RK4.
pub fn linear_step_rk4(grid: &mut LinearGrid, t: f64, dt: f64, cfg: &LinearConfig) {
    let stage = |base: &LinearGrid, a: f64, k: &[f64]| {
        let mut g = base.clone();
        g.data.par_iter_mut().zip(k).for_each(|(v, k)| *v += a * k);
        g
    };
    let k1 = linear_rhs(grid, t, cfg);
    let k2 = linear_rhs(&stage(grid, 0.5 * dt, &k1), t + 0.5 * dt, cfg);
    let k3 = linear_rhs(&stage(grid, 0.5 * dt, &k2), t + 0.5 * dt, cfg);
    let k4 = linear_rhs(&stage(grid, dt, &k3), t + dt, cfg);
    grid.data
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, v)| *v += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
}

// ---------------------------------------------------------------------------
// Source models with known radiated power
// ---------------------------------------------------------------------------

/// Smooth switch-on r(t) = 1 − e^{−(t/τ)²}, with r(0) = ṙ(0) = 0.
/// Returns (r, ṙ, r̈).
fn ramp(t: f64, tau: f64) -> (f64, f64, f64) {
    let e = (-(t / tau).powi(2)).pexp();
    (1.0 - e, 2.0 * t / (tau * tau) * e, (2.0 / (tau * tau) - 4.0 * t * t / tau.powi(4)) * e)
}

/// A rotating mass quadrupole in the xy-plane with conserved stress–energy.
///
/// Built from a superpotential S^ij = g(x) M^ij(t), g = e^{−|x−c|²/s²}:
/// ```text
///   T^00 = ∂_i∂_j S^ij,   T^0i = −∂_t ∂_j S^ij,   T^ij = ∂_t² S^ij,
/// ```
/// which satisfies ∂_μ T^μν = 0 identically. M = A r(t) [[cos wt, sin wt, 0],
/// [sin wt, −cos wt, 0], [0, 0, 0]] with w = 2Ω: the pattern rotates
/// counter-clockwise about z at angular velocity Ω, and the ramp r(t) switches
/// it on smoothly so that zero gravitational initial data is consistent.
/// The mass quadrupole is I^ij = 2 M^ij ∫g.
#[derive(Debug, Clone, Copy)]
pub struct RotatingQuadrupole {
    pub amplitude: f64,
    /// Gaussian width s.
    pub width: f64,
    /// Pattern angular velocity Ω (gravitational-wave frequency 2Ω).
    pub omega: f64,
    /// Ramp time τ.
    pub ramp: f64,
    pub centre: [f64; 3],
}

impl Default for RotatingQuadrupole {
    fn default() -> Self {
        Self { amplitude: 1.0, width: 0.6, omega: 0.8, ramp: 0.5, centre: [0.0; 3] }
    }
}

impl RotatingQuadrupole {
    /// T_μν (lower indices) at (t, x), in [`sym_index`] order.
    pub fn stress_energy(&self, t: f64, x: [f64; 3]) -> [f64; 10] {
        let s = self.width;
        let w = 2.0 * self.omega;
        let phi = w * t;
        let (r0, r1, r2) = ramp(t, self.ramp);
        let (m, md, mdd) = (self.amplitude * r0, self.amplitude * r1, self.amplitude * r2);
        let rot = [[phi.pcos(), phi.psin()], [phi.psin(), -phi.pcos()]];
        let rot_d = [[-w * phi.psin(), w * phi.pcos()], [w * phi.pcos(), w * phi.psin()]];
        let mut mm = [[0.0; 3]; 3];
        let mut mdot = [[0.0; 3]; 3];
        let mut mddot = [[0.0; 3]; 3];
        for i in 0..2 {
            for j in 0..2 {
                mm[i][j] = m * rot[i][j];
                mdot[i][j] = md * rot[i][j] + m * rot_d[i][j];
                mddot[i][j] = (mdd - w * w * m) * rot[i][j] + 2.0 * md * rot_d[i][j];
            }
        }
        let y = [x[0] - self.centre[0], x[1] - self.centre[1], x[2] - self.centre[2]];
        let g = (-(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]) / (s * s)).pexp();
        let mut out = [0.0; 10];
        // T^00 = M^ij ∂_i∂_j g = (4/s⁴)(y·M·y) g   (M is trace-free)
        let mut ymy = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                ymy += y[i] * mm[i][j] * y[j];
            }
        }
        out[sym_index(0, 0)] = 4.0 / s.powi(4) * ymy * g;
        // T^0i = −Ṁ^ij ∂_j g = (2/s²)(Ṁ y)_i g;  lower index: T_0i = −T^0i
        for i in 0..3 {
            let my: f64 = (0..3).map(|j| mdot[i][j] * y[j]).sum();
            out[sym_index(0, i + 1)] = -(2.0 / (s * s)) * my * g;
        }
        // T_ij = T^ij = M̈^ij g
        for i in 0..3 {
            for j in i..3 {
                out[sym_index(i + 1, j + 1)] = mddot[i][j] * g;
            }
        }
        out
    }

    /// Radiated gravitational-wave power once fully switched on.
    ///
    /// Quadrupole formula P = (1/5) ⟨I⃛_ij I⃛_ij⟩ with I = 2M∫g, ∫g = π^{3/2}s³:
    /// Σ(M⃛_ij)² = 2A²w⁶, so P = (8/5) A² w⁶ (∫g)². Because the source has
    /// Gaussian width s, its far field carries the form factor e^{−w²s²/4}
    /// (the Fourier transform of g at |k| = w), so P is multiplied by e^{−w²s²/2}.
    pub fn radiated_power(&self) -> f64 {
        let w = 2.0 * self.omega;
        let s = self.width;
        let int_g = PI.ppowf(1.5) * s.powi(3);
        1.6 * self.amplitude.powi(2) * w.powi(6) * int_g * int_g * (-(w * s).powi(2) / 2.0).pexp()
    }

    /// Radiated angular momentum about z per unit time: d J_z/dt = P/Ω
    /// (mode m = 2 at frequency 2Ω).
    pub fn radiated_torque(&self) -> f64 {
        self.radiated_power() / self.omega
    }
}

/// An electric dipole p(t) = p₀ r(t) (cos ωt, sin ωt, 0) rotating
/// counter-clockwise about z, carried by the current J = ṗ(t) g(x) with a
/// normalised Gaussian g (∫g = 1, width s).
///
/// Its charge density follows from continuity: ρ = −p·∇g.
#[derive(Debug, Clone, Copy)]
pub struct RotatingDipole {
    pub moment: f64,
    pub width: f64,
    pub omega: f64,
    pub ramp: f64,
}

impl Default for RotatingDipole {
    fn default() -> Self {
        Self { moment: 1.0, width: 0.6, omega: 2.0, ramp: 0.5 }
    }
}

impl RotatingDipole {
    fn g(&self, x: [f64; 3]) -> f64 {
        let s = self.width;
        (-(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) / (s * s)).pexp() / (PI.ppowf(1.5) * s.powi(3))
    }

    /// Dipole moment p(t) and its time derivative.
    pub fn moment_at(&self, t: f64) -> ([f64; 3], [f64; 3]) {
        let (r, rd, _) = ramp(t, self.ramp);
        let (c, s) = ((self.omega * t).pcos(), (self.omega * t).psin());
        let p = [self.moment * r * c, self.moment * r * s, 0.0];
        let pd = [
            self.moment * (rd * c - r * self.omega * s),
            self.moment * (rd * s + r * self.omega * c),
            0.0,
        ];
        (p, pd)
    }

    /// Current density J = ṗ g.
    pub fn current(&self, t: f64, x: [f64; 3]) -> [f64; 3] {
        let (_, pd) = self.moment_at(t);
        let g = self.g(x);
        [pd[0] * g, pd[1] * g, pd[2] * g]
    }

    /// Charge density ρ = −p·∇g.
    pub fn charge(&self, t: f64, x: [f64; 3]) -> f64 {
        let (p, _) = self.moment_at(t);
        let g = self.g(x);
        let s2 = self.width * self.width;
        // ∇g = −(2x/s²) g
        (2.0 / s2) * g * (p[0] * x[0] + p[1] * x[1] + p[2] * x[2])
    }

    /// Radiated power once fully switched on: Larmor P = (2/3)|p̈|² = (2/3)p₀²ω⁴,
    /// times the finite-size form factor e^{−ω²s²/2}.
    pub fn radiated_power(&self) -> f64 {
        let w = self.omega;
        2.0 / 3.0 * self.moment.powi(2) * w.powi(4) * (-(w * self.width).powi(2) / 2.0).pexp()
    }

    /// d L_z/dt = P/ω (mode m = 1).
    pub fn radiated_torque(&self) -> f64 {
        self.radiated_power() / self.omega
    }
}

// ---------------------------------------------------------------------------
// Gauge-consistent gravitational initial data
// ---------------------------------------------------------------------------

/// Set h̄ and Π at time `t` so that the Lorenz condition and its time
/// derivative both vanish for the given source:
/// ```text
///   h̄_00 = −16π ∇⁻² T_00,   h̄_0j = −16π ∇⁻² T_0j,   Π_00 = ∂_i h̄_0i,
///   all other h̄_μν and Π_μν = 0.
/// ```
/// Check: C_ν = −Π_0ν + ∂_i h̄_iν vanishes by construction, and
/// ∂_t C_ν = −∇²h̄_0ν − 16πT_0ν + ∂_i Π_iν = 0 for each ν. Requires
/// Sommerfeld mode (free-space Poisson solves with multipole boundary values).
/// Returns the largest relative CG residual.
pub fn set_consistent_gravity_data(grid: &mut LinearGrid, t: f64, source: GravitySource) -> f64 {
    assert_eq!(grid.boundary, LinearBoundary::Sommerfeld, "needs grid-centred coordinates");
    let n = grid.n;
    let h = grid.h;
    let npts = n * n * n;
    let tmunu: Vec<[f64; 10]> = (0..npts)
        .into_par_iter()
        .map(|p| {
            let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
            match source {
                GravitySource::None => [0.0; 10],
                GravitySource::Electromagnetic => em_stress_energy(grid.e(ix, iy, iz), grid.b(ix, iy, iz)),
                GravitySource::Prescribed(f) => f(t, grid.point(ix, iy, iz)),
            }
        })
        .collect();

    for p in 0..npts {
        for a in 0..10 {
            grid.data[p * LIN_FIELDS + OFF_H + a] = 0.0;
            grid.data[p * LIN_FIELDS + OFF_P + a] = 0.0;
        }
    }
    let mut worst: f64 = 0.0;
    for nu in 0..4 {
        let comp = sym_index(0, nu);
        let f: Vec<f64> = tmunu.iter().map(|t| t[comp]).collect();
        if f.iter().all(|v| *v == 0.0) {
            continue;
        }
        let sol = crate::poisson::solve_free_space(&f, n, h, 1e-12, 10_000);
        worst = worst.max(sol.relative_residual);
        for p in 0..npts {
            grid.data[p * LIN_FIELDS + OFF_H + comp] = -16.0 * PI * sol.phi[p];
        }
    }
    // Π_00 = ∂_i h̄_0i where the 4th-order stencil fits.
    let r = 2..n - 2;
    for ix in r.clone() {
        for iy in r.clone() {
            for iz in r.clone() {
                let div: f64 = (1..4).map(|i| grid.d1(ix, iy, iz, i - 1, OFF_H + sym_index(0, i))).sum();
                grid.set(ix, iy, iz, OFF_P + sym_index(0, 0), div);
            }
        }
    }
    worst
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

/// Points where 4th-order first derivatives are available (reach ±2).
fn derivative_points(grid: &LinearGrid) -> std::ops::Range<usize> {
    match grid.boundary {
        LinearBoundary::Periodic => 0..grid.n,
        LinearBoundary::Sommerfeld => 2..grid.n - 2,
    }
}

fn rms(grid: &LinearGrid, f: impl Fn(usize, usize, usize) -> f64 + Sync) -> f64 {
    let r = derivative_points(grid);
    let (sum, count) = r
        .clone()
        .into_par_iter()
        .map(|ix| {
            let mut s = 0.0;
            let mut c = 0usize;
            for iy in r.clone() {
                for iz in r.clone() {
                    let v = f(ix, iy, iz);
                    s += v * v;
                    c += 1;
                }
            }
            (s, c)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if count == 0 { 0.0 } else { (sum / count as f64).sqrt() }
}

/// RMS of ∇·E and ∇·B (both vanish for source-free Maxwell).
pub fn divergence_l2(grid: &LinearGrid) -> (f64, f64) {
    let div = |off: usize| {
        rms(grid, |ix, iy, iz| (0..3).map(|i| grid.d1(ix, iy, iz, i, off + i)).sum())
    };
    (div(OFF_E), div(OFF_B))
}

/// RMS over points and ν of the Lorenz condition C_ν = −Π_0ν + ∂_i h̄_iν.
pub fn lorenz_constraint_l2(grid: &LinearGrid) -> f64 {
    rms(grid, |ix, iy, iz| lorenz_violation_at(grid, ix, iy, iz))
}

/// Same as [`lorenz_constraint_l2`] but only over points with |x| ≤ `radius`
/// (Sommerfeld mode). Excludes violations created at the outer boundary,
/// which travel inward at the speed of light.
pub fn lorenz_constraint_l2_in_ball(grid: &LinearGrid, radius: f64) -> f64 {
    let r = derivative_points(grid);
    let (mut sum, mut count) = (0.0, 0usize);
    for ix in r.clone() {
        for iy in r.clone() {
            for iz in r.clone() {
                let x = grid.point(ix, iy, iz);
                if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] <= radius * radius {
                    let v = lorenz_violation_at(grid, ix, iy, iz);
                    sum += v * v;
                    count += 1;
                }
            }
        }
    }
    if count == 0 { 0.0 } else { (sum / count as f64).sqrt() }
}

/// |C_ν| (Euclidean norm over ν) at one point.
fn lorenz_violation_at(grid: &LinearGrid, ix: usize, iy: usize, iz: usize) -> f64 {
    let mut s = 0.0;
    for nu in 0..4 {
        let mut c = -grid.get(ix, iy, iz, OFF_P + sym_index(0, nu));
        for i in 1..4 {
            c += grid.d1(ix, iy, iz, i - 1, OFF_H + sym_index(i, nu));
        }
        s += c * c;
    }
    s.sqrt()
}

/// Electromagnetic energy ∫ (E² + B²)/8π d³x over the evolved points.
pub fn em_energy(grid: &LinearGrid) -> f64 {
    let r = grid.interior();
    let h3 = grid.h.powi(3);
    r.clone()
        .into_par_iter()
        .map(|ix| {
            let mut s = 0.0;
            for iy in r.clone() {
                for iz in r.clone() {
                    let e = grid.e(ix, iy, iz);
                    let b = grid.b(ix, iy, iz);
                    s += (e.iter().map(|v| v * v).sum::<f64>() + b.iter().map(|v| v * v).sum::<f64>()) / (8.0 * PI);
                }
            }
            s * h3
        })
        .sum()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Plane EM wave along k = (2π/L)(1,1,0) with E ∥ z:
    /// E = ẑ cos θ, B = k̂ × E = (1,−1,0)/√2 cos θ, θ = k·x − |k|t.
    fn em_plane_wave(l: f64, t: f64, x: [f64; 3]) -> [f64; 6] {
        let k = 2.0 * PI / l;
        let theta = k * (x[0] + x[1]) - k * 2f64.sqrt() * t;
        let c = theta.cos();
        let s2 = 1.0 / 2f64.sqrt();
        [0.0, 0.0, c, s2 * c, -s2 * c, 0.0]
    }

    /// Free gravitational plane wave in one component: h̄ = cos θ, Π = |k| sin θ,
    /// with θ = k·x − |k|t, k = (2π/L)(1, 2, 0).
    fn gw_plane_wave(l: f64, t: f64, x: [f64; 3]) -> (f64, f64) {
        let k = 2.0 * PI / l;
        let kn = k * 5f64.sqrt();
        let theta = k * (x[0] + 2.0 * x[1]) - kn * t;
        (theta.cos(), kn * theta.sin())
    }

    fn plane_wave_error(n: usize) -> (f64, f64) {
        let l = 2.0;
        let h = l / n as f64;
        let mut g = LinearGrid::new(n, h, LinearBoundary::Periodic);
        g.fill(|x| {
            let mut row = [0.0; LIN_FIELDS];
            row[..6].copy_from_slice(&em_plane_wave(l, 0.0, x));
            let (hb, p) = gw_plane_wave(l, 0.0, x);
            row[OFF_H + sym_index(1, 2)] = hb;
            row[OFF_P + sym_index(1, 2)] = p;
            row
        });
        let dt = 0.25 * h;
        let steps = (0.5 / dt).round() as usize;
        let cfg = LinearConfig::default();
        let mut t = 0.0;
        for _ in 0..steps {
            linear_step_rk4(&mut g, t, dt, &cfg);
            t += dt;
        }
        let (mut em, mut gw) = (0.0f64, 0.0f64);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = g.point(ix, iy, iz);
                    let ex = em_plane_wave(l, t, x);
                    for f in 0..6 {
                        em = em.max((g.get(ix, iy, iz, f) - ex[f]).abs());
                    }
                    let (hb, _) = gw_plane_wave(l, t, x);
                    gw = gw.max((g.get(ix, iy, iz, OFF_H + sym_index(1, 2)) - hb).abs());
                }
            }
        }
        (em, gw)
    }

    /// Test L1: EM and gravitational plane waves in a periodic box match the
    /// exact solution and converge at 4th order.
    #[test]
    fn plane_waves_converge_at_fourth_order() {
        let (em1, gw1) = plane_wave_error(16);
        let (em2, gw2) = plane_wave_error(32);
        let (oe, og) = ((em1 / em2).log2(), (gw1 / gw2).log2());
        println!("L1: EM {em1:.2e} → {em2:.2e} (order {oe:.2}), GW {gw1:.2e} → {gw2:.2e} (order {og:.2})");
        assert!(oe > 3.7 && og > 3.7, "orders EM {oe:.2}, GW {og:.2}");
        assert!(em2 < 1e-3 && gw2 < 1e-3);
    }

    /// The discrete divergence of E and B does not change in time (central
    /// differences commute, so div curl = 0 discretely), and the EM energy is
    /// conserved up to RK4's time-step error. RK4 is slightly dissipative
    /// (|amplification| = 1 − (ω dt)⁶/144 per step), so the energy lost over a
    /// fixed time scales like dt⁵: halving dt must cut it by ≳ 16×.
    #[test]
    fn maxwell_preserves_divergence_and_energy() {
        let n = 24;
        let l = 4.0;
        let h = l / n as f64;
        let k = 2.0 * PI / l;
        let init = |x: [f64; 3]| {
            // E = ∇ × (ẑ ψ), ψ = sin(kx) cos(2ky + 0.3), plus E_x(z) and B_z(x).
            let mut row = [0.0; LIN_FIELDS];
            let (a, b) = (k * x[0], 2.0 * k * x[1] + 0.3);
            row[0] = 2.0 * k * a.sin() * (-b.sin()) + 0.2 * (k * x[2]).cos();
            row[1] = -k * a.cos() * b.cos();
            row[5] = 0.1 * (k * x[0]).sin();
            row
        };
        let run = |dt: f64| {
            let mut g = LinearGrid::new(n, h, LinearBoundary::Periodic);
            g.fill(init);
            let e0 = em_energy(&g);
            let (de0, db0) = divergence_l2(&g);
            let cfg = LinearConfig::default();
            let steps = (1.6 / dt).round() as usize;
            for s in 0..steps {
                linear_step_rk4(&mut g, s as f64 * dt, dt, &cfg);
            }
            let (de, db) = divergence_l2(&g);
            // The sampled field has a truncation-size discrete divergence; the
            // scheme must keep it exactly constant.
            assert!((de - de0).abs() < 1e-12 && (db - db0).abs() < 1e-12, "divergence changed: {de0:e}→{de:e}, {db0:e}→{db:e}");
            (em_energy(&g) - e0).abs() / e0
        };
        let (d1, d2) = (run(0.2 * h), run(0.1 * h));
        println!("energy drift {d1:.2e} (dt = 0.2h) → {d2:.2e} (dt = 0.1h), ratio {:.1}", d1 / d2);
        assert!(d1 < 1e-5, "energy drift {d1:e}");
        assert!(d1 / d2 > 16.0, "energy drift is not a time-step error: ratio {:.1}", d1 / d2);
    }

    /// Test L4: the evolution is exactly linear. Two runs with prescribed
    /// gravitational sources and EM fields, and one run of their sum, agree
    /// to round-off.
    #[test]
    fn superposition_is_exact() {
        let n = 16;
        let h = 0.25;
        let src_a = |t: f64, x: [f64; 3]| {
            let mut s = [0.0; 10];
            s[sym_index(1, 1)] = (t + x[0]).sin() * (x[1] * 0.7).cos();
            s[sym_index(0, 2)] = 0.3 * (x[2] - t).cos();
            s
        };
        let src_b = |t: f64, x: [f64; 3]| {
            let mut s = [0.0; 10];
            s[sym_index(1, 1)] = 0.5 * (2.0 * t).cos() * x[1].sin();
            s[sym_index(3, 3)] = (x[0] + x[2]).sin();
            s
        };
        let src_ab = |t: f64, x: [f64; 3]| {
            let (a, b) = (src_a(t, x), src_b(t, x));
            let mut s = [0.0; 10];
            for i in 0..10 {
                s[i] = a[i] + b[i];
            }
            s
        };
        let init_a = |x: [f64; 3]| {
            let mut r = [0.0; LIN_FIELDS];
            r[2] = (x[0] * 1.3).sin();
            r[OFF_H + 4] = (x[1]).cos();
            r
        };
        let init_b = |x: [f64; 3]| {
            let mut r = [0.0; LIN_FIELDS];
            r[4] = (x[2] * 0.8).cos();
            r[OFF_P + 7] = (x[0] - x[1]).sin();
            r
        };
        let run = |init: &(dyn Fn([f64; 3]) -> [f64; LIN_FIELDS] + Sync), src: &(dyn Fn(f64, [f64; 3]) -> [f64; 10] + Sync)| {
            let mut g = LinearGrid::new(n, h, LinearBoundary::Sommerfeld);
            g.fill(init);
            let cfg = LinearConfig { source: GravitySource::Prescribed(src), current: None, eps_ko: 0.1 };
            for s in 0..10 {
                linear_step_rk4(&mut g, s as f64 * 0.05, 0.05, &cfg);
            }
            g
        };
        let ga = run(&init_a, &src_a);
        let gb = run(&init_b, &src_b);
        let init_ab = |x: [f64; 3]| {
            let (a, b) = (init_a(x), init_b(x));
            let mut r = [0.0; LIN_FIELDS];
            for i in 0..LIN_FIELDS {
                r[i] = a[i] + b[i];
            }
            r
        };
        let gab = run(&init_ab, &src_ab);
        let scale = gab.raw().iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let err = ga.raw().iter().zip(gb.raw()).zip(gab.raw()).map(|((a, b), c)| (a + b - c).abs()).fold(0.0, f64::max);
        println!("L4: max |a + b − (a+b)| = {err:.2e} (field scale {scale:.2e})");
        assert!(err < 1e-13 * scale.max(1.0), "superposition violated: {err:e}");
    }

    fn lorenz_violation(n: usize, conserved: bool) -> f64 {
        let l = 6.0;
        let h = l / n as f64;
        let q = RotatingQuadrupole { centre: [3.0, 3.0, 3.0], ..RotatingQuadrupole::default() };
        // Dropping the momentum density T_0i breaks conservation.
        let src = move |t: f64, x: [f64; 3]| {
            let mut s = q.stress_energy(t, x);
            if !conserved {
                for i in 1..4 {
                    s[sym_index(0, i)] = 0.0;
                }
            }
            s
        };
        let mut g = LinearGrid::new(n, h, LinearBoundary::Periodic);
        let cfg = LinearConfig { source: GravitySource::Prescribed(&src), current: None, eps_ko: 0.0 };
        let dt = 0.25 * h;
        let steps = (1.5 / dt).round() as usize;
        for s in 0..steps {
            linear_step_rk4(&mut g, s as f64 * dt, dt, &cfg);
        }
        lorenz_constraint_l2(&g)
    }

    /// Test L5: for a conserved source the Lorenz gauge condition is
    /// preserved — its violation is pure truncation error and converges to
    /// zero at 4th order. Dropping the source's momentum density (breaking
    /// conservation) produces an O(1) violation that does not converge.
    #[test]
    fn lorenz_gauge_preserved_for_conserved_source() {
        let (c1, c2) = (lorenz_violation(24, true), lorenz_violation(48, true));
        let broken = lorenz_violation(48, false);
        let order = (c1 / c2).log2();
        println!("L5: conserved {c1:.2e} → {c2:.2e} (order {order:.2}); non-conserved {broken:.2e}");
        assert!(order > 3.5, "Lorenz violation order {order:.2}");
        assert!(broken > 100.0 * c2, "non-conserved source not detected: {broken:e} vs {c2:e}");
    }

    /// EM stress–energy against closed forms: energy density, Poynting
    /// momentum, trace of the spatial stress S = ρ (EM is trace-free).
    #[test]
    fn em_stress_energy_closed_forms() {
        let e = [0.3, -1.2, 0.5];
        let b = [0.7, 0.2, -0.4];
        let t = em_stress_energy(e, b);
        let e2: f64 = e.iter().map(|v| v * v).sum();
        let b2: f64 = b.iter().map(|v| v * v).sum();
        assert!((t[sym_index(0, 0)] - (e2 + b2) / (8.0 * PI)).abs() < 1e-15);
        let sx = e[1] * b[2] - e[2] * b[1];
        assert!((t[sym_index(0, 1)] + sx / (4.0 * PI)).abs() < 1e-15);
        let trace = t[sym_index(1, 1)] + t[sym_index(2, 2)] + t[sym_index(3, 3)];
        assert!((trace - t[sym_index(0, 0)]).abs() < 1e-15, "S ≠ ρ");
        // −T_00 + Σ T_ii = 0 (trace-free in 4D)
        assert!((-t[0] + trace).abs() < 1e-15);
    }

    /// With Sommerfeld boundaries, an outgoing EM pulse leaves the box: after
    /// it has passed the boundary, almost no energy remains.
    #[test]
    fn em_pulse_leaves_through_sommerfeld_boundary() {
        let n = 41;
        let h = 0.2; // box [−4, 4]³
        let sigma = 0.7;
        let mut g = LinearGrid::new(n, h, LinearBoundary::Sommerfeld);
        // E = ∇ × (ẑ ψ), ψ = e^{−r²/σ²}: divergence-free, B = 0.
        g.fill(|x| {
            let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
            let psi = (-r2 / (sigma * sigma)).exp();
            let mut row = [0.0; LIN_FIELDS];
            row[0] = -2.0 * x[1] / (sigma * sigma) * psi;
            row[1] = 2.0 * x[0] / (sigma * sigma) * psi;
            row
        });
        let e0 = em_energy(&g);
        let cfg = LinearConfig { source: GravitySource::None, current: None, eps_ko: 0.05 };
        let dt = 0.25 * h;
        let steps = (9.0 / dt).round() as usize;
        for s in 0..steps {
            linear_step_rk4(&mut g, s as f64 * dt, dt, &cfg);
        }
        let left = em_energy(&g) / e0;
        println!("EM energy remaining after the pulse left: {left:.2e}");
        assert!(left < 1e-3, "{left:e} of the energy is still in the box");
    }

    #[test]
    fn sym_index_is_a_bijection() {
        let mut seen = [false; 10];
        for mu in 0..4 {
            for nu in mu..4 {
                let k = sym_index(mu, nu);
                assert!(!seen[k]);
                seen[k] = true;
                assert_eq!(k, sym_index(nu, mu));
            }
        }
        assert!(seen.iter().all(|&s| s));
    }
}

/// The Z4c image of the linear metric (for Ψ₄ and the ADM integrals, measured exactly as
/// in a nonlinear run): γ_ij = δ_ij + h_ij, K_ij = −½(ḣ_ij − ∂_ih_0j − ∂_jh_0i) with
/// h_μν = h̄_μν − ½η_μν h̄, α = 1 − ½h_00, zero shift; ∂_ih_0j at 4th order (2nd order
/// one cell from the edge, 0 on the edge).
pub fn z4c_image(lin: &LinearGrid) -> crate::z4c_grid::Z4cGrid {
    use crate::z4c_grid::{Z4cBoundary, Z4cGrid};
    let (n, h) = (lin.n(), lin.h());
    let raw = lin.raw();
    let npts = n * n * n;
    let lower = |p: usize, off: usize| -> [f64; 10] {
        let hb = &raw[p * LIN_FIELDS + off..p * LIN_FIELDS + off + 10];
        let tr = -hb[sym_index(0, 0)] + hb[sym_index(1, 1)] + hb[sym_index(2, 2)] + hb[sym_index(3, 3)];
        let mut out = [0.0; 10];
        for mu in 0..4 {
            for nu in mu..4 {
                let eta = if mu != nu { 0.0 } else if mu == 0 { -1.0 } else { 1.0 };
                out[sym_index(mu, nu)] = hb[sym_index(mu, nu)] - 0.5 * eta * tr;
            }
        }
        out
    };
    let hh: Vec<[f64; 10]> = (0..npts).map(|p| lower(p, OFF_H)).collect();
    let hd: Vec<[f64; 10]> = (0..npts).map(|p| lower(p, OFF_P)).collect();
    let idx = |x: [f64; 3]| {
        let i = |c: f64| ((c / h) + 0.5 * (n as f64 - 1.0)).round() as usize;
        (i(x[0]) * n + i(x[1])) * n + i(x[2])
    };
    let d_h0 = |p: usize, i: usize, j: usize| -> f64 {
        let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
        let c = [ix, iy, iz][i];
        let at = |s: isize| {
            let mut q = [ix as isize, iy as isize, iz as isize];
            q[i] += s;
            hh[((q[0] as usize) * n + q[1] as usize) * n + q[2] as usize][sym_index(0, j + 1)]
        };
        if c >= 2 && c + 2 < n {
            (-at(2) + 8.0 * at(1) - 8.0 * at(-1) + at(-2)) / (12.0 * h)
        } else if c >= 1 && c + 1 < n {
            (at(1) - at(-1)) / (2.0 * h)
        } else {
            0.0
        }
    };
    let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
    g.fill_from_adm(|x| {
        let p = idx(x);
        let mut gam = [0.0; 6];
        let mut k = [0.0; 6];
        for (c, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].into_iter().enumerate() {
            let delta = if i == j { 1.0 } else { 0.0 };
            gam[c] = delta + hh[p][sym_index(i + 1, j + 1)];
            k[c] = -0.5 * (hd[p][sym_index(i + 1, j + 1)] - d_h0(p, i, j) - d_h0(p, j, i));
        }
        let alpha = 1.0 - 0.5 * hh[p][sym_index(0, 0)];
        (gam, k, alpha, [0.0; 3])
    });
    g
}
