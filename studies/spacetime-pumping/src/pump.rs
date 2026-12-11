//! Pump protocols (research plan, Phase A / Gate A).
//!
//! # Source model
//!
//! The primary model is *source-free* Einstein–Maxwell: the emitters on the
//! ring are represented by the electromagnetic wave packets they emit. Every
//! packet is an exact, divergence-free vacuum Maxwell field, so the
//! electromagnetic stress–energy is conserved and gravity sourced by it
//! satisfies ∇_μ T^μν = 0 without any model of the emitter hardware.
//!
//! # Wave packet
//!
//! With ψ_c = A G(x) e^{i k·(x−c)}, G = e^{−|x−c|²/σ²}, and a constant complex
//! polarisation m, the complex electric field is
//! ```text
//!   E_c = ∇ × (m ψ_c) = (a × m) ψ_c,     a = ∇ψ_c/ψ_c = −2(x − c)/σ² + i k,
//! ```
//! a curl, hence exactly divergence-free. The magnetic field is built in
//! Fourier space, B̂_c(q) = q̂ × Ê_c(q) ([`crate::spectral`]), so that every
//! Fourier component travels along its own wave vector: the packet moves
//! forward only, apart from the part of its spectrum with q·k̂ < 0, which is
//! suppressed by e^{−(kσ)²/4} in amplitude.
//!
//! *Lesson recorded in the plan:* the paraxial shortcut B = −(i/|k|)∇×∇×(mψ)
//! treats all components as having wavenumber |k| and leaves an O(1/(kσ)²)
//! backward-moving part — measured as a centroid speed of 0.93c at kσ = 5.
//!
//! # Pump protocol
//!
//! N emitters sit on a ring of radius R in the xy-plane at angles 2πj/N.
//! Shot n = cycle·N + j is fired by emitter j at time t_n = n Δt, aimed past
//! the centre with impact parameter b, so that it carries angular momentum
//! ≈ +b·U about z. Consecutive shots come from consecutive emitters
//! (counter-clockwise), so the firing pattern rotates with period N Δt.
//! Packets propagate freely, so the whole train is placed in the initial data:
//! at t = 0 packet n sits a distance t_n behind its emitter along its
//! direction of travel and passes the emitter at t ≈ t_n.

use numerical_relativity::pmath::Portable;
use crate::spectral::{dft3, wavenumber, C};
use rayon::prelude::*;
use numerical_relativity::linear::{LinearBoundary, LinearGrid, OFF_B, OFF_E};
use std::f64::consts::PI;

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

// ---------------------------------------------------------------------------
// Wave packet
// ---------------------------------------------------------------------------

/// Polarisation of a packet relative to its direction of travel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Polarisation {
    /// E along k̂ × ẑ-ish: m = e₂ with (e₁, e₂, k̂) right-handed and e₁ ∝ ẑ × k̂.
    Linear,
    /// Circular, m = (e₁ + i e₂)/√2.
    CircularPlus,
    /// Circular, m = (e₁ − i e₂)/√2.
    CircularMinus,
    /// Out-of-plane pumps (tilt > 0): circular, with the helicity of each
    /// packet chosen so that its spin has a +z component (aligned with the
    /// orbital L_z of the ring): CircularPlus on upward packets, CircularMinus
    /// on downward ones.
    SpinAligned,
    /// As [`Self::SpinAligned`] with every helicity reversed: spin along −z.
    SpinAnti,
}

/// A Gaussian electromagnetic wave packet.
#[derive(Debug, Clone, Copy)]
pub struct WavePacket {
    pub centre: [f64; 3],
    /// Wave vector k (|k| = 2π/λ); the packet travels along k̂.
    pub k: [f64; 3],
    pub sigma: f64,
    pub amplitude: f64,
    pol: [C; 3],
}

impl WavePacket {
    pub fn new(centre: [f64; 3], direction: [f64; 3], lambda: f64, sigma: f64, amplitude: f64, pol: Polarisation) -> Self {
        let d = norm(direction);
        let khat = [direction[0] / d, direction[1] / d, direction[2] / d];
        let kmag = 2.0 * PI / lambda;
        let k = [kmag * khat[0], kmag * khat[1], kmag * khat[2]];
        let reference = if khat[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let e1 = {
            let c = cross(reference, khat);
            let n = norm(c);
            [c[0] / n, c[1] / n, c[2] / n]
        };
        let e2 = cross(khat, e1);
        let r = 1.0 / 2f64.sqrt();
        let pol = match pol {
            Polarisation::SpinAligned | Polarisation::SpinAnti => {
                // per packet: CircularPlus has spin along +k̂
                let plus = (khat[2] > 0.0) == (pol == Polarisation::SpinAligned);
                assert!(khat[2] != 0.0, "spin-locked polarisation needs a tilted packet");
                return Self::new(centre, direction, lambda, sigma, amplitude, if plus { Polarisation::CircularPlus } else { Polarisation::CircularMinus });
            }
            Polarisation::Linear => [C::new(e2[0], 0.0), C::new(e2[1], 0.0), C::new(e2[2], 0.0)],
            Polarisation::CircularPlus => [C::new(r * e1[0], r * e2[0]), C::new(r * e1[1], r * e2[1]), C::new(r * e1[2], r * e2[2])],
            Polarisation::CircularMinus => [C::new(r * e1[0], -r * e2[0]), C::new(r * e1[1], -r * e2[1]), C::new(r * e1[2], -r * e2[2])],
        };
        Self { centre, k, sigma, amplitude, pol }
    }

    pub fn wavenumber(&self) -> f64 {
        norm(self.k)
    }

    pub fn direction(&self) -> [f64; 3] {
        let k = self.wavenumber();
        [self.k[0] / k, self.k[1] / k, self.k[2] / k]
    }

    /// Complex electric field E_c = (a × m) ψ_c at x (t = 0). The physical
    /// field is its real part.
    pub fn complex_e(&self, x: [f64; 3]) -> [C; 3] {
        let y = [x[0] - self.centre[0], x[1] - self.centre[1], x[2] - self.centre[2]];
        let s2 = self.sigma * self.sigma;
        let g = self.amplitude * (-(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]) / s2).pexp();
        if g == 0.0 {
            return [C::default(); 3];
        }
        let phase = self.k[0] * y[0] + self.k[1] * y[1] + self.k[2] * y[2];
        let psi = C::new(g * phase.pcos(), g * phase.psin());
        let a = [
            C::new(-2.0 * y[0] / s2, self.k[0]),
            C::new(-2.0 * y[1] / s2, self.k[1]),
            C::new(-2.0 * y[2] / s2, self.k[2]),
        ];
        let m = &self.pol;
        let axm = [
            a[1].mul(m[2]).sub(a[2].mul(m[1])),
            a[2].mul(m[0]).sub(a[0].mul(m[2])),
            a[0].mul(m[1]).sub(a[1].mul(m[0])),
        ];
        [axm[0].mul(psi), axm[1].mul(psi), axm[2].mul(psi)]
    }

    /// Energy U = (1/8π) ∫ (E² + B²).
    ///
    /// With the one-way B, ∫B² = ∫E² exactly, and ∫E² = ½ ∫|E_c|² up to
    /// terms of order e^{−(kσ)²/2}. For real m ⊥ k or circular m,
    /// |a × m|² = |k × m|² + (4/σ⁴)|y × m|², whose Gaussian average gives
    /// ```text
    ///   U = A² (π/2)^{3/2} σ³ [ k² |m⊥|² + 2|m|²/σ² ] / 8π.
    /// ```
    pub fn energy(&self) -> f64 {
        let khat = self.direction();
        let mk = C::new(
            self.pol[0].re * khat[0] + self.pol[1].re * khat[1] + self.pol[2].re * khat[2],
            self.pol[0].im * khat[0] + self.pol[1].im * khat[1] + self.pol[2].im * khat[2],
        );
        let m2: f64 = self.pol.iter().map(|c| c.norm2()).sum();
        let mperp2 = m2 - mk.norm2();
        let k = self.wavenumber();
        let s = self.sigma;
        self.amplitude.powi(2) * (PI / 2.0).ppowf(1.5) * s.powi(3) * (k * k * mperp2 + 2.0 * m2 / (s * s)) / (8.0 * PI)
    }
}

// ---------------------------------------------------------------------------
// Pump protocol
// ---------------------------------------------------------------------------

/// A rotating ring of emitters firing a train of wave packets.
#[derive(Debug, Clone, Copy)]
pub struct PumpProtocol {
    /// Number of emitters N on the ring.
    pub emitters: usize,
    /// Ring radius R.
    pub ring_radius: f64,
    /// Impact parameter b (0 ≤ b < R) of every shot about the z-axis.
    pub impact_parameter: f64,
    /// Number of full turns K (N·K shots in total).
    pub cycles: usize,
    /// Time Δt between consecutive shots; one turn of the pattern takes N·Δt.
    pub interval: f64,
    pub wavelength: f64,
    /// Gaussian width σ of each packet.
    pub width: f64,
    /// Field amplitude A of each packet (sets ε).
    pub amplitude: f64,
    pub polarisation: Polarisation,
    /// Out-of-plane angle θ (degrees) of every shot: even emitters fire
    /// upwards, odd ones downwards (N even: no net momentum along z). Each
    /// emitter sits at height ∓R cos α tan θ, so that every packet still
    /// passes the z-axis at distance b in the plane z = 0. θ = 0: the
    /// planar ring.
    pub tilt_degrees: f64,
    /// Where each packet has its Gaussian waist (focus). [`Focus::Start`]: at its
    /// starting point at t = 0, set back by t_n (the original protocol; later
    /// packets reach the centre strongly defocused). [`Focus::Emitter`]: at its
    /// emitter, reached at t = t_n, so every turn is the same.
    pub focus: Focus,
}

/// Position of each packet's waist, see [`PumpProtocol::focus`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Focus {
    #[default]
    Start,
    Emitter,
}

/// The Phase B baseline of the research plan (Gate A).
impl Default for PumpProtocol {
    fn default() -> Self {
        Self {
            emitters: 4,
            ring_radius: 3.0,
            impact_parameter: 1.0,
            cycles: 1,
            interval: 0.75,
            wavelength: 1.5,
            width: 0.8,
            amplitude: 1.0,
            polarisation: Polarisation::Linear,
            tilt_degrees: 0.0,
            focus: Focus::Start,
        }
    }
}

/// One shot of a protocol.
#[derive(Debug, Clone, Copy)]
pub struct Shot {
    pub emitter: usize,
    /// Time t_n at which the packet passes its emitter.
    pub fire_time: f64,
    /// Time at which the packet is closest to the z-axis (distance b).
    pub closest_approach_time: f64,
    /// The packet at t = 0 is the Gaussian packet centred at
    /// `packet.centre + d·focus_delay` (its waist), propagated back in time by
    /// `focus_delay`: 0 for [`Focus::Start`], t_n for [`Focus::Emitter`].
    pub focus_delay: f64,
    pub packet: WavePacket,
}

impl PumpProtocol {
    /// Emitter j's position and the unit direction of its shots: −r̂ rotated
    /// towards +φ̂ by α = asin(b/R), so that (x × d)_z = b cos θ > 0, then
    /// tilted by ±θ out of the plane (upwards for even j).
    fn emitter(&self, j: usize) -> ([f64; 3], [f64; 3]) {
        let phi = 2.0 * PI * j as f64 / self.emitters as f64;
        let (rhat, phihat) = ([phi.pcos(), phi.psin(), 0.0], [-phi.psin(), phi.pcos(), 0.0]);
        let sa = self.impact_parameter / self.ring_radius;
        let ca = (1.0 - sa * sa).sqrt();
        let up = if j % 2 == 0 { 1.0 } else { -1.0 };
        let (st, ct) = if self.tilt_degrees == 0.0 { (0.0, 1.0) } else { self.tilt().sin_cos() };
        let pos = [self.ring_radius * rhat[0], self.ring_radius * rhat[1], -up * self.ring_radius * ca * st / ct];
        let d = [ct * (-ca * rhat[0] + sa * phihat[0]), ct * (-ca * rhat[1] + sa * phihat[1]), up * st];
        (pos, d)
    }

    /// All shots, in firing order.
    pub fn shots(&self) -> Vec<Shot> {
        assert!(self.impact_parameter >= 0.0 && self.impact_parameter < self.ring_radius);
        assert!(self.tilt_degrees == 0.0 || self.emitters % 2 == 0, "a tilted pump needs an even number of emitters");
        assert!(self.tilt_degrees >= 0.0 && self.tilt_degrees < 90.0);
        let ca = (1.0 - (self.impact_parameter / self.ring_radius).powi(2)).sqrt();
        // path length from the emitter to the closest approach (in-plane speed cos θ)
        let to_axis = self.ring_radius * ca / self.tilt().pcos();
        (0..self.emitters * self.cycles)
            .map(|n| {
                let j = n % self.emitters;
                let t_n = n as f64 * self.interval;
                let (pos, d) = self.emitter(j);
                let centre = [pos[0] - d[0] * t_n, pos[1] - d[1] * t_n, pos[2] - d[2] * t_n];
                Shot {
                    emitter: j,
                    fire_time: t_n,
                    closest_approach_time: t_n + to_axis,
                    focus_delay: match self.focus {
                        Focus::Start => 0.0,
                        Focus::Emitter => t_n,
                    },
                    packet: WavePacket::new(centre, d, self.wavelength, self.width, self.amplitude, self.polarisation),
                }
            })
            .collect()
    }

    /// The train's E and B at t = 0 on an n³ grid-centred grid of spacing h
    /// (index (ix·n + iy)·n + iz). B is built spectrally so every packet is
    /// one-way. Packets must be well inside the box.
    pub fn fields(&self, n: usize, h: f64) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
        train_fields(&self.shots(), n, h)
    }

    /// Write the train's E and B into a Sommerfeld-mode linear grid
    /// (gravitational fields untouched); see [`Self::fields`].
    pub fn fill_linear_grid(&self, grid: &mut LinearGrid) {
        assert_eq!(grid.boundary(), LinearBoundary::Sommerfeld);
        let n = grid.n();
        let (e, b) = self.fields(n, grid.h());
        for p in 0..n * n * n {
            let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
            for c in 0..3 {
                grid.set(ix, iy, iz, OFF_E + c, e[p][c]);
                grid.set(ix, iy, iz, OFF_B + c, b[p][c]);
            }
        }
    }

    /// Out-of-plane angle θ in radians.
    pub fn tilt(&self) -> f64 {
        self.tilt_degrees.to_radians()
    }

    /// Period of the rotating firing pattern, N·Δt.
    pub fn pattern_period(&self) -> f64 {
        self.emitters as f64 * self.interval
    }

    /// Angular velocity of the firing pattern, 2π/(N Δt).
    pub fn pattern_angular_velocity(&self) -> f64 {
        2.0 * PI / self.pattern_period()
    }

    /// Total energy (packets assumed not to overlap).
    pub fn energy(&self) -> f64 {
        self.shots().iter().map(|s| s.packet.energy()).sum()
    }

    /// Approximate total L_z ≈ b·U cos θ (orbital; exact up to the
    /// O(1/(kσ)²) difference between |P| and U for a finite packet) plus the
    /// spin ±U sin θ/ω of the spin-locked polarisations.
    pub fn angular_momentum_z_estimate(&self) -> f64 {
        let u = self.energy();
        let spin = u * self.tilt().psin() * self.wavelength / (2.0 * PI);
        self.impact_parameter * u * self.tilt().pcos()
            + match self.polarisation {
                Polarisation::SpinAligned => spin,
                Polarisation::SpinAnti => -spin,
                _ => 0.0,
            }
    }

    /// Radius containing every packet at t = 0: centre plus 3 widths, with the
    /// width of a packet propagated back from its waist by `focus_delay`,
    /// σ√(1 + (τ/z_R)²), z_R = kσ²/2.
    pub fn extent(&self) -> f64 {
        let zr = PI / self.wavelength * self.width * self.width;
        self.shots()
            .iter()
            .map(|s| norm(s.packet.centre) + 3.0 * self.width * (1.0 + (s.focus_delay / zr).powi(2)).sqrt())
            .fold(0.0, f64::max)
    }

    /// Dimensionless strength ε = U_total/R (G = c = 1).
    pub fn strength(&self) -> f64 {
        self.energy() / self.ring_radius
    }
}

/// E and B at t = 0 of a train of shots on an n³ grid-centred grid of spacing h
/// (index (ix·n + iy)·n + iz), built in Fourier space.
///
/// A packet E_c = ∇ψ × m with ψ = A e^{−|x−c|²/σ²} e^{ik·(x−c)} has the transform
/// Ê(q) = i (q × m) A (πσ²)^{3/2} e^{−σ²|q−k|²/4} e^{−iq·c}; the grid DFT of its
/// samples is that divided by h³, times e^{iq·x₀} for the grid origin x₀. A shot
/// with focus delay τ is the packet with its waist at c = centre + d·τ, propagated
/// back by τ: each mode times e^{+i|q|τ} (one-way, positive frequency). B is the
/// one-way field q̂ × Ê. One inverse DFT per component; the physical fields are
/// the real parts. Exact in vacuum up to periodic images, so packets must lie well
/// inside the box ([`PumpProtocol::extent`]).
pub fn train_fields(shots: &[Shot], n: usize, h: f64) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let npts = n * n * n;
    let x0 = numerical_relativity::boundary::coord(0, n, h);
    let qs: Vec<f64> = (0..n).map(|m| wavenumber(m, n, h)).collect();
    struct P {
        c: [f64; 3],
        k: [f64; 3],
        m: [C; 3],
        s2: f64,
        pref: f64,
        tau: f64,
    }
    let ps: Vec<P> = shots
        .iter()
        .map(|s| {
            let w = &s.packet;
            let d = w.direction();
            let tau = s.focus_delay;
            let c = [w.centre[0] + d[0] * tau, w.centre[1] + d[1] * tau, w.centre[2] + d[2] * tau];
            let s2 = w.sigma * w.sigma;
            P { c, k: w.k, m: w.pol, s2, pref: w.amplitude * (PI * s2).ppowf(1.5) / (h * h * h), tau }
        })
        .collect();
    let mut eh: Vec<[C; 3]> = vec![[C::default(); 3]; npts];
    eh.par_iter_mut().enumerate().for_each(|(p, out)| {
        let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
        let q = [qs[ix], qs[iy], qs[iz]];
        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        let mut acc = [C::default(); 3];
        for pk in &ps {
            let dq2 = (q[0] - pk.k[0]).powi(2) + (q[1] - pk.k[1]).powi(2) + (q[2] - pk.k[2]).powi(2);
            let ex = -pk.s2 * dq2 / 4.0;
            if ex < -60.0 {
                continue;
            }
            let g = pk.pref * ex.pexp();
            // phase: −q·c (packet position) + q·x₀ (grid origin, all three axes) + |q|τ (back-propagation)
            let ph = -(q[0] * pk.c[0] + q[1] * pk.c[1] + q[2] * pk.c[2]) + x0 * (q[0] + q[1] + q[2]) + qn * pk.tau;
            let psi = C::new(g * ph.pcos(), g * ph.psin());
            // i (q × m) ψ̂
            let qxm = [
                pk.m[2].scale(q[1]).sub(pk.m[1].scale(q[2])),
                pk.m[0].scale(q[2]).sub(pk.m[2].scale(q[0])),
                pk.m[1].scale(q[0]).sub(pk.m[0].scale(q[1])),
            ];
            for c in 0..3 {
                acc[c] = acc[c].add(C::new(0.0, 1.0).mul(qxm[c]).mul(psi));
            }
        }
        *out = acc;
    });
    let mut e_c = [vec![C::default(); npts], vec![C::default(); npts], vec![C::default(); npts]];
    let mut b_c = [vec![C::default(); npts], vec![C::default(); npts], vec![C::default(); npts]];
    for p in 0..npts {
        let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
        let q = [qs[ix], qs[iy], qs[iz]];
        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        let e = eh[p];
        for c in 0..3 {
            e_c[c][p] = e[c];
        }
        if qn > 0.0 {
            let u = [q[0] / qn, q[1] / qn, q[2] / qn];
            b_c[0][p] = e[2].scale(u[1]).sub(e[1].scale(u[2]));
            b_c[1][p] = e[0].scale(u[2]).sub(e[2].scale(u[0]));
            b_c[2][p] = e[1].scale(u[0]).sub(e[0].scale(u[1]));
        }
    }
    drop(eh);
    for comp in e_c.iter_mut().chain(b_c.iter_mut()) {
        dft3(comp, n, true);
    }
    let e = (0..npts).map(|p| [e_c[0][p].re, e_c[1][p].re, e_c[2][p].re]).collect();
    let b = (0..npts).map(|p| [b_c[0][p].re, b_c[1][p].re, b_c[2][p].re]).collect();
    (e, b)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectral::one_way_magnetic_field;
    use numerical_relativity::linear::{linear_step_rk4, GravitySource, LinearConfig};

    /// The original construction: sum of complex_e on the grid, one-way B by DFT.
    fn fields_direct(shots: &[Shot], n: usize, h: f64) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
        let npts = n * n * n;
        let mut e_c = [vec![C::default(); npts], vec![C::default(); npts], vec![C::default(); npts]];
        for p in 0..npts {
            let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
            let x = [numerical_relativity::boundary::coord(ix, n, h), numerical_relativity::boundary::coord(iy, n, h), numerical_relativity::boundary::coord(iz, n, h)];
            for s in shots {
                let e = s.packet.complex_e(x);
                for c in 0..3 {
                    e_c[c][p] = e_c[c][p].add(e[c]);
                }
            }
        }
        let b_c = one_way_magnetic_field(&e_c, n, h);
        let e = (0..npts).map(|p| [e_c[0][p].re, e_c[1][p].re, e_c[2][p].re]).collect();
        let b = (0..npts).map(|p| [b_c[0][p].re, b_c[1][p].re, b_c[2][p].re]).collect();
        (e, b)
    }

    fn max_rel_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
        let scale = a.iter().flat_map(|v| v.iter()).fold(0.0f64, |m, x| m.max(x.abs()));
        a.iter().zip(b).flat_map(|(u, v)| (0..3).map(move |c| (u[c] - v[c]).abs())).fold(0.0, f64::max) / scale
    }

    #[test]
    fn fourier_train_reproduces_the_direct_construction() {
        // Focus::Start through train_fields must give the original fields: the
        // baseline train (4 packets) and a tilted circular one, at production-like h.
        for p in [PumpProtocol::default(), PumpProtocol { cycles: 2, tilt_degrees: 30.0, polarisation: Polarisation::SpinAligned, ..PumpProtocol::default() }] {
            let (n, h) = (104, 0.2); // box ±10.3: the last packet reaches about 7.7
            let shots = p.shots();
            let (e1, b1) = train_fields(&shots, n, h);
            let (e0, b0) = fields_direct(&shots, n, h);
            let (de, db) = (max_rel_diff(&e0, &e1), max_rel_diff(&b0, &b1));
            println!("Fourier train vs direct (K = {}, tilt {}): max |ΔE|/max|E| = {de:.2e}, |ΔB| = {db:.2e}", p.cycles, p.tilt_degrees);
            // residual: periodic images of the outermost packets (1e-10 for the baseline)
            assert!(de < 1e-6 && db < 1e-6, "ΔE {de}, ΔB {db}");
        }
    }

    #[test]
    fn emitter_focus_reaches_its_waist_at_the_emitter() {
        // One shot fired at t_n = 6 with Focus::Emitter: at t = 0 it is a converging,
        // widened packet; propagated forward exactly by 6 it must be the Gaussian
        // packet with its waist at the emitter.
        let p = PumpProtocol { emitters: 1, cycles: 3, interval: 3.0, ring_radius: 1.5, impact_parameter: 0.5, focus: Focus::Emitter, ..PumpProtocol::default() };
        let shot = p.shots()[2];
        assert_eq!(shot.focus_delay, 6.0);
        let (n, h) = (96, 0.25);
        let npts = n * n * n;
        let (e, b) = train_fields(&[shot], n, h);
        // widened at t = 0: compare the field maximum with the focused packet's
        let at_waist = Shot { focus_delay: 0.0, packet: WavePacket { centre: [shot.packet.centre[0] + shot.packet.direction()[0] * 6.0, shot.packet.centre[1] + shot.packet.direction()[1] * 6.0, shot.packet.centre[2]], ..shot.packet }, ..shot };
        let (ew, bw) = fields_direct(&[at_waist], n, h);
        let peak = |f: &[[f64; 3]]| f.iter().map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()).fold(0.0, f64::max);
        println!("emitter focus: peak |E| at t = 0 is {:.3} of the focused packet's", peak(&e) / peak(&ew));
        assert!(peak(&e) < 0.4 * peak(&ew), "the packet should start defocused");
        // propagate (E, B) forward by 6: one-way modes, E_c(q) e^{−i|q|t}; rebuild E_c from the
        // real fields via the one-way relation E_c = E + i(q̂ × B)·… is not needed: use train_fields'
        // own spectrum instead, i.e. compare against a shot with delay 0 advanced in the other order.
        let mut ec = [vec![C::default(); npts], vec![C::default(); npts], vec![C::default(); npts]];
        for pidx in 0..npts {
            for c in 0..3 {
                // for a one-way positive-frequency field, E_c = E − i (q̂ × B)ˆ… in Fourier space;
                // here simply E + i·H[E], built below from E and B
                ec[c][pidx] = C::new(e[pidx][c], 0.0);
            }
        }
        // for a one-way field, Ê_c(q) = Ê(q) − q̂ × B̂(q) (transverse parts)
        let mut bc = [vec![C::default(); npts], vec![C::default(); npts], vec![C::default(); npts]];
        for pidx in 0..npts {
            for c in 0..3 {
                bc[c][pidx] = C::new(b[pidx][c], 0.0);
            }
        }
        for comp in ec.iter_mut().chain(bc.iter_mut()) {
            dft3(comp, n, false);
        }
        for pidx in 0..npts {
            let (ix, iy, iz) = (pidx / (n * n), (pidx / n) % n, pidx % n);
            let q = [wavenumber(ix, n, h), wavenumber(iy, n, h), wavenumber(iz, n, h)];
            let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
            if qn == 0.0 {
                continue;
            }
            let u = [q[0] / qn, q[1] / qn, q[2] / qn];
            let bb = [bc[0][pidx], bc[1][pidx], bc[2][pidx]];
            let uxb = [bb[2].scale(u[1]).sub(bb[1].scale(u[2])), bb[0].scale(u[2]).sub(bb[2].scale(u[0])), bb[1].scale(u[0]).sub(bb[0].scale(u[1]))];
            let t = 6.0;
            let ph = C::new((qn * t).cos(), -(qn * t).sin());
            for c in 0..3 {
                // E − q̂×B is the positive-frequency (complex) one-way field E_c
                ec[c][pidx] = ec[c][pidx].sub(uxb[c]).mul(ph);
            }
        }
        for comp in ec.iter_mut() {
            dft3(comp, n, true);
        }
        let later: Vec<[f64; 3]> = (0..npts).map(|q| [ec[0][q].re, ec[1][q].re, ec[2][q].re]).collect();
        let d = max_rel_diff(&ew, &later);
        println!("emitter focus, propagated by t_n = 6: max |ΔE|/max|E| against the focused packet = {d:.2e}");
        // residual: periodic images of the widened packet at t = 0 (box ±12)
        assert!(d < 1e-5, "{d}");
        let _ = bw;
    }

    /// Energy, momentum P = ∫E×B/4π, L_z = ∫(x × (E×B))_z/4π and energy
    /// centroid of the EM fields on a grid.
    fn moments(g: &LinearGrid) -> (f64, [f64; 3], f64, [f64; 3]) {
        let n = g.n();
        let h3 = g.h().powi(3);
        let (mut u, mut p, mut l, mut c) = (0.0, [0.0; 3], 0.0, [0.0; 3]);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let x = g.point(ix, iy, iz);
                    let e = [g.get(ix, iy, iz, OFF_E), g.get(ix, iy, iz, OFF_E + 1), g.get(ix, iy, iz, OFF_E + 2)];
                    let b = [g.get(ix, iy, iz, OFF_B), g.get(ix, iy, iz, OFF_B + 1), g.get(ix, iy, iz, OFF_B + 2)];
                    let du = (e.iter().map(|v| v * v).sum::<f64>() + b.iter().map(|v| v * v).sum::<f64>()) / (8.0 * PI) * h3;
                    let s = cross(e, b);
                    for k in 0..3 {
                        p[k] += s[k] / (4.0 * PI) * h3;
                        c[k] += du * x[k];
                    }
                    l += (x[0] * s[1] - x[1] * s[0]) / (4.0 * PI) * h3;
                    u += du;
                }
            }
        }
        (u, p, l, [c[0] / u, c[1] / u, c[2] / u])
    }

    fn grid_with(protocol_or_packet: &PumpProtocol, n: usize, h: f64) -> LinearGrid {
        let mut g = LinearGrid::new(n, h, LinearBoundary::Sommerfeld);
        protocol_or_packet.fill_linear_grid(&mut g);
        g
    }

    /// A single-shot "protocol" for testing one packet: emitter 0 at (R,0,0)
    /// firing with impact parameter b, so the packet starts on the ring.
    fn single(lambda: f64, b: f64, pol: Polarisation) -> PumpProtocol {
        PumpProtocol { emitters: 1, cycles: 1, ring_radius: 1.5, impact_parameter: b, wavelength: lambda, polarisation: pol, ..PumpProtocol::default() }
    }

    /// The spectral initial data is divergence-free (spectrally exact; the
    /// 4th-order finite-difference divergence measures truncation only) and
    /// its energy matches the closed-form U.
    #[test]
    fn packet_energy_and_divergence() {
        use numerical_relativity::linear::divergence_l2;
        for (lambda, pol) in [(1.0, Polarisation::Linear), (0.8, Polarisation::CircularPlus)] {
            let p = single(lambda, 0.5, pol);
            let g = grid_with(&p, 81, 0.1);
            let (u, _, _, _) = moments(&g);
            let (de, db) = divergence_l2(&g);
            let e_scale = (8.0 * PI * u / (8.0f64).powi(3)).sqrt() * 2.0 * PI / lambda;
            println!("λ={lambda} {pol:?}: U/U_formula = {:.5}, div E/scale = {:.1e}, div B/scale = {:.1e}", u / p.energy(), de / e_scale, db / e_scale);
            assert!((u / p.energy() - 1.0).abs() < 2e-3, "energy");
            assert!(de / e_scale < 1e-2 && db / e_scale < 1e-2, "divergence");
        }
    }

    /// Exact conservation laws of the free Maxwell field: the energy centroid
    /// moves with velocity P/U, and energy and momentum are conserved.
    ///
    /// |P|/U < 1 for a one-way packet: its plane-wave components point in
    /// slightly different directions, ⟨q̂⟩ ≈ k̂ (1 − 1/(kσ)²). The grid must
    /// resolve the wavelength well, because the 4th-order scheme's group
    /// velocity is (8 cos kh − 2 cos 2kh)/6: 0.976 at 10 points per wavelength
    /// (measured centroid lag 3.7%), 0.9985 at 20.
    #[test]
    fn packet_moves_with_velocity_p_over_u() {
        let p = PumpProtocol {
            emitters: 1,
            cycles: 1,
            ring_radius: 1.0,
            impact_parameter: 0.0,
            wavelength: 2.0,
            width: 1.0,
            ..PumpProtocol::default()
        };
        let mut g = grid_with(&p, 81, 0.1); // 20 points per wavelength
        let (u0, p0, _, c0) = moments(&g);
        let cfg = LinearConfig { source: GravitySource::None, current: None, eps_ko: 0.0 };
        let (dt, t_end): (f64, f64) = (0.025, 1.0);
        for s in 0..(t_end / dt).round() as usize {
            linear_step_rk4(&mut g, s as f64 * dt, dt, &cfg);
        }
        let (u1, p1, _, c1) = moments(&g);
        let v = [p0[0] / u0, p0[1] / u0, p0[2] / u0];
        let moved = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]];
        let err = norm([moved[0] - v[0] * t_end, moved[1] - v[1] * t_end, moved[2] - v[2] * t_end]);
        let kappa = 2.0 * PI / 2.0 * 1.0; // kσ
        println!(
            "|P|/U = {:.4} (1 − 1/(kσ)² = {:.4}); centroid error {:.2}% of |v|t; ΔU/U = {:.1e}, ΔP/P = {:.1e}",
            norm(v),
            1.0 - 1.0 / (kappa * kappa),
            100.0 * err / (norm(v) * t_end),
            (u1 - u0) / u0,
            norm([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]) / norm(p0)
        );
        assert!(norm(v) < 1.0 && norm(v) > 0.85);
        assert!(err < 0.01 * norm(v) * t_end, "centroid does not move with P/U");
        assert!(((u1 - u0) / u0).abs() < 1e-4);
    }

    /// Orbital angular momentum: L_z = (c × P)_z exactly for a packet centred
    /// at c (no intrinsic orbital part by symmetry); for the protocol
    /// geometry (c × P̂)_z = b.
    #[test]
    fn packet_angular_momentum() {
        let p = single(0.8, 0.7, Polarisation::Linear);
        let g = grid_with(&p, 81, 0.1);
        let (u, mom, l, _) = moments(&g);
        let c = p.shots()[0].packet.centre;
        let orbital = c[0] * mom[1] - c[1] * mom[0];
        println!("L_z/(c×P)_z = {:.5}, L_z/(bU) = {:.4}", l / orbital, l / (0.7 * u));
        assert!((l / orbital - 1.0).abs() < 2e-3);
        assert!((l / (0.7 * u) - 1.0).abs() < 0.03);
    }

    /// A circular packet travelling along +z carries spin ±U/ω along z.
    #[test]
    fn circular_packet_spin() {
        for (pol, sign) in [(Polarisation::CircularPlus, 1.0), (Polarisation::CircularMinus, -1.0)] {
            let mut g = LinearGrid::new(73, 0.1, LinearBoundary::Sommerfeld);
            // Build directly: packet at the origin moving along +z.
            let w = WavePacket::new([0.0; 3], [0.0, 0.0, 1.0], 0.6, 0.8, 1.0, pol);
            let n = g.n();
            let mut e_c = [vec![C::default(); n * n * n], vec![C::default(); n * n * n], vec![C::default(); n * n * n]];
            for q in 0..n * n * n {
                let e = w.complex_e(g.point(q / (n * n), (q / n) % n, q % n));
                for c in 0..3 {
                    e_c[c][q] = e[c];
                }
            }
            let b_c = one_way_magnetic_field(&e_c, n, g.h());
            for q in 0..n * n * n {
                let (ix, iy, iz) = (q / (n * n), (q / n) % n, q % n);
                for c in 0..3 {
                    g.set(ix, iy, iz, OFF_E + c, e_c[c][q].re);
                    g.set(ix, iy, iz, OFF_B + c, b_c[c][q].re);
                }
            }
            let (u, _, l, _) = moments(&g);
            let ratio = l / (u / w.wavenumber());
            println!("{pol:?}: L_z/(U/ω) = {ratio:.4}");
            assert!((ratio - sign).abs() < 0.03, "spin {ratio} for {pol:?}");
        }
    }

    #[test]
    fn protocol_geometry_and_timing() {
        let p = PumpProtocol { cycles: 2, ..PumpProtocol::default() };
        let shots = p.shots();
        assert_eq!(shots.len(), 8);
        for (n, s) in shots.iter().enumerate() {
            assert_eq!(s.emitter, n % 4);
            assert!((s.fire_time - n as f64 * p.interval).abs() < 1e-12);
            let c = s.packet.centre;
            let d = s.packet.direction();
            let at_fire = [c[0] + d[0] * s.fire_time, c[1] + d[1] * s.fire_time];
            assert!(((at_fire[0].powi(2) + at_fire[1].powi(2)).sqrt() - p.ring_radius).abs() < 1e-12);
            let lz = c[0] * d[1] - c[1] * d[0];
            assert!((lz - p.impact_parameter).abs() < 1e-12);
            let tc = s.closest_approach_time;
            let at_c = [c[0] + d[0] * tc, c[1] + d[1] * tc];
            assert!(((at_c[0].powi(2) + at_c[1].powi(2)).sqrt() - p.impact_parameter).abs() < 1e-12);
        }
        assert!((p.pattern_angular_velocity() - 2.0 * PI / 3.0).abs() < 1e-12);
        assert!((p.angular_momentum_z_estimate() - p.impact_parameter * p.energy()).abs() < 1e-12);
    }

    /// Tilted pump: every packet passes the z-axis at distance b in the plane
    /// z = 0 at its closest-approach time, emitters alternate up and down
    /// (no net momentum), and the orbital L_z per packet is b cos θ.
    #[test]
    fn tilted_protocol_geometry() {
        let p = PumpProtocol { cycles: 2, tilt_degrees: 40.0, ..PumpProtocol::default() };
        let mut pz = 0.0;
        for s in p.shots() {
            let (c, d) = (s.packet.centre, s.packet.direction());
            let tc = s.closest_approach_time;
            let x = [c[0] + d[0] * tc, c[1] + d[1] * tc, c[2] + d[2] * tc];
            assert!(((x[0].powi(2) + x[1].powi(2)).sqrt() - p.impact_parameter).abs() < 1e-12);
            assert!(x[2].abs() < 1e-12, "closest approach off the plane: z = {}", x[2]);
            // closest to the axis in the plane: d_in ⊥ x_in
            assert!((x[0] * d[0] + x[1] * d[1]).abs() < 1e-12);
            assert!(((c[0] * d[1] - c[1] * d[0]) - p.impact_parameter * p.tilt().cos()).abs() < 1e-12);
            assert!((d[2].abs() - p.tilt().sin()).abs() < 1e-12 && (d[2] > 0.0) == (s.emitter % 2 == 0));
            pz += d[2];
        }
        assert!(pz.abs() < 1e-12);
        let flat = PumpProtocol { cycles: 2, ..PumpProtocol::default() };
        for (a, b) in p.shots().iter().zip(flat.shots()) {
            assert!((a.closest_approach_time - b.closest_approach_time - (p.ring_radius * (8f64 / 9.0).sqrt()) * (1.0 / p.tilt().cos() - 1.0)).abs() < 1e-12);
        }
    }

    /// Spin-locked polarisations on a tilted pump, measured on the grid: the
    /// train's J_z = ∫(x × (E×B))_z/4π is b U cos θ for linear polarisation,
    /// and the aligned and anti-aligned trains differ from it by ±U sin θ/ω.
    /// P_z of the whole train vanishes.
    #[test]
    fn tilted_spin_locked_angular_momentum() {
        let base = PumpProtocol { tilt_degrees: 45.0, wavelength: 0.5, width: 0.7, ring_radius: 2.0, impact_parameter: 0.7, interval: 0.0, ..PumpProtocol::default() };
        let mut j = Vec::new();
        for pol in [Polarisation::Linear, Polarisation::SpinAligned, Polarisation::SpinAnti] {
            let p = PumpProtocol { polarisation: pol, ..base };
            let g = grid_with(&p, 91, 0.1);
            let (u, mom, l, _) = moments(&g);
            println!("{pol:?}: U = {u:.4e}, P_z/U = {:.1e}, J_z/U = {:.4}, estimate {:.4}", mom[2] / u, l / u, p.angular_momentum_z_estimate() / p.energy());
            assert!(mom[2].abs() < 1e-3 * u);
            assert!((l / p.angular_momentum_z_estimate() - 1.0).abs() < 0.03, "{pol:?}");
            j.push(l / u);
        }
        let spin = base.tilt().sin() * base.wavelength / (2.0 * PI);
        println!("aligned − linear = {:.4}, linear − anti = {:.4}, U sin θ/ω per U = {spin:.4}", j[1] - j[0], j[0] - j[2]);
        assert!(((j[1] - j[0]) / spin - 1.0).abs() < 0.03 && ((j[0] - j[2]) / spin - 1.0).abs() < 0.03);
    }
}
