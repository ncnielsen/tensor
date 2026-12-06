//! Wave-zone gravitational radiation from the source (research plan, Gate B).
//!
//! In linearized gravity (Lorenz gauge) the far field of a compact source is
//! exactly
//! ```text
//!   h^TT_ij(t, r n̂) = (4/r) Λ_ij,kl(n̂) S_kl(n̂, t − r),
//!   S_kl(n̂, u) = ∫ T_kl(u + n̂·x′, x′) d³x′,
//! ```
//! so the radiated energy and angular momentum follow from the source alone,
//! with no near-zone contamination and no need for a large box:
//! ```text
//!   dE/du dΩ = (r²/32π) |ḣ^TT|² = |Λ Ṡ|² / 2π,
//!   dJ_z/du  = (1/2π) ∮ [ −ΛṠ : ∂_φ(ΛS) + 2((ΛS)_ax (ΛṠ)_ay − (ΛS)_ay (ΛṠ)_ax) ] dΩ
//! ```
//! (the flux formulas of [`crate::flux`] with r h = 4ΛS).
//!
//! [`RadiationIntegral`] accumulates S_kl in bins of retarded time u for the
//! directions of a [`SphereQuadrature`]: at simulation time t a source point
//! x′ deposits T_kl(t, x′) d³x′ at u = t − n̂·x′ (linear interpolation between
//! the two nearest bins). With bin width Δu = Δt (the time step) every point
//! contributes once per bin on average, so the bins approximate S(u) directly.

use crate::flux::{ring_derivative, tt_project};
use crate::sphere::SphereQuadrature;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Accumulator for S_kl(n̂, u) (6 spatial components xx, xy, xz, yy, yz, zz).
#[derive(Debug, Clone)]
pub struct RadiationIntegral {
    pub dirs: SphereQuadrature,
    u0: f64,
    du: f64,
    nbins: usize,
    /// s[dir][bin][c]
    s: Vec<Vec<[f64; 6]>>,
    /// Earliest and latest deposit times and the largest |x| deposited: a
    /// retarded-time bin is complete only for u ∈ [t_first + r_max, t_last − r_max].
    t_first: f64,
    t_last: f64,
    r_max: f64,
}

impl RadiationIntegral {
    /// Directions from `n_theta` Gauss–Legendre rings; retarded time bins of
    /// width `du` covering [u0, u0 + nbins·du).
    pub fn new(n_theta: usize, u0: f64, du: f64, nbins: usize) -> Self {
        let dirs = SphereQuadrature::new(1.0, n_theta);
        let s = vec![vec![[0.0; 6]; nbins]; dirs.nodes.len()];
        Self { dirs, u0, du, nbins, s, t_first: f64::INFINITY, t_last: f64::NEG_INFINITY, r_max: 0.0 }
    }

    /// Range of retarded time in which every deposited source point has
    /// contributed (outside it the bins are only partly filled).
    pub fn complete_range(&self) -> (f64, f64) {
        (self.t_first + self.r_max, self.t_last - self.r_max)
    }

    fn bin_u(&self, i: usize) -> f64 {
        self.u0 + i as f64 * self.du
    }

    /// Deposit the source T_kl(t, x) (6 components) times the volume `dv`,
    /// sampled at simulation time t. `dt_over_du` = Δt/Δu converts the time
    /// sampling into the bin density (1 when Δu = Δt).
    pub fn deposit(&mut self, t: f64, x: [f64; 3], t_kl: &[f64; 6], dv: f64, dt_over_du: f64) {
        let w = dv * dt_over_du;
        self.t_first = self.t_first.min(t);
        self.t_last = self.t_last.max(t);
        self.r_max = self.r_max.max((x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt());
        for (d, node) in self.dirs.nodes.iter().enumerate() {
            let u = t - (node.x[0] * x[0] + node.x[1] * x[1] + node.x[2] * x[2]);
            let f = (u - self.u0) / self.du;
            if f < 0.0 {
                continue;
            }
            let i = f.floor() as usize;
            if i + 1 >= self.nbins {
                continue;
            }
            let a = f - i as f64;
            let bins = &mut self.s[d];
            for c in 0..6 {
                bins[i][c] += (1.0 - a) * w * t_kl[c];
                bins[i + 1][c] += a * w * t_kl[c];
            }
        }
    }

    /// Deposit many source points sampled at the same time t, in parallel
    /// over directions (each direction owns its bins). Bitwise identical to
    /// calling [`Self::deposit`] for each point in order.
    pub fn deposit_many(&mut self, t: f64, points: &[([f64; 3], [f64; 6])], dv: f64, dt_over_du: f64) {
        if points.is_empty() {
            return;
        }
        let w = dv * dt_over_du;
        self.t_first = self.t_first.min(t);
        self.t_last = self.t_last.max(t);
        for (x, _) in points {
            self.r_max = self.r_max.max((x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt());
        }
        let (u0, du, nbins) = (self.u0, self.du, self.nbins);
        self.s.par_iter_mut().zip(self.dirs.nodes.par_iter()).for_each(|(bins, node)| {
            for (x, t_kl) in points {
                let u = t - (node.x[0] * x[0] + node.x[1] * x[1] + node.x[2] * x[2]);
                let f = (u - u0) / du;
                if f < 0.0 {
                    continue;
                }
                let i = f.floor() as usize;
                if i + 1 >= nbins {
                    continue;
                }
                let a = f - i as f64;
                for c in 0..6 {
                    bins[i][c] += (1.0 - a) * w * t_kl[c];
                    bins[i + 1][c] += a * w * t_kl[c];
                }
            }
        });
    }

    fn sym(c: &[f64; 6]) -> [[f64; 3]; 3] {
        [[c[0], c[1], c[2]], [c[1], c[3], c[4]], [c[2], c[4], c[5]]]
    }

    /// Radiated energy E = ∫du ∮ |ΛṠ|²/2π dΩ and angular momentum J_z over
    /// the complete range of retarded time ([`Self::complete_range`]).
    pub fn energy_and_angular_momentum(&self) -> (f64, f64) {
        let (ua, ub) = self.complete_range();
        self.energy_and_angular_momentum_over(ua, ub)
    }

    /// Same over the whole accumulated range. Correct when the source is
    /// active only well inside the run (e.g. pulses that overlap briefly):
    /// then the partly filled bins at both ends receive nothing significant.
    pub fn energy_and_angular_momentum_all(&self) -> (f64, f64) {
        self.energy_and_angular_momentum_over(f64::NEG_INFINITY, f64::INFINITY)
    }

    fn energy_and_angular_momentum_over(&self, ua: f64, ub: f64) -> (f64, f64) {
        let nd = self.dirs.nodes.len();
        let nphi = self.dirs.n_phi;
        let mut e = 0.0;
        let mut j = 0.0;
        for i in 1..self.nbins - 1 {
            let u = self.bin_u(i);
            if u < ua || u > ub {
                continue;
            }
            // ΛS and ΛṠ (central difference in u) per direction
            let mut ls = vec![[[0.0; 3]; 3]; nd];
            let mut lsd = vec![[[0.0; 3]; 3]; nd];
            for (d, node) in self.dirs.nodes.iter().enumerate() {
                let n = node.x;
                ls[d] = tt_project(&Self::sym(&self.s[d][i]), n);
                let mut sd = [0.0; 6];
                for c in 0..6 {
                    sd[c] = (self.s[d][i + 1][c] - self.s[d][i - 1][c]) / (2.0 * self.du);
                }
                lsd[d] = tt_project(&Self::sym(&sd), n);
            }
            // ∂_φ(ΛS) along each ring
            let mut dphi = vec![[[0.0; 3]; 3]; nd];
            for ring in 0..self.dirs.n_theta {
                let base = ring * nphi;
                for a in 0..3 {
                    for b in 0..3 {
                        let vals: Vec<f64> = (0..nphi).map(|k| ls[base + k][a][b]).collect();
                        let dv = ring_derivative(&vals);
                        for k in 0..nphi {
                            dphi[base + k][a][b] = dv[k];
                        }
                    }
                }
            }
            for (d, node) in self.dirs.nodes.iter().enumerate() {
                let (p, q, r) = (&lsd[d], &ls[d], &dphi[d]);
                let mut pw = 0.0;
                let mut orb = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        pw += p[a][b] * p[a][b];
                        orb -= p[a][b] * r[a][b];
                    }
                }
                let mut spin = 0.0;
                for a in 0..3 {
                    spin += 2.0 * (q[a][0] * p[a][1] - q[a][1] * p[a][0]);
                }
                e += node.weight * pw / (2.0 * PI) * self.du;
                j += node.weight * (orb + spin) / (2.0 * PI) * self.du;
            }
        }
        (e, j)
    }

    /// Radiated power per bin, P(u) = ∮ |ΛṠ|²/2π dΩ, over the complete range.
    pub fn power_series(&self) -> Vec<(f64, f64)> {
        let (ua, ub) = self.complete_range();
        self.power_series_over(ua, ub)
    }

    /// Power series over the whole accumulated range (see
    /// [`Self::energy_and_angular_momentum_all`]).
    pub fn power_series_all(&self) -> Vec<(f64, f64)> {
        self.power_series_over(f64::NEG_INFINITY, f64::INFINITY)
    }

    fn power_series_over(&self, ua: f64, ub: f64) -> Vec<(f64, f64)> {
        (1..self.nbins - 1)
            .filter(|&i| self.bin_u(i) >= ua && self.bin_u(i) <= ub)
            .map(|i| {
                let mut p = 0.0;
                for (d, node) in self.dirs.nodes.iter().enumerate() {
                    let mut sd = [0.0; 6];
                    for c in 0..6 {
                        sd[c] = (self.s[d][i + 1][c] - self.s[d][i - 1][c]) / (2.0 * self.du);
                    }
                    let l = tt_project(&Self::sym(&sd), node.x);
                    let mut s2 = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            s2 += l[a][b] * l[a][b];
                        }
                    }
                    p += node.weight * s2 / (2.0 * PI);
                }
                (self.u0 + i as f64 * self.du, p)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::{sym_index, RotatingQuadrupole};

    /// The rotating mass quadrupole (conserved, analytic T_μν) radiates the
    /// power and angular momentum of the quadrupole formula with its finite-size
    /// factor. The source integral is exact in linear theory, so the steady-state
    /// power over whole periods must match to the discretisation error.
    #[test]
    fn rotating_quadrupole_from_source_integral() {
        let q = RotatingQuadrupole { omega: 1.0, ramp: 0.5, ..RotatingQuadrupole::default() };
        let (half, h): (f64, f64) = (2.6, 0.13);
        let n = (2.0 * half / h).round() as usize + 1;
        let c = |i: usize| (i as f64 - 0.5 * (n as f64 - 1.0)) * h;
        let dt = 0.02;
        let t_end = 14.0;
        let nbins = (t_end / dt) as usize + 400;
        let mut rad = RadiationIntegral::new(8, -4.0, dt, nbins);
        let mut t = 0.0;
        while t <= t_end {
            let mut pts = Vec::new();
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        let x = [c(ix), c(iy), c(iz)];
                        if x[0] * x[0] + x[1] * x[1] + x[2] * x[2] > half * half {
                            continue;
                        }
                        let tm = q.stress_energy(t, x);
                        let tij = [
                            tm[sym_index(1, 1)], tm[sym_index(1, 2)], tm[sym_index(1, 3)],
                            tm[sym_index(2, 2)], tm[sym_index(2, 3)], tm[sym_index(3, 3)],
                        ];
                        pts.push((x, tij));
                    }
                }
            }
            rad.deposit_many(t, &pts, h * h * h, 1.0);
            t += dt;
        }
        // Steady state: average power over whole periods inside the complete
        // range [t_first + r_max, t_last − r_max] = [2.6, 11.4], after the ramp.
        let period = PI / q.omega;
        let series = rad.power_series();
        let window: Vec<f64> = series.iter().filter(|(u, _)| *u >= 4.0 && *u < 4.0 + 2.0 * period).map(|(_, p)| *p).collect();
        let p_avg = window.iter().sum::<f64>() / window.len() as f64;
        println!("source integral: P/P_exact = {:.4}", p_avg / q.radiated_power());
        assert!((p_avg / q.radiated_power() - 1.0).abs() < 0.02, "power");
        let (e, j) = rad.energy_and_angular_momentum();
        println!("total E = {e:.4e}, J = {j:.4e}, J Ω/E = {:.4}", j * q.omega / e);
        assert!((j * q.omega / e - 1.0).abs() < 0.03, "dJ/dE = 1/Ω");
    }

    /// The parallel batch deposit gives bitwise the same bins as the serial one.
    #[test]
    fn deposit_many_matches_deposit() {
        let mut a = RadiationIntegral::new(6, -3.0, 0.05, 300);
        let mut b = a.clone();
        let mut state: u64 = 12345;
        let mut rnd = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for step in 0..20 {
            let t = step as f64 * 0.05;
            let pts: Vec<([f64; 3], [f64; 6])> =
                (0..50).map(|_| ([2.0 * rnd(), 2.0 * rnd(), 2.0 * rnd()], [rnd(), rnd(), rnd(), rnd(), rnd(), rnd()])).collect();
            for (x, tij) in &pts {
                a.deposit(t, *x, tij, 0.01, 1.0);
            }
            b.deposit_many(t, &pts, 0.01, 1.0);
        }
        assert_eq!(a.s, b.s);
        assert_eq!(a.complete_range(), b.complete_range());
    }
}
