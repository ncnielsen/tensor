//! Black-hole initial data for the moving-puncture method (roadmap item 2).
//!
//! # Brill–Lindquist data
//!
//! Time-symmetric (K_ij = 0), conformally flat data for black holes at rest:
//! γ_ij = ψ⁴ δ_ij with ψ = 1 + Σ_a m_a / (2 |x − x_a|). ψ is harmonic away from the
//! punctures x_a, so the Hamiltonian constraint R = 0 holds there exactly, and the ADM mass
//! is Σ m_a. One puncture is Schwarzschild in isotropic coordinates, horizon at r = m/2.
//!
//! In the Z4c variables χ = ψ⁻⁴ → 0 at a puncture. Place punctures between grid points (the
//! grid of a Sommerfeld box has a point at the origin when n is odd; [`staggered`] moves a
//! position half a cell off the grid) so that every stored value is finite.
//!
//! The lapse can start "pre-collapsed", α = ψ⁻², which spares the gauge the initial
//! collapse; the shift starts at zero. Bowen–York data with momentum and spin follow later.

/// One puncture: bare mass `mass` at `position`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Puncture {
    pub mass: f64,
    pub position: [f64; 3],
}

/// Initial lapse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitialLapse {
    One,
    /// α = ψ⁻²
    PreCollapsed,
}

/// The conformal factor ψ = 1 + Σ m_a / (2 r_a).
pub fn psi(punctures: &[Puncture], x: [f64; 3]) -> f64 {
    1.0 + punctures
        .iter()
        .map(|p| {
            let r = ((x[0] - p.position[0]).powi(2) + (x[1] - p.position[1]).powi(2) + (x[2] - p.position[2]).powi(2)).sqrt();
            p.mass / (2.0 * r)
        })
        .sum::<f64>()
}

/// Brill–Lindquist ADM data (γ_ij, K_ij, α, β^i), for [`crate::z4c_grid::Z4cGrid::fill_from_adm`].
pub fn brill_lindquist(punctures: Vec<Puncture>, lapse: InitialLapse) -> impl Fn([f64; 3]) -> ([f64; 6], [f64; 6], f64, [f64; 3]) + Sync {
    move |x| {
        let s = psi(&punctures, x);
        let p4 = s.powi(4);
        let alpha = match lapse {
            InitialLapse::One => 1.0,
            InitialLapse::PreCollapsed => 1.0 / (s * s),
        };
        ([p4, 0.0, 0.0, p4, 0.0, p4], [0.0; 6], alpha, [0.0; 3])
    }
}

/// `x` moved by half a grid spacing `h` along each axis, so that a puncture there lies at the
/// centre of a grid cell, as far as possible from every grid point.
pub fn staggered(x: [f64; 3], h: f64) -> [f64; 3] {
    [x[0] + 0.5 * h, x[1] + 0.5 * h, x[2] + 0.5 * h]
}

/// A Bowen–York puncture: bare mass, position, linear momentum P and spin S.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BowenYork {
    pub mass: f64,
    pub position: [f64; 3],
    pub momentum: [f64; 3],
    pub spin: [f64; 3],
}

/// The flat-space Bowen–York extrinsic curvature Â_ij (xx, xy, xz, yy, yz, zz) of all
/// punctures at `x`:
/// Â_ij = 3/(2r²) [P_i n_j + P_j n_i − (δ_ij − n_i n_j) P·n] + 3/r³ [ε_kil S^l n^k n_j + ε_kjl S^l n^k n_i].
/// It is traceless and divergence-free in flat space, so K_ij = ψ⁻² Â_ij satisfies the
/// momentum constraint for any conformal factor ψ.
pub fn bowen_york_curvature(punctures: &[BowenYork], x: [f64; 3]) -> [f64; 6] {
    let mut a = [0.0; 6];
    let pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
    let eps = |i: usize, j: usize, k: usize| -> f64 {
        match (i, j, k) {
            (0, 1, 2) | (1, 2, 0) | (2, 0, 1) => 1.0,
            (0, 2, 1) | (2, 1, 0) | (1, 0, 2) => -1.0,
            _ => 0.0,
        }
    };
    for p in punctures {
        let d = [x[0] - p.position[0], x[1] - p.position[1], x[2] - p.position[2]];
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let nv = [d[0] / r, d[1] / r, d[2] / r];
        let pn = p.momentum[0] * nv[0] + p.momentum[1] * nv[1] + p.momentum[2] * nv[2];
        for (c, &(i, j)) in pairs.iter().enumerate() {
            let del = if i == j { 1.0 } else { 0.0 };
            let mut v = 1.5 / (r * r) * (p.momentum[i] * nv[j] + p.momentum[j] * nv[i] - (del - nv[i] * nv[j]) * pn);
            let mut s = 0.0;
            for k in 0..3 {
                for l in 0..3 {
                    s += eps(k, i, l) * p.spin[l] * nv[k] * nv[j] + eps(k, j, l) * p.spin[l] * nv[k] * nv[i];
                }
            }
            v += 3.0 / (r * r * r) * s;
            a[c] += v;
        }
    }
    a
}

/// Bowen–York data by the puncture method (Brandt & Brügmann 1997): ψ = 1 + 1/a + u with
/// 1/a = Σ m/(2r), and u regular, from Δu + b (1 + a(1 + u))⁻⁷ = 0, b = a⁷ Â_ijÂ^ij / 8
/// (flat indices). Solved on the points of an n³ grid with spacing h (grid-centred
/// coordinates, as [`crate::z4c_grid::Z4cGrid`] with Sommerfeld boundaries) by fixed-point
/// iteration of the 4th-order Poisson solver. Punctures must not sit on grid points
/// (use [`staggered`]).
pub struct BowenYorkData {
    punctures: Vec<BowenYork>,
    n: usize,
    h: f64,
    /// u at every grid point
    pub u: Vec<f64>,
    /// fixed-point iterations used
    pub iterations: usize,
}

impl BowenYorkData {
    pub fn solve(punctures: Vec<BowenYork>, n: usize, h: f64, tol: f64) -> Result<Self, String> {
        use crate::boundary::coord;
        let npts = n * n * n;
        let mut inv_a = vec![0.0; npts];
        let mut b = vec![0.0; npts];
        for p in 0..npts {
            let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
            let x = [coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)];
            let ia: f64 = punctures
                .iter()
                .map(|q| {
                    let r = ((x[0] - q.position[0]).powi(2) + (x[1] - q.position[1]).powi(2) + (x[2] - q.position[2]).powi(2)).sqrt();
                    q.mass / (2.0 * r)
                })
                .sum();
            let ah = bowen_york_curvature(&punctures, x);
            let a2 = ah[0] * ah[0] + ah[3] * ah[3] + ah[5] * ah[5] + 2.0 * (ah[1] * ah[1] + ah[2] * ah[2] + ah[4] * ah[4]);
            let a = 1.0 / ia;
            inv_a[p] = ia;
            b[p] = a.powi(7) * a2 / 8.0;
        }
        let mut u = vec![0.0; npts];
        for it in 1..=200 {
            let f: Vec<f64> = (0..npts).map(|p| -b[p] * (1.0 + (1.0 + u[p]) / inv_a[p]).powi(-7)).collect();
            let next = crate::poisson::solve_free_space(&f, n, h, 1e-13, 20_000).phi;
            let change = next.iter().zip(&u).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            u = next;
            if !change.is_finite() {
                return Err("Bowen–York solve diverged".into());
            }
            if change < tol {
                return Ok(Self { punctures, n, h, u, iterations: it });
            }
        }
        Err("Bowen–York solve: no convergence in 200 iterations".into())
    }

    /// ψ at grid point (ix, iy, iz).
    pub fn psi_at(&self, ix: usize, iy: usize, iz: usize) -> f64 {
        use crate::boundary::coord;
        let (n, h) = (self.n, self.h);
        let x = [coord(ix, n, h), coord(iy, n, h), coord(iz, n, h)];
        let ia: f64 = self.punctures.iter().map(|q| {
            let r = ((x[0] - q.position[0]).powi(2) + (x[1] - q.position[1]).powi(2) + (x[2] - q.position[2]).powi(2)).sqrt();
            q.mass / (2.0 * r)
        }).sum();
        1.0 + ia + self.u[(ix * n + iy) * n + iz]
    }

    /// ADM data at the grid's own points, for [`crate::z4c_grid::Z4cGrid::fill_from_adm`] on
    /// a grid of the same n and h: γ_ij = ψ⁴δ_ij, K_ij = ψ⁻²Â_ij, the given initial lapse
    /// (pre-collapsed: ψ⁻²), zero shift.
    pub fn adm(&self, lapse: InitialLapse) -> impl Fn([f64; 3]) -> ([f64; 6], [f64; 6], f64, [f64; 3]) + Sync + '_ {
        move |x| {
            let (n, h) = (self.n, self.h);
            let idx = |c: f64| ((c / h) + (n - 1) as f64 / 2.0).round() as usize;
            let s = self.psi_at(idx(x[0]), idx(x[1]), idx(x[2]));
            let p4 = s.powi(4);
            let ah = bowen_york_curvature(&self.punctures, x);
            let k = ah.map(|v| v / (s * s));
            let alpha = match lapse {
                InitialLapse::One => 1.0,
                InitialLapse::PreCollapsed => 1.0 / (s * s),
            };
            ([p4, 0.0, 0.0, p4, 0.0, p4], k, alpha, [0.0; 3])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::z4c_grid::{Z4cBoundary, Z4cGrid};

    /// Away from the punctures the data satisfy both constraints: H converges to zero at 4th
    /// order, and K = 0 makes M vanish exactly.
    #[test]
    fn brill_lindquist_satisfies_the_constraints() {
        let half = 6.0;
        let pair = |h: f64| {
            vec![Puncture { mass: 0.5, position: staggered([3.0, 0.0, 0.0], h) }, Puncture { mass: 0.3, position: staggered([-3.0, 1.0, 0.0], h) }]
        };
        let ham = |n: usize| {
            let h = 2.0 * half / (n - 1) as f64;
            let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            g.fill_from_adm(brill_lindquist(pair(h), InitialLapse::PreCollapsed));
            // a ball that excludes both punctures
            let c = g.constraints(1.5);
            (c.hamiltonian_rms, c.momentum_rms)
        };
        let ((h1, m1), (h2, _)) = (ham(41), ham(81));
        let order = (h1 / h2).log2();
        println!("Brill–Lindquist: H rms {h1:.2e} → {h2:.2e} (order {order:.2}), M rms {m1:e}");
        assert!(order > 3.6, "order {order:.2}");
        assert_eq!(m1, 0.0);
    }

    /// Bowen–York: the momentum constraint holds exactly by construction (up to truncation),
    /// the solved Hamiltonian constraint converges to zero away from the punctures, and the
    /// Komar angular momentum of a spinning puncture equals its spin S, an exact property
    /// of the data.
    #[test]
    fn bowen_york_spin_satisfies_the_constraints_and_carries_its_spin() {
        let half = 8.0;
        let run = |n: usize| {
            let h = 2.0 * half / (n - 1) as f64;
            let p = vec![BowenYork { mass: 1.0, position: staggered([0.0; 3], h), momentum: [0.0; 3], spin: [0.0, 0.0, 0.2] }];
            let data = BowenYorkData::solve(p, n, h, 1e-12).unwrap();
            let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            g.fill_from_adm(data.adm(InitialLapse::PreCollapsed));
            let c = g.constraints_in_shell(staggered([0.0; 3], h), 2.0, 5.0);
            (c.hamiltonian_rms, c.momentum_rms, g.komar_angular_momentum_z(4.0, 16), data.iterations)
        };
        let (h1, m1, j1, it1) = run(49);
        let (h2, m2, j2, _) = run(97);
        println!("Bowen–York spin 0.2: H {h1:.2e} → {h2:.2e} (order {:.2}), M {m1:.2e} → {m2:.2e} (order {:.2}), J_Komar {j1:.5} → {j2:.5}, {it1} iterations",
            (h1 / h2).log2(), (m1 / m2).log2());
        assert!((h1 / h2).log2() > 3.0 && (m1 / m2).log2() > 3.0);
        assert!((j2 / 0.2 - 1.0).abs() < 2e-3, "Komar J = {j2}");
    }

    /// Schwarzschild (one puncture): the horizon sits at r = m/2 (areal radius 2m), every stored
    /// value is finite, and the flat ADM surface integral on a sphere of radius R about the
    /// puncture converges to its exact value for these data, ψ(R)³ m (−8ψ³∂_rψ = 4ψ³m/R²,
    /// integrated over the sphere and divided by 16π).
    #[test]
    fn schwarzschild_horizon_and_mass() {
        let p = vec![Puncture { mass: 1.0, position: [0.0; 3] }];
        let s = psi(&p, [0.5, 0.0, 0.0]);
        assert!((s - 2.0).abs() < 1e-15);
        assert!((s * s * 0.5 - 2.0).abs() < 1e-15);
        let r: f64 = 5.0;
        let exact = (1.0 + 1.0 / (2.0 * r)).powi(3);
        let err = |n: usize| {
            let h = 16.0 / (n - 1) as f64;
            let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
            // n odd puts a grid point at the origin; keep the puncture just off it (the sphere
            // integral is centred on the origin, so the offset must be tiny)
            let pos = [1e-3 * h, 2e-3 * h, 3e-3 * h];
            g.fill_from_adm(brill_lindquist(vec![Puncture { mass: 1.0, position: pos }], InitialLapse::PreCollapsed));
            assert!(g.raw().iter().all(|v| v.is_finite()));
            (g.adm_mass(r, 16) - exact).abs()
        };
        let (e1, e2) = (err(41), err(81));
        println!("Schwarzschild m = 1: |ADM(R = 5) - psi(R)^3| {e1:.2e} -> {e2:.2e} (exact {exact:.6})");
        assert!(e2 < 0.2 * e1 && e2 < 0.01, "errors {e1:e}, {e2:e}");
    }
}
