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
