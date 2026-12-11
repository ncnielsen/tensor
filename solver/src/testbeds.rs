//! The community "Apples with Apples" testbeds for numerical relativity: robust stability,
//! linear wave and gauge wave, as specified by Alcubierre et al., *Toward standard testbeds
//! for numerical relativity*, Class. Quantum Grav. 21, 589 (2004), arXiv:gr-qc/0305023.
//!
//! Common setup: a periodic channel x ∈ [0, 1) of 50ρ points (dx = 1/(50ρ)), ρ = 1, 2, 4,
//! run to T = 1000 crossing times. The data vary along x only, so the channel is one point
//! wide in y and z: this gives bit-for-bit the results of the specified 3 × 3 cross-section
//! (tested in `z4c_grid`). Coordinates are x = i·dx rather than the paper's cell centres
//! −0.5 + (i + ½)dx; on a periodic domain that is a translation, and the exact solutions are
//! evaluated at the grid's own points.
//!
//! What this code cannot yet run as specified, and therefore does not run: the shifted gauge
//! wave (it needs a harmonic shift condition) and the polarized Gowdy waves (the expanding
//! direction needs a prescribed time-dependent lapse).

use crate::z4c::{Z4cParams, Z4C_FIELDS, Z_ALPHA, Z_BETA, Z_CHI, Z_GT};
use crate::z4c_grid::Z4cGrid;
use std::f64::consts::PI;

/// One of the testbeds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Testbed {
    /// Flat space plus noise of amplitude 1e-10/ρ² in every evolved field; harmonic slicing,
    /// zero shift; dt = dx/2. The test: no exponential growth of the constraints.
    RobustStability,
    /// ds² = −dt² + dx² + (1 + b)dy² + (1 − b)dz², b = A sin 2π(x − t), A = 1e-8; lapse 1, zero
    /// shift (geodesic slicing); dt = dx/4. Error: max |γ_zz − exact|.
    LinearWave,
    /// ds² = −H dt² + H dx² + dy² + dz², H = 1 + A sin 2π(x − t), A = 0.01 or 0.1; harmonic
    /// slicing, zero shift; dt = dx/4. Error: RMS of γ_xx − exact.
    GaugeWave { amplitude: f64 },
    /// ds² = −H dt² + 2(H−1) dt dx + (2−H) dx² + dy² + dz², H = 1 − A sin 2π(x − t) (Babiuc et al.
    /// 2008): flat space in harmonic coordinates with a shift. Harmonic slicing and harmonic shift;
    /// dt = dx/4. Error: RMS of γ_xx − exact.
    ShiftedGaugeWave { amplitude: f64 },
}

impl Testbed {
    /// Parse "robust-stability", "linear-wave", "gauge-wave-0.01" or "gauge-wave-0.1".
    pub fn parse(s: &str) -> Option<Testbed> {
        match s {
            "robust-stability" => Some(Testbed::RobustStability),
            "linear-wave" => Some(Testbed::LinearWave),
            _ => {
                if let Some(a) = s.strip_prefix("shifted-gauge-wave-") {
                    a.parse().ok().map(|amplitude| Testbed::ShiftedGaugeWave { amplitude })
                } else {
                    s.strip_prefix("gauge-wave-").and_then(|a| a.parse().ok()).map(|amplitude| Testbed::GaugeWave { amplitude })
                }
            }
        }
    }

    pub fn name(&self) -> String {
        match self {
            Testbed::RobustStability => "robust-stability".into(),
            Testbed::LinearWave => "linear-wave".into(),
            Testbed::GaugeWave { amplitude } => format!("gauge-wave-{amplitude}"),
            Testbed::ShiftedGaugeWave { amplitude } => format!("shifted-gauge-wave-{amplitude}"),
        }
    }

    /// The time step as a fraction of dx (the paper's Courant factors).
    pub fn courant(&self) -> f64 {
        match self {
            Testbed::RobustStability => 0.5,
            _ => 0.25,
        }
    }

    /// The specified gauge: harmonic slicing and zero shift, except the linear wave (lapse
    /// fixed at 1). [`TestbedGauge::Puncture`] replaces it with 1+log slicing and the Gamma
    /// driver (η = 2), as Cao and Hilditch, PRD 85, 124032 (2012), ran Z4c.
    pub fn params(&self, kappa1: f64, gauge: TestbedGauge) -> Z4cParams {
        match gauge {
            TestbedGauge::Specified if matches!(self, Testbed::ShiftedGaugeWave { .. }) => {
                Z4cParams { kappa1, kappa2: 0.0, eta: 0.0, evolve_lapse: true, harmonic: true, evolve_shift: true, harmonic_shift: true }
            }
            TestbedGauge::Specified => {
                let harmonic = !matches!(self, Testbed::LinearWave);
                Z4cParams { kappa1, kappa2: 0.0, eta: 0.0, evolve_lapse: harmonic, harmonic, evolve_shift: false, harmonic_shift: false }
            }
            TestbedGauge::Puncture => Z4cParams { kappa1, kappa2: 0.0, eta: 2.0, evolve_lapse: true, harmonic: false, evolve_shift: true, harmonic_shift: false },
        }
    }

    /// Exact ADM data (γ_ij, K_ij, α, β^i) at time t (flat space for robust stability).
    pub fn exact(&self, x: f64, t: f64) -> ([f64; 6], [f64; 6], f64, [f64; 3]) {
        let ph = 2.0 * PI * (x - t);
        match *self {
            Testbed::RobustStability => ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], 1.0, [0.0; 3]),
            Testbed::LinearWave => {
                let a = 1e-8;
                let b = a * ph.sin();
                // K_ij = −∂_t γ_ij / 2α
                let k = PI * a * ph.cos();
                ([1.0, 0.0, 0.0, 1.0 + b, 0.0, 1.0 - b], [0.0, 0.0, 0.0, k, 0.0, -k], 1.0, [0.0; 3])
            }
            Testbed::GaugeWave { amplitude: a } => {
                let hh = 1.0 + a * ph.sin();
                let kxx = PI * a * ph.cos() / hh.sqrt();
                ([hh, 0.0, 0.0, 1.0, 0.0, 1.0], [kxx, 0.0, 0.0, 0.0, 0.0, 0.0], hh.sqrt(), [0.0; 3])
            }
            Testbed::ShiftedGaugeWave { amplitude: a } => {
                // γ_xx = 2 − H, β_x = H − 1 so β^x = (H − 1)/(2 − H), α = 1/√(2 − H),
                // K_xx = (−∂_tγ_xx + 2D_xβ_x)/2α = −πA cos φ/√(2 − H)
                let hh = 1.0 - a * ph.sin();
                let gxx = 2.0 - hh;
                ([gxx, 0.0, 0.0, 1.0, 0.0, 1.0], [-PI * a * ph.cos() / gxx.sqrt(), 0.0, 0.0, 0.0, 0.0, 0.0], 1.0 / gxx.sqrt(), [(hh - 1.0) / gxx, 0.0, 0.0])
            }
        }
    }
}

/// The coordinate conditions of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestbedGauge {
    /// As the 2004 specification says (see [`Testbed::params`]).
    Specified,
    /// 1+log slicing ∂_t α = −2αK̂ and the Gamma driver ∂_t β^i = ¾Γ̃^i − ηβ^i, η = 2.
    Puncture,
}

impl TestbedGauge {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "specified" => Some(Self::Specified),
            "puncture" => Some(Self::Puncture),
            _ => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Self::Specified => "specified",
            Self::Puncture => "puncture",
        }
    }
}

/// One output line: the norms the paper asks for, at time `t`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TestbedRow {
    pub t: f64,
    pub hamiltonian_linf: f64,
    pub hamiltonian_l2: f64,
    pub momentum_linf: f64,
    pub momentum_l2: f64,
    /// Linear wave: max |γ_zz − exact|; gauge wave: RMS of γ_xx − exact; robust stability:
    /// max |γ_xx − 1|.
    pub error: f64,
    pub alpha_min: f64,
    pub alpha_max: f64,
}

impl TestbedRow {
    pub const HEADER: &'static str = "t,H_linf,H_l2,M_linf,M_l2,error,alpha_min,alpha_max";
    pub fn csv(&self) -> String {
        format!(
            "{},{:e},{:e},{:e},{:e},{:e},{:.16},{:.16}",
            self.t, self.hamiltonian_linf, self.hamiltonian_l2, self.momentum_linf, self.momentum_l2, self.error, self.alpha_min, self.alpha_max
        )
    }
}

/// Settings of a testbed run.
#[derive(Clone, Copy, Debug)]
pub struct TestbedRun {
    pub test: Testbed,
    /// Resolution factor ρ: 50ρ points across the period.
    pub rho: usize,
    /// End time in crossing times (the paper: 1000).
    pub t_end: f64,
    /// Output every this many crossing times.
    pub every: f64,
    /// Kreiss–Oliger dissipation (the paper's methods have none of their own beyond the
    /// integrator's; report the value used).
    pub eps_ko: f64,
    /// Z4c constraint damping κ₁.
    pub kappa1: f64,
    pub gauge: TestbedGauge,
}

/// The grid with the test's initial data at t = 0.
pub fn initial_grid(test: Testbed, rho: usize) -> Z4cGrid {
    let n = 50 * rho;
    let mut g = Z4cGrid::new_box([n, 1, 1], 1.0 / n as f64);
    g.fill_from_adm(|x| test.exact(x[0], 0.0));
    if test == Testbed::RobustStability {
        // xorshift noise in (−a, a) on every evolved field; the shift stays zero
        let amp = 1e-10 / (rho * rho) as f64;
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15 ^ rho as u64;
        for (i, v) in g.raw_mut().iter_mut().enumerate() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let f = i % Z4C_FIELDS;
            if (Z_BETA..Z_BETA + 3).contains(&f) {
                continue;
            }
            *v += amp * (2.0 * (state >> 11) as f64 / (1u64 << 53) as f64 - 1.0);
        }
    }
    g
}

/// The norms of `g` at time `t`.
pub fn measure(test: Testbed, g: &Z4cGrid, t: f64) -> TestbedRow {
    let c = g.periodic_constraints();
    let n = g.dims()[0];
    let (mut amin, mut amax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut emax, mut e2) = (0.0f64, 0.0);
    for ix in 0..n {
        let x = g.point(ix, 0, 0)[0];
        let alpha = g.get(ix, 0, 0, Z_ALPHA);
        amin = amin.min(alpha);
        amax = amax.max(alpha);
        let chi = g.get(ix, 0, 0, Z_CHI);
        let (ge, _, _, _) = test.exact(x, t);
        let e = match test {
            Testbed::LinearWave => g.get(ix, 0, 0, Z_GT + 5) / chi - ge[5],
            _ => g.get(ix, 0, 0, Z_GT) / chi - ge[0],
        };
        emax = emax.max(e.abs());
        e2 += e * e;
    }
    let error = match test {
        Testbed::GaugeWave { .. } | Testbed::ShiftedGaugeWave { .. } => (e2 / n as f64).sqrt(),
        _ => emax,
    };
    TestbedRow {
        t,
        hamiltonian_linf: c.hamiltonian_linf,
        hamiltonian_l2: c.hamiltonian_l2,
        momentum_linf: c.momentum_linf,
        momentum_l2: c.momentum_l2,
        error,
        alpha_min: amin,
        alpha_max: amax,
    }
}

/// Run a testbed; `row` is called at t = 0 and every `every` crossing times. Stops early
/// (returning the time) if the state stops being finite: the paper's "or until the code
/// crashes".
pub fn run(r: &TestbedRun, mut row: impl FnMut(&TestbedRow)) -> Result<(), f64> {
    let mut g = initial_grid(r.test, r.rho);
    let params = r.test.params(r.kappa1, r.gauge);
    let dx = 1.0 / (50 * r.rho) as f64;
    let dt = r.test.courant() * dx;
    let steps_per_out = (r.every / dt).round() as usize;
    let n_out = (r.t_end / r.every).round() as usize;
    row(&measure(r.test, &g, 0.0));
    let mut step = 0usize;
    for _ in 0..n_out {
        for _ in 0..steps_per_out {
            g.step_rk4(dt, &params, r.eps_ko);
            step += 1;
        }
        let t = step as f64 * dt;
        if !g.raw().iter().all(|v| v.is_finite()) {
            return Err(t);
        }
        row(&measure(r.test, &g, t));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact data satisfy the constraints: at t = 0 the monitor shows only truncation
    /// error, and for the gauge and linear waves the error against the exact solution is 0.
    #[test]
    fn initial_data_are_exact() {
        for test in [Testbed::LinearWave, Testbed::GaugeWave { amplitude: 0.1 }, Testbed::ShiftedGaugeWave { amplitude: 0.1 }] {
            let g = initial_grid(test, 1);
            let m = measure(test, &g, 0.0);
            assert!(m.error < 1e-15, "{test:?}: error {}", m.error);
            assert!(m.hamiltonian_linf < 1e-10, "{test:?}: H {}", m.hamiltonian_linf);
        }
    }

    /// Short runs: the gauge wave converges to the exact solution at 4th order; the linear
    /// wave converges until its error reaches round-off.
    #[test]
    fn short_runs_converge() {
        let err = |test: Testbed, rho: usize| {
            let r = TestbedRun { test, rho, t_end: 1.0, every: 1.0, eps_ko: 0.0, kappa1: 0.0, gauge: TestbedGauge::Specified };
            let mut last = None;
            run(&r, |row| last = Some(*row)).unwrap();
            last.unwrap().error
        };
        let gw = Testbed::GaugeWave { amplitude: 0.1 };
        let (e1, e2) = (err(gw, 1), err(gw, 2));
        let order = (e1 / e2).log2();
        let sgw = Testbed::ShiftedGaugeWave { amplitude: 0.1 };
        let (s1, s2) = (err(sgw, 1), err(sgw, 2));
        let sorder = (s1 / s2).log2();
        println!("shifted gauge wave A = 0.1, T = 1: {s1:.2e} → {s2:.2e} (order {sorder:.2})");
        assert!(sorder > 3.5 && s2 < 1e-4, "shifted gauge wave order {sorder:.2}, error {s2:e}");
        let (l1, l2) = (err(Testbed::LinearWave, 1), err(Testbed::LinearWave, 2));
        let lorder = (l1 / l2).log2();
        println!("gauge wave A = 0.1, T = 1: {e1:.2e} → {e2:.2e} (order {order:.2}); linear wave: {l1:.2e} → {l2:.2e} (order {lorder:.2})");
        assert!(order > 3.5, "gauge wave order {order:.2}");
        // A = 1e-8: by ρ = 2 the error (1e-14) is tens of rounding units of γ_zz ≈ 1, so
        // round-off flattens the order; the truncation part alone is 4th order.
        assert!(lorder > 2.8 && l2 < 2e-14, "linear wave order {lorder:.2}, error {l2:e}");
    }

    #[test]
    fn names_round_trip() {
        for t in [Testbed::RobustStability, Testbed::LinearWave, Testbed::GaugeWave { amplitude: 0.01 }, Testbed::GaugeWave { amplitude: 0.1 }, Testbed::ShiftedGaugeWave { amplitude: 0.1 }] {
            assert_eq!(Testbed::parse(&t.name()), Some(t));
        }
    }
}
