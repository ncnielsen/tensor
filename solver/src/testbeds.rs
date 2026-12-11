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

use crate::pmath::Portable;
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
    /// Polarized Gowdy spacetime, expanding direction, from t = 1 with the exact lapse
    /// α = t^{-1/4} e^{λ/4} prescribed; zero shift; dt = dx/4. The paper's z is our x.
    /// Error: max relative difference of γ_xx (Gowdy g_zz) and γ_yy (Gowdy g_xx) from exact.
    GowdyExpanding,
    /// Polarized Gowdy spacetime, collapsing direction: from t₀ (the 20th zero of J₀(2πt)),
    /// time-reversed, harmonic slicing from lapse 1, zero shift; dt = dx/4. Same error measure.
    GowdyCollapsing,
}

/// J₀(x) and J₁(x) for x ≥ 0 to near machine precision: Miller's backward recurrence for
/// x ≤ 25, the Hankel asymptotic expansion above.
pub fn bessel_j01(x: f64) -> (f64, f64) {
    assert!(x >= 0.0);
    if x == 0.0 {
        return (1.0, 0.0);
    }
    if x <= 25.0 {
        let n = 2 * ((x as usize) + 30);
        let (mut jp1, mut j) = (0.0f64, 1e-300f64);
        let (mut j1, mut norm) = (0.0, 0.0);
        for k in (1..=n).rev() {
            let jm1 = 2.0 * k as f64 / x * j - jp1;
            jp1 = j;
            j = jm1;
            // j is now J_{k-1}
            if k - 1 == 1 {
                j1 = j;
            }
            if (k - 1) % 2 == 0 && k - 1 > 0 {
                norm += 2.0 * j;
            }
            if jp1.abs() > 1e250 {
                // rescale to avoid overflow
                jp1 *= 1e-250;
                j *= 1e-250;
                j1 *= 1e-250;
                norm *= 1e-250;
            }
        }
        let j0 = j;
        norm += j0;
        return (j0 / norm, j1 / norm);
    }
    // Hankel: J_ν(x) = √(2/πx) (P cos χ − Q sin χ), χ = x − νπ/2 − π/4
    let hankel = |nu: f64| {
        let mu = 4.0 * nu * nu;
        let (mut p, mut q) = (1.0, 0.0);
        let mut term = 1.0;
        let z8 = 8.0 * x;
        for k in 1..40 {
            let kf = k as f64;
            term *= (mu - (2.0 * kf - 1.0).powi(2)) / (kf * z8);
            if k % 2 == 1 {
                q += if (k / 2) % 2 == 0 { term } else { -term };
            } else {
                p += if (k / 2) % 2 == 1 { -term } else { term };
            }
            if term.abs() < 1e-17 {
                break;
            }
        }
        let chi = x - nu * PI / 2.0 - PI / 4.0;
        (2.0 / (PI * x)).sqrt() * (p * chi.pcos() - q * chi.psin())
    };
    (hankel(0.0), hankel(1.0))
}

/// The polarized Gowdy solution P = J₀(2πt) cos 2πz (Alcubierre et al. 2004, eqs. 4.15–4.24) at
/// Gowdy time t and position z: (g_xx, g_yy, g_zz), their t-derivatives, and λ.
fn gowdy(t: f64, z: f64) -> ([f64; 3], [f64; 3], f64) {
    let (j0, j1) = bessel_j01(2.0 * PI * t);
    let (a0, a1) = bessel_j01(2.0 * PI);
    let (c, sn) = ((2.0 * PI * z).pcos(), (2.0 * PI * z).psin());
    let p = j0 * c;
    let p_t = -2.0 * PI * j1 * c;
    let p_z = -2.0 * PI * j0 * sn;
    let lam = -2.0 * PI * t * j0 * j1 * c * c + 2.0 * PI * PI * t * t * (j0 * j0 + j1 * j1)
        - 0.5 * ((2.0 * PI).powi(2) * (a0 * a0 + a1 * a1) - 2.0 * PI * a0 * a1);
    let lam_t = t * (p_t * p_t + p_z * p_z);
    let (gxx, gyy, gzz) = (t * p.pexp(), t * (-p).pexp(), t.ppowf(-0.5) * (0.5 * lam).pexp());
    let dg = [p.pexp() * (1.0 + t * p_t), (-p).pexp() * (1.0 - t * p_t), gzz * (-0.5 / t + 0.5 * lam_t)];
    ([gxx, gyy, gzz], dg, lam)
}

/// The 20th zero of J₀(2πt), the collapsing run's initial Gowdy time.
pub const GOWDY_T0: f64 = 9.8753205829098;

/// c of the collapsing run, t = t₀ e^{−c s}: chosen so that the harmonic lapse c t^{3/4} e^{λ/4}
/// is 1 at t₀ (λ is uniform there since J₀(2πt₀) = 0).
pub fn gowdy_c() -> f64 {
    let (_, _, lam0) = gowdy(GOWDY_T0, 0.0);
    GOWDY_T0.ppowf(-0.75) * (-0.25 * lam0).pexp()
}

impl Testbed {
    /// Parse "robust-stability", "linear-wave", "gauge-wave-0.01" or "gauge-wave-0.1".
    pub fn parse(s: &str) -> Option<Testbed> {
        match s {
            "robust-stability" => Some(Testbed::RobustStability),
            "linear-wave" => Some(Testbed::LinearWave),
            "gowdy-expanding" => Some(Testbed::GowdyExpanding),
            "gowdy-collapsing" => Some(Testbed::GowdyCollapsing),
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
            Testbed::GowdyExpanding => "gowdy-expanding".into(),
            Testbed::GowdyCollapsing => "gowdy-collapsing".into(),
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
                Z4cParams { kappa1, kappa2: 0.0, eta: 0.0, evolve_lapse: true, harmonic: true, evolve_shift: true, harmonic_shift: true, driver_unit: false, scheme: crate::z4c::Scheme::Z4c }
            }
            TestbedGauge::Specified if *self == Testbed::GowdyExpanding => {
                // lapse prescribed by the runner (frozen in the equations)
                Z4cParams { kappa1, kappa2: 0.0, eta: 0.0, evolve_lapse: false, harmonic: false, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c }
            }
            TestbedGauge::Specified => {
                let harmonic = !matches!(self, Testbed::LinearWave);
                Z4cParams { kappa1, kappa2: 0.0, eta: 0.0, evolve_lapse: harmonic, harmonic, evolve_shift: false, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c }
            }
            TestbedGauge::Puncture => Z4cParams { kappa1, kappa2: 0.0, eta: 2.0, evolve_lapse: true, harmonic: false, evolve_shift: true, harmonic_shift: false, driver_unit: false, scheme: crate::z4c::Scheme::Z4c },
            TestbedGauge::PunctureCh => Z4cParams { kappa1, kappa2: 0.0, eta: 2.0, evolve_lapse: true, harmonic: false, evolve_shift: true, harmonic_shift: false, driver_unit: true, scheme: crate::z4c::Scheme::Z4c },
        }
    }

    /// Exact ADM data (γ_ij, K_ij, α, β^i) at time t (flat space for robust stability).
    pub fn exact(&self, x: f64, t: f64) -> ([f64; 6], [f64; 6], f64, [f64; 3]) {
        let ph = 2.0 * PI * (x - t);
        match *self {
            Testbed::RobustStability => ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], 1.0, [0.0; 3]),
            Testbed::LinearWave => {
                let a = 1e-8;
                let b = a * ph.psin();
                // K_ij = −∂_t γ_ij / 2α
                let k = PI * a * ph.pcos();
                ([1.0, 0.0, 0.0, 1.0 + b, 0.0, 1.0 - b], [0.0, 0.0, 0.0, k, 0.0, -k], 1.0, [0.0; 3])
            }
            Testbed::GaugeWave { amplitude: a } => {
                let hh = 1.0 + a * ph.psin();
                let kxx = PI * a * ph.pcos() / hh.sqrt();
                ([hh, 0.0, 0.0, 1.0, 0.0, 1.0], [kxx, 0.0, 0.0, 0.0, 0.0, 0.0], hh.sqrt(), [0.0; 3])
            }
            Testbed::ShiftedGaugeWave { amplitude: a } => {
                // γ_xx = 2 − H, β_x = H − 1 so β^x = (H − 1)/(2 − H), α = 1/√(2 − H),
                // K_xx = (−∂_tγ_xx + 2D_xβ_x)/2α = −πA cos φ/√(2 − H)
                let hh = 1.0 - a * ph.psin();
                let gxx = 2.0 - hh;
                ([gxx, 0.0, 0.0, 1.0, 0.0, 1.0], [-PI * a * ph.pcos() / gxx.sqrt(), 0.0, 0.0, 0.0, 0.0, 0.0], 1.0 / gxx.sqrt(), [(hh - 1.0) / gxx, 0.0, 0.0])
            }
            Testbed::GowdyExpanding | Testbed::GowdyCollapsing => {
                // our x is the paper's z; our (y, z) its (x, y). K_ij = −∂_tγ_ij/(2α) with the
                // geometric lapse α = t^{-1/4}e^{λ/4} of Gowdy time t; time reversal flips K.
                let (gt, sign, lapse) = if *self == Testbed::GowdyExpanding {
                    (1.0 + t, 1.0, None)
                } else {
                    let c = gowdy_c();
                    let tg = GOWDY_T0 * (-c * t).pexp();
                    (tg, -1.0, Some(c))
                };
                let (g, dg, lam) = gowdy(gt, x);
                let a_geo = gt.ppowf(-0.25) * (0.25 * lam).pexp();
                let k = |i: usize| -sign * dg[i] / (2.0 * a_geo);
                let alpha = match lapse {
                    None => a_geo,
                    Some(c) => c * gt.ppowf(0.75) * (0.25 * lam).pexp(),
                };
                ([g[2], 0.0, 0.0, g[0], 0.0, g[1]], [k(2), 0.0, 0.0, k(0), 0.0, k(1)], alpha, [0.0; 3])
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
    /// As `Puncture`, with the Gamma driver's coefficient 1 instead of ¾ (as Cao & Hilditch 2012 ran Z4c).
    PunctureCh,
}

impl TestbedGauge {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "specified" => Some(Self::Specified),
            "puncture" => Some(Self::Puncture),
            "puncture-ch" => Some(Self::PunctureCh),
            _ => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Self::Specified => "specified",
            Self::Puncture => "puncture",
            Self::PunctureCh => "puncture-ch",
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
    /// The formulation (Z4c by default; CCZ4 and Z4cc, roadmap 1g).
    pub scheme: crate::z4c::Scheme,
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
            Testbed::GowdyExpanding | Testbed::GowdyCollapsing => {
                let ex = (g.get(ix, 0, 0, Z_GT) / chi - ge[0]) / ge[0];
                let ey = (g.get(ix, 0, 0, Z_GT + 3) / chi - ge[3]) / ge[3];
                if ex.abs() > ey.abs() { ex } else { ey }
            }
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

/// One RK4 step with the lapse prescribed by the exact solution: set at every stage time
/// (its own right-hand side is zero, as a frozen field).
fn step_prescribed_lapse(g: &mut Z4cGrid, test: Testbed, t: f64, dt: f64, params: &Z4cParams, eps_ko: f64) {
    let n = g.dims()[0];
    let set_lapse = |g: &mut Z4cGrid, time: f64| {
        for ix in 0..n {
            let x = g.point(ix, 0, 0)[0];
            let b = g.index(ix, 0, 0);
            g.raw_mut()[b + Z_ALPHA] = test.exact(x, time).2;
        }
    };
    let y0 = g.raw().to_vec();
    set_lapse(g, t);
    let k1 = g.rhs(params, eps_ko);
    let stage = |g: &mut Z4cGrid, k: &[f64], c: f64| g.raw_mut().iter_mut().zip(&y0).zip(k).for_each(|((v, y), k)| *v = y + c * k);
    stage(g, &k1, 0.5 * dt);
    set_lapse(g, t + 0.5 * dt);
    let k2 = g.rhs(params, eps_ko);
    stage(g, &k2, 0.5 * dt);
    set_lapse(g, t + 0.5 * dt);
    let k3 = g.rhs(params, eps_ko);
    stage(g, &k3, dt);
    set_lapse(g, t + dt);
    let k4 = g.rhs(params, eps_ko);
    g.raw_mut().iter_mut().enumerate().for_each(|(i, v)| *v = y0[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
    set_lapse(g, t + dt);
}

/// Run a testbed; `row` is called at t = 0 and every `every` crossing times. Stops early
/// (returning the time) if the state stops being finite: the paper's "or until the code
/// crashes".
pub fn run(r: &TestbedRun, mut row: impl FnMut(&TestbedRow)) -> Result<(), f64> {
    let mut g = initial_grid(r.test, r.rho);
    let params = crate::z4c::Z4cParams { scheme: r.scheme, ..r.test.params(r.kappa1, r.gauge) };
    let dx = 1.0 / (50 * r.rho) as f64;
    let dt = r.test.courant() * dx;
    let steps_per_out = (r.every / dt).round() as usize;
    let n_out = (r.t_end / r.every).round() as usize;
    row(&measure(r.test, &g, 0.0));
    let mut step = 0usize;
    for _ in 0..n_out {
        for _ in 0..steps_per_out {
            if r.test == Testbed::GowdyExpanding && r.gauge == TestbedGauge::Specified {
                step_prescribed_lapse(&mut g, r.test, step as f64 * dt, dt, &params, r.eps_ko);
            } else {
                g.step_rk4(dt, &params, r.eps_ko);
            }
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
            let r = TestbedRun { test, rho, t_end: 1.0, every: 1.0, eps_ko: 0.0, kappa1: 0.0, gauge: TestbedGauge::Specified, scheme: crate::z4c::Scheme::Z4c };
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

    /// The Bessel functions: known values, the 20th zero quoted by the paper, J₀′ = −J₁ across the
    /// switch between recurrence and asymptotic expansion; and the collapsing run's constant c,
    /// which the paper quotes as 0.0021195119214617 (a check of the λ formula).
    #[test]
    fn gowdy_ingredients() {
        let (j0, j1) = bessel_j01(1.0);
        assert!((j0 - 0.7651976865579666).abs() < 1e-14 && (j1 - 0.4400505857449335).abs() < 1e-14, "{j0} {j1}");
        assert!(bessel_j01(2.0 * PI * GOWDY_T0).0.abs() < 1e-12);
        for x in [5.0, 24.9, 25.1, 60.0, 6000.0] {
            let d = 1e-5;
            let dj0 = (bessel_j01(x + d).0 - bessel_j01(x - d).0) / (2.0 * d);
            assert!((dj0 + bessel_j01(x).1).abs() < 1e-8, "x = {x}: J0' {dj0} vs -J1 {}", -bessel_j01(x).1);
        }
        let c = gowdy_c();
        println!("Gowdy c = {c:.16} (paper: 0.0021195119214617)");
        assert!((c / 0.0021195119214617 - 1.0).abs() < 1e-10, "c = {c}");
        // the collapsing run starts with lapse 1 everywhere
        assert!((Testbed::GowdyCollapsing.exact(0.3, 0.0).2 - 1.0).abs() < 1e-12);
    }

    /// Gowdy, both directions: the constraints converge at 4th order on the expanding initial data
    /// (the collapsing data at t₀ are homogeneous, so there H is round-off), and short runs
    /// converge to the exact solution at 4th order.
    #[test]
    fn gowdy_converges() {
        for test in [Testbed::GowdyExpanding, Testbed::GowdyCollapsing] {
            let h = |rho| measure(test, &initial_grid(test, rho), 0.0).hamiltonian_linf;
            let ho = (h(1) / h(2)).log2();
            let err = |rho: usize| {
                let r = TestbedRun { test, rho, t_end: 1.0, every: 1.0, eps_ko: 0.0, kappa1: 0.0, gauge: TestbedGauge::Specified, scheme: crate::z4c::Scheme::Z4c };
                let mut last = None;
                run(&r, |row| last = Some(*row)).unwrap();
                last.unwrap().error.abs()
            };
            let (e1, e2) = (err(1), err(2));
            let eo = (e1 / e2).log2();
            println!("{test:?}: H at t = 0 {:.1e} → {:.1e} (order {ho:.2}); error at T = 1 {e1:.2e} → {e2:.2e} (order {eo:.2})", h(1), h(2));
            if test == Testbed::GowdyCollapsing {
                // at t₀, J₀(2πt₀) = 0 makes P ≡ 0: the slice is homogeneous and H is round-off
                assert!(h(1) < 1e-12 && h(2) < 1e-12, "H at t₀: {:e}, {:e}", h(1), h(2));
            } else {
                assert!(ho > 3.5, "{test:?}: H order {ho:.2}");
            }
            assert!(eo > 3.5, "{test:?}: error order {eo:.2}");
        }
    }

    #[test]
    fn names_round_trip() {
        for t in [Testbed::RobustStability, Testbed::LinearWave, Testbed::GaugeWave { amplitude: 0.01 }, Testbed::GaugeWave { amplitude: 0.1 }, Testbed::ShiftedGaugeWave { amplitude: 0.1 }, Testbed::GowdyExpanding, Testbed::GowdyCollapsing] {
            assert_eq!(Testbed::parse(&t.name()), Some(t));
        }
    }
}
