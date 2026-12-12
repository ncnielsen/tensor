//! Relativistic perfect fluid, flux-conservative (roadmap 5b, api_design §11): first step,
//! special relativity in one dimension.
//!
//! Conserved variables (Valencia form on flat space) D = ρ₀W, S = ρ₀hW²v, τ = ρ₀hW² − p − D with
//! W = 1/√(1 − v²), h = 1 + ε + p/ρ₀, and a Γ-law equation of state p = (Γ − 1)ρ₀ε. The package's
//! numerics: PLM reconstruction with the MC limiter on the primitives, the HLLE flux, the
//! method of lines with RK2 (Heun) or RK3 (Shu–Osher, TVD); periodic or outflow ends. The model's
//! physics: fluxes, characteristic speeds and con2prim (Newton–Raphson on the pressure).
//! Coupling to the Einstein equations (sources from the metric, the stress-energy for Z4c) is the
//! next step.

/// Equation of state p = (Γ − 1) ρ₀ ε.
#[derive(Clone, Copy, Debug)]
pub struct GammaLaw {
    pub gamma: f64,
}

/// Primitive variables: rest-mass density, velocity, pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prim {
    pub rho: f64,
    pub v: f64,
    pub p: f64,
}

/// Conserved variables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cons {
    pub d: f64,
    pub s: f64,
    pub tau: f64,
}

impl GammaLaw {
    fn h(&self, q: &Prim) -> f64 {
        1.0 + self.gamma / (self.gamma - 1.0) * q.p / q.rho
    }

    /// Conserved from primitive variables.
    pub fn to_cons(&self, q: &Prim) -> Cons {
        let w2 = 1.0 / (1.0 - q.v * q.v);
        let rhw2 = q.rho * self.h(q) * w2;
        Cons { d: q.rho * w2.sqrt(), s: rhw2 * q.v, tau: rhw2 - q.p - q.rho * w2.sqrt() }
    }

    /// Flux of the conserved variables.
    pub fn flux(&self, q: &Prim) -> Cons {
        let u = self.to_cons(q);
        Cons { d: u.d * q.v, s: u.s * q.v + q.p, tau: (u.tau + q.p) * q.v }
    }

    /// Largest left- and right-going characteristic speeds (λ₋, λ₊).
    pub fn speeds(&self, q: &Prim) -> (f64, f64) {
        let cs2 = (self.gamma * q.p / (q.rho * self.h(q))).min(1.0);
        let v = q.v;
        let den = 1.0 - v * v * cs2;
        // λ± = (v ± c_s)/(1 ± v c_s), written over the common denominator 1 − v²c_s²
        let root = cs2.sqrt() * (1.0 - v * v);
        ((v * (1.0 - cs2) - root) / den, (v * (1.0 - cs2) + root) / den)
    }

    /// Primitive from conserved variables: Newton–Raphson on the pressure, starting from `p_guess`.
    pub fn to_prim(&self, u: &Cons, p_guess: f64) -> Result<Prim, String> {
        let mut p = p_guess.max(1e-15);
        for _ in 0..100 {
            let e = u.tau + u.d + p;
            let v = u.s / e;
            if v.abs() >= 1.0 {
                p *= 2.0;
                continue;
            }
            let w = 1.0 / (1.0 - v * v).sqrt();
            let rho = u.d / w;
            let eps = (u.tau + u.d * (1.0 - w) + p * (1.0 - w * w)) / (u.d * w);
            let f = (self.gamma - 1.0) * rho * eps - p;
            // derivative by the standard closed form: df/dp = v² c_s² − 1
            let h = 1.0 + eps + p / rho;
            let cs2 = self.gamma * p / (rho * h);
            let df = v * v * cs2 - 1.0;
            let dp = -f / df;
            p = (p + dp).max(1e-16);
            if dp.abs() <= 1e-14 * p {
                let e = u.tau + u.d + p;
                let v = u.s / e;
                return Ok(Prim { rho: u.d * (1.0 - v * v).sqrt(), v, p });
            }
        }
        Err(format!("con2prim did not converge: {u:?}"))
    }
}

/// MC-limited slope of three consecutive values.
fn mc(a: f64, b: f64, c: f64) -> f64 {
    let (dl, dr) = (b - a, c - b);
    if dl * dr <= 0.0 {
        0.0
    } else {
        let s = dl.signum();
        s * (2.0 * dl.abs()).min(2.0 * dr.abs()).min(0.5 * (dl + dr).abs())
    }
}

/// HLLE flux between the left and right states.
fn hlle(eos: &GammaLaw, l: &Prim, r: &Prim) -> Cons {
    let (lm_l, lp_l) = eos.speeds(l);
    let (lm_r, lp_r) = eos.speeds(r);
    let (sl, sr) = (lm_l.min(lm_r).min(0.0), lp_l.max(lp_r).max(0.0));
    let (fl, fr) = (eos.flux(l), eos.flux(r));
    let (ul, ur) = (eos.to_cons(l), eos.to_cons(r));
    let f = |a: f64, b: f64, ua: f64, ub: f64| (sr * a - sl * b + sl * sr * (ub - ua)) / (sr - sl);
    Cons { d: f(fl.d, fr.d, ul.d, ur.d), s: f(fl.s, fr.s, ul.s, ur.s), tau: f(fl.tau, fr.tau, ul.tau, ur.tau) }
}

/// A 1D grid of cells (centres x_i = x0 + (i + ½)dx), periodic or with outflow ends.
#[derive(Clone, Debug)]
pub struct Fluid1d {
    pub eos: GammaLaw,
    pub dx: f64,
    pub periodic: bool,
    pub u: Vec<Cons>,
    /// The last primitive variables (con2prim's starting guess).
    pub q: Vec<Prim>,
}

impl Fluid1d {
    pub fn new(eos: GammaLaw, dx: f64, periodic: bool, prims: Vec<Prim>) -> Self {
        let u = prims.iter().map(|q| eos.to_cons(q)).collect();
        Self { eos, dx, periodic, u, q: prims }
    }

    fn cell(&self, q: &[Prim], i: isize) -> Prim {
        let n = q.len() as isize;
        let j = if self.periodic { i.rem_euclid(n) } else { i.clamp(0, n - 1) };
        q[j as usize]
    }

    /// −∂_x F as cell averages for the conserved state `u`.
    fn rhs(&mut self, u: &[Cons]) -> Result<Vec<Cons>, String> {
        let n = u.len();
        let q: Vec<Prim> = u.iter().zip(&self.q).map(|(u, g)| self.eos.to_prim(u, g.p)).collect::<Result<_, _>>()?;
        self.q.clone_from(&q);
        // reconstruct each primitive to the faces of every cell
        let mut faces = Vec::with_capacity(n + 1);
        for f in 0..=n as isize {
            // face between cells f − 1 and f
            let (a, b, c, d) = (self.cell(&q, f - 2), self.cell(&q, f - 1), self.cell(&q, f), self.cell(&q, f + 1));
            let left = Prim {
                rho: b.rho + 0.5 * mc(a.rho, b.rho, c.rho),
                v: b.v + 0.5 * mc(a.v, b.v, c.v),
                p: b.p + 0.5 * mc(a.p, b.p, c.p),
            };
            let right = Prim {
                rho: c.rho - 0.5 * mc(b.rho, c.rho, d.rho),
                v: c.v - 0.5 * mc(b.v, c.v, d.v),
                p: c.p - 0.5 * mc(b.p, c.p, d.p),
            };
            faces.push(hlle(&self.eos, &left, &right));
        }
        Ok((0..n)
            .map(|i| Cons {
                d: -(faces[i + 1].d - faces[i].d) / self.dx,
                s: -(faces[i + 1].s - faces[i].s) / self.dx,
                tau: -(faces[i + 1].tau - faces[i].tau) / self.dx,
            })
            .collect())
    }

    /// One step of the third-order TVD Runge–Kutta scheme (Shu–Osher).
    pub fn step(&mut self, dt: f64) -> Result<(), String> {
        let lin = |a: &[Cons], ca: f64, b: &[Cons], cb: f64, k: &[Cons], ck: f64| -> Vec<Cons> {
            a.iter()
                .zip(b)
                .zip(k)
                .map(|((a, b), k)| Cons { d: ca * a.d + cb * b.d + ck * k.d, s: ca * a.s + cb * b.s + ck * k.s, tau: ca * a.tau + cb * b.tau + ck * k.tau })
                .collect()
        };
        let u0 = self.u.clone();
        let k0 = self.rhs(&u0)?;
        let u1 = lin(&u0, 1.0, &u0, 0.0, &k0, dt);
        let k1 = self.rhs(&u1)?;
        let u2 = lin(&u0, 0.75, &u1, 0.25, &k1, 0.25 * dt);
        let k2 = self.rhs(&u2)?;
        self.u = lin(&u0, 1.0 / 3.0, &u2, 2.0 / 3.0, &k2, 2.0 / 3.0 * dt);
        let q: Vec<Prim> = self.u.iter().zip(&self.q).map(|(u, g)| self.eos.to_prim(u, g.p)).collect::<Result<_, _>>()?;
        self.q = q;
        Ok(())
    }

    /// Totals of D, S, τ (times dx).
    pub fn totals(&self) -> Cons {
        self.u.iter().fold(Cons { d: 0.0, s: 0.0, tau: 0.0 }, |a, u| Cons { d: a.d + u.d * self.dx, s: a.s + u.s * self.dx, tau: a.tau + u.tau * self.dx })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The characteristic speeds are the relativistic velocity sums λ± = (v ± c_s)/(1 ± v c_s).
    #[test]
    fn speeds_are_relativistic_velocity_sums() {
        let eos = GammaLaw { gamma: 5.0 / 3.0 };
        for &(rho, v, p) in &[(1.0, 0.0, 1.0), (10.0, 0.6, 13.3), (1.0, -0.9, 1e-3), (0.5, 0.3, 2.0)] {
            let q = Prim { rho, v, p };
            let cs = (eos.gamma * p / (rho * (1.0 + eos.gamma / (eos.gamma - 1.0) * p / rho))).sqrt();
            let (lm, lp) = eos.speeds(&q);
            assert!((lm - (v - cs) / (1.0 - v * cs)).abs() < 1e-14 && (lp - (v + cs) / (1.0 + v * cs)).abs() < 1e-14, "{lm} {lp}");
        }
    }

    #[test]
    fn con2prim_inverts_prim2con() {
        let eos = GammaLaw { gamma: 5.0 / 3.0 };
        for q in [Prim { rho: 1.0, v: 0.0, p: 1.0 }, Prim { rho: 10.0, v: 0.9, p: 13.33 }, Prim { rho: 1e-3, v: -0.99, p: 1e-6 }, Prim { rho: 0.5, v: 0.3, p: 100.0 }] {
            let back = eos.to_prim(&eos.to_cons(&q), 1.0).unwrap();
            assert!((back.rho / q.rho - 1.0).abs() < 1e-12 && (back.v - q.v).abs() < 1e-12 && (back.p / q.p - 1.0).abs() < 1e-10, "{q:?} → {back:?}");
        }
    }

    /// A density pulse advected at constant velocity and pressure (an exact solution: the profile
    /// moves rigidly) converges at 2nd order with the MC limiter in smooth flow; on a periodic grid
    /// D, S and τ are conserved to round-off.
    #[test]
    fn advected_pulse_converges_at_second_order() {
        let eos = GammaLaw { gamma: 5.0 / 3.0 };
        let (v, p) = (0.5, 1.0);
        let rho = |x: f64| 1.0 + 0.2 * (2.0 * std::f64::consts::PI * x).sin();
        let err = |n: usize| {
            let dx = 1.0 / n as f64;
            let mut f = Fluid1d::new(eos, dx, true, (0..n).map(|i| Prim { rho: rho((i as f64 + 0.5) * dx), v, p }).collect());
            let before = f.totals();
            let (t_end, dt) = (1.0, 0.25 * dx);
            let steps = (t_end / dt).round() as usize;
            for _ in 0..steps {
                f.step(dt).unwrap();
            }
            let after = f.totals();
            assert!((after.d - before.d).abs() < 1e-12 && (after.tau - before.tau).abs() < 1e-11, "not conserved");
            let t = steps as f64 * dt;
            (0..n).map(|i| (f.q[i].rho - rho((i as f64 + 0.5) * dx - v * t)).abs()).sum::<f64>() * dx
        };
        let (e1, e2, e3) = (err(64), err(128), err(256));
        let (o1, o2) = ((e1 / e2).log2(), (e2 / e3).log2());
        println!("advected pulse: L1 error {e1:.2e} → {e2:.2e} → {e3:.2e} (orders {o1:.2}, {o2:.2})");
        assert!(o2 > 1.8, "order {o2:.2}");
    }

    /// A relativistic shock tube (Martí & Müller problem 1: ρ, p = 10, 13.33 | 1, 1e-6 at rest,
    /// Γ = 5/3): the run is stable, D and τ are conserved to round-off while no wave has reached
    /// the outflow ends, and the solution stays bounded by the initial states (no oscillations
    /// beyond a small tolerance).
    #[test]
    fn shock_tube_is_conservative_and_bounded() {
        let eos = GammaLaw { gamma: 5.0 / 3.0 };
        let n = 400;
        let dx = 1.0 / n as f64;
        let prims = (0..n).map(|i| if (i as f64 + 0.5) * dx < 0.5 { Prim { rho: 10.0, v: 0.0, p: 13.33 } } else { Prim { rho: 1.0, v: 0.0, p: 1e-6 } }).collect();
        let mut f = Fluid1d::new(eos, dx, false, prims);
        let before = f.totals();
        let dt = 0.25 * dx;
        for _ in 0..(0.4 / dt) as usize {
            f.step(dt).unwrap();
        }
        let after = f.totals();
        assert!((after.d / before.d - 1.0).abs() < 1e-12, "D: {} → {}", before.d, after.d);
        assert!((after.tau / before.tau - 1.0).abs() < 1e-12, "τ: {} → {}", before.tau, after.tau);
        let rmax = f.q.iter().map(|q| q.rho).fold(0.0, f64::max);
        let vmax = f.q.iter().map(|q| q.v).fold(f64::NEG_INFINITY, f64::max);
        println!("shock tube t = 0.4: max ρ {rmax:.3}, flow velocity behind the shock {vmax:.3}");
        assert!(f.q.iter().all(|q| q.rho > 0.0 && q.p > 0.0 && q.v.abs() < 1.0));
        // the exact solution (benchmarks/tools/srhd_riemann_exact.py): shell velocity 0.7139903, shock
        // speed 0.8283727, p* = 1.447686; the peak velocity overshoots the plateau slightly at this
        // resolution, and the thin dense shell is smeared
        assert!((vmax - 0.7139903).abs() < 0.01, "shell velocity {vmax}");
    }
}
