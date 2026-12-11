//! Fixed mesh refinement: nested boxes, each with half the spacing of its parent (roadmap 3a).
//!
//! Levels are concentric cubic grids centred on the origin; level l has spacing h₀/2^l and an
//! odd point count, so every second point of a fine level coincides with a point of its parent.
//! Level 0 has the outer (Sommerfeld/NewRad) boundary; every finer level's boundary band is
//! *prescribed*: filled from its parent by 4th-order Lagrange interpolation in space and
//! quadratic interpolation in time (parent states at t − Δt, t, t + Δt; linear on the first
//! step). Time stepping is Berger–Oliger with RK4: a level takes two steps per parent step, its
//! band refilled at every Runge–Kutta stage. After a parent step, the parent points covered by
//! the child's interior (away from the interface) take the child's values (restriction by
//! injection).
//!
//! Not yet: refined levels on the GPU, moving boxes, adaptive refinement. The time interpolation
//! of the band to Runge–Kutta stage times is second order in time at the interface.

use crate::sphere::interpolate;
use crate::z4c::Z4cParams;
use crate::z4c_grid::{Z4cBoundary, Z4cGrid};

/// Points of a fine level's interior next to the interface that are not restricted to the parent.
const RESTRICT_MARGIN: usize = 6;

/// A hierarchy of nested levels; level 0 is the coarsest.
pub struct Refined {
    pub levels: Vec<Z4cGrid>,
    /// For each level l ≥ 1: its parent's state at the previous parent time (for the quadratic
    /// time interpolation), if a step has been taken.
    older: Vec<Option<Vec<f64>>>,
    pub t: f64,
}

impl Refined {
    /// Nest `levels` (coarsest first). Each must be a cubic Sommerfeld grid with odd n, half the
    /// spacing of the previous, and lie inside it with room for the interpolation stencils.
    pub fn new(mut levels: Vec<Z4cGrid>) -> Self {
        assert!(!levels.is_empty());
        for l in 1..levels.len() {
            let (p, c) = (&levels[l - 1], &levels[l]);
            // even child indices must fall on parent points: (n_child − 1)/2 even
            assert!(c.n() % 4 == 1 && p.n() % 2 == 1, "a refined level needs n ≡ 1 (mod 4), its parent an odd n");
            assert!((c.h() * 2.0 - p.h()).abs() < 1e-12 * p.h(), "level {l} must have half its parent's spacing");
            let (hc, hp) = ((c.n() - 1) as f64 / 2.0 * c.h(), (p.n() - 1) as f64 / 2.0 * p.h());
            assert!(hc <= hp - 4.0 * p.h(), "level {l} (half-width {hc}) must lie inside its parent (half-width {hp}) with a margin");
        }
        for g in levels.iter_mut().skip(1) {
            g.set_prescribed_boundary(true);
        }
        let older = vec![None; levels.len()];
        Self { levels, older, t: 0.0 }
    }

    /// Fill level `l`'s boundary band from its parent at time fraction `s` ∈ [0, 1] of the
    /// parent step: parent state = quadratic (or linear) interpolation of `older`, `old`, `new`.
    fn fill_band(child: &mut Z4cGrid, parent_n: usize, parent_h: f64, old: &[f64], new: &[f64], older: Option<&[f64]>, s: f64) {
        let (n, h, st) = (child.n(), child.h(), child.raw().len() / (child.n() * child.n() * child.n()));
        let band = 3usize;
        // weights at s for nodes −1, 0, 1 (in units of the parent step): quadratic or linear
        let (w_older, w_old, w_new) = match older {
            Some(_) => (0.5 * s * (s - 1.0), 1.0 - s * s, 0.5 * s * (s + 1.0)),
            None => (0.0, 1.0 - s, s),
        };
        let coord = |i: usize| (i as f64 - (n - 1) as f64 / 2.0) * h;
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let edge = ix < band || iy < band || iz < band || ix >= n - band || iy >= n - band || iz >= n - band;
                    if !edge {
                        continue;
                    }
                    let x = [coord(ix), coord(iy), coord(iz)];
                    let b = child.index(ix, iy, iz);
                    for f in 0..st {
                        let at = |state: &[f64]| interpolate(state, parent_n, parent_h, st, f, x).expect("refined level must lie inside its parent");
                        let mut v = w_old * at(old) + w_new * at(new);
                        if let Some(o) = older {
                            v += w_older * at(o);
                        }
                        child.raw_mut()[b + f] = v;
                    }
                }
            }
        }
    }

    /// Copy the child's values to the coincident parent points inside the child's interior.
    fn restrict(parent: &mut Z4cGrid, child: &Z4cGrid) {
        let (nc, np) = (child.n(), parent.n());
        let st = child.raw().len() / (nc * nc * nc);
        let off = (np - 1) / 2 - (nc - 1) / 4; // parent index of child index 0 (child index even)
        let lo = RESTRICT_MARGIN + (RESTRICT_MARGIN % 2);
        for cx in (lo..nc - lo).step_by(2) {
            for cy in (lo..nc - lo).step_by(2) {
                for cz in (lo..nc - lo).step_by(2) {
                    let (px, py, pz) = (off + cx / 2, off + cy / 2, off + cz / 2);
                    let (bc, bp) = (child.index(cx, cy, cz), parent.index(px, py, pz));
                    let vals: Vec<f64> = child.raw()[bc..bc + st].to_vec();
                    parent.raw_mut()[bp..bp + st].copy_from_slice(&vals);
                }
            }
        }
    }

    /// One RK4 step of level `l` by `dt`, its band refilled from the parent at every stage.
    fn rk4_level(&mut self, l: usize, dt: f64, params: &Z4cParams, eps_ko: f64, parent: Option<(&[f64], &[f64], Option<&[f64]>, f64, f64, usize, f64)>) {
        // parent = (old, new, older, s0, ds, parent_n, parent_h): this step covers s0 .. s0 + ds
        let g = &mut self.levels[l];
        let y0 = g.raw().to_vec();
        let fill = |g: &mut Z4cGrid, frac: f64| {
            if let Some((old, new, older, s0, ds, pn, ph)) = parent {
                Self::fill_band(g, pn, ph, old, new, older, s0 + frac * ds);
            }
        };
        let k1 = g.rhs(params, eps_ko);
        let set = |g: &mut Z4cGrid, k: &[f64], c: f64| g.raw_mut().iter_mut().zip(&y0).zip(k).for_each(|((v, y), k)| *v = y + c * k);
        set(g, &k1, 0.5 * dt);
        fill(g, 0.5);
        let k2 = g.rhs(params, eps_ko);
        set(g, &k2, 0.5 * dt);
        fill(g, 0.5);
        let k3 = g.rhs(params, eps_ko);
        set(g, &k3, dt);
        fill(g, 1.0);
        let k4 = g.rhs(params, eps_ko);
        g.raw_mut().iter_mut().enumerate().for_each(|(i, v)| *v = y0[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
        fill(g, 1.0);
    }

    /// Advance level `l` (and all finer levels) by `dt`, the parent state being interpolated
    /// between `parent` = (old, new, older, s0, ds) when l > 0.
    fn advance(&mut self, l: usize, dt: f64, params: &Z4cParams, eps_ko: f64, parent: Option<(&[f64], &[f64], Option<&[f64]>, f64, f64, usize, f64)>) {
        let old = self.levels[l].raw().to_vec();
        self.rk4_level(l, dt, params, eps_ko, parent);
        if l + 1 < self.levels.len() {
            let new = self.levels[l].raw().to_vec();
            let older = self.older[l + 1].take();
            let (pn, ph) = (self.levels[l].n(), self.levels[l].h());
            for half in 0..2 {
                self.advance(l + 1, 0.5 * dt, params, eps_ko, Some((&old, &new, older.as_deref(), 0.5 * half as f64, 0.5, pn, ph)));
            }
            self.older[l + 1] = Some(old);
            let (lo, hi) = self.levels.split_at_mut(l + 1);
            Self::restrict(&mut lo[l], &hi[0]);
        }
    }

    /// One step of the coarsest level by `dt` (finer levels take 2^l steps).
    pub fn step(&mut self, dt: f64, params: &Z4cParams, eps_ko: f64) {
        self.advance(0, dt, params, eps_ko, None);
        self.t += dt;
    }

    /// Fill every level from ADM data (as [`Z4cGrid::fill_from_adm`]).
    pub fn fill_from_adm(&mut self, adm: impl Fn([f64; 3]) -> ([f64; 6], [f64; 6], f64, [f64; 3]) + Sync + Copy) {
        for g in &mut self.levels {
            g.fill_from_adm(adm);
        }
    }
}

/// A level's spacing must be its parent's halved: helper to build nested cubes of `n` points
/// each, coarsest spacing `h0`, outer boundary Sommerfeld.
pub fn nested_cubes(n: usize, h0: f64, n_levels: usize) -> Vec<Z4cGrid> {
    (0..n_levels).map(|l| Z4cGrid::new(n, h0 / (1u64 << l) as f64, Z4cBoundary::Sommerfeld)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::z4c::{Z_ALPHA, Z_CHI};

    fn pulse(x: [f64; 3]) -> ([f64; 6], [f64; 6], f64, [f64; 3]) {
        let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], 1.0 + 0.02 * (-r2).exp(), [0.0; 3])
    }

    /// The band of a child filled from its parent reproduces cubic data exactly, and
    /// restriction copies the child's values to the coincident parent points.
    #[test]
    fn prolongation_is_exact_for_cubics_and_restriction_injects() {
        let cubic = |x: [f64; 3]| 1.0 + 0.1 * x[0] - 0.02 * x[1] * x[1] + 0.003 * x[0] * x[1] * x[2] + 0.001 * x[2] * x[2] * x[2];
        let adm = move |x: [f64; 3]| ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], cubic(x), [0.0; 3]);
        let mut levels = nested_cubes(21, 0.4, 2);
        levels[0].fill_from_adm(adm);
        let parent = levels[0].raw().to_vec();
        let mut r = Refined::new(levels);
        let (pn, ph) = (r.levels[0].n(), r.levels[0].h());
        Refined::fill_band(&mut r.levels[1], pn, ph, &parent, &parent, None, 0.0);
        let c = &r.levels[1];
        let n = c.n();
        let mut err = 0.0f64;
        for (ix, iy, iz) in [(0, 0, 0), (1, 5, 2), (n - 1, 7, n - 2), (10, n - 3, 0)] {
            err = err.max((c.get(ix, iy, iz, Z_ALPHA) - cubic(c.point(ix, iy, iz))).abs());
        }
        assert!(err < 1e-13, "prolongation error {err}");
        // restriction: perturb the child interior, restrict, check a coincident parent point
        let mut child = r.levels[1].clone();
        let mid = (n - 1) / 2;
        let b = child.index(mid, mid, mid);
        child.raw_mut()[b + Z_CHI] = 0.5;
        Refined::restrict(&mut r.levels[0], &child);
        let pm = (r.levels[0].n() - 1) / 2;
        assert_eq!(r.levels[0].get(pm, pm, pm, Z_CHI), 0.5);
    }

    /// A lapse pulse crossing the refinement interface: the fine level agrees with a uniform
    /// grid of the fine spacing, and the difference converges as both are refined.
    #[test]
    #[ignore = "about a minute; run with --ignored"]
    fn pulse_through_the_interface_converges() {
        let params = Z4cParams::default();
        let run = |n: usize, h0: f64| {
            let mut r = Refined::new(nested_cubes(n, h0, 2));
            r.fill_from_adm(pulse);
            let mut u = Z4cGrid::new(2 * n - 1, h0 / 2.0, Z4cBoundary::Sommerfeld);
            u.fill_from_adm(pulse);
            let dt = 0.25 * h0;
            let steps = (2.0 / dt).round() as usize;
            for _ in 0..steps {
                r.step(dt, &params, 0.1);
                for _ in 0..2 {
                    u.step_rk4(0.5 * dt, &params, 0.1);
                }
            }
            // compare the fine level with the uniform grid on the fine level's points
            let f = &r.levels[1];
            let nf = f.n();
            let off = (u.n() - nf) / 2;
            let mut d = 0.0f64;
            for i in 3..nf - 3 {
                for j in 3..nf - 3 {
                    for k in 3..nf - 3 {
                        d = d.max((f.get(i, j, k, Z_ALPHA) - u.get(i + off, j + off, k + off, Z_ALPHA)).abs());
                    }
                }
            }
            d
        };
        let (d1, d2) = (run(17, 0.5), run(33, 0.25));
        println!("refined vs uniform (lapse pulse 0.02, t = 2): max diff {d1:.2e} → {d2:.2e} (order {:.2})", (d1 / d2).log2());
        assert!(d2 < 0.25 * d1 && d2 < 1e-4, "{d1:e} → {d2:e}");
    }
}
