//! Head-on collision of two equal black holes from rest (Brill–Lindquist, each bare mass 0.5,
//! total ADM mass 1) on nested refinement levels with the moving-puncture gauge.
//! Every `every` M: the smallest lapse on the finest level; apparent horizons (each puncture,
//! and a common one about the origin once it exists); Ψ₄ on a sphere on the coarsest level:
//! |ψ₄₂₀| and the radiated energy (Psi4Flux, sphere integral, no harmonics).
//!
//! Note: `psi4_mode` uses `spin_weighted_ylm`, which has a known sign error (review item B8);
//! only the amplitude of the (2,0) mode is printed until it is fixed.
//!
//!     cargo run --release -p numerical-relativity --example head_on -- [n] [h0] [levels] [separation] [t_end] [every] [R_extract]
use numerical_relativity::horizon::{find_horizon, HorizonSettings};
use numerical_relativity::psi4::{psi4_mode, sample_psi4, Psi4Flux};
use numerical_relativity::punctures::{brill_lindquist, staggered, InitialLapse, Puncture};
use numerical_relativity::refinement::{nested_cubes, Refined};
use numerical_relativity::sphere::SphereQuadrature;
use numerical_relativity::z4c::{Z4cParams, Z_ALPHA};

fn main() {
    let a: Vec<f64> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let n = a.first().map_or(65, |&v| v as usize);
    let h0 = a.get(1).copied().unwrap_or(0.5);
    let nl = a.get(2).map_or(4, |&v| v as usize);
    let sep = a.get(3).copied().unwrap_or(2.0);
    let t_end = a.get(4).copied().unwrap_or(60.0);
    let every = a.get(5).copied().unwrap_or(1.0);
    let r_ext = a.get(6).copied().unwrap_or(10.0);
    let mut levels = nested_cubes(n, h0, nl);
    levels[0].set_radpower(Some(1.0));
    let hf = h0 / (1u64 << (nl - 1)) as f64;
    let (mut p1, mut p2) = (staggered([0.0, 0.0, 0.5 * sep], hf), staggered([0.0, 0.0, -0.5 * sep], hf));
    let mut r = Refined::new(levels);
    r.fill_from_adm(brill_lindquist(vec![Puncture { mass: 0.5, position: p1 }, Puncture { mass: 0.5, position: p2 }], InitialLapse::PreCollapsed));
    let params = Z4cParams::default();
    let dt = 0.25 * h0;
    let steps = (t_end / dt).round() as usize;
    let out_every = ((every / dt).round() as usize).max(1);
    let sphere = SphereQuadrature::new(r_ext, 12);
    let mut flux = Psi4Flux::new(sphere.clone());
    let hs = HorizonSettings { l_max: 6, n_theta: 12, tol: 1e-7, ..Default::default() };
    // the common horizon is elongated (peanut-shaped): more harmonics and a gentler flow
    let step: f64 = std::env::var("NR_COMMON_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.2);
    let lmax: usize = std::env::var("NR_COMMON_LMAX").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let hs_common = HorizonSettings { l_max: lmax, n_theta: lmax + 6, tol: 1e-7, step, max_iter: 4000, ..Default::default() };
    println!("# head-on BL, m = 0.5 + 0.5, separation {sep}; {nl} levels of {n}^3, h = {h0} .. {hf}; extraction R = {r_ext}");
    println!("# t, alpha_min, M_irr(1), M_irr(2), M_irr(common), |psi4_20|*R, E_rad, wall s, z(puncture 1)");
    let start = std::time::Instant::now();
    // horizon guesses (mean radius); the common one is None until first found
    let (mut g1, mut g2, mut gc): (f64, f64, Option<f64>) = (0.3, 0.3, None);
    // the finest level that holds a trial surface of radius `rad` about `c` with a margin, and the
    // centre in that level's coordinates
    let level_for = |r: &Refined, c: [f64; 3], rad: f64| -> Option<(usize, [f64; 3])> {
        (0..r.levels.len()).rev().find_map(|l| {
            let (g, o) = (&r.levels[l], r.origin(l));
            let half = 0.5 * (g.n() - 1) as f64 * g.h();
            let local = [c[0] - o[0], c[1] - o[1], c[2] - o[2]];
            let margin = 1.1 * rad + 4.0 * g.h();
            (0..3).all(|i| local[i].abs() + margin <= half).then_some((l, local))
        })
    };
    let mut e_rad = 0.0;
    for s in 0..=steps {
        let t = s as f64 * dt;
        // Ψ₄ every coarse step for the energy integral
        let coarse = &r.levels[0];
        let w = coarse.weyl_fields();
        let psi = sample_psi4(&w, coarse.n(), coarse.h(), &sphere);
        let (de_dt, _) = flux.add(&psi, dt);
        e_rad += de_dt * dt;
        let e = e_rad;
        if s % out_every == 0 {
            let f = r.levels.last().unwrap();
            let nf = f.n();
            let amin = f.raw().chunks(f.raw().len() / (nf * nf * nf)).map(|p| p[Z_ALPHA]).fold(f64::INFINITY, f64::min);
            let find_with = |c: [f64; 3], guess: f64, set: &HorizonSettings| -> Option<(f64, f64)> {
                let (l, local) = level_for(&r, c, guess * 1.3)?;
                find_horizon(&r.levels[l], local, guess * 1.3, set).map(|h| (h.irreducible_mass, h.mean_radius))
            };
            let find = |c: [f64; 3], guess: f64| find_with(c, guess, &hs);
            let m1 = find(p1, g1).map_or(f64::NAN, |(m, rr)| {
                g1 = rr;
                m
            });
            let m2 = find(p2, g2).map_or(f64::NAN, |(m, rr)| {
                g2 = rr;
                m
            });
            let mid = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]), 0.5 * (p1[2] + p2[2])];
            let tries: Vec<f64> = match gc { Some(g) => vec![g], None => vec![0.9, 1.2, 1.6] };
            let mc = tries.iter().find_map(|&g| find_with(mid, g, &hs_common)).map_or(f64::NAN, |(m, rr)| {
                gc = Some(rr);
                m
            });
            let mode = psi4_mode(&sphere, &psi, 2, 0);
            let amp = (mode[0] * mode[0] + mode[1] * mode[1]).sqrt() * r_ext;
            println!("{t:.2}, {amin:.5}, {m1:.5}, {m2:.5}, {mc:.5}, {amp:.4e}, {e:.4e}, {:.0}, {:.4}", start.elapsed().as_secs_f64(), p1[2]);
            if !f.raw().iter().all(|v| v.is_finite()) {
                println!("# non-finite state");
                std::process::exit(1);
            }
        }
        if s < steps {
            r.step(dt, &params, 0.1);
            // moving punctures: dx/dt = −β
            p1 = r.track(p1, dt);
            p2 = r.track(p2, dt);
        }
    }
}
