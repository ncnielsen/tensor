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
    let p1 = staggered([0.0, 0.0, 0.5 * sep], hf);
    let p2 = staggered([0.0, 0.0, -0.5 * sep], hf);
    let mut r = Refined::new(levels);
    r.fill_from_adm(brill_lindquist(vec![Puncture { mass: 0.5, position: p1 }, Puncture { mass: 0.5, position: p2 }], InitialLapse::PreCollapsed));
    let params = Z4cParams::default();
    let dt = 0.25 * h0;
    let steps = (t_end / dt).round() as usize;
    let out_every = ((every / dt).round() as usize).max(1);
    let sphere = SphereQuadrature::new(r_ext, 12);
    let mut flux = Psi4Flux::new(sphere.clone());
    let hs = HorizonSettings { l_max: 6, n_theta: 12, tol: 1e-7, ..Default::default() };
    println!("# head-on BL, m = 0.5 + 0.5, separation {sep}; {nl} levels of {n}^3, h = {h0} .. {hf}; extraction R = {r_ext}");
    println!("# t, alpha_min, M_irr(1), M_irr(2), M_irr(common), |psi4_20|*R, E_rad, wall s");
    let start = std::time::Instant::now();
    let (mut g1, mut g2, mut gc) = (0.3, 0.3, 1.5);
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
            let find = |c: [f64; 3], guess: &mut f64| {
                let h = find_horizon(f, c, *guess * 1.3, &hs);
                if let Some(h) = &h {
                    *guess = h.mean_radius;
                }
                h.map_or(f64::NAN, |h| h.irreducible_mass)
            };
            let m1 = find(p1, &mut g1);
            let m2 = find(p2, &mut g2);
            let mc = find([0.0; 3], &mut gc);
            let mode = psi4_mode(&sphere, &psi, 2, 0);
            let amp = (mode[0] * mode[0] + mode[1] * mode[1]).sqrt() * r_ext;
            println!("{t:.2}, {amin:.5}, {m1:.5}, {m2:.5}, {mc:.5}, {amp:.4e}, {e:.4e}, {:.0}", start.elapsed().as_secs_f64());
            if !f.raw().iter().all(|v| v.is_finite()) {
                println!("# non-finite state");
                std::process::exit(1);
            }
        }
        if s < steps {
            r.step(dt, &params, 0.1);
        }
    }
}
