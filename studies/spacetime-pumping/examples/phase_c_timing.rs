//! Timing of the parts of one Phase C step (development aid).
use numerical_relativity_pump::phase_c::{initial_grid, PhaseCConfig};
use std::time::Instant;

fn main() {
    // Optional argument: grid spacing (default 0.2, the coarse Phase C grid).
    let mut cfg = PhaseCConfig::baseline(0.042426);
    cfg.h = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(0.2);
    let t0 = Instant::now();
    let (mut g, m, it) = initial_grid(&cfg);
    println!("n = {}, CTT {:.1} s ({it} iterations, M = {m:.4e})", g.n(), t0.elapsed().as_secs_f64());
    let dt = 0.25 * g.h();
    let t = Instant::now();
    g.step_rk4(dt, &cfg.params, cfg.eps_ko);
    println!("rk4 step {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    g.step_rk4(dt, &cfg.params, cfg.eps_ko);
    println!("rk4 step {:.2} s (second, shift now nonzero)", t.elapsed().as_secs_f64());
    // the pointwise Z4c algebra alone, once per point
    {
        use numerical_relativity::z4c::{z4c_rhs, Z4cDerivs, Z4cMatter, Z4C_FIELDS};
        let npts = g.n().pow(3);
        let mut u = [0.0; Z4C_FIELDS];
        u[0] = 1.0;
        u[1] = 1.0;
        u[4] = 1.0;
        u[6] = 1.0;
        u[18] = 1.0;
        let mut d = Z4cDerivs::default();
        d.dchi[0] = 1e-3;
        let t = Instant::now();
        let mut acc = 0.0;
        for p in 0..npts {
            u[7] = p as f64 * 1e-9;
            let r = z4c_rhs(&u, &d, &[0.0; Z4C_FIELDS], &Z4cMatter::default(), &cfg.params);
            acc += r[7];
        }
        println!("pointwise z4c_rhs × {npts}: {:.2} s ({acc:.3e})", t.elapsed().as_secs_f64());
    }
    let sum: f64 = g.raw().iter().map(|v| v.abs()).sum();
    println!("checksum {sum:.17e}");
    let t = Instant::now();
    let w = g.weyl_fields();
    println!("weyl_fields {:.2} s ({} values)", t.elapsed().as_secs_f64(), w.len());
    let t = Instant::now();
    let _ = g.adm_mass(cfg.adm_radius, cfg.n_theta);
    println!("adm_mass {:.2} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let _ = g.adm_angular_momentum_z(cfg.adm_radius, cfg.n_theta);
    println!("adm_jz {:.2} s", t.elapsed().as_secs_f64());
}
