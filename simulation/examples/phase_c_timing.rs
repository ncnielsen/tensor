//! Timing of the parts of one Phase C step (development aid).
use simulation::phase_c::{initial_grid, PhaseCConfig};
use std::time::Instant;

fn main() {
    let mut cfg = PhaseCConfig::baseline(0.042426);
    cfg.h = 0.2;
    let t0 = Instant::now();
    let (mut g, m, it) = initial_grid(&cfg);
    println!("n = {}, CTT {:.1} s ({it} iterations, M = {m:.4e})", g.n(), t0.elapsed().as_secs_f64());
    let dt = 0.25 * g.h();
    let t = Instant::now();
    g.step_rk4(dt, &cfg.params, cfg.eps_ko);
    println!("rk4 step {:.2} s", t.elapsed().as_secs_f64());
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
