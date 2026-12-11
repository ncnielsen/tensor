//! Diagnostic: is the early ADM-mass drift in Phase C real or a quadrature
//! artefact? Evolves a cheap nonlinear Phase C grid and prints the ADM mass and
//! J_z on several spheres with several angular resolutions.
//! Usage: phase_c_massdiag [h] [half] [t_end] [amplitude] [frozen shift 0/1] [radpower]
use numerical_relativity_pump::phase_c::{initial_grid, PhaseCConfig};
use numerical_relativity::z4c_grid::{Z_B, Z_E};

fn main() {
    let a: Vec<f64> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let mut cfg = PhaseCConfig::baseline(*a.get(3).unwrap_or(&0.042426));
    cfg.h = *a.first().unwrap_or(&0.3);
    cfg.half = *a.get(1).unwrap_or(&12.0);
    let t_end = *a.get(2).unwrap_or(&6.0);
    if a.get(4) == Some(&1.0) {
        cfg.params.evolve_shift = false;
        println!("shift frozen");
    }
    let (mut g, m_ctt, _) = initial_grid(&cfg);
    // radpower argument: 0 = plain Sommerfeld; default: the config's (4)
    if let Some(&p) = a.get(5) {
        g.set_radpower(if p > 0.0 { Some(p) } else { None });
    }
    let dt = 0.25 * g.h();
    let steps = (t_end / dt).round() as usize;
    println!("n = {}, h = {:.4}, M_CTT = {m_ctt:.6e}", g.n(), g.h());
    let radii = [6.0, 8.0, 9.5];
    let nth = [12, 24, 48];
    for step in 0..=steps {
        if step % 4 == 0 {
            let mut line = format!("t = {:5.2}", step as f64 * dt);
            for &r in &radii {
                for &q in &nth {
                    line += &format!(" M({r},{q}) = {:.5e}", g.adm_mass(r, q));
                }
                line += &format!(" J({r},48) = {:.4e} |", g.adm_angular_momentum_z(r, 48));
            }
            // flat-space EM energy and L_z inside each radius
            let (n, h) = (g.n(), g.h());
            let mut u = [0.0; 3];
            let mut lz = [0.0; 3];
            for ix in 0..n {
                for iy in 0..n {
                    for iz in 0..n {
                        let x = g.point(ix, iy, iz);
                        let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                        let e: Vec<f64> = (0..3).map(|c| g.get(ix, iy, iz, Z_E + c)).collect();
                        let b: Vec<f64> = (0..3).map(|c| g.get(ix, iy, iz, Z_B + c)).collect();
                        let w = (e.iter().map(|v| v * v).sum::<f64>() + b.iter().map(|v| v * v).sum::<f64>()) / (8.0 * std::f64::consts::PI);
                        let s = [e[1] * b[2] - e[2] * b[1], e[2] * b[0] - e[0] * b[2], e[0] * b[1] - e[1] * b[0]];
                        let l = (x[0] * s[1] - x[1] * s[0]) / (4.0 * std::f64::consts::PI);
                        for (k, &rr) in radii.iter().enumerate() {
                            if r < rr {
                                u[k] += w * h * h * h;
                                lz[k] += l * h * h * h;
                            }
                        }
                    }
                }
            }
            for k in 0..3 {
                line += &format!(" U({}) = {:.5e} L({}) = {:.4e}", radii[k], u[k], radii[k], lz[k]);
            }
            println!("{line}");
        }
        if step < steps {
            g.step_rk4(dt, &cfg.params, cfg.eps_ko);
        }
    }
}
