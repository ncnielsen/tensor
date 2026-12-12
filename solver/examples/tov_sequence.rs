//! The equilibrium sequence of polytropic TOV stars: gravitational mass, rest mass and radii against the
//! central density, the maximum mass (the onset of the radial instability), and the stable star with the
//! same rest mass as a given unstable one (the target of the "migration test").
//!
//!     cargo run --release -p numerical-relativity --example tov_sequence -- [K] [Gamma] [rho_c of the unstable star]
use numerical_relativity::fluid3d::Tov;

fn main() {
    let a: Vec<f64> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let (k, gamma, rho_u) = (a.first().copied().unwrap_or(100.0), a.get(1).copied().unwrap_or(2.0), a.get(2).copied().unwrap_or(7.993e-3));
    println!("# K = {k}, Gamma = {gamma}");
    println!("# rho_c, M, M_rest, R_areal, R_isotropic");
    let mut best = (0.0, 0.0);
    let mut rho = 2e-4;
    while rho < 2e-2 {
        let t = Tov::solve(k, gamma, rho);
        println!("{rho:.4e}, {:.5}, {:.5}, {:.4}, {:.4}", t.mass, t.rest_mass, t.radius, t.radius_isotropic);
        if t.mass > best.1 {
            best = (rho, t.mass);
        }
        rho *= 1.1;
    }
    // refine the maximum by golden-section search
    let (mut lo, mut hi) = (best.0 / 1.1, best.0 * 1.1);
    for _ in 0..60 {
        let (m1, m2) = (lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo));
        if Tov::solve(k, gamma, m1).mass > Tov::solve(k, gamma, m2).mass { hi = m2 } else { lo = m1 }
    }
    let rho_max = 0.5 * (lo + hi);
    let tm = Tov::solve(k, gamma, rho_max);
    println!("# maximum mass: rho_c = {rho_max:.5e}, M = {:.5}, M_rest = {:.5}", tm.mass, tm.rest_mass);
    let tu = Tov::solve(k, gamma, rho_u);
    println!("# unstable star: rho_c = {rho_u:.4e}, M = {:.5}, M_rest = {:.5}, R = {:.4} (isotropic {:.4})", tu.mass, tu.rest_mass, tu.radius, tu.radius_isotropic);
    // the stable star (rho_c below the maximum) with the same rest mass: bisection
    let (mut lo, mut hi) = (1e-5, rho_max);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if Tov::solve(k, gamma, mid).rest_mass < tu.rest_mass { lo = mid } else { hi = mid }
    }
    let ts = Tov::solve(k, gamma, 0.5 * (lo + hi));
    println!("# stable star of the same rest mass: rho_c = {:.5e}, M = {:.5}, R = {:.4} (isotropic {:.4}); binding energy released {:.5}",
        0.5 * (lo + hi), ts.mass, ts.radius, ts.radius_isotropic, tu.mass - ts.mass);
}
