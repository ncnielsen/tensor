//! The TOV oscillation run of `numerical-relativity`'s example `tov_oscillation` on the GPU: the same
//! star, grid and output (t, ρ_c, α_c, rest mass), equal to the processor's bit for bit. Prints the
//! wall-clock time per step (after setup) to stderr.
//!
//!     cargo run --release -p numerical-relativity-gpu --example tov_oscillation_gpu -- \
//!         [cowling|z4c|ccz4] [n] [h] [t_end] [every]
use numerical_relativity::fluid::GammaLaw;
use numerical_relativity::fluid3d::{Fluid3d, FluidZ4c, Tov};
use numerical_relativity::z4c::{Scheme, Z4cParams, Z_ALPHA, Z4C_FIELDS};
use numerical_relativity::z4c_grid::{Z4cBoundary, Z4cGrid};
use numerical_relativity_gpu::{GpuFluid, GpuFluidZ4c};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("cowling").to_string();
    let num = |i: usize, d: f64| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (n, h, t_end, every) = (num(1, 49.0) as usize, num(2, 0.5), num(3, 1000.0), num(4, 1.0));
    let tov = Tov::solve(100.0, 2.0, 1.28e-3);
    let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
    g.fill_from_adm(|x| tov.at(x).0);
    let eos = GammaLaw { gamma: 2.0 };
    let fluid = Fluid3d::new(eos, &g, 1e-10, |x| tov.at(x).1);
    let c = (n - 1) / 2;
    let pc = (c * n + c) * n + c;
    let dt = 0.25 * h;
    println!("# TOV K=100 Gamma=2 rho_c=1.28e-3 (M = {:.4}, R = {:.3}), {mode} on the GPU, n = {n}, h = {h}, dt = {dt}", tov.mass, tov.radius);
    println!("# t, rho_c, alpha_c, rest_mass");
    let steps = (t_end / dt).round() as usize;
    let out_every = ((every / dt).round() as usize).max(1);
    let report = |t: f64, u: &[[f64; 5]], q: &[[f64; 5]], a: f64| {
        let mass = u.iter().map(|u| u[0]).sum::<f64>() * h.powi(3);
        println!("{t:.4}, {:.12e}, {:.12e}, {:.12e}", q[pc][0], a, mass);
    };
    let mut start = std::time::Instant::now();
    match mode.as_str() {
        "cowling" => {
            let a = g.get(c, c, c, Z_ALPHA);
            let mut f = GpuFluid::new(&fluid, &g)?;
            start = std::time::Instant::now(); // after setup (kernel compilation)
            for s in 0..=steps {
                if s % out_every == 0 {
                    let (u, q) = f.download()?;
                    report(s as f64 * dt, &u, &q, a);
                }
                if s < steps {
                    f.step(dt).map_err(|e| format!("t = {}: {e}", s as f64 * dt))?;
                }
            }
        }
        "z4c" | "ccz4" => {
            let scheme = if mode == "ccz4" { Scheme::Ccz4 } else { Scheme::Z4c };
            let fz = FluidZ4c { grid: g, fluid, params: Z4cParams { scheme, ..Z4cParams::default() }, eps_ko: 0.1 };
            let mut gz = GpuFluidZ4c::new(&fz)?;
            start = std::time::Instant::now(); // after setup (kernel compilation)
            for s in 0..=steps {
                if s % out_every == 0 {
                    let (u, q) = gz.download_fluid()?;
                    let z = gz.download_z4c()?;
                    report(s as f64 * dt, &u, &q, z[pc * Z4C_FIELDS + Z_ALPHA]);
                }
                if s < steps {
                    gz.step(dt).map_err(|e| format!("t = {}: {e}", s as f64 * dt))?;
                }
            }
        }
        other => return Err(format!("mode {other}: cowling, z4c or ccz4")),
    }
    eprintln!("{steps} steps in {:.1} s: {:.2} ms per step", start.elapsed().as_secs_f64(), 1e3 * start.elapsed().as_secs_f64() / steps.max(1) as f64);
    Ok(())
}
