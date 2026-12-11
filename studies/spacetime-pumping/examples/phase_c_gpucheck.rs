//! GPU port acceptance on the real Phase C grid: evolve the initial data of a
//! run a few RK4 steps on the CPU and on the GPU and compare the full state
//! bit for bit; time the pieces of a GPU step.
//!
//! Usage: `phase_c_gpucheck [h] [steps]` (default the coarse grid, h = 0.2, 3 steps).

use numerical_relativity_pump::phase_c::{initial_grid, PhaseCConfig};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let h: f64 = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(0.2);
    let steps: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(3);
    let mut cfg = PhaseCConfig::baseline(0.042426);
    cfg.h = h;
    let (mut g, _, _) = initial_grid(&cfg);
    let (n, hh) = (g.n(), g.h());
    let nf = g.raw().len() / (n * n * n);
    let dt = 0.25 * hh;
    let mut gz = numerical_relativity_gpu::GpuZ4c::new(n, hh, nf, g.raw()).expect("GPU");
    gz.set_radpower(cfg.radpower).unwrap();
    println!("n = {n}, h = {hh:.4}, {nf} fields, {} M values", g.raw().len() / 1_000_000);
    let t = Instant::now();
    for _ in 0..steps {
        g.step_rk4(dt, &cfg.params, cfg.eps_ko);
    }
    let cpu_s = t.elapsed().as_secs_f64() / steps as f64;
    gz.step_rk4(dt, &cfg.params, cfg.eps_ko).unwrap();
    gz.synchronize().unwrap();
    let t = Instant::now();
    for _ in 1..steps {
        gz.step_rk4(dt, &cfg.params, cfg.eps_ko).unwrap();
    }
    gz.synchronize().unwrap();
    let gpu_s = t.elapsed().as_secs_f64() / (steps - 1).max(1) as f64;
    let mut out = vec![0.0; g.raw().len()];
    let t = Instant::now();
    gz.download_state(&mut out).unwrap();
    let dl = t.elapsed().as_secs_f64();
    let (mut diff, mut ndiff) = (0.0f64, 0usize);
    for (a, b) in g.raw().iter().zip(&out) {
        diff = diff.max((a - b).abs());
        if a != b {
            ndiff += 1;
        }
    }
    let t = Instant::now();
    let w = g.weyl_fields();
    let weyl = t.elapsed().as_secs_f64();
    println!("after {steps} RK4 steps: max |Δ| = {diff:.2e}, {ndiff} of {} values differ", out.len());
    println!("per step: CPU {cpu_s:.3} s ({} threads), GPU {gpu_s:.3} s; download {dl:.3} s; weyl_fields (CPU) {weyl:.3} s ({} values)", rayon::current_num_threads(), w.len());
    assert_eq!(ndiff, 0, "GPU and CPU states differ");
}
