//! Time per coarse step of a refined hierarchy on the processor and on the GPU, and a check that
//! both agree bit for bit. Two punctures (Brill–Lindquist, separation 2) on nested cubes.
//!
//!     cargo run --release -p numerical-relativity-gpu --example refined_speed -- [n] [levels] [steps] [cpu|gpu|both]
use numerical_relativity::refinement::{nested_cubes, Refined};
use numerical_relativity::z4c::Z4cParams;
use numerical_relativity_gpu::GpuRefined;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (n, nl, steps) = (num(0, 65), num(1, 4), num(2, 4));
    let mode = a.get(3).map(String::as_str).unwrap_or("both");
    let h0 = 16.0 / (n - 1) as f64; // coarse half-width 8
    use numerical_relativity::punctures::{brill_lindquist, staggered, InitialLapse, Puncture};
    // the punctures between grid points of every level
    let hf = h0 / (1u64 << (nl - 1)) as f64;
    let (p1, p2) = (staggered([0.0, 0.0, 1.0], hf), staggered([0.0, 0.0, -1.0], hf));
    let bl = brill_lindquist(vec![Puncture { mass: 0.5, position: p1 }, Puncture { mass: 0.5, position: p2 }], InitialLapse::PreCollapsed);
    let make = || {
        let mut levels = nested_cubes(n, h0, nl);
        levels[0].set_radpower(Some(1.0));
        let mut r = Refined::new(levels);
        r.fill_from_adm(&bl);
        r
    };
    let params = Z4cParams::default();
    let dt = 0.25 * h0;
    let points: usize = (0..nl).map(|_| n * n * n).sum();
    println!("n = {n}, {nl} levels ({:.1} M points), {steps} coarse steps ({} finest steps each)", points as f64 / 1e6, 1 << (nl - 1));
    let mut cpu = make();
    let mut cpu_time = None;
    if mode != "gpu" {
        let t = std::time::Instant::now();
        for _ in 0..steps {
            cpu.step(dt, &params, 0.1);
        }
        let s = t.elapsed().as_secs_f64() / steps as f64;
        println!("processor: {s:.2} s per coarse step ({} threads)", rayon_threads());
        cpu_time = Some(s);
    }
    if mode != "cpu" {
        let mut mirror = make();
        let mut g = GpuRefined::new(&mirror)?;
        g.step(dt, &params, 0.1)?; // warm-up (first launches)
        let mut g = GpuRefined::new(&make())?;
        let t = std::time::Instant::now();
        for _ in 0..steps {
            g.step(dt, &params, 0.1)?;
        }
        g.download_into(&mut mirror)?;
        let s = t.elapsed().as_secs_f64() / steps as f64;
        print!("GPU: {s:.3} s per coarse step");
        if let Some(c) = cpu_time {
            let diff: usize = cpu.levels.iter().zip(&mirror.levels).map(|(a, b)| a.raw().iter().zip(b.raw()).filter(|(x, y)| x.to_bits() != y.to_bits()).count()).sum();
            print!(", {:.0}x the processor; {diff} values differ", c / s);
        }
        println!();
    }
    Ok(())
}

fn rayon_threads() -> String {
    std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| std::thread::available_parallelism().map(|n| n.to_string()).unwrap_or_default())
}
