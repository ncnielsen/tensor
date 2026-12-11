//! Single-pulse focus test (review A1, 10 Dec 2026).
//!
//! The pump places every packet at t = 0 with its Gaussian waist at its starting
//! point, set back along its path by its firing time t_n. Question: how wide is a
//! packet when it reaches its emitter (path t_n) and the centre (path t_n + 2.83)?
//!
//! One packet of the production shape (λ = 1.5, σ = 0.8, linear polarisation),
//! moving along +x, is propagated exactly in vacuum: each Fourier mode of the
//! complex (positive-frequency) field E_c is multiplied by e^{−i|q|t}. No grid
//! evolution, so no discretisation error. Measured on |E_c|²: the centroid along x,
//! the transverse RMS radius √⟨y² + z²⟩, and the peak intensity, each against the
//! Gaussian-beam prediction σ√(1 + (z/z_R)²)/√2 with z_R = kσ²/2.
//!
//! Run: cargo run --release -p simulation --example single_pulse_focus
use numerical_relativity_pump::pump::{Polarisation, WavePacket};
use numerical_relativity_pump::spectral::{dft3, C};
use std::f64::consts::PI;

fn wavenumber(m: usize, n: usize, h: f64) -> f64 {
    let mm = if m <= n / 2 { m as f64 } else { m as f64 - n as f64 };
    2.0 * PI * mm / (n as f64 * h)
}

fn main() {
    let (lambda, sigma) = (1.5, 0.8);
    let (n, h) = (128usize, 0.25);
    let coord = |i: usize| (i as f64 - (n as f64 - 1.0) / 2.0) * h;
    let x0 = -8.0;
    let packet = WavePacket::new([x0, 0.0, 0.0], [1.0, 0.0, 0.0], lambda, sigma, 1.0, Polarisation::Linear);
    let npts = n * n * n;
    let mut ec = [vec![C::default(); npts], vec![C::default(); npts], vec![C::default(); npts]];
    for p in 0..npts {
        let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
        let e = packet.complex_e([coord(ix), coord(iy), coord(iz)]);
        for c in 0..3 {
            ec[c][p] = e[c];
        }
    }
    for comp in ec.iter_mut() {
        dft3(comp, n, false);
    }
    let k = 2.0 * PI / lambda;
    let zr = k * sigma * sigma / 2.0;
    println!("single packet: λ = {lambda}, σ = {sigma}, kσ = {:.2}, Rayleigh range z_R = {zr:.3}; exact vacuum propagation, n = {n}, h = {h}", k * sigma);
    println!("{:>6} {:>9} {:>11} {:>11} {:>9} {:>13} {:>11}", "path", "centroid", "rms radius", "beam pred.", "ratio", "peak |E|²/t=0", "beam pred.");
    let mut peak0 = 0.0;
    // paths: 0, baseline first/last packet at the centre, K = 3 at 0.5 and 0.75, K = 6 at 0.5
    for &t in &[0.0, 2.83, 5.1, 8.3, 11.1, 14.3] {
        let mut f = ec.clone();
        for p in 0..npts {
            let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
            let q = [wavenumber(ix, n, h), wavenumber(iy, n, h), wavenumber(iz, n, h)];
            let w = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
            let ph = C::new((w * t).cos(), -(w * t).sin());
            for comp in f.iter_mut() {
                comp[p] = comp[p].mul(ph);
            }
        }
        for comp in f.iter_mut() {
            dft3(comp, n, true);
        }
        let (mut s, mut sx, mut sr2, mut peak) = (0.0, 0.0, 0.0, 0.0f64);
        for p in 0..npts {
            let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
            let i2 = f[0][p].norm2() + f[1][p].norm2() + f[2][p].norm2();
            let (x, y, z) = (coord(ix), coord(iy), coord(iz));
            s += i2;
            sx += i2 * x;
            sr2 += i2 * (y * y + z * z);
            peak = peak.max(i2);
        }
        if t == 0.0 {
            peak0 = peak;
        }
        let rms = (sr2 / s).sqrt();
        let pred = sigma * (1.0 + (t / zr).powi(2)).sqrt() / 2f64.sqrt();
        println!(
            "{t:>6.2} {:>9.3} {rms:>11.3} {pred:>11.3} {:>9.3} {:>13.4} {:>11.4}",
            sx / s - x0,
            rms / pred,
            peak / peak0,
            1.0 / (1.0 + (t / zr).powi(2))
        );
    }
}
