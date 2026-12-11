//! Cross-machine identity of initial data (roadmap 3y-2). Prints one checksum over the bits of
//! initial data that use sin, cos, exp, ln and powf. With the feature `portable-math` the number
//! must be the same on every machine (compare Linux, Windows, other CPUs); without it, it may
//! differ between C libraries. Run:
//!   cargo test --release -p numerical-relativity --features portable-math --test portable_checksum -- --nocapture
use numerical_relativity::fluid3d::Tov;
use numerical_relativity::testbeds::{initial_grid, Testbed};

fn fnv(bits: impl Iterator<Item = u64>) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bits {
        for k in 0..8 {
            h ^= (b >> (8 * k)) & 0xff;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

#[test]
fn initial_data_checksum() {
    let mut parts = Vec::new();
    for t in [Testbed::GaugeWave { amplitude: 0.1 }, Testbed::GowdyExpanding, Testbed::ShiftedGaugeWave { amplitude: 0.1 }] {
        let g = initial_grid(t, 2);
        parts.push(fnv(g.raw().iter().map(|v| v.to_bits())));
    }
    let tov = Tov::solve(100.0, 2.0, 1.28e-3);
    let pts = (0..2000).map(|i| {
        let x = [0.01 * i as f64, 0.003 * i as f64, -0.002 * i as f64];
        let ((g, _, a, _), q) = tov.at(x);
        [g[0].to_bits(), a.to_bits(), q[0].to_bits(), q[4].to_bits()]
    });
    parts.push(fnv(pts.flatten()));
    let all = fnv(parts.iter().copied());
    println!("portable-math {}: initial-data checksum {all:016x} (parts {:x?})", cfg!(feature = "portable-math"), parts);
}
