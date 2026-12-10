//! Diagnostic: the Z4c right-hand side at t = 0 of the Phase C initial data
//! along a line from the centre to the outer face, through the Sommerfeld
//! band. A boundary condition inconsistent with the interior evolution shows
//! as a jump between the last interior points and the band.
//! Usage: phase_c_bandcheck [h] [half] [amplitude]
use numerical_relativity_pump::phase_c::{initial_grid, PhaseCConfig};

fn main() {
    let a: Vec<f64> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let mut cfg = PhaseCConfig::baseline(*a.get(2).unwrap_or(&0.042426));
    cfg.h = *a.first().unwrap_or(&0.3);
    cfg.half = *a.get(1).unwrap_or(&11.0);
    let (g, _, _) = initial_grid(&cfg);
    let rhs = g.rhs_at_t0(&cfg.params);
    let n = g.n();
    let st = g.raw().len() / (n * n * n);
    let names = ["chi", "gxx", "gxy", "gxz", "gyy", "gyz", "gzz", "Khat", "Axx", "Axy", "Axz", "Ayy", "Ayz", "Azz", "Theta", "Gx", "Gy", "Gz", "alpha", "bx", "by", "bz", "Bx", "By", "Bz"];
    let c = n / 2;
    // a line along x at y = z = 0 and a diagonal-ish line at y = x/2
    for (label, line) in [("x axis", (c..n).map(|i| (i, c, c)).collect::<Vec<_>>()), ("y = x/2", (c..n).map(|i| (i, c + (i - c) / 2, c)).collect())] {
        println!("== {label}: field value of the rhs at the last 8 points (x = {:?})", line[line.len() - 8..].iter().map(|p| format!("{:.2}", g.coord(p.0))).collect::<Vec<_>>());
        for f in 0..st.min(names.len()) {
            let vals: Vec<String> = line[line.len() - 8..].iter().map(|&(ix, iy, iz)| format!("{:+.2e}", rhs[g.index(ix, iy, iz) + f])).collect();
            println!("{:6} {}", names[f], vals.join(" "));
        }
    }
}
