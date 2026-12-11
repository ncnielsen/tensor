//! Spectral (discrete Fourier) tools on the n³ grid.
//!
//! Used to build *exactly one-way* electromagnetic initial data: given the
//! complex, positive-frequency electric field E_c(x) (divergence-free), the
//! magnetic field of the solution in which every Fourier mode travels along
//! its own wave vector q is
//! ```text
//!   B̂_c(q) = q̂ × Ê_c(q),
//! ```
//! i.e. B_c = −i (−∇²)^{−1/2} ∇ × E_c, which satisfies ∂_t E = ∇ × B exactly
//! for E_c(t) = e^{−i(−∇²)^{1/2} t} E_c(0). Physical fields are E = Re E_c,
//! B = Re B_c. The DFT treats the box as periodic, so the fields must be
//! negligible at the box edges.
//!
//! The DFT is a direct O(n) sum per output point along each axis (O(n⁴)
//! total), which is fast enough for initial data on grids up to ~150³ and
//! works for any n.

use numerical_relativity::pmath::Portable;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Complex number (re, im).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct C {
    pub re: f64,
    pub im: f64,
}

impl C {
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    pub fn mul(self, o: C) -> C {
        C::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline]
    pub fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    pub fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    pub fn scale(self, s: f64) -> C {
        C::new(self.re * s, self.im * s)
    }
    #[inline]
    pub fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// In-place 1D DFT along `axis` of an n³ array (row-major ix, iy, iz).
/// `sign` = −1 forward (e^{−2πi jk/n}), +1 inverse (unnormalised).
fn dft_axis(data: &mut [C], n: usize, axis: usize, sign: f64) {
    let tw: Vec<C> = (0..n)
        .map(|m| {
            let a = sign * 2.0 * PI * m as f64 / n as f64;
            C::new(a.pcos(), a.psin())
        })
        .collect();
    let stride = match axis {
        0 => n * n,
        1 => n,
        _ => 1,
    };
    // Enumerate the n² lines along `axis` by their base offset.
    let bases: Vec<usize> = (0..n * n)
        .map(|l| {
            let (a, b) = (l / n, l % n);
            match axis {
                0 => a * n + b,
                1 => a * n * n + b,
                _ => (a * n + b) * n,
            }
        })
        .collect();
    let lines: Vec<Vec<C>> = bases
        .par_iter()
        .map(|&base| {
            let input: Vec<C> = (0..n).map(|j| data[base + j * stride]).collect();
            (0..n)
                .map(|k| {
                    let mut s = C::default();
                    for (j, v) in input.iter().enumerate() {
                        s = s.add(v.mul(tw[(j * k) % n]));
                    }
                    s
                })
                .collect()
        })
        .collect();
    for (base, line) in bases.iter().zip(lines) {
        for (j, v) in line.into_iter().enumerate() {
            data[base + j * stride] = v;
        }
    }
}

/// 3D DFT (forward if `inverse` is false; inverse includes the 1/n³ factor).
pub fn dft3(data: &mut [C], n: usize, inverse: bool) {
    assert_eq!(data.len(), n * n * n);
    let sign = if inverse { 1.0 } else { -1.0 };
    for axis in 0..3 {
        dft_axis(data, n, axis, sign);
    }
    if inverse {
        let s = 1.0 / (n * n * n) as f64;
        data.par_iter_mut().for_each(|v| *v = v.scale(s));
    }
}

/// Angular wavenumber of DFT index m on n points with spacing h.
pub fn wavenumber(m: usize, n: usize, h: f64) -> f64 {
    let mm = if m <= n / 2 { m as f64 } else { m as f64 - n as f64 };
    2.0 * PI * mm / (n as f64 * h)
}

/// One-way magnetic field: B_c = IDFT[ q̂ × `DFT[E_c]` ] for the three complex
/// components of E_c on an n³ grid of spacing h. Returns B_c.
pub fn one_way_magnetic_field(e_c: &[Vec<C>; 3], n: usize, h: f64) -> [Vec<C>; 3] {
    let mut eh = e_c.clone();
    for comp in eh.iter_mut() {
        dft3(comp, n, false);
    }
    let mut bh = [vec![C::default(); n * n * n], vec![C::default(); n * n * n], vec![C::default(); n * n * n]];
    for p in 0..n * n * n {
        let (ix, iy, iz) = (p / (n * n), (p / n) % n, p % n);
        let q = [wavenumber(ix, n, h), wavenumber(iy, n, h), wavenumber(iz, n, h)];
        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        if qn == 0.0 {
            continue;
        }
        let u = [q[0] / qn, q[1] / qn, q[2] / qn];
        let e = [eh[0][p], eh[1][p], eh[2][p]];
        bh[0][p] = e[2].scale(u[1]).sub(e[1].scale(u[2]));
        bh[1][p] = e[0].scale(u[2]).sub(e[2].scale(u[0]));
        bh[2][p] = e[1].scale(u[0]).sub(e[0].scale(u[1]));
    }
    for comp in bh.iter_mut() {
        dft3(comp, n, true);
    }
    bh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dft_round_trip_and_single_mode() {
        let n = 9;
        let mut d: Vec<C> = (0..n * n * n).map(|p| C::new((p as f64 * 0.37).sin(), (p as f64 * 0.11).cos())).collect();
        let orig = d.clone();
        dft3(&mut d, n, false);
        dft3(&mut d, n, true);
        for (a, b) in d.iter().zip(&orig) {
            assert!(a.sub(*b).norm2().sqrt() < 1e-12);
        }
        // e^{2πi·2·ix/n} transforms to n³ at index (2, 0, 0).
        let mut m: Vec<C> = (0..n * n * n)
            .map(|p| {
                let ix = p / (n * n);
                let a = 2.0 * PI * 2.0 * ix as f64 / n as f64;
                C::new(a.cos(), a.sin())
            })
            .collect();
        dft3(&mut m, n, false);
        let peak = 2 * n * n;
        assert!((m[peak].re - (n * n * n) as f64).abs() < 1e-9);
        let rest: f64 = m.iter().enumerate().filter(|(p, _)| *p != peak).map(|(_, v)| v.norm2()).sum();
        assert!(rest.sqrt() < 1e-9);
    }
}
