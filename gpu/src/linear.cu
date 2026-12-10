// The linear code on the GPU: Maxwell + linearized gravity in Lorenz gauge
// (solver::linear::linear_rhs, Sommerfeld/NewRad band) and the map of its
// metric to Z4c variables (phase_c::run_linear_until's to_adm followed by
// Z4cGrid::fill_from_adm), so that the Weyl and sphere kernels of z4c.cu can
// be applied. Compiled together with z4c.cu (shares coord, d1_axis,
// somm_newrad, det6, inverse6, sym6 and the Z4c field indices). Same
// operation order as the CPU; field-major layout u[f * npts + p].

#define LIN_NF 26
#define L_E 0
#define L_B 3
#define L_H 6
#define L_P 16

// solver::linear::sym_index
__device__ __forceinline__ int sym10(int mu, int nu) {
    int a = mu <= nu ? mu : nu, b = mu <= nu ? nu : mu;
    if (a == 0) return b;         // 00 01 02 03 → 0..3
    if (a == 1) return 3 + b;     // 11 12 13 → 4..6
    if (a == 2) return 5 + b;     // 22 23 → 7, 8
    return 9;                     // 33
}

// em_stress_energy
__device__ void em_t(const double* e, const double* b, double* t) {
    double e2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
    double b2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
    double s[3] = {e[1] * b[2] - e[2] * b[1], e[2] * b[0] - e[0] * b[2], e[0] * b[1] - e[1] * b[0]};
    t[sym10(0, 0)] = (e2 + b2) / (8.0 * PI_D);
    for (int i = 0; i < 3; i++) {
        t[sym10(0, i + 1)] = -s[i] / (4.0 * PI_D);
        for (int j = i; j < 3; j++) {
            double delta = i == j ? 0.5 * (e2 + b2) : 0.0;
            t[sym10(i + 1, j + 1)] = (-e[i] * e[j] - b[i] * b[j] + delta) / (4.0 * PI_D);
        }
    }
}

// interior points [band, n - band)³ (linear_rhs, Sommerfeld mode, no current)
// u holds x-planes [x0, x0 + nxl) (the whole grid: 0, n); (ix, iy, iz) global
__device__ void lin_rhs_point(const double* __restrict__ u, int ix, int iy, int iz, int n, int x0, int nxl, double h, double eps_ko,
                              double* row) {
    long npts = (long)nxl * n * n, nn = (long)n * n;
    long p = ((long)(ix - x0) * n + iy) * n + iz;
    long st[3] = {nn, (long)n, 1};
#define U(f, off) u[(long)(f) * npts + p + (off)]
    // LinearGrid::d1: (−f(2) + 8 f(1) − 8 f(−1) + f(−2)) / (12 h)
#define D1(a, f) ((-U(f, 2 * st[a]) + 8.0 * U(f, st[a]) - 8.0 * U(f, -st[a]) + U(f, -2 * st[a])) / (12.0 * h))
    double cb[3] = {D1(1, L_B + 2) - D1(2, L_B + 1), D1(2, L_B + 0) - D1(0, L_B + 2), D1(0, L_B + 1) - D1(1, L_B + 0)};
    double ce[3] = {D1(1, L_E + 2) - D1(2, L_E + 1), D1(2, L_E + 0) - D1(0, L_E + 2), D1(0, L_E + 1) - D1(1, L_E + 0)};
    for (int i = 0; i < 3; i++) {
        row[L_E + i] = cb[i] - 4.0 * PI_D * 0.0;
        row[L_B + i] = -ce[i];
    }
    double e[3] = {U(L_E, 0), U(L_E + 1, 0), U(L_E + 2, 0)};
    double b[3] = {U(L_B, 0), U(L_B + 1, 0), U(L_B + 2, 0)};
    double src[10];
    em_t(e, b, src);
    for (int a = 0; a < 10; a++) {
        row[L_H + a] = U(L_P + a, 0);
        int f = L_H + a;
        double u0 = U(f, 0), s = 0.0;
        for (int ax = 0; ax < 3; ax++)
            s += -U(f, 2 * st[ax]) + 16.0 * U(f, st[ax]) - 30.0 * u0 + 16.0 * U(f, -st[ax]) - U(f, -2 * st[ax]);
        row[L_P + a] = s / (12.0 * h * h) + 16.0 * PI_D * src[a];
    }
    if (eps_ko != 0.0) {
        for (int f = 0; f < LIN_NF; f++) {
            double s = 0.0;
            for (int ax = 0; ax < 3; ax++)
                s += U(f, 3 * st[ax]) - 6.0 * U(f, 2 * st[ax]) + 15.0 * U(f, st[ax]) - 20.0 * U(f, 0) + 15.0 * U(f, -st[ax]) -
                     6.0 * U(f, -2 * st[ax]) + U(f, -3 * st[ax]);
            row[f] += eps_ko / (64.0 * h) * s;
        }
    }
#undef D1
#undef U
}

extern "C" __global__ void lin_rhs_interior(const double* __restrict__ u, double* __restrict__ r, int n, int band,
                                            double h, double eps_ko) {
    int m = n - 2 * band;
    long q = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (long)m * m * m) return;
    int iz = band + q % m, iy = band + (q / m) % m, ix = band + q / ((long)m * m);
    long npts = (long)n * n * n;
    long p = ((long)ix * n + iy) * n + iz;
    double row[LIN_NF];
    lin_rhs_point(u, ix, iy, iz, n, 0, n, h, eps_ko, row);
    for (int f = 0; f < LIN_NF; f++) r[(long)f * npts + p] = row[f];
}

// band points: Sommerfeld (asymptotic 0, speed 1) for every field; newrad
// adds w[p]·(interior rhs − Sommerfeld) at the clamped interior point
extern "C" __global__ void lin_rhs_band(const double* __restrict__ u, double* __restrict__ r, const double* __restrict__ w,
                                        int n, int band, double h, int newrad) {
    long npts = (long)n * n * n;
    long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npts) return;
    int iz = p % n, iy = (p / n) % n, ix = p / ((long)n * n);
    bool edge = ix < band || ix >= n - band || iy < band || iy >= n - band || iz < band || iz >= n - band;
    if (!edge) return;
    if (!newrad) {
        double x = coord(ix, n, h), y = coord(iy, n, h), z = coord(iz, n, h);
        double rr = sqrt(x * x + y * y + z * z);
        double nx = x / rr, ny = y / rr, nz = z / rr;
        for (int f = 0; f < LIN_NF; f++) {
            long fo = (long)f * npts;
            double g[3];
            grad_axis(u, fo, ix, iy, iz, n, 0, h, g);
            double radial = nx * g[0] + ny * g[1] + nz * g[2];
            r[fo + p] = -1.0 * (radial + (u[fo + p] - 0.0) / rr);
        }
        return;
    }
    int hi = n - band - 1;
    int jx = ix < band ? band : (ix > hi ? hi : ix);
    int jy = iy < band ? band : (iy > hi ? hi : iy);
    int jz = iz < band ? band : (iz > hi ? hi : iz);
    long pj = ((long)jx * n + jy) * n + jz;
    for (int f = 0; f < LIN_NF; f++) {
        long fo = (long)f * npts;
        double k = r[fo + pj] - somm_newrad(u, fo, jx, jy, jz, n, 0, h, 0.0, 1.0);
        r[fo + p] = somm_newrad(u, fo, ix, iy, iz, n, 0, h, 0.0, 1.0) + k * w[p];
    }
}

// lowered h_μν = h̄_μν − ½ η_μν h̄ (the closure `lower` of run_linear_until)
__device__ __forceinline__ double lowered(const double* u, long npts, long p, int off, int mu, int nu) {
    double tr = -u[(long)(off + sym10(0, 0)) * npts + p] + u[(long)(off + sym10(1, 1)) * npts + p] +
                u[(long)(off + sym10(2, 2)) * npts + p] + u[(long)(off + sym10(3, 3)) * npts + p];
    double eta = mu != nu ? 0.0 : (mu == 0 ? -1.0 : 1.0);
    return u[(long)(off + sym10(mu, nu)) * npts + p] - 0.5 * eta * tr;
}

// ∂_i h_0j (4th order, 2nd order one cell from the edge, 0 on the edge)
__device__ double d_h0(const double* u, long npts, int ix, int iy, int iz, int n, int x0, double h, int i, int j) {
    int idx[3] = {ix, iy, iz};
    int c = idx[i];
    long st[3] = {(long)n * n, (long)n, 1};
    long p = ((long)(ix - x0) * n + iy) * n + iz;
#define HAT(s) lowered(u, npts, p + (long)(s) * st[i], L_H, 0, j + 1)
    if (c >= 2 && c + 2 < n) return (-HAT(2) + 8.0 * HAT(1) - 8.0 * HAT(-1) + HAT(-2)) / (12.0 * h);
    if (c >= 1 && c + 1 < n) return (HAT(1) - HAT(-1)) / (2.0 * h);
    return 0.0;
#undef HAT
}

// linear fields → Z4c variables at every point (from_adm), Γ̃ set to zero
// the Z4c image at global point (ix, iy, iz): u holds lin planes from x0 (npl points
// per field, local index pl), z the image with the same layout
// xder = 0: skip the x-derivative of h_0j (planes whose ±2 x-neighbours are not held;
// their K is then wrong and must not be used)
__device__ void lin_to_z4c_point(const double* __restrict__ u, double* __restrict__ z, long npts, long p,
                                 int ix, int iy, int iz, int n, int x0, double h, int xder) {
    const int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
    double gam[6], k[6];
    for (int c = 0; c < 6; c++) {
        int i = ij[c][0], j = ij[c][1];
        double delta = i == j ? 1.0 : 0.0;
        gam[c] = delta + lowered(u, npts, p, L_H, i + 1, j + 1);
        double dij = (i == 0 && !xder) ? 0.0 : d_h0(u, npts, ix, iy, iz, n, x0, h, i, j);
        double dji = (j == 0 && !xder) ? 0.0 : d_h0(u, npts, ix, iy, iz, n, x0, h, j, i);
        k[c] = -0.5 * (lowered(u, npts, p, L_P, i + 1, j + 1) - dij - dji);
    }
    double alpha = 1.0 - 0.5 * lowered(u, npts, p, L_H, 0, 0);
    // solver::z4c::from_adm
    double chi = pow(det6(gam), -1.0 / 3.0);
    double ginv[6];
    inverse6(gam, ginv);
    double ktr = -0.0;
    for (int i = 0; i < 3; i++) {
        double s = -0.0;
        for (int j = 0; j < 3; j++) s += ginv[sym6(i, j)] * k[sym6(i, j)];
        ktr += s;
    }
    z[(long)CHI * npts + p] = chi;
    for (int c = 0; c < 6; c++) {
        z[(long)(GT + c) * npts + p] = chi * gam[c];
        z[(long)(AT + c) * npts + p] = chi * (k[c] - gam[c] * ktr / 3.0);
    }
    z[(long)KHAT * npts + p] = ktr;
    z[(long)THETA * npts + p] = 0.0;
    for (int c = 0; c < 3; c++) {
        z[(long)(GAM + c) * npts + p] = 0.0;
        z[(long)(BETA + c) * npts + p] = 0.0;
    }
    z[(long)ALPHA * npts + p] = alpha;
}

extern "C" __global__ void lin_to_z4c(const double* __restrict__ u, double* __restrict__ z, int n, double h) {
    long npts = (long)n * n * n;
    long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npts) return;
    int iz = p % n, iy = (p / n) % n, ix = p / ((long)n * n);
    lin_to_z4c_point(u, z, npts, p, ix, iy, iz, n, 0, h, 1);
}

// slab: the image of every plane held in u (planes [x0, x0 + nxl)); planes whose
// ±2 neighbours are not held get wrong K, and are only used for their metric
extern "C" __global__ void lin_to_z4c_slab(const double* __restrict__ u, double* __restrict__ z, int x0, int nxl, int n, double h) {
    long nn = (long)n * n, npl = (long)nxl * nn;
    long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npl) return;
    int iz = p % n, iy = (p / n) % n, ix = x0 + (int)(p / nn);
    // d_h0 reads ±2 planes along x (±1 within 2 of the grid faces): only where held
    int lx = ix - x0;
    // (ix < 2 or ix ≥ n − 2: d_h0 reads ±1 at most, and such planes are held only if the buffer reaches the face)
    int xder = (lx >= 2 && lx < nxl - 2) || (ix < 2 && x0 == 0) || (ix >= n - 2 && x0 + nxl == n);
    lin_to_z4c_point(u, z, npl, p, ix, iy, iz, n, x0, h, xder);
}

// inverse conformal metric at every point (6 × npts)
extern "C" __global__ void gt_inverse(const double* __restrict__ z, double* __restrict__ inv, int n) {
    long npts = (long)n * n * n;
    long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npts) return;
    double g[6], o[6];
    for (int c = 0; c < 6; c++) g[c] = z[(long)(GT + c) * npts + p];
    inverse6(g, o);
    for (int c = 0; c < 6; c++) inv[(long)c * npts + p] = o[c];
}

// Γ̃^i = −∂_j γ̃^ij on [2, n − 2)³ (fill_from_adm)
extern "C" __global__ void gamma_tilde(double* __restrict__ z, const double* __restrict__ inv, int n, double h) {
    int m = n - 4;
    long q = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (long)m * m * m) return;
    int iz = 2 + q % m, iy = 2 + (q / m) % m, ix = 2 + q / ((long)m * m);
    long npts = (long)n * n * n;
    long p = ((long)ix * n + iy) * n + iz;
    long st[3] = {(long)n * n, (long)n, 1};
    for (int i = 0; i < 3; i++) {
        double g = 0.0;
        for (int j = 0; j < 3; j++) {
            long o = (long)sym6(i, j) * npts + p;
#define IAT(k) inv[o + (long)(k) * st[j]]
            g -= (-IAT(2) + 8.0 * IAT(1) - 8.0 * IAT(-1) + IAT(-2)) / (12.0 * h);
#undef IAT
        }
        z[(long)(GAM + i) * npts + p] = g;
    }
}

// the linear rhs (interior or band) at global point (ix, iy, iz); u holds planes from x0
__device__ void lin_lsrk_point(const double* __restrict__ u, int x0, int nxl, const double* __restrict__ w,
                               int ix, int iy, int iz, long gp, int n, int band, double h, double eps_ko, int newrad, double* rv) {
    long npts = (long)nxl * n * n;
    long p = ((long)(ix - x0) * n + iy) * n + iz;
    bool edge = ix < band || ix >= n - band || iy < band || iy >= n - band || iz < band || iz >= n - band;
    if (!edge) {
        lin_rhs_point(u, ix, iy, iz, n, x0, nxl, h, eps_ko, rv);
    } else if (!newrad) {
        double x = coord(ix, n, h), y = coord(iy, n, h), z = coord(iz, n, h);
        double rr = sqrt(x * x + y * y + z * z);
        double nx = x / rr, ny = y / rr, nz = z / rr;
        for (int f = 0; f < LIN_NF; f++) {
            long fo = (long)f * npts;
            double g[3];
            grad_axis(u, fo, ix, iy, iz, n, x0, h, g);
            double radial = nx * g[0] + ny * g[1] + nz * g[2];
            rv[f] = -1.0 * (radial + (u[fo + p] - 0.0) / rr);
        }
    } else {
        int hi = n - band - 1;
        int jx = ix < band ? band : (ix > hi ? hi : ix);
        int jy = iy < band ? band : (iy > hi ? hi : iy);
        int jz = iz < band ? band : (iz > hi ? hi : iz);
        double ri[LIN_NF];
        lin_rhs_point(u, jx, jy, jz, n, x0, nxl, h, eps_ko, ri);
        for (int f = 0; f < LIN_NF; f++) {
            long fo = (long)f * npts;
            double k = ri[f] - somm_newrad(u, fo, jx, jy, jz, n, x0, h, 0.0, 1.0);
            rv[f] = somm_newrad(u, fo, ix, iy, iz, n, x0, h, 0.0, 1.0) + k * w[gp];
        }
    }
}

// low-storage RK stage for the linear code (as z4c_lsrk_stage)
extern "C" __global__ void lin_lsrk_stage(const double* __restrict__ u, double* __restrict__ du,
                                          const double* __restrict__ w, int n, int band, double h, double eps_ko,
                                          int newrad, double a, double dt) {
    long npts = (long)n * n * n;
    long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npts) return;
    int iz = p % n, iy = (p / n) % n, ix = p / ((long)n * n);
    double rv[LIN_NF];
    lin_lsrk_point(u, 0, n, w, ix, iy, iz, p, n, band, h, eps_ko, newrad, rv);
    for (int f = 0; f < LIN_NF; f++) {
        long q = (long)f * npts + p;
        du[q] = a == 0.0 ? dt * rv[f] : a * du[q] + dt * rv[f];
    }
}

// slab version: u planes from ux0 (unx held), du the slab's planes [dx0, dx0 + dnx)
extern "C" __global__ void lin_lsrk_stage_slab(const double* __restrict__ u, int ux0, int unx,
                                               double* __restrict__ du, int dx0, int dnx,
                                               const double* __restrict__ w, int n, int band, double h, double eps_ko,
                                               int newrad, double a, double dt) {
    long nn = (long)n * n, npd = (long)dnx * nn;
    long pd = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (pd >= npd) return;
    int iz = pd % n, iy = (pd / n) % n, ix = dx0 + (int)(pd / nn);
    long gp = ((long)ix * n + iy) * n + iz;
    double rv[LIN_NF];
    lin_lsrk_point(u, ux0, unx, w, ix, iy, iz, gp, n, band, h, eps_ko, newrad, rv);
    for (int f = 0; f < LIN_NF; f++) {
        long q = (long)f * npd + pd;
        du[q] = a == 0.0 ? dt * rv[f] : a * du[q] + dt * rv[f];
    }
}

// Γ̃^i = −∂_j γ̃^ij at local point p of z (npl points per field), with the inverse
// recomputed at each stencil point (no stored inverse; same values as gamma_tilde)
__device__ void gamma_tilde_point(double* __restrict__ z, long npts, long p, const long* st, double h) {
    double gam[3];
    for (int i = 0; i < 3; i++) {
        double g = 0.0;
        for (int j = 0; j < 3; j++) {
            double v[5];
            for (int k = -2; k <= 2; k++) {
                if (k == 0) continue;
                long pk = p + (long)k * st[j];
                double gt[6], o[6];
                for (int c = 0; c < 6; c++) gt[c] = z[(long)(GT + c) * npts + pk];
                inverse6(gt, o);
                v[k + 2] = o[sym6(i, j)];
            }
            g -= (-v[4] + 8.0 * v[3] - 8.0 * v[1] + v[0]) / (12.0 * h);
        }
        gam[i] = g;
    }
    // written after all reads of this point's neighbours' GT (GAM is a separate field)
    for (int i = 0; i < 3; i++) z[(long)(GAM + i) * npts + p] = gam[i];
}

extern "C" __global__ void gamma_tilde_direct(double* __restrict__ z, int n, double h) {
    int m = n - 4;
    long q = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (long)m * m * m) return;
    int iz = 2 + q % m, iy = 2 + (q / m) % m, ix = 2 + q / ((long)m * m);
    long npts = (long)n * n * n;
    long p = ((long)ix * n + iy) * n + iz;
    long st[3] = {(long)n * n, (long)n, 1};
    gamma_tilde_point(z, npts, p, st, h);
}

// slab: Γ̃ on global planes [gx0, gx1) ∩ [2, n − 2), iy, iz in [2, n − 2); z holds planes from x0
extern "C" __global__ void gamma_tilde_slab(double* __restrict__ z, int x0, int nxl, int gx0, int gx1, int n, double h) {
    int lo = gx0 < 2 ? 2 : gx0, hi = gx1 > n - 2 ? n - 2 : gx1;
    int m = n - 4, mx = hi - lo;
    long q = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (mx <= 0 || q >= (long)mx * m * m) return;
    int iz = 2 + q % m, iy = 2 + (q / m) % m, ix = lo + q / ((long)m * m);
    long nn = (long)n * n, npl = (long)nxl * nn;
    long p = ((long)(ix - x0) * n + iy) * n + iz;
    long st[3] = {nn, (long)n, 1};
    gamma_tilde_point(z, npl, p, st, h);
}
