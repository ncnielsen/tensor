// Fixed and moving mesh refinement on the GPU (release 0.5): the operations of
// solver::refinement::Refined, line by line, so that every level equals the processor's bit for bit.
// States are field-major (field f of point p at f·npts + p), points p = (ix·n + iy)·n + iz.

// out = y0 + c·k (an RK4 stage: `y + c * k`)
extern "C" __global__ void rf_set(double* __restrict__ out, const double* __restrict__ y0, const double* __restrict__ k,
                                  double c, long len) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    out[i] = y0[i] + c * k[i];
}

// acc = acc + c·k (the sum k1 + 2k2 + 2k3 + k4, built left to right)
extern "C" __global__ void rf_acc_add(double* __restrict__ acc, const double* __restrict__ k, double c, long len) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    acc[i] = acc[i] + c * k[i];
}

// acc = k1 + 2·k2 is built as acc = k1 (a copy), then rf_acc_add; k4 is added with c = 1.0 (1.0·k = k exactly).

// The 4×4×4 Lagrange sum of sphere::interpolate: sum over a of wx[a]·(sum over b of wy[b]·(sum over c of
// wz[c]·state)), each sum from +0.0.
__device__ __forceinline__ double rf_interp(const double* __restrict__ s, long fo, int np, int bx, const double* wx,
                                            int by, const double* wy, int bz, const double* wz) {
    double sum = 0.0;
    for (int a = 0; a < 4; a++) {
        double sy = 0.0;
        for (int b = 0; b < 4; b++) {
            long row = ((long)(bx + a) * np + by + b) * np + bz;
            double sz = 0.0;
            for (int c = 0; c < 4; c++) sz += wz[c] * s[fo + row + c];
            sy += wy[b] * sz;
        }
        sum += wx[a] * sy;
    }
    return sum;
}

// Refined::fill_band: every band point of the child (within `band` of its faces), every field, from the
// parent at the time weights (w_older, w_old, w_new). Per axis a and child index i the stencil base
// base[a·nc + i] and weights wt[(a·nc + i)·4 ..] come from the host (sphere::axis_stencil itself).
extern "C" __global__ void rf_fill_band(double* __restrict__ child, int nc, int nf, int band,
                                        const double* __restrict__ old, const double* __restrict__ nw,
                                        const double* __restrict__ older, int has_older, int np,
                                        double w_older, double w_old, double w_new,
                                        const int* __restrict__ base, const double* __restrict__ wt) {
    long npc = (long)nc * nc * nc;
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= npc * nf) return;
    int f = t / npc;
    long p = t % npc;
    int iz = p % nc, iy = (p / nc) % nc, ix = p / ((long)nc * nc);
    bool edge = ix < band || iy < band || iz < band || ix >= nc - band || iy >= nc - band || iz >= nc - band;
    if (!edge) return;
    long npp = (long)np * np * np;
    long fo = (long)f * npp;
    int bx = base[ix], by = base[nc + iy], bz = base[2 * nc + iz];
    const double* wx = wt + (long)ix * 4;
    const double* wy = wt + (long)(nc + iy) * 4;
    const double* wz = wt + (long)(2 * nc + iz) * 4;
    double v = w_old * rf_interp(old, fo, np, bx, wx, by, wy, bz, wz) + w_new * rf_interp(nw, fo, np, bx, wx, by, wy, bz, wz);
    if (has_older) v += w_older * rf_interp(older, fo, np, bx, wx, by, wy, bz, wz);
    child[(long)f * npc + p] = v;
}

// Refined::restrict: the child's values at even indices lo ≤ c < nc − lo copied to the coincident parent
// points (parent index off[a] + c/2).
extern "C" __global__ void rf_restrict(double* __restrict__ parent, const double* __restrict__ child, int np, int nc, int nf,
                                       int offx, int offy, int offz, int lo) {
    int m = (nc - 2 * lo + 1) / 2; // number of even indices in [lo, nc − lo)
    long cnt = (long)m * m * m;
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= cnt * nf) return;
    int f = t / cnt;
    long q = t % cnt;
    int kz = q % m, ky = (q / m) % m, kx = q / ((long)m * m);
    int cx = lo + 2 * kx, cy = lo + 2 * ky, cz = lo + 2 * kz;
    long pc = ((long)cx * nc + cy) * nc + cz;
    long pp = ((long)(offx + cx / 2) * np + offy + cy / 2) * np + offz + cz / 2;
    parent[(long)f * np * np * np + pp] = child[(long)f * nc * nc * nc + pc];
}
