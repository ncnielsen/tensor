// The relativistic perfect fluid on the GPU (release 0.4): the kernels of solver::fluid3d, written
// line by line from the Rust so that every result equals the processor's bit for bit. Rust `.sum()`
// starts at -0.0, an explicit `let mut x = 0.0` at +0.0; f64::min/max are fmin/fmax (a NaN argument
// gives the other one); expressions keep the Rust evaluation order (left to right, no contraction:
// compiled with fmad off / -ffp-contract=off).
//
// Layouts (point p = (ix·n + iy)·n + iz): fluid u and q point-major, 5 per point; the metric 53 per
// point (MG.. offsets below); the Z4c state field-major (field f at f·npts + p), as in z4c.cu.
// The host prepends the Z4c field indices (F_CHI, F_GT, F_KHAT, F_AT, F_THETA, F_ALPHA, F_BETA).

// Every device function is inlined: on AMD a separate call with these per-point arrays can overflow the
// default stack without an error (found on an RX 9070 XT for the Z4c low-storage stage, 12 Dec 2026).
#define MSZ 53
#define MG 0      // γ_ij (6)
#define MGI 6     // γ^ij (6)
#define MSQ 12    // √γ
#define MK 13     // K_ij (6)
#define MAL 19    // α
#define MBE 20    // β^i (3)
#define MDA 23    // ∂_i α (3)
#define MDB 26    // ∂_j β^i at 26 + 3j + i
#define MDG 35    // ∂_a γ_c at 35 + 6a + c

__constant__ int SYMF[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};

__device__ __forceinline__ double fl_det(const double* s) {
    double xx = s[0], xy = s[1], xz = s[2], yy = s[3], yz = s[4], zz = s[5];
    return xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
}

__device__ __forceinline__ void fl_inverse(const double* s, double* o) {
    double xx = s[0], xy = s[1], xz = s[2], yy = s[3], yz = s[4], zz = s[5];
    double d = fl_det(s);
    o[0] = (yy * zz - yz * yz) / d;
    o[1] = (xz * yz - xy * zz) / d;
    o[2] = (xy * yz - xz * yy) / d;
    o[3] = (xx * zz - xz * xz) / d;
    o[4] = (xy * xz - xx * yz) / d;
    o[5] = (xx * yy - xy * xy) / d;
}

// lower(g, v): v_i = Σ_j g_{ij} v^j (sum from -0.0)
__device__ __forceinline__ void fl_lower(const double* g, const double* v, double* vl) {
    for (int i = 0; i < 3; i++) {
        double s = -0.0;
        for (int j = 0; j < 3; j++) s += g[SYMF[i][j]] * v[j];
        vl[i] = s;
    }
}

__device__ __forceinline__ double fl_enthalpy(double gamma, const double* q) {
    return 1.0 + gamma / (gamma - 1.0) * q[4] / q[0];
}

__device__ __forceinline__ void fl_to_cons(double gamma, const double* m, const double* q, double* u) {
    double v[3] = {q[1], q[2], q[3]};
    double vl[3];
    fl_lower(m + MG, v, vl);
    double v2 = -0.0;
    for (int i = 0; i < 3; i++) v2 += v[i] * vl[i];
    double w2 = 1.0 / (1.0 - v2);
    double h = fl_enthalpy(gamma, q);
    double rhw2 = q[0] * h * w2;
    double d = q[0] * sqrt(w2);
    double sg = m[MSQ];
    u[0] = sg * d;
    u[1] = sg * rhw2 * vl[0];
    u[2] = sg * rhw2 * vl[1];
    u[3] = sg * rhw2 * vl[2];
    u[4] = sg * (rhw2 - q[4] - d);
}

__device__ __forceinline__ double fl_atm_pressure(double gamma, double rho_atm) {
    return (gamma - 1.0) * rho_atm * 1e-6;
}

// GammaLaw::to_prim (solver::fluid): Newton–Raphson on the pressure. Returns 0 on success.
__device__ __forceinline__ int fl_eos_to_prim(double gamma, double d, double s, double tau, double p_guess, double* rho, double* vv, double* pp) {
    double p = fmax(p_guess, 1e-15);
    for (int it = 0; it < 100; it++) {
        double e = tau + d + p;
        double v = s / e;
        if (fabs(v) >= 1.0) {
            p *= 2.0;
            continue;
        }
        double w = 1.0 / sqrt(1.0 - v * v);
        double r = d / w;
        double eps = (tau + d * (1.0 - w) + p * (1.0 - w * w)) / (d * w);
        double f = (gamma - 1.0) * r * eps - p;
        double h = 1.0 + eps + p / r;
        double cs2 = gamma * p / (r * h);
        double df = v * v * cs2 - 1.0;
        double dp = -f / df;
        p = fmax(p + dp, 1e-16);
        if (fabs(dp) <= 1e-14 * p) {
            double e2 = tau + d + p;
            double v2 = s / e2;
            *rho = d * sqrt(1.0 - v2 * v2);
            *vv = v2;
            *pp = p;
            return 0;
        }
    }
    return 1;
}

__device__ __forceinline__ void fl_atm(double gamma, double rho_atm, double* q) {
    q[0] = rho_atm; q[1] = 0.0; q[2] = 0.0; q[3] = 0.0; q[4] = fl_atm_pressure(gamma, rho_atm);
}

// Fluid3d::to_prim. Returns 0, or 1 for a failed recovery inside the matter (an error on the CPU).
__device__ __forceinline__ int fl_to_prim(double gamma, double rho_atm, const double* m, const double* u, const double* guess, double* q) {
    double sg = m[MSQ];
    double s[3] = {u[1] / sg, u[2] / sg, u[3] / sg};
    double d = u[0] / sg, tau = u[4] / sg;
    if (d <= 100.0 * rho_atm || tau <= 0.0) { fl_atm(gamma, rho_atm, q); return 0; }
    double su[3];
    for (int i = 0; i < 3; i++) {
        double a = -0.0;
        for (int j = 0; j < 3; j++) a += m[MGI + SYMF[i][j]] * s[j];
        su[i] = a;
    }
    double s2 = -0.0;
    for (int i = 0; i < 3; i++) s2 += s[i] * su[i];
    double smag = sqrt(s2);
    // |S| ≥ τ + D has no primitives: cap it just below, keeping the direction (as Fluid3d::to_prim)
    double lim = (1.0 - 1e-10) * (tau + d);
    if (smag > lim) {
        double f = lim / smag;
        smag = lim;
        for (int i = 0; i < 3; i++) su[i] = su[i] * f;
    }
    double rho, v, p;
    if (fl_eos_to_prim(gamma, d, smag, tau, guess[4], &rho, &v, &p) != 0) {
        if (d < 1e4 * rho_atm) { fl_atm(gamma, rho_atm, q); return 0; }
        if (d < 1e6 * rho_atm) {
            // cold recovery of a surface cell (as Fluid3d::to_prim)
            p = (gamma - 1.0) * d * 1e-6;
            double e0 = tau + d + p;
            v = fmin(smag / e0, 1.0 - 1e-10);
            rho = d * sqrt(1.0 - v * v);
        } else {
            return 1;
        }
    }
    if (rho < rho_atm) { fl_atm(gamma, rho_atm, q); return 0; }
    double e = tau + d + p;
    q[0] = rho; q[1] = su[0] / e; q[2] = su[1] / e; q[3] = su[2] / e; q[4] = p;
    return 0;
}

// Fluid3d::mean: the metric of a face (only γ, γ^-1, √γ, K, α, β are used by the flux)
__device__ __forceinline__ void fl_mean(const double* a, const double* b, double* o) {
    for (int c = 0; c < 6; c++) o[MG + c] = 0.5 * (a[MG + c] + b[MG + c]);
    fl_inverse(o + MG, o + MGI);
    o[MSQ] = sqrt(fl_det(o + MG));
    for (int c = 0; c < 6; c++) o[MK + c] = 0.5 * (a[MK + c] + b[MK + c]);
    o[MAL] = 0.5 * (a[MAL] + b[MAL]);
    for (int i = 0; i < 3; i++) o[MBE + i] = 0.5 * (a[MBE + i] + b[MBE + i]);
}

// Fluid3d::flux: flux through a face normal to `ax`, and the speeds
__device__ __forceinline__ void fl_flux(double gamma, const double* m, const double* q, int ax, double* f, double* lm, double* lp) {
    double u[5];
    fl_to_cons(gamma, m, q, u);
    double v[3] = {q[1], q[2], q[3]};
    double vt = m[MAL] * v[ax] - m[MBE + ax];
    for (int k = 0; k < 5; k++) f[k] = u[k] * vt;
    f[1 + ax] += m[MSQ] * m[MAL] * q[4];
    f[4] += m[MSQ] * m[MAL] * q[4] * v[ax];
    double vl[3];
    fl_lower(m + MG, v, vl);
    double v2 = -0.0;
    for (int i = 0; i < 3; i++) v2 += v[i] * vl[i];
    v2 = fmin(v2, 1.0 - 1e-15);
    double h = fl_enthalpy(gamma, q);
    double c2 = fmin(gamma * q[4] / (q[0] * h), 1.0);
    double gaa = m[MGI + SYMF[ax][ax]];
    double root = sqrt(fmax(c2 * (1.0 - v2) * (gaa * (1.0 - v2 * c2) - v[ax] * v[ax] * (1.0 - c2)), 0.0));
    double den = 1.0 - v2 * c2;
    *lm = m[MAL] / den * (v[ax] * (1.0 - c2) - root) - m[MBE + ax];
    *lp = m[MAL] / den * (v[ax] * (1.0 - c2) + root) - m[MBE + ax];
}

// Fluid3d::source
__device__ __forceinline__ void fl_source(double gamma, const double* m, const double* q, const double* u, double* out) {
    double v[3] = {q[1], q[2], q[3]};
    double vl[3];
    fl_lower(m + MG, v, vl);
    double v2 = -0.0;
    for (int i = 0; i < 3; i++) v2 += v[i] * vl[i];
    double w2 = 1.0 / (1.0 - v2);
    double h = fl_enthalpy(gamma, q);
    double rhw2 = q[0] * h * w2;
    double sg = m[MSQ];
    double d = u[0] / sg, tau = u[4] / sg;
    double s[3] = {u[1] / sg, u[2] / sg, u[3] / sg};
#define SUP(j, k) (rhw2 * v[j] * v[k] + q[4] * m[MGI + SYMF[j][k]])
    out[0] = 0.0;
    for (int i = 0; i < 3; i++) {
        double val = -(tau + d) * m[MDA + i];
        for (int k = 0; k < 3; k++) val += s[k] * m[MDB + 3 * i + k];
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) val += 0.5 * m[MAL] * SUP(j, k) * m[MDG + 6 * i + SYMF[j][k]];
        out[1 + i] = sg * val;
    }
    double st = 0.0;
    for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 3; k++) st += m[MAL] * SUP(j, k) * m[MK + SYMF[j][k]];
        double sj = -0.0;
        for (int k = 0; k < 3; k++) sj += m[MGI + SYMF[j][k]] * s[k];
        st -= sj * m[MDA + j];
    }
    out[4] = sg * st;
#undef SUP
}

__device__ __forceinline__ double fl_mc(double a, double b, double c) {
    double dl = b - a, dr = c - b;
    if (dl * dr <= 0.0) return 0.0;
    double sgn = dl > 0.0 ? 1.0 : -1.0;
    return sgn * fmin(fmin(2.0 * fabs(dl), 2.0 * fabs(dr)), 0.5 * fabs(dl + dr));
}

// ---- kernels ----

// The metric quantities at every point from the Z4c state zu (nz fields, field-major); flat in the
// outer two layers (Fluid3d::metric_from with Z4cGrid::adm_with_derivatives / gauge_with_derivatives).
extern "C" __global__ void fluid_metric(const double* __restrict__ zu, double* __restrict__ met, int n, double h) {
    long npts = (long)n * n * n;
    long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npts) return;
    int iz = p % n, iy = (p / n) % n, ix = p / ((long)n * n);
    double* m = met + p * MSZ;
    bool inner = ix >= 2 && ix + 2 < n && iy >= 2 && iy + 2 < n && iz >= 2 && iz + 2 < n;
    for (int k = 0; k < MSZ; k++) m[k] = 0.0;
    if (inner) {
        long st[3] = {(long)n * n, (long)n, 1};
#define Z(f, off) zu[(long)(f) * npts + p + (off)]
#define D1(f, a) ((-Z(f, 2 * st[a]) + 8.0 * Z(f, st[a]) - 8.0 * Z(f, -st[a]) + Z(f, -2 * st[a])) / (12.0 * h))
        double chi = Z(F_CHI, 0);
        double ktr = Z(F_KHAT, 0) + 2.0 * Z(F_THETA, 0);
        for (int c = 0; c < 6; c++) m[MG + c] = Z(F_GT + c, 0) / chi;
        for (int c = 0; c < 6; c++) m[MK + c] = Z(F_AT + c, 0) / chi + m[MG + c] * ktr / 3.0;
        for (int a = 0; a < 3; a++) {
            double dchi = D1(F_CHI, a);
            for (int c = 0; c < 6; c++) m[MDG + 6 * a + c] = D1(F_GT + c, a) / chi - Z(F_GT + c, 0) * dchi / (chi * chi);
        }
        m[MAL] = Z(F_ALPHA, 0);
        for (int i = 0; i < 3; i++) m[MBE + i] = Z(F_BETA + i, 0);
        for (int a = 0; a < 3; a++) m[MDA + a] = D1(F_ALPHA, a);
        for (int j = 0; j < 3; j++)
            for (int i = 0; i < 3; i++) m[MDB + 3 * j + i] = D1(F_BETA + i, j);
#undef D1
#undef Z
    } else {
        m[MG + 0] = 1.0; m[MG + 3] = 1.0; m[MG + 5] = 1.0;
        m[MAL] = 1.0;
    }
    fl_inverse(m + MG, m + MGI);
    m[MSQ] = sqrt(fl_det(m + MG));
}

// q = to_prim(u) at every point, the old q as the guess; err = 1 on a failed recovery in the matter
extern "C" __global__ void fluid_to_prim(const double* __restrict__ u, double* __restrict__ q, const double* __restrict__ met,
                                         int n, double gamma, double rho_atm, int* err) {
    long npts = (long)n * n * n;
    long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npts) return;
    double guess[5], out[5];
    for (int k = 0; k < 5; k++) guess[k] = q[p * 5 + k];
    if (fl_to_prim(gamma, rho_atm, met + p * MSZ, u + p * 5, guess, out) != 0) {
        atomicCAS(err, 0, (int)(p + 1)); // the first failing point, for the error message
        return;
    }
    for (int k = 0; k < 5; k++) q[p * 5 + k] = out[k];
}

// k = du/dt from the primitives q (Fluid3d::rhs after the recovery): interior points 3 .. n − 3
extern "C" __global__ void fluid_rhs(const double* __restrict__ u, const double* __restrict__ q, const double* __restrict__ met,
                                     double* __restrict__ k, int n, double h, double gamma) {
    long npts = (long)n * n * n;
    long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npts) return;
    int iz = p % n, iy = (p / n) % n, ix = p / ((long)n * n);
    double out[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    int lo = 3, hi = n - 3;
    if (ix >= lo && ix < hi && iy >= lo && iy < hi && iz >= lo && iz < hi) {
        long st[3] = {(long)n * n, (long)n, 1};
        for (int ax = 0; ax < 3; ax++) {
            double face[2][5];
            for (int fi = 0; fi < 2; fi++) {
                int off = fi;
                long pa = p + (off - 2) * st[ax], pb = p + (off - 1) * st[ax], pc = p + off * st[ax], pd = p + (off + 1) * st[ax];
                const double *qa = q + pa * 5, *qb = q + pb * 5, *qc = q + pc * 5, *qd = q + pd * 5;
                double l[5], r[5];
                for (int v = 0; v < 5; v++) l[v] = qb[v] + 0.5 * fl_mc(qa[v], qb[v], qc[v]);
                for (int v = 0; v < 5; v++) r[v] = qc[v] - 0.5 * fl_mc(qb[v], qc[v], qd[v]);
                if (!(l[0] > 0.0 && l[4] > 0.0)) for (int v = 0; v < 5; v++) l[v] = qb[v];
                if (!(r[0] > 0.0 && r[4] > 0.0)) for (int v = 0; v < 5; v++) r[v] = qc[v];
                double mf[MSZ];
                fl_mean(met + pb * MSZ, met + pc * MSZ, mf);
                double fl[5], fr[5], lml, lpl, lmr, lpr;
                fl_flux(gamma, mf, l, ax, fl, &lml, &lpl);
                fl_flux(gamma, mf, r, ax, fr, &lmr, &lpr);
                double sl = fmin(fmin(lml, lmr), 0.0), sr = fmax(fmax(lpl, lpr), 0.0);
                double ul[5], ur[5];
                fl_to_cons(gamma, mf, l, ul);
                fl_to_cons(gamma, mf, r, ur);
                for (int v = 0; v < 5; v++)
                    face[fi][v] = sr - sl > 0.0 ? (sr * fl[v] - sl * fr[v] + sl * sr * (ur[v] - ul[v])) / (sr - sl) : 0.0;
            }
            for (int v = 0; v < 5; v++) out[v] -= (face[1][v] - face[0][v]) / h;
        }
        double s[5];
        fl_source(gamma, met + p * MSZ, q + p * 5, u + p * 5, s);
        for (int v = 0; v < 5; v++) out[v] += s[v];
    }
    for (int v = 0; v < 5; v++) k[p * 5 + v] = out[v];
}

// The fluid's stress-energy into the Z4c state's source fields (ρ, S_i, S_ij, S at src, src + 1, …)
extern "C" __global__ void fluid_stress(const double* __restrict__ q, const double* __restrict__ met, double* __restrict__ zu,
                                        int n, int src, double gamma) {
    long npts = (long)n * n * n;
    long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npts) return;
    const double* m = met + p * MSZ;
    const double* qq = q + p * 5;
    double v[3] = {qq[1], qq[2], qq[3]};
    double vl[3];
    fl_lower(m + MG, v, vl);
    double v2 = -0.0;
    for (int i = 0; i < 3; i++) v2 += v[i] * vl[i];
    double h = fl_enthalpy(gamma, qq);
    double e = qq[0] * h / (1.0 - v2);
    const int ci[6] = {0, 0, 0, 1, 1, 2}, cj[6] = {0, 1, 2, 1, 2, 2};
    zu[(long)src * npts + p] = e - qq[4];
    for (int i = 0; i < 3; i++) zu[(long)(src + 1 + i) * npts + p] = e * vl[i];
    for (int c = 0; c < 6; c++) zu[(long)(src + 4 + c) * npts + p] = e * vl[ci[c]] * vl[cj[c]] + qq[4] * m[MG + c];
    zu[(long)(src + 10) * npts + p] = e * v2 + 3.0 * qq[4];
}

// Fluid3d::update_primitives: q from u at every point; atmosphere cells made consistent
extern "C" __global__ void fluid_update_prim(double* __restrict__ u, double* __restrict__ q, const double* __restrict__ met,
                                             int n, double gamma, double rho_atm, int* err) {
    long npts = (long)n * n * n;
    long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npts) return;
    const double* m = met + p * MSZ;
    double guess[5], out[5];
    for (int k = 0; k < 5; k++) guess[k] = q[p * 5 + k];
    if (fl_to_prim(gamma, rho_atm, m, u + p * 5, guess, out) != 0) {
        atomicCAS(err, 0, (int)(p + 1)); // the first failing point, for the error message
        return;
    }
    for (int k = 0; k < 5; k++) q[p * 5 + k] = out[k];
    if (out[0] <= rho_atm && out[1] == 0.0 && out[2] == 0.0 && out[3] == 0.0) fl_to_cons(gamma, m, out, u + p * 5);
}

// out = a·x + b·y + c·k (the TVD RK3 combinations of Fluid3d::step and FluidZ4c::step)
extern "C" __global__ void fluid_lin(double* __restrict__ out, const double* __restrict__ x, double a, const double* __restrict__ y,
                                     double b, const double* __restrict__ k, double c, long len) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    out[i] = a * x[i] + b * y[i] + c * k[i];
}
