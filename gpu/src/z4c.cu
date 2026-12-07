// Z4c right-hand side on the GPU (port module 2). A line-by-line translation
// of solver::z4c::{z4c_rhs, ricci_conformal, advect_upwind4} and of the
// interior part of Z4cGrid::rhs (Sommerfeld mode: plain offsets, interior
// points only; the boundary band follows in module 3). The order of every
// floating-point operation is the CPU's, so with fmad=false the results agree
// bit for bit. Layout: field-major, u[f * npts + p], p = (ix*n + iy)*n + iz.

#define CHI 0
#define GT 1
#define KHAT 7
#define AT 8
#define THETA 14
#define GAM 15
#define ALPHA 18
#define BETA 19
#define NZ4C 22

__device__ const double PI_D = 3.14159265358979323846;

__device__ __forceinline__ int sym6(int i, int j) {
    int a = i <= j ? i : j, b = i <= j ? j : i;
    if (a == 0) return b;          // 00→0, 01→1, 02→2
    if (a == 1) return b + 2;      // 11→3, 12→4
    return 5;
}

__device__ __forceinline__ double det6(const double* s) {
    double xx = s[0], xy = s[1], xz = s[2], yy = s[3], yz = s[4], zz = s[5];
    return xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
}

__device__ void inverse6(const double* s, double* o) {
    double xx = s[0], xy = s[1], xz = s[2], yy = s[3], yz = s[4], zz = s[5];
    double d = det6(s);
    o[0] = (yy * zz - yz * yz) / d;
    o[1] = (xz * yz - xy * zz) / d;
    o[2] = (xy * yz - xz * yy) / d;
    o[3] = (xx * zz - xz * xz) / d;
    o[4] = (xy * xz - xx * yz) / d;
    o[5] = (xx * yy - xy * xy) / d;
}

__device__ void full6(const double* s, double* m) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) m[i * 3 + j] = s[sym6(i, j)];
}

// ---- stencils (q = f*npts + p, s = point stride of the axis) ----
__device__ __forceinline__ double d1(const double* u, long q, long s, double h) {
    return (-u[q + 2 * s] + 8.0 * u[q + s] - 8.0 * u[q - s] + u[q - 2 * s]) / (12.0 * h);
}

__device__ double d2(const double* u, long q, long sa, long sb, double h) {
    double h2 = h * h;
    if (sa == sb)
        return (-u[q + 2 * sa] + 16.0 * u[q + sa] - 30.0 * u[q] + 16.0 * u[q - sa] - u[q - 2 * sa]) / (12.0 * h2);
    const double w[5] = {1.0, -8.0, 0.0, 8.0, -1.0};
    double s = 0.0;
    for (int i = 0; i < 5; i++) {
        if (w[i] == 0.0) continue;
        long bi = q + (i - 2) * sa;
        for (int j = 0; j < 5; j++) {
            if (w[j] == 0.0) continue;
            s += w[i] * w[j] * u[bi + (j - 2) * sb];
        }
    }
    return s / (144.0 * h2);
}

__device__ __forceinline__ double advect_upwind4(const double* u, long q, long s, double beta, double h) {
    double d;
    if (beta >= 0.0)
        d = (-3.0 * u[q - s] - 10.0 * u[q] + 18.0 * u[q + s] - 6.0 * u[q + 2 * s] + u[q + 3 * s]) / (12.0 * h);
    else
        d = -(-3.0 * u[q + s] - 10.0 * u[q] + 18.0 * u[q - s] - 6.0 * u[q - 2 * s] + u[q - 3 * s]) / (12.0 * h);
    return beta * d;
}

// ---- Ricci tensor of γ = γ̃/χ (solver::z4c::ricci_conformal) ----
__device__ void ricci_conformal(double chi, const double* dchi, const double* ddchi, const double* gt,
                                const double (*dgt)[6], const double (*ddgt)[6], const double* gam,
                                const double (*dgam)[3], double* out) {
    double gi[6];
    inverse6(gt, gi);
    double gm[9], gim[9], dgm[3][9];
    full6(gt, gm);
    full6(gi, gim);
    for (int k = 0; k < 3; k++) full6(dgt[k], dgm[k]);
#define G(i, j) gm[3 * (i) + (j)]
#define GI(i, j) gim[3 * (i) + (j)]
#define DG(k, i, j) dgm[k][3 * (i) + (j)]
    double c_low[3][3][3], c_up[3][3][3];
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) c_low[k][i][j] = 0.5 * (DG(i, k, j) + DG(j, k, i) - DG(k, i, j));
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double s = -0.0;
                for (int l = 0; l < 3; l++) s += GI(k, l) * c_low[l][i][j];
                c_up[k][i][j] = s;
            }
    double dd_chi[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = -0.0;
            for (int k = 0; k < 3; k++) s += c_up[k][i][j] * dchi[k];
            dd_chi[i][j] = ddchi[i * 3 + j] - s;
        }
    double lap_chi = -0.0, grad2 = -0.0;
    for (int l = 0; l < 3; l++) {
        double s = -0.0;
        for (int m = 0; m < 3; m++) s += GI(l, m) * dd_chi[l][m];
        lap_chi += s;
    }
    for (int l = 0; l < 3; l++) {
        double s = -0.0;
        for (int m = 0; m < 3; m++) s += GI(l, m) * dchi[l] * dchi[m];
        grad2 += s;
    }
    for (int c = 0; c < 6; c++) {
        const int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
        int i = I[c], j = J[c];
        double r = 0.0;
        for (int l = 0; l < 3; l++)
            for (int m = 0; m < 3; m++) r -= 0.5 * GI(l, m) * ddgt[l * 3 + m][c];
        for (int k = 0; k < 3; k++) {
            r += 0.5 * (G(k, i) * dgam[j][k] + G(k, j) * dgam[i][k]);
            r += gam[k] * 0.5 * (c_low[i][j][k] + c_low[j][i][k]);
        }
        for (int l = 0; l < 3; l++)
            for (int m = 0; m < 3; m++) {
                double s = 0.0;
                for (int k = 0; k < 3; k++) {
                    s += c_up[k][l][i] * c_low[j][k][m] + c_up[k][l][j] * c_low[i][k][m];
                    s += c_up[k][i][m] * c_low[k][l][j];
                }
                r += GI(l, m) * s;
            }
        double r_chi = (dd_chi[i][j] + G(i, j) * lap_chi) / (2.0 * chi)
                     - (dchi[i] * dchi[j] + 3.0 * G(i, j) * grad2) / (4.0 * chi * chi);
        out[c] = r + r_chi;
    }
#undef G
#undef GI
#undef DG
}

// ---- pointwise Z4c right-hand side (solver::z4c::z4c_rhs) ----
struct Derivs {
    double dchi[3], ddchi[9], dgt[3][6], ddgt[9][6], dkhat[3], dtheta[3], dgam[3][3];
    double dalpha[3], ddalpha[9], dbeta[3][3], ddbeta[9][3];
};
struct Matter { double rho, s_i[3], s_ij[6], s; };

__device__ void z4c_rhs(const double* u, const Derivs& d, const double* adv, const Matter& m,
                        double kappa1, double kappa2, double eta, int evolve_lapse, int harmonic,
                        int evolve_shift, double* r) {
    double chi = u[CHI];
    double gt[6], at[6];
    for (int c = 0; c < 6; c++) { gt[c] = u[GT + c]; at[c] = u[AT + c]; }
    double khat = u[KHAT], theta = u[THETA], alpha = u[ALPHA];
    double gam[3] = {u[GAM], u[GAM + 1], u[GAM + 2]};
    double beta[3] = {u[BETA], u[BETA + 1], u[BETA + 2]};
    double ktr = khat + 2.0 * theta;
    double gi[6];
    inverse6(gt, gi);
    double gm[9], gim[9], am[9], dgm[3][9];
    full6(gt, gm);
    full6(gi, gim);
    full6(at, am);
    for (int k = 0; k < 3; k++) full6(d.dgt[k], dgm[k]);
#define G(i, j) gm[3 * (i) + (j)]
#define GI(i, j) gim[3 * (i) + (j)]
#define A(i, j) am[3 * (i) + (j)]
#define DG(k, i, j) dgm[k][3 * (i) + (j)]
    double cu[3][3][3];
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double s = -0.0;
                for (int l = 0; l < 3; l++) s += 0.5 * GI(k, l) * (DG(i, l, j) + DG(j, l, i) - DG(l, i, j));
                cu[k][i][j] = s;
            }
    double gam_d[3];
    for (int i = 0; i < 3; i++) {
        double s = -0.0;
        for (int j = 0; j < 3; j++) {
            double t = -0.0;
            for (int k = 0; k < 3; k++) t += GI(j, k) * cu[i][j][k];
            s += t;
        }
        gam_d[i] = s;
    }
    const double* dchi = d.dchi;
    double cphys[3][3][3];
    for (int k = 0; k < 3; k++) {
        double up = -0.0;
        for (int l = 0; l < 3; l++) up += GI(k, l) * dchi[l];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double dki = k == i ? 1.0 : 0.0, dkj = k == j ? 1.0 : 0.0;
                cphys[k][i][j] = cu[k][i][j] - (dki * dchi[j] + dkj * dchi[i] - G(i, j) * up) / (2.0 * chi);
            }
    }
    double ddal[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = -0.0;
            for (int k = 0; k < 3; k++) s += cphys[k][i][j] * d.dalpha[k];
            ddal[i][j] = d.ddalpha[i * 3 + j] - s;
        }
    double lap_alpha;
    {
        double s = -0.0;
        for (int i = 0; i < 3; i++) {
            double t = -0.0;
            for (int j = 0; j < 3; j++) t += GI(i, j) * ddal[i][j];
            s += t;
        }
        lap_alpha = chi * s;
    }
    double a_up[3][3], a_mix[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = -0.0;
            for (int k = 0; k < 3; k++) s += GI(i, k) * A(k, j);
            a_mix[i][j] = s;
        }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = -0.0;
            for (int k = 0; k < 3; k++) s += a_mix[i][k] * GI(k, j);
            a_up[i][j] = s;
        }
    double aa = -0.0;
    for (int i = 0; i < 3; i++) {
        double t = -0.0;
        for (int j = 0; j < 3; j++) t += A(i, j) * a_up[i][j];
        aa += t;
    }
    double ric[6];
    ricci_conformal(chi, dchi, d.ddchi, gt, d.dgt, d.ddgt, gam, d.dgam, ric);
    double rscalar;
    {
        double s = -0.0;
        for (int i = 0; i < 3; i++) {
            double t = -0.0;
            for (int j = 0; j < 3; j++) t += GI(i, j) * ric[sym6(i, j)];
            s += t;
        }
        rscalar = chi * s;
    }
    double div_beta = d.dbeta[0][0] + d.dbeta[1][1] + d.dbeta[2][2];

    for (int f = 0; f < NZ4C; f++) r[f] = 0.0;
    r[CHI] = 2.0 / 3.0 * chi * (alpha * ktr - div_beta);
    const int I[6] = {0, 0, 0, 1, 1, 2}, J[6] = {0, 1, 2, 1, 2, 2};
    double x[6];
    for (int c = 0; c < 6; c++) x[c] = -ddal[I[c]][J[c]] + alpha * (ric[c] - 8.0 * PI_D * m.s_ij[c]);
    double x_tr = -0.0;
    for (int i = 0; i < 3; i++) {
        double t = -0.0;
        for (int j = 0; j < 3; j++) t += GI(i, j) * x[sym6(i, j)];
        x_tr += t;
    }
    for (int c = 0; c < 6; c++) {
        int i = I[c], j = J[c];
        double lie_g = -0.0, aak = -0.0, lie_a = -0.0;
        for (int k = 0; k < 3; k++) lie_g += G(i, k) * d.dbeta[j][k] + G(j, k) * d.dbeta[i][k];
        r[GT + c] = -2.0 * alpha * A(i, j) + lie_g - 2.0 / 3.0 * G(i, j) * div_beta;
        for (int k = 0; k < 3; k++) aak += A(i, k) * a_mix[k][j];
        for (int k = 0; k < 3; k++) lie_a += A(i, k) * d.dbeta[j][k] + A(j, k) * d.dbeta[i][k];
        r[AT + c] = chi * (x[c] - G(i, j) * x_tr / 3.0) + alpha * (ktr * A(i, j) - 2.0 * aak) + lie_a
                  - 2.0 / 3.0 * A(i, j) * div_beta;
    }
    r[KHAT] = -lap_alpha + alpha * (aa + ktr * ktr / 3.0) + kappa1 * (1.0 - kappa2) * alpha * theta
            + 4.0 * PI_D * alpha * (m.s + m.rho);
    r[THETA] = 0.5 * alpha * (rscalar - aa + 2.0 / 3.0 * ktr * ktr - 2.0 * kappa1 * (2.0 + kappa2) * theta - 16.0 * PI_D * m.rho);
    for (int i = 0; i < 3; i++) {
        double v = 0.0;
        for (int j = 0; j < 3; j++) {
            v -= 2.0 * a_up[i][j] * d.dalpha[j];
            v += 2.0 * alpha * (-1.5 * a_up[i][j] * dchi[j] / chi - GI(i, j) * (2.0 * d.dkhat[j] + d.dtheta[j]) / 3.0
                                - 8.0 * PI_D * GI(i, j) * m.s_i[j]);
            for (int k = 0; k < 3; k++) {
                v += 2.0 * alpha * cu[i][j][k] * a_up[j][k];
                v += GI(j, k) * d.ddbeta[j * 3 + k][i] + GI(i, j) * d.ddbeta[j * 3 + k][k] / 3.0;
            }
        }
        v += 2.0 / 3.0 * gam_d[i] * div_beta;
        double s = -0.0;
        for (int k = 0; k < 3; k++) s += gam_d[k] * d.dbeta[k][i];
        v -= s;
        v -= 2.0 * alpha * kappa1 * (gam[i] - gam_d[i]);
        r[GAM + i] = v;
    }
    if (evolve_lapse) r[ALPHA] = harmonic ? -alpha * alpha * khat : -2.0 * alpha * khat;
    if (evolve_shift)
        for (int i = 0; i < 3; i++) r[BETA + i] = 0.75 * gam[i] - eta * beta[i];
    for (int f = 0; f < NZ4C; f++) {
        bool frozen = (f == ALPHA && !evolve_lapse) || (f >= BETA && !evolve_shift);
        if (!frozen) r[f] += adv[f];
    }
#undef G
#undef GI
#undef A
#undef DG
}

// ---- grid kernel: interior points (Z4cGrid::rhs, Sommerfeld mode) ----
// nf = fields per point (22: vacuum). Writes r at interior points only.
extern "C" __global__ void z4c_rhs_interior(const double* __restrict__ u, double* __restrict__ r,
                                            int n, int band, int nf, double h, double eps_ko,
                                            double kappa1, double kappa2, double eta,
                                            int evolve_lapse, int harmonic, int evolve_shift) {
    int m = n - 2 * band;
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)m * m * m) return;
    int iz = band + t % m, iy = band + (t / m) % m, ix = band + t / ((long)m * m);
    long npts = (long)n * n * n;
    long p = ((long)ix * n + iy) * n + iz;
    const long S[3] = {(long)n * n, (long)n, 1};
#define Q(f) ((long)(f) * npts + p)
    double uu[NZ4C];
    for (int f = 0; f < NZ4C; f++) uu[f] = u[Q(f)];
    Derivs d;
    for (int k = 0; k < 3; k++) {
        d.dchi[k] = d1(u, Q(CHI), S[k], h);
        d.dkhat[k] = d1(u, Q(KHAT), S[k], h);
        d.dtheta[k] = d1(u, Q(THETA), S[k], h);
        d.dalpha[k] = d1(u, Q(ALPHA), S[k], h);
        for (int c = 0; c < 6; c++) d.dgt[k][c] = d1(u, Q(GT + c), S[k], h);
        for (int i = 0; i < 3; i++) {
            d.dgam[k][i] = d1(u, Q(GAM + i), S[k], h);
            d.dbeta[k][i] = d1(u, Q(BETA + i), S[k], h);
        }
        for (int l = k; l < 3; l++) {
            double v = d2(u, Q(CHI), S[k], S[l], h);
            d.ddchi[k * 3 + l] = v; d.ddchi[l * 3 + k] = v;
            v = d2(u, Q(ALPHA), S[k], S[l], h);
            d.ddalpha[k * 3 + l] = v; d.ddalpha[l * 3 + k] = v;
            for (int c = 0; c < 6; c++) {
                v = d2(u, Q(GT + c), S[k], S[l], h);
                d.ddgt[k * 3 + l][c] = v; d.ddgt[l * 3 + k][c] = v;
            }
            for (int i = 0; i < 3; i++) {
                v = d2(u, Q(BETA + i), S[k], S[l], h);
                d.ddbeta[k * 3 + l][i] = v; d.ddbeta[l * 3 + k][i] = v;
            }
        }
    }
    double beta[3] = {uu[BETA], uu[BETA + 1], uu[BETA + 2]};
    double adv[NZ4C];
    for (int f = 0; f < NZ4C; f++) adv[f] = 0.0;
    if (beta[0] != 0.0 || beta[1] != 0.0 || beta[2] != 0.0)
        for (int f = 0; f < NZ4C; f++) {
            double s = -0.0;
            for (int k = 0; k < 3; k++) s += advect_upwind4(u, Q(f), S[k], beta[k], h);
            adv[f] = s;
        }
    Matter mt;
    mt.rho = 0.0; mt.s = 0.0;
    for (int i = 0; i < 3; i++) mt.s_i[i] = 0.0;
    for (int c = 0; c < 6; c++) mt.s_ij[c] = 0.0;
    double out[NZ4C];
    z4c_rhs(uu, d, adv, mt, kappa1, kappa2, eta, evolve_lapse, harmonic, evolve_shift, out);
    double scale = eps_ko / (64.0 * h);
    for (int f = 0; f < nf; f++) {
        double rv = f < NZ4C ? out[f] : 0.0;
        if (eps_ko != 0.0) {
            double s = 0.0;
            long q = Q(f);
            for (int a = 0; a < 3; a++) {
                long sa = S[a];
#define V(k) u[q + (k) * sa]
                s += V(3) - 6.0 * V(2) + 15.0 * V(1) - 20.0 * V(0) + 15.0 * V(-1) - 6.0 * V(-2) + V(-3);
#undef V
            }
            rv += scale * s;
        }
        r[Q(f)] = rv;
    }
#undef Q
}
