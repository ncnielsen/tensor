#!/usr/bin/env python3
# Independent check: the common apparent horizon of two equal Brill-Lindquist holes (bare masses 1/2,
# at z = +-a), axisymmetric, from the exact conformal factor. Time-symmetric, conformally flat:
# Theta = psi^-2 (H_flat + 4 n.grad(psi)/psi). Surface r(theta) = sum a_l P_l(cos theta), l even.
import math, sys
def legendre(l, x):
    p0, p1 = 1.0, x
    if l == 0: return 1.0
    for k in range(2, l + 1):
        p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
    return p1
def gauss(n):
    xs, ws = [], []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1): p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp; x -= dx
            if abs(dx) < 1e-15: break
        xs.append(x); ws.append(2 / ((1 - x * x) * dp * dp))
    return xs, ws
def theta_exp(coef, a, rho, z):
    psi = lambda r_, z_: 1 + 0.25 / math.hypot(r_, z_ - a) + 0.25 / math.hypot(r_, z_ + a)
    R = lambda th: sum(c * legendre(2 * k, math.cos(th)) for k, c in enumerate(coef))
    F = lambda r_, z_: math.hypot(r_, z_) - R(math.atan2(r_, z_))
    e = 1e-5
    def n(r_, z_):
        gr = (F(r_ + e, z_) - F(r_ - e, z_)) / (2 * e); gz = (F(r_, z_ + e) - F(r_, z_ - e)) / (2 * e)
        m = math.hypot(gr, gz); return gr / m, gz / m
    E = 1e-4
    nr_p = n(rho + E, z)[0] * (rho + E); nr_m = n(rho - E, z)[0] * (rho - E)
    nz_p = n(rho, z + E)[1]; nz_m = n(rho, z - E)[1]
    hflat = (nr_p - nr_m) / (2 * E) / rho + (nz_p - nz_m) / (2 * E)
    nr, nz = n(rho, z); p = psi(rho, z)
    dpr = (psi(rho + e, z) - psi(rho - e, z)) / (2 * e); dpz = (psi(rho, z + e) - psi(rho, z - e)) / (2 * e)
    return (hflat + 4 * (nr * dpr + nz * dpz) / p) / (p * p)
def residual(coef, a, xs, ws):
    res = [0.0] * len(coef)
    for x, w in zip(xs, ws):
        th = math.acos(x); r = sum(c * legendre(2 * k, x) for k, c in enumerate(coef))
        t = theta_exp(coef, a, r * math.sin(th), r * math.cos(th))
        for k in range(len(coef)): res[k] += w * t * legendre(2 * k, x) * (4 * k + 1) / 2
    return res
def solve(A, b):
    n = len(b); A = [row[:] + [bb] for row, bb in zip(A, b)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(A[i][c])); A[c], A[p] = A[p], A[c]
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            for k in range(c, n + 1): A[r][k] -= f * A[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1): x[r] = (A[r][n] - sum(A[r][k] * x[k] for k in range(r + 1, n))) / A[r][r]
    return x
def find(sep, r0, nl=5):
    a = sep / 2; xs, ws = gauss(24); coef = [r0] + [0.0] * (nl - 1)
    for it in range(60):
        f = residual(coef, a, xs, ws); nrm = math.sqrt(sum(v * v for v in f))
        if nrm < 1e-7: return coef, it
        J = []
        for i in range(nl):
            c2 = coef[:]; c2[i] += 1e-6; f2 = residual(c2, a, xs, ws)
            J.append([(f2[k] - f[k]) / 1e-6 for k in range(nl)])
        J = [[J[i][k] for i in range(nl)] for k in range(nl)]
        d = solve(J, [-v for v in f]); lam = 1.0
        while lam > 1e-4:
            c3 = [c + lam * dd for c, dd in zip(coef, d)]
            try:
                if math.sqrt(sum(v * v for v in residual(c3, a, xs, ws))) < nrm: coef = c3; break
            except (ValueError, ZeroDivisionError): pass
            lam /= 2
        else: return None, it
    return None, 60
for sep in [0.5, 0.7, 0.75, 0.76, 0.77, 0.78]:
    for r0 in [0.45, 0.55, 0.7, 0.9]:
        c, it = find(sep, r0)
        if c:
            print(f"separation {sep}: horizon, r(pole) {sum(c):.4f}, r(equator) {sum(cc*legendre(2*k,0.0) for k,cc in enumerate(c)):.4f}, coef {[round(v,4) for v in c]} ({it} its, from r0 {r0})"); break
    else: print(f"separation {sep}: not found")
