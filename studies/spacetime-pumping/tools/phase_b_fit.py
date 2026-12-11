#!/usr/bin/env python3
"""Separate radiation from the near-zone field (research plan, Gate B).

For one Phase B run with several extraction spheres, integrate the GW power
through each sphere over time, E(R) = ∫P(R, t) dt, and fit

    E(R) = E_rad + c · R^(−q)

Radiation carries the same energy through every sphere (the constant E_rad);
a near-zone field h ∝ 1/r^p contributes c R^(−q) with q = 2(p − 1). q is found
by a grid search, E_rad and c by linear least squares for each q.

Usage: python3 -I studies/spacetime-pumping/tools/phase_b_fit.py studies/spacetime-pumping/results/phase_b/<run>.csv [caps]
"""
import csv
import re
import sys

path = sys.argv[1]
which = "caps" if len(sys.argv) > 2 and sys.argv[2] == "caps" else "sphere"
rows = list(csv.DictReader(open(path)))
t = [float(r["t"]) for r in rows]
radii = sorted({float(m.group(1)) for k in rows[0] for m in [re.match(rf"P_{which}_R([0-9.]+)$", k)] if m})


def energy(radius):
    key = f"P_{which}_R{radius:g}"
    p = [float(r[key]) for r in rows]
    return sum(0.5 * (p[i] + p[i - 1]) * (t[i] - t[i - 1]) for i in range(1, len(t)))


es = [energy(r) for r in radii]
print(f"{which}: " + ", ".join(f"E({r:g}) = {e:.3e}" for r, e in zip(radii, es)))


def fit(q):
    # least squares for E = a + c x with x = R^-q
    xs = [r ** (-q) for r in radii]
    n = len(xs)
    mx, me = sum(xs) / n, sum(es) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    c = sum((x - mx) * (e - me) for x, e in zip(xs, es)) / sxx
    a = me - c * mx
    res = sum((a + c * x - e) ** 2 for x, e in zip(xs, es))
    return res, a, c


best = min((fit(q / 100.0) + (q / 100.0,) for q in range(50, 1001)), key=lambda v: v[0])
res, e_rad, c, q = best
rel_res = (res / len(es)) ** 0.5 / max(es)
print(f"fit: E_rad = {e_rad:.3e}, c = {c:.3e}, q = {q:.2f} (rms residual {rel_res:.1e} of max E)")
print(f"radiated fraction at the outermost sphere: {e_rad / es[-1]:.3f}")
