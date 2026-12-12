#!/usr/bin/env python3
"""Exact solution of a 1D special-relativistic Riemann problem (no tangential velocity), Γ-law gas,
for the case rarefaction to the left and shock to the right (e.g. Martí & Müller's problem 1:
rho_L = 10, p_L = 13.33, rho_R = 1, p_R = 1e-6, v = 0, Γ = 5/3). Prints the pressure, velocity and
densities in the middle states and the shock speed. Method: Martí & Müller (1994), Pons et al. (2000):
p* where the velocity behind the rarefaction equals the velocity behind the shock (bisection)."""
import math, sys
G = 5.0 / 3.0
rhoL, pL, vL = 10.0, 13.33, 0.0
rhoR, pR, vR = 1.0, 1e-6, 0.0
if len(sys.argv) == 7:
    rhoL, pL, vL, rhoR, pR, vR = map(float, sys.argv[1:])
def h(rho, p): return 1 + G / (G - 1) * p / rho
def cs(rho, p): return math.sqrt(G * p / (rho * h(rho, p)))
def rarefaction(p):
    """velocity behind a left-facing rarefaction from state L, at pressure p (isentropic)"""
    rho = rhoL * (p / pL) ** (1 / G)
    s = math.sqrt(G - 1)
    a, aL = cs(rho, p), cs(rhoL, pL)
    A = ((s - a) / (s + a) * (s + aL) / (s - aL)) ** (2 / s)
    # the gas speeds up to the right as the pressure falls: (1+v)/(1-v) grows by A
    r = (1 + vL) / (1 - vL) * A
    return (r - 1) / (r + 1), rho
def shock(p):
    """velocity behind a right-facing shock into state R (Taub adiabat), its density and speed"""
    hR = h(rhoR, pR)
    # Taub: h*^2 - hR^2 = (h*/rho* + hR/rhoR)(p - pR), rho* = G/(G-1) p/(h*-1): solve for h* by bisection
    def f(hs):
        rs = G / (G - 1) * p / (hs - 1)
        return hs * hs - hR * hR - (hs / rs + hR / rhoR) * (p - pR)
    lo, hi = 1.0 + 1e-15, 1e6
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0: hi = mid
        else: lo = mid
    hs = 0.5 * (lo + hi); rs = G / (G - 1) * p / (hs - 1)
    j = math.sqrt((p - pR) / (hR / rhoR - hs / rs))
    WR = 1 / math.sqrt(1 - vR * vR)
    Vs = (rhoR**2 * WR**2 * vR + j * math.sqrt(j * j + rhoR**2 * WR**2 * (1 - vR * vR))) / (rhoR**2 * WR**2 + j * j)
    Ws = 1 / math.sqrt(1 - Vs * Vs)
    v = (hR * WR * vR + Ws * (p - pR) / j) / (hR * WR + (p - pR) * (Ws * vR / j + 1 / (rhoR * WR)))
    return v, rs, Vs
lo, hi = pR * (1 + 1e-12), pL
for _ in range(300):
    mid = math.sqrt(lo * hi) if lo > 0 else 0.5 * (lo + hi)
    if rarefaction(mid)[0] > shock(mid)[0]: lo = mid
    else: hi = mid
p = 0.5 * (lo + hi)
v1, rho1 = rarefaction(p); v2, rho2, Vs = shock(p)
print(f"p* = {p:.10g}\nv* = {v1:.10f} (rarefaction side) = {v2:.10f} (shock side)\nrho behind the rarefaction = {rho1:.10g}\nrho of the shell (behind the shock) = {rho2:.10g}\nshock speed = {Vs:.10f}")
