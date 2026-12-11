#!/usr/bin/env python3
"""Phase B report: one table over all finished runs (research plan, M4b).

Reads studies/spacetime-pumping/results/phase_b/summary.csv (written by examples/phase_b.rs)
and prints, per run:
  - EM energy left in the ball after the pulses passed, relative to its peak (P1)
  - GW energy through the spheres R1 < R2 (full sphere and polar caps) and the
    ratio E(R1)/E(R2): 1 for clean radiation; > 1 means energy is lost between
    the spheres (the flux-loss diagnostic of plan §"first look")
  - coherence factor C_K = E_GW(K) / (K · E_GW(1)) against the run with the
    same protocol and K = 1 (P3)
  - J_GW/E_GW · Ω_pattern: sign and size of the radiated angular momentum (P6)
  - frame dragging at the centre: peak and mean while pumping (P4)

Usage: python3 -I studies/spacetime-pumping/tools/phase_b_report.py [summary.csv]
"""
import csv
import math
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "studies/spacetime-pumping/results/phase_b/summary.csv"
rows = list(csv.DictReader(open(path)))
f = lambda r, k: float(r[k])


def key(r):
    return (r["emitters"], r["interval"], r["b"], r["polarisation"], r["h"], r["half"])


singles = {key(r): r for r in rows if r["cycles"] == "1"}

hdr = f"{'run':15} {'K':>2} {'EMleft':>8} {'E_R1':>9} {'E_R2':>9} {'R1/R2':>6} {'q':>5} {'caps':>6} {'C_K':>6} {'JΩ/E':>7} {'ω_peak':>8} {'ω_mean':>8}"
print(hdr)
print("-" * len(hdr))
for r in rows:
    k = int(r["cycles"])
    em_left = f(r, "final_em_ball") / f(r, "peak_em_ball")
    e1, e2 = f(r, "E_gw_sphere_R1"), f(r, "E_gw_sphere_R2")
    c1, c2 = f(r, "E_gw_caps_R1"), f(r, "E_gw_caps_R2")
    omega = 2 * math.pi / (int(r["emitters"]) * float(r["interval"]))
    j_over_e = f(r, "J_gw_sphere_R2") * omega / e2 if e2 else float("nan")
    # Effective fall-off: E(R) ∝ R^(−q). Radiation (h ∝ 1/r) has q = 0; a
    # field h ∝ 1/r^p gives q = 2(p − 1), e.g. q = 4 for a 1/r³ near-zone field.
    q = math.log(e1 / e2) / math.log(7.0 / 5.0)
    base = singles.get(key(r))
    ck = f(r, "E_gw_sphere_R2") / (k * f(base, "E_gw_sphere_R2")) if base and k > 1 else float("nan")
    print(
        f"{r['name']:15} {k:>2} {em_left:8.1e} {e1:9.2e} {e2:9.2e} {e1 / e2:6.2f} {q:5.2f} {c1 / c2:6.2f} "
        f"{ck:6.2f} {j_over_e:7.2f} {f(r, 'omega_peak'):8.3f} {f(r, 'omega_mean_pumping'):8.3f}"
    )
print()
print("R1/R2 ≈ 1 is required before E_GW, C_K and J/E can be trusted (radiation conserves energy between spheres).")
print("q: E(R) ∝ R^-q between the spheres; 0 for radiation, 4 for a 1/r³ near-zone field.")
print("C_K uses the outer sphere R2. JΩ/E ≈ m (the dominant azimuthal mode) for clean rotating radiation.")
