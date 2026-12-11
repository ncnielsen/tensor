#!/usr/bin/env python3
"""Summarise the "Apples with Apples" testbed runs (nr-run testbed).

    python3 -I benchmarks/tools/testbeds.py benchmarks/results/testbeds

For every configuration directory and test: how far each resolution got (completed to
T, or the crash time), the Hamiltonian-constraint maximum H∞ at chosen times, the error
against the exact solution, and convergence factors e(ρ)/e(2ρ) between resolutions (16
for 4th order, 4 for 2nd order, the paper's convention). For robust stability: the growth
of H∞ from t = 10 to the end, per resolution (no exponential growth is the criterion).
Writes <dir>/summary.md as well as printing it. Standard library only.
"""
import csv
import math
import os
import sys

TESTS = ["robust-stability", "linear-wave", "gauge-wave-0.01", "gauge-wave-0.1"]
TIMES = [10, 100, 1000]


def load(path):
    with open(path) as f:
        if f.readline().startswith("#"):
            return []
        f.seek(0)
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def at(rows, t):
    for r in rows:
        if abs(r["t"] - t) < 1e-6:
            return r
    return None


def fmt(x):
    return "—" if x is None or not math.isfinite(x) else f"{x:.2e}"


def main(root):
    out = []
    for cfg in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
        out.append(f"## {cfg}\n")
        for test in TESTS:
            runs = {}
            for f in os.listdir(os.path.join(root, cfg)):
                if f.startswith(test + "_") and f.endswith(".csv"):
                    rho = int(f.rsplit("_rho", 1)[1][:-4])
                    rows = load(os.path.join(root, cfg, f))
                    if rows:  # skip placeholders of runs still in progress elsewhere
                        runs[rho] = rows
            if not runs:
                continue
            out.append(f"### {test}\n")
            out.append("| ρ | last finite output, t | status | " + " | ".join(f"H∞ t={t}" for t in TIMES) + " | " + " | ".join(f"error t={t}" for t in TIMES) + " |")
            out.append("|---|---|---|" + "---|" * (2 * len(TIMES)))
            for rho in sorted(runs):
                rows = runs[rho]
                last = rows[-1]["t"]
                h = [at(rows, t)["H_linf"] if at(rows, t) else None for t in TIMES]
                e = [at(rows, t)["error"] if at(rows, t) else None for t in TIMES]
                # completed without infinities is not the same as passing: flag constraint blow-up
                end_h = rows[-1]["H_linf"]
                status = "crashed" if last < 999 else ("diverged (H∞ > 1e-3)" if end_h > 1e-3 else "ok")
                out.append(f"| {rho} | {last:g} | {status} | " + " | ".join(map(fmt, h)) + " | " + " | ".join(map(fmt, e)) + " |")
            rhos = sorted(runs)
            conv = []
            for a, b in zip(rhos, rhos[1:]):
                for t in TIMES:
                    ra, rb = at(runs[a], t), at(runs[b], t)
                    if ra and rb and rb["error"] > 0:
                        conv.append(f"ρ {a}→{b}, t = {t}: error ratio {ra['error'] / rb['error']:.1f}, H∞ ratio {ra['H_linf'] / max(rb['H_linf'], 1e-300):.1f}")
            if conv:
                out.append("\nConvergence factors (16 = 4th order): " + "; ".join(conv) + "\n")
            if test == "robust-stability":
                g = []
                for rho in rhos:
                    r10, rl = at(runs[rho], 10), runs[rho][-1]
                    if r10:
                        g.append(f"ρ = {rho}: H∞ ×{rl['H_linf'] / r10['H_linf']:.2f} from t = 10 to {rl['t']:g}")
                out.append("Growth: " + "; ".join(g) + "\n")
    text = "\n".join(out) + "\n"
    with open(os.path.join(root, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results/testbeds")
