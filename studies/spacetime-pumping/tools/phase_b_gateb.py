#!/usr/bin/env python3
"""Gate B evaluation from the multi-sphere Phase B runs (research plan).

For each run with six extraction spheres (R = 4..9) the time-integrated GW
energy and z-angular momentum through each sphere are fitted as
    X(R) = X_rad + c R^(−q)
(radiation is the R-independent part). Prints per run: E_rad, J_rad,
J_rad·Ω_pattern/E_rad (P6: sign and mode), coherence C_K = E_rad(K)/(K E_rad(1))
(P3), late-time flux at R = 9 relative to its peak (P5: nothing lingers), and
the quasi-static frame dragging ω_qs peak and mean while pumping (P4).

Usage: python3 -I studies/spacetime-pumping/tools/phase_b_gateb.py
"""
import csv
import math

DIR = "studies/spacetime-pumping/results/phase_b/"
RADII = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
RUNS = {  # name: (cycles, interval, impact parameter)
    "baseline_radii": (1, 0.75, 1.0),
    "k2_radii": (2, 0.75, 1.0),
    "k3_radii": (3, 0.75, 1.0),
    "slow_k1_radii": (1, 3.0, 1.0),
    "slow_k2_radii": (2, 3.0, 1.0),
    "b2_radii": (1, 0.75, 2.0),
}
N_EMITTERS = 4


def load(name):
    rows = list(csv.DictReader(open(DIR + name + ".csv")))
    return rows, [float(r["t"]) for r in rows]


def integral(rows, t, key):
    v = [float(r[key]) for r in rows]
    return sum(0.5 * (v[i] + v[i - 1]) * (t[i] - t[i - 1]) for i in range(1, len(t)))


def fit(values):
    """Best X_rad, c, q for X(R) = X_rad + c R^-q (grid search in q)."""
    best = None
    for qi in range(50, 1001):
        q = qi / 100.0
        xs = [r ** (-q) for r in RADII]
        mx, mv = sum(xs) / 6, sum(values) / 6
        sxx = sum((x - mx) ** 2 for x in xs)
        c = sum((x - mx) * (v - mv) for x, v in zip(xs, values)) / sxx
        a = mv - c * mx
        res = sum((a + c * x - v) ** 2 for x, v in zip(xs, values))
        if best is None or res < best[0]:
            best = (res, a, c, q)
    return best


results = {}
print(f"{'run':15} {'E_rad':>10} {'q_E':>5} {'J_rad':>10} {'JΩ/E':>7} {'late/peak':>9} {'ω_qs peak':>9} {'ω_qs mean':>9}")
for name, (k, dt, b) in RUNS.items():
    try:
        rows, t = load(name)
    except FileNotFoundError:
        continue
    es = [integral(rows, t, f"P_sphere_R{r:g}") for r in RADII]
    js = [integral(rows, t, f"tau_sphere_R{r:g}") for r in RADII]
    _, e_rad, _, q_e = fit(es)
    _, j_rad, _, _ = fit(js)
    omega_p = 2 * math.pi / (N_EMITTERS * dt)
    p9 = [float(r["P_sphere_R9"]) for r in rows]
    late = abs(p9[-1]) / max(abs(x) for x in p9)
    w = [float(r["omega_qs"]) for r in rows]
    t_last_fire = (N_EMITTERS * k - 1) * dt
    pump = [w[i] for i in range(len(t)) if 0 <= t[i] <= t_last_fire + 3.0]
    results[name] = e_rad
    print(f"{name:15} {e_rad:10.3e} {q_e:5.2f} {j_rad:10.3e} {j_rad * omega_p / e_rad:7.2f} {late:9.1e} "
          f"{max(w, key=abs):9.3f} {sum(pump) / len(pump):9.3f}")

print()
for name, base, k in [("k2_radii", "baseline_radii", 2), ("k3_radii", "baseline_radii", 3), ("slow_k2_radii", "slow_k1_radii", 2)]:
    if name in results and base in results:
        print(f"C_{k} ({name} vs {base}) = {results[name] / (k * results[base]):.2f}")
