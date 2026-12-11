#!/usr/bin/env python3
"""Phase D: the epsilon ladder of one protocol against its linear partner
(research plan, "Falsification criteria" and Phase D).

Inputs (from studies/spacetime-pumping/examples/phase_d.rs): <dir>/<prefix>*.run and their
outputs <name>.csv, summary.csv, ffi_summary.csv, and the linear partner
lin_<linear>.csv. Every nonlinear run must share the linear run's grid and
protocol apart from the amplitude.

1. Radiation, Delta(eps) = X_nl / (X_lin (A/A_lin)^4) - 1 for the energy and
   J_z radiated through the polar caps (FFI, omega0 = 1; full sphere as a
   check) at each extraction radius. Linear theory makes both exactly ∝ A^4.
   Analytic behaviour means Delta = a + b eps (+ c eps^2): a is the
   discretisation difference (the smallest eps measures it), b the
   second-order coefficient. The fit uses eps <= EPS_FIT; the larger eps
   test for a threshold (residual beyond the quadratic trend).
2. Storage. S(r, t) = J_z(r) - L_z(r) is zero at first order, so the plan's
   Delta = (S - eps S_1)/(eps S_1) is ill-posed (S_1 is only a numerical
   floor). Instead, in units of the train's angular momentum J0 = J_ADM(t=0):
       sigma(r, t) = S(r, t) / J0 (nonlinear) - S_lin(r, t) / J0_lin (linear),
   the gravitational storage beyond linear theory. Second order means
   sigma ∝ eps. Windows, from the protocol: pumping of the sphere r ends at
   t_p(r) = last closest approach + sqrt(r^2 - b^2) + 3 width; H3 is judged
   at t >= t_p(r) + 2R (one light-crossing time of the array).
   * The weakest run (eps <= 1e-4) has no resolvable physical storage: its
     sigma is the difference between the codes' numerics, the same at every
     eps. The storage beyond linear theory is nu = sigma(eps) - sigma(eps_ref).
   * floor(r): max |sigma(eps_ref)| over the late window (conservative).
   * persists: |mean nu| over the late window > 3 floor and > 10% of the
     peak |nu| during pumping.
   H3 supported for the protocol if, for some eps, the storage persists and
   exceeds the floor (plan: plus growth over cycles, which needs K > 1);
   refuted if no eps up to the largest gives a persisting signal.
   Caveat: J_z(r) on a small sphere is gauge dependent (Phase C design);
   the verdict must hold at three resolutions and two boxes (X2) before it
   counts.

Usage: python3 -I studies/spacetime-pumping/tools/phase_d_ladder.py [dir] [prefix] [linear]
   (defaults studies/spacetime-pumping/results/phase_d/, "eps", "linear"). Writes
   <dir>/ladder_<prefix>.csv (one row per eps).
"""
import csv
import math
import os
import sys

DIR = (sys.argv[1].rstrip("/") + "/") if len(sys.argv) > 1 else "studies/spacetime-pumping/results/phase_d/"
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "eps"
LINEAR = sys.argv[3] if len(sys.argv) > 3 else "linear"
# storage measure of the nonlinear runs: S (flat-measure ADM form, default), SK (Komar)
# or SV (Killing-defect volume integral); the last two need runs with komar = true.
# The linear partner always contributes its S (it cancels in nu).
STORAGE = sys.argv[4] if len(sys.argv) > 4 else "S"
assert STORAGE in ("S", "SK", "SV"), STORAGE
EPS_FIT = 1.1e-2
OMEGA0 = "1"


def read_run(name):
    """key -> value of <name>.run (written by the runner with every key)."""
    spec = {}
    for line in open(DIR + name + ".run"):
        line = line.split("#")[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            spec[k.strip()] = v.strip()
    return spec


def series(name):
    try:
        return list(csv.DictReader(open(DIR + name + ".csv")))
    except FileNotFoundError:
        return None


def by_name(path):
    rows = {}
    try:
        for r in csv.DictReader(open(path)):
            rows.setdefault(r["name"], []).append(r)
    except FileNotFoundError:
        pass
    return rows


def last_rows(rows, key=None):
    """The last block of rows for a name (a rerun appends a new block)."""
    if key is None:
        return rows
    out = {}
    for r in rows:
        out[(r[key], r["radius"])] = r
    return out


def fit(xs, ys, deg):
    """Least-squares polynomial fit, coefficients low to high."""
    n = deg + 1
    a = [[sum(x ** (i + j) for x in xs) for j in range(n)] for i in range(n)]
    b = [sum(y * x ** i for x, y in zip(xs, ys)) for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(a[r][c]))
        a[c], a[p], b[c], b[p] = a[p], a[c], b[p], b[c]
        for r in range(n):
            if r != c and a[c][c] != 0:
                f = a[r][c] / a[c][c]
                a[r] = [u - f * v for u, v in zip(a[r], a[c])]
                b[r] -= f * b[c]
    return [b[i] / a[i][i] if a[i][i] != 0 else float("nan") for i in range(n)]


def main():
    lin_name = "lin_" + LINEAR
    if not os.path.exists(DIR + lin_name + ".csv"):
        print(f"linear partner {DIR}{lin_name}.csv missing")
        return
    lin_spec = read_run(LINEAR)
    runs = sorted(
        f[:-4] for f in os.listdir(DIR)
        if f.startswith(PREFIX) and f.endswith(".run") and os.path.exists(DIR + f[:-4] + ".csv")
    )
    summ = by_name(DIR + "summary.csv")
    ffi = by_name(DIR + "ffi_summary.csv")
    ring = float(lin_spec["ring_radius"])
    b_imp = float(lin_spec["impact_parameter"])
    a_lin = float(lin_spec["amplitude"])
    emitters, cycles = int(lin_spec["emitters"]), int(lin_spec["cycles"])
    shots = emitters * cycles
    interval = float(lin_spec["interval"])
    # tilted pumps (tilt_degrees, absent in older run files: 0) travel R cos(a)/cos(theta) to the axis
    cos_tilt = math.cos(math.radians(float(lin_spec.get("tilt_degrees", 0))))
    ca = ring * math.sqrt(1 - (b_imp / ring) ** 2) / cos_tilt
    t_last_ca = (shots - 1) * float(lin_spec["interval"]) + ca
    width = float(lin_spec["width"])
    t_end = float(lin_spec["t_end"])
    for k in ("h", "half", "ring_radius", "impact_parameter", "emitters", "cycles", "interval", "wavelength", "width", "polarisation", "tilt_degrees", "radpower"):
        for name in runs:
            if read_run(name).get(k) != lin_spec.get(k):
                print(f"{name}: {k} = {read_run(name).get(k)} differs from the linear run ({lin_spec.get(k)}): not comparable")
                return

    # ---------------- radiation ----------------
    lin_ffi = last_rows(ffi.get(lin_name, []), "omega0")
    lin_td = {r["radius"]: r for r in summ.get(lin_name, [])}
    radii = sorted({rad for (_, rad) in lin_ffi}, key=float)
    pts = []
    for name in runs:
        rows = summ.get(name)
        if not rows:
            continue
        amp = float(rows[-1]["amplitude"])
        eps = float(rows[-1]["M_ctt"]) / ring
        nl_ffi = last_rows(ffi.get(name, []), "omega0")
        scale = (amp / a_lin) ** 4
        d = {}
        for rad in radii:
            lf, nf = lin_ffi.get((OMEGA0, rad)), nl_ffi.get((OMEGA0, rad))
            if lf is None or nf is None:
                continue
            for col, lab in (("E_caps_ffi", "E caps"), ("J_caps_ffi", "J caps"), ("E_ffi", "E full"), ("J_ffi", "J full")):
                d[(lab, rad)] = float(nf[col]) / (float(lf[col]) * scale) - 1
        pts.append({"name": name, "amp": amp, "eps": eps, "d": d})
    pts.sort(key=lambda p: p["eps"])
    print(f"Phase D ladder '{PREFIX}*' vs {lin_name} in {DIR}: {len(pts)} strengths, "
          f"eps = {', '.join(f'{p['eps']:.2g}' for p in pts)}")
    print(f"\n1. Radiation, Delta(eps) = X_nl / X_lin(A^4) - 1, FFI omega0 = {OMEGA0}")
    print("   " + "eps".rjust(9) + "".join(f"{lab + ' R' + rad:>13}" for lab in ("E caps", "J caps", "E full", "J full") for rad in radii))
    for p in pts:
        print("   " + f"{p['eps']:9.2e}" + "".join(f"{p['d'].get((lab, rad), float('nan')):+13.4%}" for lab in ("E caps", "J caps", "E full", "J full") for rad in radii))
    fits = {}
    small = [p for p in pts if p["eps"] <= EPS_FIT]
    if len(small) >= 2:
        print(f"   fit Delta = a + b eps over eps <= {EPS_FIT:g} ({len(small)} points); "
              "excess = Delta - (a + b eps) at the larger eps, in units of b eps")
        for lab in ("E caps", "J caps", "E full", "J full"):
            for rad in radii:
                xs = [p["eps"] for p in small if (lab, rad) in p["d"]]
                ys = [p["d"][(lab, rad)] for p in small if (lab, rad) in p["d"]]
                if len(xs) < 2:
                    continue
                a, b = fit(xs, ys, 1)
                fits[(lab, rad)] = (a, b)
                big = [p for p in pts if p["eps"] > EPS_FIT and (lab, rad) in p["d"]]
                ex = "  ".join(f"eps {p['eps']:.2g}: {(p['d'][(lab, rad)] - a - b * p['eps']) / (b * p['eps']):+.2f}" for p in big if b != 0)
                print(f"   {lab} R = {rad}: a = {a:+.4%}, b = {b:+.3f}" + (f"; excess {ex}" if ex else ""))

    # ---------------- storage ----------------
    lin = series(lin_name)
    inner = [c[3:] for c in lin[0] if c.startswith("S_r")]
    inner = [r for r in inner if float(r) < ring]  # the ADM sphere sees the packets leave: not a storage probe
    j0_lin = float(lin[0]["adm_jz"])
    lin_t = [float(r["t"]) for r in lin]
    measure = {"S": "S = J_z(r) - L_z(r)", "SK": "S_K = J_Komar(r) - L_z(r)", "SV": "S_V = Killing-defect volume integral"}[STORAGE]
    print(f"\n2. Storage sigma(r, t) = {STORAGE}/J0 (nonlinear) - S/J0 (linear), {measure}")
    windows = {}
    for r in inner:
        rr = float(r)
        t_p = t_last_ca + math.sqrt(max(rr * rr - b_imp * b_imp, 0.0)) + 3 * width
        windows[r] = (t_p, t_p + 2 * ring)
        print(f"   r = {r}: pumping until t_p = {t_p:.2f}, judged over [{t_p + 2 * ring:.2f}, {t_end:g}]")
    sig = {}
    for p in pts:
        s = series(p["name"])
        j0 = float(s[0]["adm_jz"])
        for r in inner:
            ts, vs = [], []
            for row in s:
                t = float(row["t"])
                k = min(range(len(lin_t)), key=lambda i: abs(lin_t[i] - t))
                if abs(lin_t[k] - t) > 1e-9:
                    continue
                ts.append(t)
                vs.append(float(row[STORAGE + "_r" + r]) / j0 - float(lin[k]["S_r" + r]) / j0_lin)
            sig[(p["name"], r)] = (ts, vs)
    # The weakest run (eps <= 1e-4) carries no resolvable physical storage:
    # its sigma is the difference between the two codes' numerics, which is
    # the same at every eps (like the offset a of the radiation). Subtracting
    # it leaves the storage beyond linear theory,
    #     nu(eps, r, t) = sigma(eps, r, t) - sigma(eps_ref, r, t),
    # second order if nu ∝ eps. Floor: the late |sigma(eps_ref)| (conservative:
    # the subtraction removes most of it).
    weak = [p for p in pts if p["eps"] <= 1e-4]
    ref = weak[0] if weak else None
    floor = {}
    for r in inner:
        t_p, t_j = windows[r]
        if ref is None:
            floor[r] = float("nan")
            print(f"   floor(r = {r}): no run with eps <= 1e-4 yet")
            continue
        ts, vs = sig[(ref["name"], r)]
        late = [abs(v) for t, v in zip(ts, vs) if t >= t_j]
        pump = [abs(v) for t, v in zip(ts, vs) if t <= t_p]
        floor[r] = max(late) if late else float("nan")
        print(f"   r = {r}: code difference (eps = {ref['eps']:.0e}): peak {max(pump):.2e} while pumping, late {floor[r]:.2e} = floor")
    print("   storage beyond linear theory nu = sigma - sigma(eps_ref):")
    print("   " + "eps".rjust(9) + "".join(f"{'peak r' + r:>12}{'peak/eps':>10}{'late r' + r:>12}{'late/eps':>10}{'persists':>10}" for r in inner))
    persisting = []
    table = []
    for p in pts:
        line = "   " + f"{p['eps']:9.2e}"
        row = {"name": p["name"], "amplitude": p["amp"], "eps": p["eps"]}
        for (lab, rad), v in sorted(p["d"].items()):
            row[f"Delta_{lab.replace(' ', '_')}_R{rad}"] = v
        for r in inner:
            t_p, t_j = windows[r]
            ts, vs = sig[(p["name"], r)]
            if ref is not None:
                rt, rv = sig[(ref["name"], r)]
                rmap = dict(zip(rt, rv))
                ts, vs = zip(*[(t, v - rmap[t]) for t, v in zip(ts, vs) if t in rmap]) if rmap else ((), ())
            pump = [v for t, v in zip(ts, vs) if t <= t_p]
            late = [v for t, v in zip(ts, vs) if t >= t_j]
            peak = max(pump, key=abs) if pump else float("nan")
            mean = sum(late) / len(late) if late else float("nan")
            fl = floor[r]
            known = bool(late) and not math.isnan(fl) and p is not ref
            pers = known and abs(mean) > 3 * fl and abs(mean) > 0.1 * abs(peak)
            if pers:
                persisting.append((p["eps"], r))
            line += f"{peak:+12.2e}{peak / p['eps']:+10.3f}{mean:+12.2e}{mean / p['eps']:+10.3f}{('yes' if pers else 'no') if known else '-':>10}"
            row.update({f"nu_peak_r{r}": peak, f"nu_late_r{r}": mean, f"floor_r{r}": fl, f"persists_r{r}": int(pers)})
        print(line)
        table.append(row)
    # growth over turns (H3: storage must keep growing over successive cycles)
    if cycles > 1 and ref is not None:
        print(f"   growth over the {cycles} turns: peak |nu|/eps in consecutive pattern periods (one per turn)")
        for r in inner:
            # consecutive, non-overlapping windows of one pattern period each,
            # centred on the mean closest-approach time of the turn's shots
            period = emitters * interval
            mid = [(k * emitters + 0.5 * (emitters - 1)) * interval + ca for k in range(cycles)]
            turns = [(m - 0.5 * period, m + 0.5 * period) for m in mid]
            print(f"   r = {r}: turn windows " + ", ".join(f"[{a:.1f}, {b:.1f}]" for a, b in turns))
            for p, row in zip(pts, table):
                if p is ref:
                    continue
                ts, vs = sig[(p["name"], r)]
                rt, rv = sig[(ref["name"], r)]
                rmap = dict(zip(rt, rv))
                nu = [(t, v - rmap[t]) for t, v in zip(ts, vs) if t in rmap]
                peaks = [max((abs(v) for t, v in nu if a <= t <= b), default=float("nan")) / p["eps"] for a, b in turns]
                for k, pk in enumerate(peaks):
                    row[f"turn{k + 1}_peak_r{r}"] = pk
                # the pass criteria of the resolution series (fixed 10 Dec) use the per-turn RMS
                rms = []
                for a, b in turns:
                    w = [v for t, v in nu if a <= t <= b]
                    rms.append(math.sqrt(sum(v * v for v in w) / len(w)) / p["eps"] if w else float("nan"))
                for k, rm in enumerate(rms):
                    row[f"turn{k + 1}_rms_r{r}"] = rm
                grow = peaks[-1] / peaks[0] if peaks[0] > 0 else float("nan")
                row[f"turn_growth_r{r}"] = grow
                print(f"      eps {p['eps']:9.2e}: " + "  ".join(f"turn {k + 1} {pk:.3f}" for k, pk in enumerate(peaks)) + f"   last/first {grow:.2f}")
                print(f"      {'':13}RMS " + "  ".join(f"turn {k + 1} {rm:.4f}" for k, rm in enumerate(rms)))
    if table:
        keys = list(dict.fromkeys(k for row in table for k in row))
        with open(DIR + f"ladder_{PREFIX}{'' if STORAGE == 'S' else '_' + STORAGE}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(table)
        print(f"   written {DIR}ladder_{PREFIX}.csv")

    # ---------------- verdict ----------------
    print("\n3. H3 for this protocol (one resolution, one box: provisional)")
    if ref is None or not pts:
        print("   no verdict: the floor needs a run with eps <= 1e-4")
    elif persisting:
        print("   storage persists beyond one crossing time above the floor at " +
              ", ".join(f"eps {e:.2g} (r = {r})" for e, r in persisting) +
              ": H3 candidate; test at three resolutions and two boxes (X2)")
    else:
        print(f"   no persisting storage up to eps = {pts[-1]['eps']:.2g}: H3 refuted for this protocol "
              "at this resolution (needs the X2 box test and the resolution study to stand)")


if __name__ == "__main__":
    main()
