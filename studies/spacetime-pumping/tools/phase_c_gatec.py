#!/usr/bin/env python3
"""Gate C evaluation of the Phase C runs (research plan, "Phase C design").

Reads studies/spacetime-pumping/results/phase_c/summary.csv and the per-run time series.

1. Radiation, nonlinear vs linear: the linear code's energy scales exactly as
   A^4 and its angular momentum as A^4, so the linear run at one amplitude A0
   predicts every amplitude: E_lin(A) = E_lin(A0) (A/A0)^4. The relative
   difference d(A) = E_nl(A)/E_lin(A) - 1 must be a + b eps with eps ∝ A^2
   (truncation plus a nonlinear part): with strengths 1:2:4 the step ratio
   (d_4 - d_2)/(d_2 - d_1) must be 2. Reported for the full spheres and the
   polar caps at each extraction radius.
2. Conservation: ADM mass and J_z drift relative to t = 0 before anything can
   reach the ADM sphere (t < t_cons), and the constraint monitor |Θ|.
3. Storage probe: J_z on the inner spheres at the end, nonlinear vs linear
   (scaled by A^2, as J itself is quadratic in the field).
4. Fit d(eps) = a + b eps by least squares (eps = M_CTT / ring radius 3):
   a is the eps -> 0 difference between the two discretisations (should
   shrink with resolution), b the nonlinear coefficient.
5. EM energy budget: the light's energy inside the ADM sphere lost to grid
   dissipation by T_CONS (column em_energy, if present).

6. The same comparison for the fixed-frequency fluxes (ffi_summary.csv) at
   each cut-off omega0; Gate C uses the caps at omega0 = 1, omega0 = 2 as check.

Usage: python3 -I studies/spacetime-pumping/tools/phase_c_gatec.py [suffix] [dir]
   (suffix "_coarse" default; dir studies/spacetime-pumping/results/phase_c/ default)
"""
import csv
import sys

SUFFIX = sys.argv[1] if len(sys.argv) > 1 else "_coarse"
DIR = (sys.argv[2].rstrip("/") + "/") if len(sys.argv) > 2 else "studies/spacetime-pumping/results/phase_c/"
AMPS = ["0.03", "0.042426", "0.06"]
LIN_AMP = "0.042426"
RING = 3.0
T_CONS = 4.0


def summary():
    rows = {}
    try:
        for r in csv.DictReader(open(DIR + "summary.csv")):
            rows.setdefault(r["name"], []).append(r)
    except FileNotFoundError:
        pass
    return rows


def series(name):
    try:
        return list(csv.DictReader(open(DIR + name + ".csv")))
    except FileNotFoundError:
        return None


def ffi_summary():
    """{name: {omega0: [rows per radius]}} from ffi_summary.csv."""
    rows = {}
    try:
        for r in csv.DictReader(open(DIR + "ffi_summary.csv")):
            rows.setdefault(r["name"], {}).setdefault(r["omega0"], []).append(r)
    except FileNotFoundError:
        pass
    return rows


def compare(s, lin, keys, title):
    print(title)
    for key, label in keys:
        compare_key(s, lin, key, label)


def compare_key(s, lin, key, label):
    for k, lrow in enumerate(lin):
        radius = lrow["radius"]
        d = []
        for a in AMPS:
            nl = s.get("base_a" + a + SUFFIX)
            if nl is None:
                d.append(None)
                continue
            scale = (float(a) / float(LIN_AMP)) ** 4
            pred = float(lrow[key]) * scale
            d.append(float(nl[k][key]) / pred - 1.0 if pred != 0 else None)
        txt = ", ".join("—" if v is None else f"{v:+.4f}" for v in d)
        ratio = ""
        if None not in d and d[1] != d[0]:
            ratio = f"   step ratio {(d[2] - d[1]) / (d[1] - d[0]):.2f} (expect 2)"
            eps = [float(s["base_a" + a + SUFFIX][0]["M_ctt"]) / RING for a in AMPS]
            me, md = sum(eps) / 3, sum(d) / 3
            b = sum((e - me) * (v - md) for e, v in zip(eps, d)) / sum((e - me) ** 2 for e in eps)
            ratio += f"; fit a = {md - b * me:+.4f}, b = {b:+.2f}"
        print(f"  {label:6} R = {radius}: linear {float(lrow[key]):.4e} at A = {LIN_AMP}; nonlinear/linear − 1 = {txt}{ratio}")


s = summary()
lin = s.get("lin_base_a" + LIN_AMP + SUFFIX)
print(f"Phase C, grid '{SUFFIX or 'fine'}', {DIR}")
if lin is None:
    print("  linear run missing")
else:
    compare(s, lin, [("E_rad", "E full"), ("E_caps", "E caps"), ("J_rad", "J full"), ("J_caps", "J caps")], " time domain:")
f = ffi_summary()
lin_f = f.get("lin_base_a" + LIN_AMP + SUFFIX, {})
for w0, lrows in lin_f.items():
    # reshape to {name: rows} for this omega0, with M_ctt from summary.csv for the fit
    sw = {}
    for a in AMPS:
        nm = "base_a" + a + SUFFIX
        if nm in f and w0 in f[nm]:
            sw[nm] = [dict(r, M_ctt=s[nm][0]["M_ctt"]) for r in f[nm][w0]] if nm in s else f[nm][w0]
    compare(sw, lrows, [("E_ffi", "E full"), ("E_caps_ffi", "E caps"), ("J_ffi", "J full"), ("J_caps_ffi", "J caps")], f" FFI, omega0 = {w0}:")

print()
for a in AMPS:
    for name in ["base_a" + a + SUFFIX, "lin_base_a" + a + SUFFIX]:
        ts = series(name)
        if not ts:
            continue
        t = [float(r["t"]) for r in ts]
        m = [float(r["adm_mass"]) for r in ts]
        j = [float(r["adm_jz"]) for r in ts]
        early = [i for i in range(len(t)) if t[i] <= T_CONS]
        dm = max(abs(m[i] / m[0] - 1) for i in early)
        dj = max(abs(j[i] / j[0] - 1) for i in early)
        th = max(float(r["theta_rms"]) for r in ts)
        inner = [k for k in ts[0] if k.startswith("jz_r")]
        fin = ", ".join(f"{k} = {float(ts[-1][k]):+.3e}" for k in inner)
        if "em_energy" in ts[0]:
            u = [float(r["em_energy"]) for r in ts]
            fin += f"; EM energy lost by t = {T_CONS}: {1 - u[early[-1]] / u[0]:.2%}"
        print(f"  {name:28} M0 = {m[0]:.5e}, J0 = {j[0]:.4e}; drift to t = {T_CONS}: M {dm:.1e}, J {dj:.1e}; max|Θ| {th:.1e}; end: {fin}")
