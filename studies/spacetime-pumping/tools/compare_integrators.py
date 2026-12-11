#!/usr/bin/env python3
"""Compare one Phase D point evolved with two time integrators (RK4 and the
low-storage RK of the gpu crate): the Gate C ratios and the storage sigma.

usage: python3 -I studies/spacetime-pumping/tools/compare_integrators.py DIR NL_A LIN_A NL_B LIN_B
  e.g. ... studies/spacetime-pumping/results/phase_d/ eps1e-2 lin_linear lsrk_eps1e-2 lin_lsrk_linear

Printed:
  * FFI E and J at every (omega0, R) for both, and the Gate C ratio
    Delta = X_nl / (X_lin (A_nl/A_lin)^4) - 1 for both integrators: the
    integrator changes Delta by |Delta_A - Delta_B|, to be compared with the
    physics in it (b eps, about 3% at eps = 0.01);
  * the storage sigma(r, t) = S/J0 (nonlinear) - S/J0 (linear) for both and the
    largest difference over the run, against the size of sigma.
"""
import csv
import sys


def last_block(path, name):
    rows = [r for r in csv.DictReader(open(path)) if r["name"] == name]
    # a rerun appends a new block; keep the last occurrence of each key
    out = {}
    for r in rows:
        out[(r.get("omega0"), r["radius"])] = r
    return out


def series(d, name):
    return list(csv.DictReader(open(d + name + ".csv")))


def amplitude(d, name):
    for r in csv.DictReader(open(d + "summary.csv")):
        if r["name"] == name:
            a = float(r["amplitude"])
    return a


def main():
    d, nla, lina, nlb, linb = sys.argv[1:6]
    print(f"Integrator comparison: A = ({nla}, {lina}), B = ({nlb}, {linb})")
    print("\n1. FFI and Gate C ratio Delta = X_nl / (X_lin (A_nl/A_lin)^4) - 1")
    print(f"{'omega0':>7}{'R':>4}{'E_nl A':>13}{'E_nl B':>13}{'rel':>10}{'Delta_E A':>11}{'Delta_E B':>11}{'Delta_J A':>11}{'Delta_J B':>11}")
    worst = 0.0
    fa, fb = last_block(d + "ffi_summary.csv", nla), last_block(d + "ffi_summary.csv", nlb)
    la, lb = last_block(d + "ffi_summary.csv", lina), last_block(d + "ffi_summary.csv", linb)
    sa = (amplitude(d, nla) / amplitude(d, lina)) ** 4
    sb = (amplitude(d, nlb) / amplitude(d, linb)) ** 4
    for key in sorted(fa, key=lambda k: (float(k[0]), float(k[1]))):
        if key not in fb or key not in la or key not in lb:
            continue
        ea, eb = float(fa[key]["E_ffi"]), float(fb[key]["E_ffi"])
        dea = ea / (float(la[key]["E_ffi"]) * sa) - 1
        deb = eb / (float(lb[key]["E_ffi"]) * sb) - 1
        dja = float(fa[key]["J_ffi"]) / (float(la[key]["J_ffi"]) * sa) - 1
        djb = float(fb[key]["J_ffi"]) / (float(lb[key]["J_ffi"]) * sb) - 1
        worst = max(worst, abs(dea - deb), abs(dja - djb))
        print(f"{key[0]:>7}{key[1]:>4}{ea:13.6e}{eb:13.6e}{eb / ea - 1:10.1e}{dea:11.4%}{deb:11.4%}{dja:11.4%}{djb:11.4%}")
    print(f"   largest change of Delta by the integrator: {worst:.2e}")

    print("\n2. Storage sigma(r, t) = S/J0 (nonlinear) - S/J0 (linear)")
    sig = {}
    for tag, nl, lin in (("A", nla, lina), ("B", nlb, linb)):
        s_nl, s_lin = series(d, nl), series(d, lin)
        j0n, j0l = float(s_nl[0]["adm_jz"]), float(s_lin[0]["adm_jz"])
        cols = [c for c in s_nl[0] if c.startswith("S_r")]
        sig[tag] = {c: [(float(a["t"]), float(a[c]) / j0n - float(b[c]) / j0l) for a, b in zip(s_nl, s_lin)] for c in cols}
    for c in sig["A"]:
        a, b = sig["A"][c], sig["B"][c]
        n = min(len(a), len(b))
        peak = max(abs(v) for _, v in a[:n])
        diff = max(abs(x[1] - y[1]) for x, y in zip(a[:n], b[:n]))
        print(f"   r = {c[3:]:>4}: max |sigma| {peak:.3e}, max |sigma_A - sigma_B| {diff:.3e} ({diff / peak:.1e} of the peak)")


if __name__ == "__main__":
    main()
