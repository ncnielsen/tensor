#!/usr/bin/env python3
"""The radial-mode frequencies of a TOV star from the central density over time (output of the
example tov_oscillation): mean and linear trend removed, Hann window, discrete Fourier transform,
peaks refined by parabolic interpolation. Frequencies in kHz for M_sun units (G = c = M_sun = 1:
time unit 4.925490947e-6 s).

    tov_frequency.py FILE [t_start]"""
import math, sys
T_UNIT = 4.925490947e-6
rows = [l.split(",") for l in open(sys.argv[1]) if l.strip() and l[0] != "#"]
t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
t = [float(r[0]) for r in rows if float(r[0]) >= t0]
x = [float(r[1]) for r in rows if float(r[0]) >= t0]
n = len(t); dt = t[1] - t[0]
mt, mx = sum(t) / n, sum(x) / n
slope = sum((a - mt) * (b - mx) for a, b in zip(t, x)) / sum((a - mt) ** 2 for a in t)
y = [(b - mx - slope * (a - mt)) * 0.5 * (1 - math.cos(2 * math.pi * i / (n - 1))) for i, (a, b) in enumerate(zip(t, x))]
nf = 8 * n  # zero padding for a smooth spectrum
def power(k):
    re = sum(v * math.cos(2 * math.pi * k * i / nf) for i, v in enumerate(y))
    im = sum(v * math.sin(2 * math.pi * k * i / nf) for i, v in enumerate(y))
    return re * re + im * im
fmax_khz = 10.0
kmax = int(fmax_khz * 1e3 * T_UNIT * nf * dt) + 2
p = [power(k) for k in range(kmax)]
peaks = [k for k in range(2, kmax - 1) if p[k] > p[k - 1] and p[k] >= p[k + 1]]
peaks.sort(key=lambda k: -p[k])
print(f"{n} samples, dt = {dt}, span {t[-1] - t[0]:.0f} M; resolution {1 / ((t[-1] - t[0]) * T_UNIT) / 1e3:.3f} kHz")
npk = int(sys.argv[3]) if len(sys.argv) > 3 else 3
for k in sorted(peaks[:npk]):
    a, b, c = p[k - 1], p[k], p[k + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c)
    f = (k + d) / (nf * dt)
    print(f"peak: {f:.6f} /M = {f / T_UNIT / 1e3:.3f} kHz (relative power {b / p[peaks[0]]:.2f})")
