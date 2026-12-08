# Phase D results

## ε ladder of the baseline protocol (7–8 Dec 2026)

Run files: `simulation/runs/phase_d/eps*.run` (nonlinear, GPU) and `linear.run` (linear
partner, one run for every ε). Grid h = 0.149, half-width 15 (n = 203), t_end = 24,
24 Gauss–Legendre rings. Analysis: `python3 -I simulation/tools/phase_d_ladder.py`
(writes `ladder_eps.csv`).

- GPU, nonlinear: 945–1697 s per strength (ε = 1e-6 … 0.095); all seven completed.
- Linear partner on 22 CPU threads: 7297 s (`lin_linear`), and the same run on the GPU
  (`lin_linear_gpu`, port module 6): 693 s. Fixed-frequency fluxes identical; time
  series equal to ≤ 3e-7 relative (instantaneous cap torques; ADM sums 3e-11 from the CPU's
  parallel reductions).

Result (provisional: one resolution, one box):

- Radiation analytic up to ε ≈ 0.1: caps energy Δ = a + bε with a = +2.5 / +1.9 %,
  b = −2.2 / −2.5 (R = 8 / 9); excess at ε = 0.03, 0.095 ≤ 0.1 bε. Caps J_z:
  a = −2.7 / −2.4 %, b = +9.5, excess −0.3 bε at ε = 0.095 (saturation, not a threshold).
- Storage beyond linear theory ν(r, t) = S/J0 (nonlinear) − S/J0 (linear) − (same at
  ε = 1e-6): during pumping second order (peak ν/ε = −0.41 at r = 1, −1.7 at r = 2 for
  ε ≤ 2e-3; smaller at larger ε); one crossing time after pumping |ν| ≤ 0.3 % of its
  peak and below the floor (5e-5, 1e-3) at every ε. H3 refuted for this protocol at
  this resolution and box.
