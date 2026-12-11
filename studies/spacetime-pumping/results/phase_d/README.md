# Phase D results

## ε ladder of the baseline protocol (7–8 Dec 2026)

Run files: `studies/spacetime-pumping/runs/phase_d/eps*.run` (nonlinear, GPU) and `linear.run` (linear
partner, one run for every ε). Grid h = 0.149, half-width 15 (n = 203), t_end = 24,
24 Gauss–Legendre rings. Analysis: `python3 -I studies/spacetime-pumping/tools/phase_d_ladder.py`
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

## Confirmation: three resolutions and the box test X2 (8 Dec 2026)

Sets `c_` (h = 0.2, ±15), `x_` (h = 0.2, ±22.5) and `f_` (h = 0.12, ±15; h = 0.1 at ±15 does
not fit the 24 GB GPU), each ε ≈ 1e-6, 1e-3, 1e-2, 3e-2, 0.095 plus the linear partner on
the GPU. Evaluate with `phase_d_ladder.py studies/spacetime-pumping/results/phase_d/ <c|x|f>_eps <c|x|f>_linear`.

| | h = 0.2 | h = 0.2, ±22.5 | h = 0.149 | h = 0.12 |
|---|---|---|---|---|
| a, caps energy R8 / R9 | +5.1 / +3.9 % | +5.1 / +3.8 % | +2.5 / +1.9 % | +1.2 / +0.9 % |
| b, caps energy | −1.0 / −1.2 | | −2.2 / −2.5 | −2.6 / −2.9 |
| a, caps J_z | −7.9 / −6.7 % | −7.8 / −6.6 % | −2.7 / −2.4 % | −1.4 / −1.3 % |
| b, caps J_z | +16 / +15 | | +9.5 / +9.5 | +10.3 / +9.9 |
| peak ν/ε, r = 2 (ε = 1e-3) | −3.3 | −3.2 | −1.7 | −1.1 |
| late ν/ε, r = 2 (all ε) | ≤ 0.001 | ≤ 0.001 | ≤ 0.001 | ≤ 0.002 |
| floor r = 2 (late, ε = 1e-6) | 1.1e-3 | 2.0e-5 | 1.0e-3 | 9.7e-4 |

- Box test X2: moving the boundary out by 1.5 changes the radiation offsets by ≤ 0.25 % and the
  storage peak by 5 %, and lowers the storage floor 50-fold (the old floor was the boundary).
  Nothing persists against the lower floor either.
- Radiation: the offsets shrink with resolution (2nd–3rd order); b converges (energy ≈ −3,
  J_z ≈ +10). No threshold at any resolution: at ε = 0.095 the energy is within 0.02 bε of
  the line at h = 0.12; J_z falls below it (saturation).
- Storage: the transient peak shrinks with resolution (Richardson: about −0.1 ε at r = 2 in
  the continuum, i.e. mostly discretisation error); one crossing time after pumping it is
  gone at every ε, resolution and box.

**Verdict: H3 is refuted for the baseline protocol (K = 1, linear polarisation).**

## Low-storage RK check (9 Dec 2026)

`lsrk_eps1e-2` and `lin_lsrk_linear`: the ladder point ε ≈ 10⁻² and the linear partner of
the first ladder (h = 0.149, ±15) again, with `integrator = lsrk` (GPU, Carpenter–Kennedy
2N-storage RK) instead of RK4. Compare with
`python3 -I studies/spacetime-pumping/tools/compare_integrators.py studies/spacetime-pumping/results/phase_d/ eps1e-2 lin_linear lsrk_eps1e-2 lin_lsrk_linear`:

| | RK4 vs low-storage RK |
|---|---|
| FFI energy, both codes | +2.4 … +3.1e-4 (relative), alike in both |
| Gate C Δ (E and J, ω₀ = 0.5, 1, 2; R = 8, 9) | changes by ≤ 2.1e-4 (Δ itself: 3–23%) |
| storage σ, r = 1 / 2 / 9.5 | ≤ 0.3% / 0.4% / 0.8% of its peak |

The integrator is far below every signal of the ladders. Run times (1233 s, 2561 s) are not
comparable with RK4: both shared iconia with the GPU queue and the CPU queue.

The pump-rate-2 ladder runs with it on the GPU (`r2g_*`, end of `queue_cycles.sh`) and
with RK4 on the CPU (`r2c_*`, `queue_rate2_cpu.sh`).


## Queue 2: several turns, circular polarisation, slower pumping (8–9 Dec 2026)

h = 0.149 (n = 203 for K = 1, larger boxes for K > 1), one resolution, one box each.
`python3 -I studies/spacetime-pumping/tools/phase_d_ladder.py studies/spacetime-pumping/results/phase_d/ <p>_eps <p>_linear`
for p = k3, k2, cp1, cm1, r15 (tables in `ladder_<p>_eps.csv`).

| protocol | ε range | b, caps energy (R 8/9) | peak ν/ε, r = 2 (weakest) | late \|ν\|/ε, every ε | persists |
|---|---|---|---|---|---|
| K = 3 turns (`k3`) | 6e-3 … 0.27 | −1.7 / −1.5 | −0.64 | ≤ 0.003 | no |
| K = 2 turns (`k2`) | 4e-3 … 0.18 | −1.7 / −1.7 | −0.83 | ≤ 0.002 | no |
| circular+ (`cp1`) | 2e-3 … 0.095 | −2.3 / −2.6 | −0.17 | ≤ 0.002 | no |
| circular− (`cm1`) | same | same | same | same | no |
| rate 0.5×, K = 2 (`r15`) | 4e-3 … 0.19 | −0.8 / −0.6 | −0.49 | ≤ 0.002 | no |

* **No storage after pumping in any protocol**, up to ε = 0.27 (K = 3, lapse minimum
  0.56). H3 is refuted for each, provisionally (one resolution and box each; the baseline
  needed both studies only to confirm the same answer).
* **Turn by turn.** At weak ε the transient storage peak per turn grows sublinearly
  (K = 3, r = 2: 0.35, 0.54, 0.64 in units of ε; increments 0.18, 0.10) and at strong ε it
  falls from turn to turn (last/first 0.3–0.9). It saturates, and it is gone one crossing
  time after the last turn.
* **Radiation** stays analytic (energy within ≈ 0.3 bε of the line up to the strongest
  point; no threshold). The cap J_z offsets of the multi-turn runs are large (up to 70%):
  with several turns the cap J_z is a small difference of large numbers and is not used
  for conclusions.
* **Polarisation: circular+ and circular− are exact mirror images.** Their time series agree
  to 1e-11 (ADM J_z, storage, EM energy), while linear polarisation differs by up to 20%.
  The packets travel in the ring plane, so each photon spin points along its in-plane
  direction of travel and has no z component; helicity reversal is the reflection
  z → −z, which leaves J_z unchanged. These runs compare circular with linear light; they
  do not test pumping with photon spin. That needs packets with an out-of-plane direction.

## Out-of-plane spin pump (queued 9 Dec 2026)

`sa_*` (photon spin aligned with the ring's rotation) and `sn_*` (anti-aligned): emitters
alternately tilted ±30° (`tilt_degrees = 30`), helicity locked to the tilt
(`polarisation = spin-aligned` / `spin-anti`), caps within 37° of the poles (`cap_cos = 0.8`),
t_end = 25, otherwise as `cp1_*`. Coarse check of the initial data (h = 0.39): J_ADM =
5.41e-3 (aligned), 4.19e-3 (anti), 4.80e-3 expected orbital part; equal mass. Evaluate each
with `phase_d_ladder.py studies/spacetime-pumping/results/phase_d/ sa_eps sa_linear` (and `sn`), then compare
the late storage of the two.

## Pump rate 1.5× (`r05_*`, 9 Dec 2026)

Interval 0.5 (baseline 0.75), K = 3, h = 0.11, ±14, t_end 26; ε = 0.0055 … 0.25.
`phase_d_ladder.py studies/spacetime-pumping/results/phase_d/ r05_eps r05_linear` (table: `ladder_r05_eps.csv`).

* **No storage after pumping** at any ε (late |ν|/ε ≤ 0.003; up to ε = 0.25).
* **Radiation** analytic: caps energy b = −1.8 / −1.9, within 0.2 bε of the line at ε = 0.25;
  the J_z radiation falls below the line (saturation). No threshold.
* **New: the transient grows turn by turn without saturating.** Peak |ν|/ε per turn, r = 2:
  0.23 → 0.52 → 1.06 at ε = 0.0055 (×4.6; r = 1: ×7.5), ×1.7 at ε = 0.08, ×2.3 at
  ε = 0.25. At the baseline rate (K = 3) it saturated (0.35 → 0.54 → 0.64) and fell from
  turn to turn at strong ε. Not storage (it vanishes one crossing time after pumping), and
  partly geometric (faster firing puts more packets inside the sphere at once), but the
  first protocol where the transient does not level off within three turns. Open: does it
  level off with more turns (K = 6 at this rate), and does it grow faster at rate 2×
  (queued)? One resolution and box only; a single weak-ε point.

## Spin pump: aligned against anti-aligned (`sa_*`, `sn_*`, 10 Dec 2026)

Tilt 30°, K = 1, h = 0.15; equal mass (M0 = 5.969e-3 at A of eps2e-3), J0 = 5.41e-3 (aligned)
and 4.19e-3 (anti). `phase_d_ladder.py … sa_eps sa_linear` and `… sn_eps sn_linear`.

* **No storage after pumping** in either (late |ν|/ε ≤ 0.001 up to ε = 0.095).
* **Clean second order:** peak ν/ε at r = 2 is −0.25, −0.22, −0.21, −0.24 (aligned) and
  −0.31, −0.26, (+0.21), −0.25 (anti) from ε = 0.002 to 0.095. The sign flip of one anti point
  is the extremum picking the other lobe.
* **The spin does not matter.** In absolute terms (ν·J0) the transient is the same within 4%:
  1.37e-3 against 1.32e-3 per unit ε at the weakest point. The difference in ν/ε is just the
  normalisation by J0. The nonlinear transient follows the energy, not the photon spin.
* Radiation analytic in both: caps energy b = −1.9 / −2.3 (aligned) and −2.4 / −2.7 (anti);
  excess ≤ 0.5 bε at ε = 0.095.

## Pump rate 1.5×: weak-ε scaling (`r05_eps1e-3`, `r05_eps5e-3`, 10 Dec 2026)

The test for the turn-by-turn growth (see "Pump rate 1.5×" above). Peak per turn at r = 2,
in units of ε:

| ε | turn 1 | turn 2 | turn 3 | ×  |
|---|---|---|---|---|
| 0.0028 | 0.238 | 0.485 | 1.136 | 4.8 |
| 0.0055 | 0.230 | 0.519 | 1.064 | 4.6 |
| 0.014  | 0.222 | 0.460 | 0.749 | 3.4 |
| 0.027  | 0.207 | 0.318 | 0.260 | 1.25 |

* At the two weakest points the growth is the same, turn by turn, to within 7%. It scales
  exactly as a second-order effect does. It is not noise from the code difference, which does
  not scale with ε and has been subtracted.
* The earlier mismatch (ν/ε −1.13 against −0.32) is saturation: the weak regime ends near
  ε ≈ 0.01. Above it the third turn is suppressed first.
* This rules out noise, not discretisation error: truncation error of the nonlinear terms
  also scales as ε². The resolution check (`r05f_*`) decides between physics and
  discretisation.

## Komar check of the storage (design and queue, 10 Dec 2026)

Is the turn-by-turn growth at rate 1.5 an artefact of how J_z(r) is measured? Two new
measures on the inner spheres, run-file key `komar = true` (nonlinear code; columns
`jk_r*`, `SK_r*`, `SV_r*` appended to the time series):

* **J_K, Komar:** (1/8π)∮ K_ij φ^i s^j dA with the curved normal and area,
  integrand √γ K_i^k φ^i n_k. The production J_z uses the flat normal and area, which
  misses the conformal factor at second order. Unit test: Bowen–York spin on
  ψ = 1 + 0.3e^{−r²/4}; J_K = spin to 1e-5, flat form 6% low.
* **S_V, Killing-defect storage:** (1/16π)∫√γ (K^ij − Kγ^ij)(L_φγ)_ij d³x inside r. The
  momentum constraint gives J_K = L_z + S_V + (constraint residual). So S_V is the storage
  with no constraint violation in it, and S_K − S_V is the constraint-violation part. It
  vanishes identically for conformally flat maximal data. Pipeline test at t = 0: S_V = 1e-25,
  against S_K = −2.4e-6 (h = 0.4), which is pure numerical error.

Runs: `r05k_eps1e-6`, `r05k_eps1e-3`, `r05k_eps2e-3` (as r05, plus komar; ~3 h, after
k6r05), and the `r05f_*` nonlinear points (h = 0.085) now with komar too. Analysis:
`phase_d_ladder.py DIR r05k_eps r05_linear SV` (or `SK`). The linear partner cancels in ν.

Reading: growth present in S_V at the same size → geometric, so physical or truncation
(r05f decides). Absent from S_V → it lives in the other two parts of
S = S_V + (S_K − S_V) + (S − S_K): S_K − S_V is constraint residual plus the mismatch between
sphere quadrature and staircase volume cut. S − S_K is *not* an error: it is the legitimate
second-order difference between the flat-measure and Komar forms (review F2, corrected 10 Dec).

## Pump rate 1.5×, six turns: the growth levels off (`k6r05_*`, 10 Dec 2026)

Same pump as `r05_*` (interval 0.5, amplitude 0.042426 for the ε ladder point), but K = 6
turns, a box of half-width 18 instead of 14, t_end 32, and the low-storage RK. Four of five
points are done: linear, eps1e-6, eps2e-3 (ε = 0.0107) and eps3e-2 (ε = 0.155). The
strongest point (eps5e-2) is still queued. ε = M/R counts every pulse, so the same amplitude
gives about twice the ε of K = 3; J0 is 1.90× larger.

Peak of the storage beyond linear theory per turn at r = 2, as ν/ε and in absolute terms
(ν·J0, units 1e-5, the same amplitude in both runs):

| run | turn 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| K = 6, ν/ε (ε = 0.0107) | 0.084 | 0.141 | 0.259 | 0.265 | 0.236 | 0.304 |
| K = 6, ν·J0 | 2.60 | 4.36 | 8.01 | 8.20 | 7.30 | 9.41 |
| K = 3, ν·J0 (`r05_eps2e-3`) | 1.92 | 4.33 | 8.88 | | | |

At r = 1: 0.010, 0.038, 0.063, 0.064, 0.065, 0.063. At ε = 0.155 the per-turn peak is flat
from turn 1 (0.033 … 0.029): saturated, as at strong ε with K = 3.

* **The amplitude stops growing after three turns** and holds a plateau over turns 3 to 6,
  at r = 1 and r = 2. It does not run away. Three turns last 6 time units, one ring crossing
  time 2R. *Corrected 10 Dec after review:* I first called this a "leaky store" that fills
  until outflow balances inflow. The signed series rules that out. ν is a **zero-mean
  oscillation at the pulse rate** (8 sign changes per turn; the per-turn mean is 1–5% of the
  RMS), so nothing is stored even while pumping. What grows and levels off is the amplitude
  of this oscillation. Peak |ν| is also the wrong summary: it is under-sampled (4.6 samples
  per 0.5 period). Use the per-turn RMS from now on. Per-turn RMS of ν/ε at r = 2:
  r05_eps1e-3: 0.110, 0.188, 0.568, 0.836, then 0.398 after pumping; k6r05_eps2e-3: 0.037, 0.062,
  0.135, 0.182, 0.171, 0.183, 0.193.
* **The first three turns reproduce** between the two runs, despite the different
  integrator and box: turns 2 and 3 agree within 1% and 10%. Turn 1 differs by 35%; it is
  the smallest and the most affected by the subtracted code difference.
* Caveat: at this ε the peak ν (3.3e-3 of J0) is of the same size as the subtracted code
  difference (2.4e-3). This sharpens the question but doesn't decide physics against
  discretisation: a truncation error fed by the same flow would plateau the same way. The
  resolution check (`r05f_*`) and the Komar storage S_V (`r05k_*`) still decide.
* No storage after pumping: H3 stays refuted for this protocol (provisional, one
  resolution).


## Review by Claude Fable 5.2 and what changed (10 Dec 2026)

An independent review (`REVIEW_fable.md` in the repo root) of the Komar code, the rate-1.5
analysis and the remaining queue. Accepted and done:

* **ν is a zero-mean oscillation, not a store** (see the six-turn section, corrected). Its
  per-turn pattern follows the subtracted code difference Σ_ref closely: Σ(ε, t) ≈
  (1 + aε)·Σ_ref(t + bε) fits with R² 0.91–1.00. That is suggestive of an ε-proportional
  rescaling or delay of a first-order error pattern, not a proof. The burden is now on the
  physical reading.
* **S_V tested against non-zero values** (F1). Before, S_V was only tested where it vanishes,
  which any sign or factor passes. Two new tests in `solver/src/z4c_grid.rs`:
  - Manufactured conformally flat data with an off-axis ψ and a non-zero K: S_V matches the
    closed form −(1/2π)∫ψ⁶Kφ·∂ln ψ to 2e-5.
  - Bowen–York spin in stretched coordinates (φ not Killing), puncture outside the sphere: the
    momentum constraint gives J_K = S_V. Measured agreement 0.06–0.25% at n = 64, 96, 128, with
    S_V = −0.0129 (6% of the spin).

  Sign and 1/16π are confirmed against the physics.
* **Reading S_V (F3).** S_V is bilinear in (K, L_φγ), so it has no first-order part, not even
  a numerical one. It needs neither the linear partner nor the ε_ref subtraction. The test is
  whether S_V(t)/J0² is the same curve at ε_ref, 0.0028 and 0.0055. The ladder tool's printed σ
  for `SV` (it subtracts the linear S) is not meaningful, although ν is unaffected.
* **A third resolution** (`r05c_*`, h = 0.149, with komar; about a third of an h = 0.11 run)
  queued before r05f. This gives the series 0.149, 0.11, 0.085, as the baseline had.
* **r05f's saturated points** (eps1e-2, eps1e-1) moved to the end of the GPU queue. They add
  least to the open question.
* **Gauge is a required branch, not a "next lever".** At second order S_V, S and S_K are
  quasi-local, gauge-dependent quantities at the order of the signal. A transient that
  converges with resolution is therefore not yet physical. Next options: S_V on the linear
  code's image (Lorenz gauge, a different code; the image's accuracy needs checking first), or
  a gauge variation of the nonlinear run. The invariant conclusions (nothing remains after
  pumping, H3 refuted; ADM J and radiated fluxes) are unaffected.
* **Overlap explains the plateau.** S_V at leading order is fixed by the linear solution: the
  cross terms of the first-order fields of the pulses inside the sphere at once. It grows until
  the first pulses' fields have left, after one crossing time 2R = 6: 3 turns at interval 0.5,
  2 at 0.75, 4 at 0.375. A fed truncation error predicts the same, so the plateau does not
  discriminate. Rate 2 (r2g/r2c) does not discriminate either; it stays as the integrator
  cross-check.

**Pass criteria for the resolution series, fixed before the results (10 Dec).** Quantity:
per-turn RMS of ν/ε at r = 2 in turn 3 (t 6–8; also turns 1–2), at the weak point
A = 0.042426 (ε = 0.0055), for h = 0.149 (r05c), 0.11 (r05), 0.085 (r05f).
* *Resolution-independent* (candidate physical, or gauge): changes by at most 15% across all
  three resolutions.
* *Numerical*: shrinks by at least 1.5× from h = 0.11 to 0.085 (second order alone would give
  1.67×, fourth 2.8×) and is larger at 0.149 than at 0.11.
* *Anything else is inconclusive*: estimate the order from the three points and say so.

The same criteria apply to S_V(t)/J0² from r05k (h = 0.11), r05c and r05f, where available.

## Resolution series: outcome (11 Dec 2026)

Runs `r05c_*` (h = 0.149), `r05_*`/`r05k_*` (0.11), `r05f_*` (0.085), weak point ε = 0.0055, r = 2.
Per-turn RMS of ν/ε (the quantity fixed on 10 Dec; `tools/phase_d_ladder.py` now prints and
tabulates it as `turn<k>_rms_r<r>`):

| measure | turn | h = 0.149 | 0.11 | 0.085 | ratios | local orders |
|---|---|---|---|---|---|---|
| S | 1 | 0.323 | 0.139 | 0.065 | 2.32, 2.12 | 2.8, 2.9 |
| S | 2 | 0.353 | 0.256 | 0.109 | 1.38, 2.35 | 1.1, 3.3 |
| S | 3 | 0.489 | 0.660 | 0.311 | 0.74, 2.12 | −1.0, 2.9 |
| S_V | 1 | 0.0074 | 0.0112 | 0.0137 | 0.66, 0.82 | grows with resolution |
| S_V | 2 | 0.0040 | 0.0058 | 0.0090 | 0.69, 0.64 | grows with resolution |
| S_V | 3 | 0.0017 | 0.0026 | 0.0040 | 0.65, 0.65 | grows with resolution |

**Verdict by the rule fixed before the results:**
- *S, turn 3 (the named quantity): inconclusive.* It shrinks 2.1× from 0.11 to 0.085 (the
  numerical criterion asks ≥ 1.5×), but it is smaller at 0.149 than at 0.11, which the criterion
  excludes. Local order 2.9 on the two finer grids; the coarsest grid is not in the asymptotic range.
- *S, turns 1 and 2: numerical.* Both conditions hold; local orders 2.8–2.9 (turn 1), 1.1 and 3.3 (turn 2).
- *Resolution-independent: no, in every turn and every measure* (all change by far more than 15%).
  The candidate-physical outcome for the turn-by-turn growth of S is ruled out.
- *S_V: inconclusive, and not converged.* It grows with resolution (by 1.2–1.6× per step),
  so its size is not yet resolved at h = 0.085. On every grid it falls from turn to turn: no build-up.

**Equal turns (`f05_*`, h = 0.11, ε = 0.0028, one nonlinear point so far):** S grows over the turns
as at rate 1.5 (RMS 0.19, 0.39, 0.86 at r = 2), while S_V stays level (0.023, 0.037, 0.016): the
fall of S_V at rate 1.5 was partly the defocusing of later turns, and with equal turns S_V still does
not accumulate. Nothing persists after pumping (H3 refuted, as for every protocol).

**Equal turns at ten times the strength (`f05_eps1e-2`, ε = 0.028; computed on the Windows side of the GPU
machine, see `windows_f05_eps1e-2/NOTE.md`):** S per-turn RMS/ε at r = 2 is 0.15, 0.20, 0.24 (growth ×1.35, against
×4.2 at ε = 0.0028: the growing part does not scale with the pumping, as a numerical effect would not); S_V/ε is
0.017, 0.037, 0.025, the same curve as at ε = 0.0028 (0.023, 0.037, 0.016): second order and no build-up over the
turns. Nothing persists after pumping.

**Third strength (`f05_eps3e-2`, ε = 0.081; also computed on the Windows side, see `windows_f05_eps3e-2/NOTE.md`):**
S_V/ε per turn at r = 2 is 0.012, 0.038, 0.028. Turn 2 is the same at all three strengths (0.037, 0.037, 0.038);
turn 3 stays at or below turn 2 at every strength (no build-up); turn 1 falls slightly with strength (0.023, 0.017,
0.012: mild saturation). Nothing persists after pumping up to ε = 0.081.

**Consequence:** the growth in S is numerical (it converges away at about third order on the
finer grids). What remains physical is S_V, a second-order storage that does not build up over the
turns; its size needs a finer grid (h ≤ 0.07) to be stated with an error bar.

## Komar check: the turn-by-turn growth is not in the geometry (`r05k_*`, 10 Dec 2026)

The three weak rate-1.5 points rerun with `komar = true`: ε_ref ≈ 3e-6, 0.0028 and 0.0055.

**S_V, read as review F3 says** (S_V(t)/J0², no subtraction). It is **one curve at all
three strengths**, ε_ref included, agreeing within 2–8%: a clean second-order (bilinear)
quantity. It is mostly one-signed (per-window mean ≈ RMS), so it is not the zero-mean
oscillation seen in S.

Mean of S_V/J0² per window at r = 2 (ε = 0.0055):

| t | 2–4 | 4–6 | 6–8 | 8–10 | 10–12 | 12–16 | 16–20 | 20–26 |
|---|---|---|---|---|---|---|---|---|
| S_V/J0² | 5.4e-3 | 1.8e-3 | 1.1e-3 | 6.1e-4 | 2.0e-4 | 3.4e-5 | 5.6e-6 | −5e-7 |

It is largest in the first turn and **falls with every turn**, then vanishes after pumping.

**The ladder tool** (peak per turn at r = 2, units of ε; the S row reproduces the r05 values):

| storage | turn 1 | 2 | 3 | last/first |
|---|---|---|---|---|
| S (flat measure) | 0.24 | 0.49 | 1.14 | ×4.8 |
| S_K (Komar) | 0.22 | 0.44 | 1.10 | ×4.9 |
| S_V (constraint-free) | 0.026 | 0.010 | 0.004 | ×0.14 |

**Reading, by the decision tree written before the runs** (see above):
- The growth appears in S and S_K with the same size, so the flat measure is not the cause.
- The growth is **absent from S_V**: by turn 3, S_V is about 300 times smaller than S, and it falls instead of growing.
- The growing oscillation therefore lives in S_K − S_V: the momentum-constraint residual plus the mismatch between sphere quadrature and staircase volume. **It is numerical, not geometric.**
- This agrees with review item 1: the pattern of ν follows the code-difference error.

**What is left, physically:** a small, positive, second-order angular momentum held by the
geometry (S_V), largest while the first turn passes and decaying after that. It does not
build up and does not persist (H3 unchanged).

**Caveats:**
- The pulses of later turns arrive defocused (review A1). The equal-turn runs `f05_*` record S_V too and will show whether S_V stays level with equal turns.
- S_V depends on the slicing; a gauge comparison is still planned.
- The resolution series (`r05c`, `r05f`) still measures how fast the numerical growth shrinks with the grid.
