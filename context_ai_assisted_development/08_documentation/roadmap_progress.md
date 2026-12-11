# Roadmap progress: from a research code to a general package

A living work log for the roadmap on numericalsolution.com (home page, "From a research code to
a general package"). Worked in a loop since 11 Dec 2026, at the user's request: take the next
open step, do it, check it, record it here, publish (plan PDF, website, commit, push, deploy),
continue. Any session resumes from the first unchecked step.

**Rules**
- Cubic grids and the running Phase D series must stay bit-for-bit unchanged; the regression gate is
  the full test suite plus a byte comparison of a pump CSV against main's.
- Production on iconia stays on tag `phase-d-production`; this work happens on `main` and on the laptop CPU
  (the GPU is busy until the series ends).
- Publishing a new crates.io version is outward-facing: ask the user first.
- Sub-steps are committed and pushed as they finish; the plan PDF and website are updated when a
  roadmap item (or a user-visible part of one) is done, not for internal sub-steps.
- Claims on the website only after a check; mark provisional results as provisional.

## 1. Standard benchmarks ("Apples with Apples") — in progress

Specification: Alcubierre et al., *Toward standard testbeds for numerical relativity*,
CQG 21, 589 (2004), arXiv:gr-qc/0305023; follow-up Babiuc et al., CQG 25, 125012 (2008),
arXiv:0709.3559. Common setup: periodic channel x ∈ [−0.5, 0.5], 50ρ cell-centred points
(dx = 1/(50ρ)), ρ = 1, 2, 4, 3 points in each trivial direction, T = 1000 crossing times.

- [x] 1a. Rectangular grids (nx, ny, nz) in `Z4cGrid` for periodic boxes; cube-only code refuses others.
      Cubic results bit-for-bit unchanged. *Done 11 Dec: `Z4cGrid::new_box`, `dims()`, `periodic_constraints()`
      (H, M in L∞ and RMS over the whole box, 4th order on warped flat space: 3.85/3.92).
      A channel (nx×3×3) and a line (nx×1×1) equal the cube's line bit for bit, so the runner uses nx×1×1.
      Gate: 162 tests pass; a pump run (nonlinear + linear, Komar on) is byte-identical before/after.*
- [ ] 1b. Benchmark runner (`nr-run bench <test>` or a `benchmarks` module): robust stability
      (noise ±1e-10/ρ², dt = dx/2), linear wave (A = 1e-8, dt = dx/4), gauge wave
      (A = 0.01, 0.1, harmonic slicing, dt = dx/4), shifted gauge wave, polarized Gowdy
      (collapsing, expanding); CSV output of the requested norms per crossing time.
- [ ] 1c. Run all at ρ = 1, 2, 4 to T = 1000 (CPU; 1D channels are cheap); convergence factors.
- [ ] 1d. Compare with the published results (qualitatively where only plots exist; cite the figure).
- [ ] 1e. Guide chapter "Standard benchmarks", website roadmap pill, plan PDF, release notes.

## 2. Black holes — planned
- [ ] 2a. Puncture initial data: Brill–Lindquist (analytic), then Bowen–York with the puncture method.
- [ ] 2b. Moving-puncture gauge: advective 1+log and Gamma driver; χ floor; tests.
- [ ] 2c. Single Schwarzschild puncture: stable to t ≫ M, trumpet slice, convergent constraints.
- [ ] 2d. Apparent-horizon finder (fast flow or spectral); mass of Schwarzschild to < 1e-3.
- [ ] 2e. Head-on Brill–Lindquist collision: merger, common horizon, waveform vs published.

## 3. Mesh refinement — planned
- [ ] 3a. Fixed box-in-box refinement (Berger–Oliger, time interpolation for RK sub-steps, 5th-order prolongation).
- [ ] 3b. GPU and out-of-core for refined grids.
- [ ] 3c. Adaptive refinement.

## 4. Several GPUs — later
## 5. More matter — later (scalar field built in, fluids, MHD)

## Log
- 11 Dec 2026, 03:10: 1a done (rectangular periodic boxes, whole-box constraint monitor).
- 11 Dec 2026: log started; specification of the AwA tests checked against the 2004 paper.
