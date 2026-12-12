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
- [x] 1b. Benchmark runner. *Done 11 Dec: `numerical_relativity::testbeds` and `nr-run testbed TEST
      [--rho 1,2,4] [--t-end 1000] [--every 10] [--ko σ] [--kappa1 κ] [--gauge specified|puncture]`:
      robust stability, linear wave, gauge wave A = 0.01 / 0.1, as specified (exact data checked;
      4th-order convergence on short runs, the linear wave down to round-off). `--gauge puncture`
      reproduces the Cao & Hilditch (PRD 85, 124032, 2012) Z4c setup (1+log, Gamma driver η = 2;
      our driver has ¾ where theirs has 1/α²). Not run, because not yet possible as specified:
      shifted gauge wave (needs a harmonic shift), Gowdy (expanding needs a prescribed lapse).
      First trial: gauge wave A = 0.1, specified gauge, crashes at t ≈ 30 (σ = 0) / 60–70
      (σ = 0.1) at every ρ, i.e. a continuum growing mode, as Cao & Hilditch report for the
      harmonic lapse; A = 0.01 runs cleanly to t = 200.*
- [x] 1b+. Harmonic shift (`Z4cParams::harmonic_shift`, `Shift::Harmonic`, CPU and GPU via evolve_shift = 2 in
      the kernel flags) and the shifted gauge wave testbed (Babiuc et al. 2008 form; exact data derived:
      α = 1/√(2−H), β^x = (H−1)/(2−H), γ_xx = 2−H, K_xx = −πA cos φ/√(2−H)); 4th order (3.99) on short runs.
      Pump run byte-identical before/after. GPU bit-equality of the new branch still to test on iconia.
- [x] 1b++. Gowdy waves (both directions): Bessel J₀/J₁ (Miller recurrence + Hankel), exact data with
      K derived (−∂_tγ/2α; time reversal for the collapsing run), prescribed exact lapse via a runner RK4 hook
      (expanding), harmonic slicing from lapse 1 (collapsing). c = 0.0021195119214608 vs the paper's
      0.0021195119214617 (checks λ). Short runs 4th order (3.95, 3.99). All tests of the 2004 spec now run.
- [x] 1c. Run all at ρ = 1, 2, 4 to T = 1000 (CPU; 1D channels are cheap); convergence factors.
      *Matrix of 36 done 11 Dec (summary: benchmarks/results/testbeds/summary.md). Robust stability and linear wave
      pass everywhere; gauge waves converge at 4th order (16.0) until they fail; specified-gauge crash times do not
      depend on ρ (A = 0.01: 450/400/500; A = 0.1: 20/30/20); puncture gauge A = 0.01 passes; puncture gauge
      A = 0.1 diverges, worse at higher ρ (H∞ 0.007/0.11/0.73): numerical, open. Shifted gauge wave and Gowdy
      runs follow.*
- [x] 1f. Open problem: puncture-gauge gauge wave A = 0.1 diverges, worse at higher ρ. Plan: short scans at
      ρ = 1, 2 varying dissipation (0.02 → 0.1), κ1 (0.02 → 0), and a Gamma-driver coefficient option (¾ vs
      1, as Cao & Hilditch: their μ_S α² Γ̃ with μ_S = 1/α²); look for the high-frequency signature (grid-scale growth) in the profiles.
      *Related (11 Dec): the expanding Gowdy run shows the same pattern: the relative error grows exponentially
      and earlier at ρ = 2 than at ρ = 1 (crash t ≈ 10 at ρ = 4; Daverio et al. report ≈ 30 for all schemes);
      dissipation 0.1 changes almost nothing. The shifted gauge wave A = 0.1 crashes at t = 50 (as published:
      only damped CCZ4 survives). Investigate both together: profiles at the onset, grid-scale vs long-wave.*
      *First scan results (11 Dec, puncture gauge, A = 0.1): the lapse collapses uniformly to ≈ 0 by t ≈ 300 (ρ = 1),
      earlier at ρ = 2, with σ = 0.02 or 0.1 alike (more dissipation only delays it). The failure is a slicing
      collapse (1+log: ∂_tα = −2αK̂ under a growing mean K); the constraint growth follows. Checked 11 Dec: Cao & Hilditch use the same lapse (−2αK̂ + advection, no K₀) and the driver coefficient 1
      (their μ_S α² with μ_S = 1/α²; I had first implemented Γ̃/α², a misreading, corrected before those runs started).
      Next: the coefficient-1 runs (`--gauge puncture-ch`).
      *Coefficient-1 results (11 Dec): no cure. The lapse still collapses uniformly, later at ρ = 1 (σ = 0.02:
      α ≈ 0.77 at t = 300, ≈ 0 by 600; σ = 0.1: α overshoots to 1.6 at t = 300, 0.07 at 600), by t = 300 at ρ = 2.
      Remaining difference from Cao & Hilditch: they ran without constraint damping (we used κ₁ = 0.02).
      Queued: κ₁ = 0 (`run_nodamp.sh`).*
      *κ₁ = 0 result (11 Dec): no cure either; the lapse collapses by t = 300 (σ = 0.02 and 0.1). With Cao & Hilditch's
      exact gauge and damping the failure remains, so the remaining suspect is dissipation strength (Daverio et al.
      use σ = 1, which made CCZ4 pass in the specified gauge): queued with σ = 1, Z4c and CCZ4.*
      *σ = 1 result (11 Dec): the constraint blow-up is gone (H∞ ≈ 4–6e-4 to t = 1000, Z4c and CCZ4; with σ = 0.02 it
      grew to 0.007/0.11/0.73), but the lapse still collapses uniformly (α → 0 by t ≈ 500–1000) with the constraints
      small: a slicing effect of 1+log on this spacetime, not a failure of the evolution. Cao & Hilditch report "no
      blow-up", which matches; whether their lapse collapses too needs their figures. The error measure (against the
      harmonic-gauge solution) does not apply in the puncture gauge. Also: damped Z4c with σ = 1 in the SPECIFIED
      gauge reaches t = 1000 at ρ = 2 with α in [0.97, 1.08], error 0.10 (Daverio et al.: Z4c-d crashes).**
- [x] 1d. Compare with the published results (qualitatively where only plots exist; cite the figure).
      *Done on the Verification page: agreement except the puncture-gauge A = 0.1 gauge wave (open problem).*
      References gathered (11 Dec):
      * Cao & Hilditch, PRD 85, 124032 (2012), arXiv:1111.2177. Z4c vs BSSNOK, 2nd-order FD, σ = 0.02,
        κ1 = 0.02, λ = 0.5 (unshifted). Robust stability and linear wave with the puncture gauge:
        no rapid growth; Z4c constraints fall (Fig. 2). Linear wave error ≈ 2e-9 at t = 1000, ρ = 4
        (Fig. 4). Gauge wave A = 0.01 and 0.1: with a harmonic lapse it blows up (Z4c later than BSSNOK;
        no crash time given); with the puncture gauge Z4c runs 1000 crossing times (Figs. 7–8).
      * Daverio, Dirian & Mitsou, arXiv:1810.12346 (2018). BSSN, CCZ4, Z4c (damped κ = 1 and undamped),
        5-point FD, RK4 (like ours). Gauge wave A = 0.1, harmonic slicing, zero shift, C = 0.25,
        σ = 1: only damped CCZ4 reaches T = 1000; Z4c (damped and undamped) crashes earlier, later than
        BSSN; no crash times given (Figs. 14–17). Robust stability only to T = 10. Gowdy expanding
        crashes at T ≈ 30 for every scheme; contracting reaches T = 1000.
- [x] 1e. Guide chapter "Standard benchmarks", website roadmap pill, plan PDF, release notes.

- [x] 1g. CCZ4 (and Z4cc) as an option next to Z4c (user request 11 Dec): the only scheme that passes the
      specified-gauge gauge wave in Daverio et al. 2018. Design: `02_design/ccz4_option.md`.
      *Implemented 11 Dec (CPU): `Scheme` {Z4c (default), Ccz4, Z4cc} in `Z4cParams`; `z4_sc_rhs` from the paper's
      (s, c) system written independently (own R̂_ij); damping as Alic et al. (the paper's Θ equation has −κΘ, the
      other terms match κ = κ₁). Cross-check: where Θ = 0 and Γ̂ = Γ̃, CCZ4 and Z4cc equal Z4c to 3.5e-17 for two
      gauge/damping settings; away from it they differ. Vacuum only; GPU refuses non-Z4c. Run file: [gauge]
      scheme; nr-run testbed --scheme. Next: the A = 0.1 gauge wave, damped CCZ4 (κ₁ = 1), to t = 1000.*
      *First results (11 Dec): damped CCZ4 (κ₁ = 1, σ = 0.02), A = 0.1: crashes at t = 120 (ρ = 1) and 310 (ρ = 2),
      against 20–30 for Z4c; error growth 0.13 and 0.10 per crossing (Z4c 0.3–0.4). Not yet the 1000 of Daverio
      et al. Next: test the constraint terms the cross-check cannot reach (linearised damping of Θ and Z about flat
      space against the analytic rates), then their damping convention, dissipation and integrator.
      Gauge-wave growth-rate scan (Z4c, A = 0.1, κ₁ = 0): with σ = 0.02 the rate converges (0.43, 0.37, 0.32 for
      ρ = 1, 2, 4): a continuum mode; with σ = 0 it rises with resolution (0.44, 0.45, 0.75, 2.5): a numerical
      instability on top, suppressed by dissipation at moderate resolution.*
      *Decisive (11 Dec): with Daverio et al.'s dissipation σ = 1 (their normalisation equals ours; we had used
      0.02), damped CCZ4 (κ₁ = 1) runs the A = 0.1 gauge wave to t = 1000 at ρ = 1 and 2 (error 1.9 → 0.17,
      α within [0.96, 1.06]), as in the paper. Damped Z4c with σ = 1 also reaches t = 1000 at ρ = 1 but its lapse
      drifts to [1.29, 1.41]. A test now pins the damping terms to the exact damped-Z4 rates (Gundlach et al.).
      Not done: the paper also imposes tr Ã = 0 after every sub-step. Queued: 1f (puncture gauge) with σ = 1.
      GPU done 11 Dec: line-by-line CUDA port, scheme carried in the flag word; GP3 on the RTX 4090 (Windows 11):
      CCZ4 (damped) and Z4cc (harmonic lapse and shift) 0 values differ from the CPU. Remaining: matter terms
      (CCZ4 is vacuum-only on CPU and GPU).*

## 2. Black holes — planned
- [x] 2a. Puncture initial data. *Done 11 Dec (while the step-1 matrix ran), `numerical_relativity::punctures`:
      Brill–Lindquist (`brill_lindquist`; H at 4.19 away from the punctures, M = 0; flat ADM integral
      = ψ(R)³ m to 6e-7) and Bowen–York by the puncture method (`BowenYorkData::solve`, fixed-point
      iteration of the 4th-order Poisson solver, 8 iterations for S = 0.2): H at 4.04, M at 4.03 in the
      shell 2 < r ≤ 5, Komar J = S to 5 digits. Pre-collapsed lapse, `staggered` positions.*
- [~] 2b. Moving-puncture gauge: advective 1+log and Gamma driver; χ floor; tests.
      *The gauge was already in z4c_rhs (advection on every evolved field, ¾Γ̃ − ηβ). Added 11 Dec:
      `z4c::CHI_FLOOR` = 1e-6 in z4c_rhs and z4c.cu (a no-op above it, so existing runs are
      unchanged), `Z4cGrid::constraints_in_shell`, example `schwarzschild_puncture`. Smoke run
      h = 0.3M stable to t = 5M. Still to do: GPU tests (GP suite on iconia, when the card is free)
      and the 2c runs.*
- [~] 2c. Single Schwarzschild puncture: stable to t ≫ M, trumpet slice, convergent constraints.
      *Run 1 (11 Dec, 3 levels of 49³, h = 0.5 … 0.125 = M/8, outer ±12M): stable to t = 40M; horizon
      coordinate radius settles at ≈ 1.22 (trumpet); M_irr 0.9991 → 0.9901 at t = 40 (1% loss at M/8).
      Its constraint shell (1.2 < r ≤ 2.4) touched the horizon, so constraints are re-measured in
      1.6 < r ≤ 3.0: run 2 (4 levels of 57³, finest M/16) running, then run 1 again with that shell
      (queued). Outputs: benchmarks/results/black_holes/.*
      *Interim (11 Dec): M_irr error until t = 14: 6.7e-4 (M/8) vs 6e-5 (M/16), factor ≈ 11 (near 4th order);
      horizon radius 1.192 in both. After t ≈ 16 both lose mass faster at the same time: likely the outer
      boundary (gauge pulse at √2, box ±12–14: back at the centre after ≈ 17). Test: a larger outer box (queue
      after the coarse rerun). The first waiter for the rerun never fired (pgrep self-match); replaced 13:20.*
- [x] 2d. Apparent-horizon finder (fast flow or spectral); mass of Schwarzschild to < 1e-3.
      *Done 11 Dec: `numerical_relativity::horizon::find_horizon` (star-shaped surface in real Y_lm,
      simplified fast flow, stops when the projection of Θ on the harmonics vanishes; the remainder
      max|Θ| is reported as the accuracy). Schwarzschild m = 1: M_irr 0.999488 → 0.999967 (h = 0.1 → 0.05,
      4th order), radius 0.4998 vs 0.5. Θ checked against the exact isotropic profile. Round-off floor
      of the resolved residual ≈ 2e-8 (finite differences of the surface).*
- [x] 2e. Head-on Brill–Lindquist collision: merger, common horizon, waveform vs published.
      *Done 12 Dec (rerun with the horizon fixes, n = 65, 4 levels, separation 2, to t = 60, via nr-farm on the GPU
      machine's CPU): common horizon found from t = 6.0 (M_irr 0.956, 0.982 at t = 7, 0.998 at t = 10), individual
      horizons until t ≈ 10 (M_irr 0.562–0.566, punctures from z = 1.03 to 0.19); final M_irr 0.9987 at t ≈ 15–20 against
      1 − E_rad = 0.9991; E_rad = 9.08e-4 M at R = 10 (within the published range, Anninos et al. 1995); Ψ₄₂₀ peak at
      t = 20. Known limitation: after t ≈ 20 M_irr drifts down (0.9937 at t = 60), as in the single-hole runs (outer
      boundary suspected; larger-box test open).*
      *First run 11 Dec (n = 65, 4 levels, h = 0.5 … 0.0625, separation 2, to t = 60; on the GPU machine's CPU under
      Windows, 3.5 h): stable to the end; individual horizons lost near t = 6; |ψ₄₂₀|·R peaks at t = 20 (retarded
      t ≈ 10); E_rad = 9.1e-4 M at R = 10 (not extrapolated, one resolution), within the published range for
      equal-mass head-on collisions from rest (Anninos et al. 1995: typically below 0.002 M, Misner data).
      Horizon finder: the common horizon is not found. Diagnosis: (1) the example searched only on the finest level
      (fixed: the finest level holding the surface) and around the initial puncture positions (fixed: tracking
      along −β); (2) the finder's flow is unstable for l ≳ 3 with its defaults (per-mode factor
      1 − ε(l(l+1) − 2)/(1 + l(l+1)/L) → 1 − εL; ε = 0.5, L = 6 gives −2): harmless for near-spherical horizons,
      fatal for the elongated common one; reproduced on static Brill–Lindquist data (separation 1.2). Next: a
      stable flow (εL < 2), then rerun.*
      *Correction (11 Dec, later): the common horizon does NOT exist at separations 0.8–1.2 in our units: the critical
      separation 1.532 of the literature is in units of one hole's mass, i.e. 0.766 for our total mass 1 (an
      independent axisymmetric solver from the exact ψ finds common horizons up to 0.76 and none from 0.77). So the
      static failures above were correct. The finder is validated on a real common horizon: separation 0.5, pole
      radius 0.57637 vs 0.5764, equator 0.44512 vs 0.4452 (independent solver), M_irr 0.998. Added: a Newton
      fallback (finite-difference Jacobian on the shape coefficients) when the flow does not converge. Remaining
      weakness: near-critical, deeply waisted common horizons (separation 0.7–0.76) are found by neither flow nor
      Newton on the grid. Next: rerun the head-on with the example's fixes and see when the common horizon is found.*
      *Prepared 11 Dec: `examples/head_on` (BL 0.5 + 0.5 on nested levels, individual and common horizons,
      |ψ₄₂₀| and radiated energy from Psi4Flux on the coarsest level). Review B8 fixed first:
      `spin_weighted_ylm` now the Goldberg sum, all five ₋₂Y₂m checked against closed forms (the old
      form had the wrong sign for odd m). Runs when the CPU (or the GPU) is free.*
- [x] 2f. Moving boxes that follow the punctures (needed for orbits); puncture tracking from β.
      *Done 11 Dec: levels carry origin offsets (grids keep local coordinates, so nothing else changes);
      `shift_level` moves a level by whole parent cells (overlap copied, new region prolongated, exact for
      cubics), `follow` moves a level and its finer ones toward a point keeping them nested, `track`
      advances a puncture along −β. Concentric results unchanged (1.59e-4 → 6.52e-6 again); a fine box moved
      by 0.5 mid-run agrees with a uniform fine grid, 6.9e-4 → 1.1e-5 (order 5.9).*
- [ ] 2i. Several independently moving box chains (one per black hole, merged into one when they overlap), on the
      processor and the GPU: the refinement a binary needs.
- [ ] 2j. Waveforms: all Ψ₄ (l, m) modes, extraction at several radii and extrapolation to infinity, the strain h from
      Ψ₄ (fixed-frequency integration); comparison with a catalogue waveform.
- [ ] 2k. Horizon diagnostics: spin (quasi-local angular momentum with an approximate Killing vector), the horizon's
      mass and spin multipoles, the final black hole's mass and spin against the radiated energy and momentum.
- [ ] 2l. Spectral-accuracy initial data for black-hole binaries (punctures with momenta and spins, solved to round-off,
      independent of the evolution grid).
- [ ] 2m. Cauchy-characteristic extraction: waveforms at future null infinity instead of finite radii.
- [ ] 2n. Black-hole excision: the interior removed from the grid behind the apparent horizon, an alternative to
      punctures (needed with formulations that do not tolerate the puncture).
- [ ] 2o. Cauchy-characteristic matching: two-way coupling of the interior evolution to a characteristic evolution
      out to null infinity.
- [ ] 2g. Equal-mass binary from Bowen–York data (quasi-circular momenta): a few orbits, merger,
      ringdown; Ψ₄ (2,2) mode compared with a published waveform (needs 3b for affordable runs).
- [x] 2h. Guide chapter "Black holes", nr-run run-file support, website, plan PDF. *Closed 12 Dec: chapter "Black holes and
      mesh refinement"; run files with `kind = "punctures"` and the observers horizon, track, psi4; website. Boxes that
      follow the punctures in run files belong to 2g/3c.*

## 3. Mesh refinement — planned
- [x] 3a. Fixed box-in-box refinement (Berger–Oliger, time interpolation for RK sub-steps, 5th-order prolongation).
      *Done 11 Dec (CPU): `numerical_relativity::refinement` (`Refined`, `nested_cubes`): concentric levels,
      spacing halved per level, n ≡ 1 (mod 4); Berger–Oliger RK4, child band refilled at every stage from
      the parent (4th-order Lagrange in space, quadratic in time); restriction by injection away from the
      interface. `Z4cGrid::set_prescribed_boundary`. Tests: prolongation exact for cubics; a lapse pulse
      crossing the interface agrees with a uniform fine grid, difference 1.6e-4 → 6.5e-6 (order 4.6).
      Prolongation is 4th-order Lagrange, not the planned 5th; fine so far.*
- [x] 3b. *Done 12 Dec for 0.5 (GpuRefined, bit for bit, 40–50×; out-of-core for refined levels not done: levels in GPU memory).* GPU and out-of-core for refined grids: prolongation/restriction kernels, levels resident on
      the card; bit-for-bit equal to the CPU refinement (as for the uniform grid).
- [x] 3c. *Done (format 2 since 0.2; boxes that follow punctures added 12 Dec for 0.5).* Refinement in nr-run run files; Ψ₄ extraction on a coarse level.
- [ ] 3d. Adaptive refinement: regrid by a truncation-error or curvature criterion, box clustering.

## 3x. AMD GPUs (HIP) — in progress (user decision 11 Dec: added next to CUDA, not replacing it)
- [x] 3x-a. Device layer in the GPU crate (allocate, copy, compile, launch, synchronise); CUDA behind it,
      bit-for-bit unchanged (GP tests on iconia).
      *Verified 11 Dec on the RTX 4090 under Windows 11 (main branch, gpu/test_on_windows.ps1): 13 pass, every
      bit-for-bit comparison 0 values differ; GP8 image/Weyl tolerance cases as on Linux (pow in the linear code).*
- [x] 3x-b. HIP implementation: runtime + hipRTC loaded at run time (the crate still builds without ROCm);
      the same `.cu` kernels (no warp intrinsics, shared memory or atomics), `-ffp-contract=off` as fmad = false.
      *Written 11 Dec (`gpu/src/hip.rs`, `--features hip`; libloading for libamdhip64/libhiprtc): the subset of the
      CUDA API the crate uses, under the same names, so lib.rs is unchanged. All streams are one HIP stream
      (ordering trivially correct; the out-of-core overlap is given up for now); host copies complete before
      returning. Compiles; with NR_REQUIRE_GPU=1 a missing device is an error, not a skip. Not yet run on AMD.*
- [x] 3x-c. *Done 12 Dec (RX 9070 XT at the second site, via the VPN): first run 11/13 — the low-storage RK stage
      differed (a non-inlined device function overflowed AMD's default stack silently); inlined (fd5a406), then 13/13 bit
      for bit; Z4c rhs 22.2 ns per point. CUDA re-tested unchanged. Log: benchmarks/results/gpu_devices/rx9070xt_20261212.txt.*
      First AMD test: Radeon RX 9070 XT (gfx1201), Ubuntu 26.04, ROCm from the Ubuntu archive; a one-script
      test (`gpu/test_on_amd.sh`). Fallback if hipRTC fails: kernels compiled ahead of time with hipcc.
- [x] 3x-d. *Closed 12 Dec: rows tested from actual runs (RTX 4090 Linux/Windows, RTX 5090, A100, H100, RX 9070 XT).* Device table (`gpu/devices.json`, rendered on the Package page) updated from the run: done for the
      table itself 11 Dec; rows move to "tested" only from an actual run.

## 3w. Keep the GPU busy between runs (user request 11 Dec 2026)
Observed 11 Dec: each new production point first solves its initial data (CTT, 8 iterations on 339³ points) on the
processor, 30–60 min with the GPU idle, before 1.5–2 h of GPU evolution: a real loss over a 14-day series.
- [ ] 3w-a. Overlap (first): solve the next point's initial data on the processor while the GPU evolves the current
      one; a queue that prepares one point ahead (memory for one extra state). Results bit for bit as before.
- [ ] 3w-b. The initial-data solve on the GPU (CTT kernels), minutes instead of an hour; verified against the CPU
      solve as the evolution is.
Both in the code on `main`; the running production series stays on its frozen code.

## 3z. Data-centre GPUs, rented (user request 11 Dec 2026)
Test the GPU backends on data-centre cards by renting cloud instances by the hour, instead of owning them.
*Plan decided by the user 12 Dec: RunPod for NVIDIA and AMD Instinct on Linux, Azure only for Windows, no AWS;
steps 0–4 in `02_design/cloud_gpu_tests.md`. `gpu/test_on_cuda.sh` added (checked on the GPU machine).*
- [x] 3z-a. *Done 12 Dec (RunPod, $3.99 for three cards): A100 SXM 80 GB and H100 SXM 80 GB pass all 13 GP tests bit for
      bit (NVRTC 12.4); Z4c rhs n = 149: A100 8.8, H100 4.6 ns per point (memory-bound, as expected; f64 peak is not
      the limit). Also the RTX 5090 (Blackwell): failed with NVRTC 12.4 (sm_120 unknown) — fixed by an architecture
      fallback (5a4fec4), then 13/13 bit for bit with NVRTC 12.8 natively and with 12.4 through the fallback.
      Logs: benchmarks/results/gpu_devices/.* NVIDIA (A100 or H100): the GP tests (bit for bit against the CPU) and a speed measurement (GP2/GP4 style:
      ns per point per right-hand side; f64 is about 30× faster than on the RTX 4090). Moves rows of `gpu/devices.json`
      from "expected" to "tested".
- [x] 3z-b. *Done 12 Dec (RunPod MI300X, ROCm 6.4): 15/15 tests incl. the fluid GF1/GF2 and the run-file test GF3, bit for bit;
      Z4c rhs 6.3 ns per point. Log: benchmarks/results/gpu_devices/mi300x_20261212.txt.* AMD Instinct (MI250/MI300) with the HIP backend, after the RX 9070 XT test (3x-c): GP tests and speed.
- [ ] 3z-c. *Nice to have (user decision 12 Dec): parked — Azure's automatic GPU quota was rejected and the support
      ticket could not be created for the new subscription; Windows is covered by the RTX 4090, the data-centre cards by
      Linux; users of the crates can report Windows Server results.* NVIDIA data-centre card under Windows Server (e.g. Azure's NC A100 v4 / NCads H100 v5 families offer
      Windows images with the data-centre driver; check availability per card and region when renting), with
      `gpu/test_on_windows.ps1`: completes the Windows column of the device table for data-centre cards.
- Practicalities: Linux images with the driver (CUDA / ROCm); the repository's test scripts (`gpu/test_on_amd.sh`, a CUDA
  counterpart), strict mode NR_REQUIRE_GPU=1; an hour or two per card; results and costs recorded here. Ask the user
  before renting (it costs money); no account details in the repository.

## 3y. Distributed computing on commodity hardware — planned (user decision 11 Dec: Headscale, SSH keys only)
Design: `02_design/distributed_compute.md`. Tier 1 (internet): a run farm of independent runs on heterogeneous
machines; tier 2 (one machine or LAN): one run on several devices (with 4a). Never one run across the internet.
- [x] 3y-1. *Closed 12 Dec: laptop, GPU machine and the AMD test machine on the VPN; tested from outside (single TCP port, relay).* Connectivity: self-hosted Headscale; laptop, RTX 4090 machine (Ubuntu), RX 9070 XT test machine; SSH keys only.
      *Server done 11 Dec (`farm/vpn/setup_server.sh`): Headscale 0.29.8 on the development laptop, built-in relay,
      one forwarded range 3478–3479, Let's Encrypt certificate through DNS (auto-renewed), DNS updater every 5 min;
      the laptop is the first member. Three fixes on the way (example-config placeholder relay addresses; the
      service check; a root-owned relay key). Next: the RTX 4090 machine and the RX 9070 XT machine as members
      (a client script), the first test from outside the home network.*
      *The GPU machine joined 11 Dec (Linux): direct WireGuard path inside the home (16 ms), SSH over the VPN address,
      password login off. Pitfall: the home router has no hairpin NAT, so a machine in the same home cannot reach the
      server's public address; `join.sh` takes the server's home address as a third argument (written to /etc/hosts).
      Next: the RX 9070 XT machine from the other home (the first path across the internet).*
- [x] 3y-2. ~~Portable maths~~: dropped by user decision (11 Dec). Tried: a `libm`-based trait gave identical
      initial-data checksums on Linux and Windows (without it they differ in the last bits); reverted because
      the renamed calls cost readability. Cross-platform runs agree to round-off; same-platform runs bit for bit.
- [x] 3y-3. `nr-farm` minimal: coordinator, workers, jobs, results back. *In use from 11 Dec night: the ρ = 4 benchmark runs, the head-on rerun and the fluid runs on the GPU machine's processor.*
      *First version 11 Dec (`farm/`, binary `nr-farm`): push model over SSH (or local), job = commit + build +
      command + inputs, results = the job folder; per-worker slots, nice, CPU list, environment; add / status /
      dispatch / collect / run. End-to-end test with a local worker (inputs, environment, slots, failure, results).
      Next: the GPU machine and the AMD machine as SSH workers once they are in the network.
      Windows workers done 11 Dec: PowerShell over SSH (encoded commands), transfers with Windows' tar, jobs started
      through WMI (they outlive the SSH session), build and job at Idle priority with a CPU mask (inherited by what
      they start). Tested on the GPU machine's Windows side: input, environment, Idle + mask 0x000F0000, a failing
      job (exit 3), shipped code. Two fixes on the way: PowerShell loses Start-Process exit codes unless the handle
      is read; progress messages on stderr.*
- [x] 3y-4. Checkpoint migration, capability matching, per-machine etiquette.
      *Part done 11 Dec: priorities, dependencies (`after`), cancel and retry in nr-farm; tested end to end. Capability
      matching by kind and per-machine etiquette (nice, CPU list, environment) are in the first version.
      Checkpoint migration done 11 Dec: `nr-farm migrate NAME` stops a running job (the whole process group; cancel
      now does the same, before it could leave the program running), fetches its folder with the checkpoints, and
      queues it to start on a different worker, where the folder goes back before the command runs. Tested: a
      resumable counting job moved after 15 of 40 steps resumed at 15 on the other worker and finished.*
- [ ] 3y-5. Verification by duplicate segments on different machines.
- [ ] 3y-6. Tier 2: one run across devices in one machine / LAN (with 4a).

## 4. Several GPUs — later
- [ ] 4a. Domain decomposition of one level across GPUs in one machine (slabs with halos, as the
      out-of-core code already streams slabs); bit-for-bit equal to one GPU.
- [ ] 4b. Several machines: MPI-style halo exchange between nodes; the orchestrator of the programme's
      compute part (commodity hardware).
- [ ] 4c. Scaling measurements and a guide chapter.

## 5. More matter — later
- [x] 5a. The scalar field (now a test in the repository) as a built-in matter model, CPU and GPU.
      *Done 11 Dec: `matter::ScalarField` (the GPU test's bit-matching Rust) and `SCALAR_FIELD_CUDA` + `GpuMatter`
      in the GPU crate; GP13 uses the library type (to be rerun on the GPU); the exact-wave check passes for
      the built-in model (order 3.63, as the user-code version).*
- [x] 5b. *Done in release 0.3 (12 Dec).* Perfect fluid (Valencia formulation, high-resolution shock capturing), a TOV star test.
      *5b-1 done 11 Dec (`fluid`, special relativity, 1D): Γ-law, con2prim (Newton on p), PLM/MC, HLLE, TVD RK3.
      Advected pulse converges at 1.99; D, τ conserved to round-off; Martí & Müller problem 1 stable, shell
      velocity 0.719 vs 0.714 (value to confirm). Next: 3D on the curved slice with metric sources and the
      stress-energy for Z4c (5b-2), then TOV in Cowling (5b-3).*
      *Fix 11 Dec: the 1D wave speeds had (1 − v²c²) for (1 − v²) under the root (too large, so only more
      diffusive; now tested against (v ± c)/(1 ± vc)).
      5b-2 first part done 11 Dec (`fluid3d`): Valencia on a fixed curved slice (Cowling), metric sources, curved
      characteristic speeds, atmosphere; TOV solver (K = 100, Γ = 2, ρ_c = 1.28e-3: M = 1.4002, R = 9.586, rest
      mass 1.506 as published). Flat 3D shock tube = 1D to 1.5e-15. TOV in Cowling, h = 0.5, to t = 20: ρ_c
      within 0.22%, rest mass to 3e-5. Next: the stress-energy into Z4c (full coupling), then a longer, finer
      TOV run (oscillation frequencies against the published ones).*
      *Full coupling done 11 Dec: `Z4cGrid::set_source` (stress-energy from outside, added to built-in matter;
      None = the old path) and `fluid3d::FluidZ4c` (fluid and Z4c in one TVD RK3 step, metric refreshed every
      stage). TOV with Z4c (1+log, Gamma driver, κ₁ = 0.02), h = 0.5, to t = 20: ρ_c within 3.2%, α_c within
      0.7%, rest mass to 2e-5. Next: the same at h = 0.25 (the 3.2% must shrink), then the radial oscillation
      frequency against the published value.*
      *h = 0.25 (n = 97) result 11 Dec: ρ_c within 1.8% (h = 0.5: 3.2%; ratio 1.74, order ≈ 0.8), α_c within 0.56%
      (0.67%), rest mass to 3e-5. The drift shrinks, below second order: the surface (kink + atmosphere) is first order
      and drives the radial oscillation that dominates ρ_c. Next: h = 0.125 (n = 193) as a farm job on the GPU machine's
      processor; then the oscillation frequency.*
      *Design approved 11 Dec (api_design §11): `ConservativeMatter`, PLM+MC and HLLE first, Γ-law/polytrope,
      release 0.3. Tests: shock tubes, TOV in Cowling, TOV with full GR.*
- [ ] 5c. Magnetohydrodynamics (ideal GRMHD), standard tests.
- [ ] 5d. Higher-order fluid numerics: PPM and WENO reconstruction, the HLLC Riemann solver, positivity preservation.
- [ ] 5e. Equations of state: piecewise polytropes and tabulated nuclear equations of state (temperature, electron
      fraction), with the primitive recovery they need.
- [ ] 5f. Fluids with mesh refinement: conservative interpolation and flux correction at level interfaces.
- [ ] 5g. Binary neutron-star initial data: import of standard solver outputs (e.g. FUKA, LORENE).
- [ ] 5h. Neutrino transport: a leakage scheme first, then a two-moment (M1) scheme.
- [ ] 5i. Complex scalar fields: boson stars (equilibrium data, stability, collisions) and self-interacting fields,
      as built-in matter models on the processor and the GPU.
- [ ] 5j. Massive vector fields (Proca), e.g. for superradiance and vector boson stars.
- [ ] 5k. Modified gravity: scalar–Gauss–Bonnet type theories in a well-posed formulation, for tests of general
      relativity with mergers.
- [ ] 5l. Tracer particles advected with the fluid (ejecta, mixing), their histories as output.

## 7. Methods and infrastructure — later (gaps found 12 Dec 2026)
- [ ] 7a. Discontinuous Galerkin discretisation (exponential convergence for smooth fields) with a finite-volume
      fallback where shocks form; long, accurate waveforms.
- [ ] 7b. Generalized harmonic formulation as an option next to Z4c and CCZ4.
- [ ] 7c. Constraint-preserving, absorbing outer boundary conditions (Z4c and generalized harmonic).
- [ ] 7d. A general elliptic solver for initial data (extended conformal thin sandwich): spinning black holes,
      boson stars, superposed objects, beyond the special cases.
- [ ] 7e. Task-based parallelism for many nodes (asynchronous, with load balancing), building on 4a/4b.
- [ ] 7f. Refinement criteria set by users and matter models (tagging), with adaptive refinement (3d).
- [ ] 7g. Cosmology: expanding (FLRW) backgrounds, cosmological initial data, beyond the periodic box.
- [ ] 7h. Standard 3D output for visualisation (VTK / XDMF), readable by ParaView and VisIt.
- [ ] 7i. A Python interface: set up, run and analyse from Python and notebooks.
- [ ] 7j. Hyperboloidal evolution (from the literature watch, adopted by the user 12 Dec; arXiv 2612.09955, 2612.12985):
      slices that reach future null infinity, so waveforms need neither extrapolation nor a characteristic code; with
      moving excision on hyperboloidal slices for long field evolutions around black holes. An alternative route to
      2j/2m/2o.

## 6. A general run-file format
- [~] 6x-a. HDF5 run output (`output::RunOutput`, `hdf5-pure` 0.48.0 pinned): series per observer, attributes,
      atomic write, round-trip test. Not yet cross-checked with h5py/h5dump: neither is installed here or on
      iconia (needs the user: e.g. `sudo apt install hdf5-tools`).
- [x] 6x-b. Format-2 parser (`runfile::parse`, `is_format_2`): grid/levels, initial data (flat, punctures,
      study kinds passed through), gauge (incl. harmonic shift, pre-collapsed lapse), evolution, observers;
      errors name the section; unknown keys rejected.
- [x] 6x-c. Format-2 runner (`runner::{build, validate, describe, run}`) and `nr-run check|run` dispatch by format:
      levels centred on `centre` (`Refined::new_centred`), flat / Brill–Lindquist / Bowen–York (solved per level)
      data, punctures refused on grid points, observers constraints/adm/horizon/track/psi4, one HDF5 file
      (rewritten every 5 min and at the end). Horizon searches that cannot fit are refused by `check`.
      Format-1 output byte-identical. Not yet: GPU, the pumping study as a format-2 kind (6x-d).
      *Checkpoints added 11 Dec (6x-e): whole state incl. observers and output; stop+resume equals a straight run
      bit for bit; other run files refused; removed after completion.*
- [x] 6c. **Released 12 Dec 2026, 14:07: 0.4.0 on crates.io (five crates), tag v0.4.0; 197 tests pass.** 0.4.0, the fluid on the GPU (user decision 12 Dec; chosen first among the open items). Items: (1) kernels and
      bit-for-bit tests against the processor; (2) AMD (HIP) check; (3) GPU example and speed; (4) guide, website,
      changelog; (5) open question for the user: GPU runs from run files (nr-run has no GPU path yet); (6) publish.
      *(1) done 12 Dec: `gpu/src/fluid.cu` + `fluid.rs`: GpuFluid (fixed spacetime) and GpuFluidZ4c (coupled through the
      matter interface: the stress-energy in 11 extra fields, Z4c kernels unchanged); GF1 (6 steps) and GF2 (4 steps,
      fluid and Z4c) 0 values differ on the RTX 4090. All device functions inlined (the AMD stack lesson).*
      *(3) done 12 Dec: example `tov_oscillation_gpu` (cowling|z4c|ccz4), output identical character for character to
      the processor runs (21 lines to t = 20, both modes); 10.7 ms per step coupled, 3.0 ms Cowling (n = 49, RTX 4090
      shared with production) against 431 / 128 ms on the laptop's 8 threads: about 40×.*
      *(2) done 12 Dec: MI300X (rented) passes GF1–GF3 bit for bit. (5) done 12 Dec (user: in 0.4): `[evolution] device = "gpu"`
      for stars; nr-run supplies the stepper; GF3 run-file output equal to the processor's, also resumed (RTX 4090, MI300X).*
- [ ] 6d. 0.5.0 "black holes on the GPU", scope decided by the user 12 Dec: (A) mesh refinement on the GPU (3b):
      prolongation/restriction, buffer zones, per-level time stepping in kernels, bit for bit against the processor;
      (B) boxes that follow the punctures in run files (3c); (C) `device = "gpu"` for every run kind (black holes,
      benchmarks), not only stars; (E) the horizon finder near the critical separation (common horizon found as soon
      as it exists). Then 0.6: the orbiting binary (2g) as the showcase. Estimate about 6 days of work.
      (F) added by the user 12 Dec: `nr-farm` published with 0.5: reviewed for general use (no assumptions about our
      machines), README, guide chapter "Running on several machines", tests; 3y-5 (verification by duplicates) with 0.6.
      *(F) done 12 Dec: own README, publish on, VPN scripts take NR_VPN_NAME / NR_VPN_CONTACT / NR_VPN_SERVER, clearer error
      outside a git repository, guide chapter; tests pass; packages cleanly. At release: publish without `--exclude nr-farm`.*
      *(A) done 12 Dec: `gpu/src/refine.cu` + `refine.rs`, GpuRefined: levels on one stream sharing the compiled Z4c kernels;
      band fill with the host's own stencil weights, injection, RK4 in the processor's order; moves through the processor
      objects. GR1 (3 levels, NewRad, moved 3×, resumed): 0 of 1.6 M values differ. Two punctures, n = 65, 4 levels:
      0.58 s per coarse step on the RTX 4090 against 28.8 s on the laptop's 8 threads (24.0 s on 16 threads of the GPU
      machine): 40–50×, 0 values differ (example refined_speed).*
      *(C) done 12 Dec: `[evolution] device = "gpu"` for every package kind (flat, punctures, tov); the runner's
      RefinedStepper downloads only what it reads (β every step for tracking, level 0 every step for a Ψ₄ flux, all for
      observers and checkpoints). GR2: a puncture run file with every observer equals the processor's bit for bit, also
      resumed.*
      *(B) done 12 Dec: `[grid] follow = k` (puncture k) or `"mean"`, `follow_from`; `Refined::try_follow` checks that every
      moved level stays inside its parent (an error, not a panic); on the GPU a move goes through the processor objects.
      GR3: a puncture off the box centre, the finest box moves on the first step; horizon, track and constraints equal
      to the processor's bit for bit; M_irr 0.9995. Example h5dump (print an HDF5 output as CSV).*
- [ ] 6x-d. The pumping study as a format-2 kind: deferred. The study's runner has fixed measurements,
      linear partner and CSV output; format 1 keeps working for it. Revisit when the study moves to the
      release code.
- [x] 6x. (closed 12 Dec: superseded by format 2, 6x-b/6x-c) `nr-run run` currently runs only the spacetime-pumping study's run files (pump protocol). For 0.2: a
      general run file (grid or refinement levels, initial data: analytic, Brill–Lindquist, Bowen–York,
      matter; gauge; observers: constraints, ADM, Ψ₄ spheres, horizons; checkpoints), with the pump as one
      initial-data/source kind provided by the study crate. Keeps format 1 files working.

## 6. Releases
- [x] 6a. **Released 12 Dec 2026, 02:41: 0.2.0 on crates.io (five crates), tag v0.2.0.** Scope decided by the user 11 Dec: CCZ4/Z4cc IN 0.2; the HIP (AMD) backend OUT of 0.2 (until it has run on
      hardware); fluids in 0.3. Their code already in the crates goes behind non-default features for 0.2 and is
      listed in the changelog as not part of the release. Estimate given 11 Dec: about 14–15 Dec, then the user's
      go-ahead to publish.
      **User approved publishing 0.2 (11 Dec, 22:47)** once the ρ = 4 benchmark runs (paper settings) and the head-on
      rerun (common horizon) are done and recorded: publish then without asking again.
      0.2.0 when items 1, 2a–2e and run-file format 2 (centred boxes; one HDF5 file per run via `hdf5-pure`) are done (ask the user before publishing): CHANGELOG, guide,
      crates.io, website, Zenodo DOI (once the user has enabled Zenodo).

- [x] 6b. **Released 12 Dec 2026, 12:51: 0.3.0 on crates.io (five crates), tag v0.3.0; includes the HIP backend (RX 9070 XT passed).** 0.3.0, scope decided by the user 12 Dec: fluids on the CPU, uniform grids; HIP if the RX 9070 XT test passes by
      then; fluids on the GPU in 0.4; fluids with mesh refinement later. Items: (1) TOV equilibrium convergence (h = 0.125
      running); (2) the radial F-mode frequency against published values, Cowling and full GR; (3) the shock-tube value
      confirmed against Martí & Müller; (4) fluids in run files and nr-run (matter kind "fluid", TOV data, EOS, HDF5
      fields); (5) guide chapter "Fluids", website, changelog; (6) remove the unstable-fluids gate, tests, publish.
      Estimate: about 3–4 days of loop work plus compute (the oscillation runs are the long pole).
      *Item 3 done 12 Dec: an exact SRHD Riemann solver (benchmarks/tools/srhd_riemann_exact.py) gives for Martí & Müller's
      problem 1: v* = 0.7139903, shock speed 0.8283727, p* = 1.447686, shell density 5.0706 (the literature's 0.714 / 0.828);
      the 1D test now asserts against it (peak 0.719 at the coarse test grid, 0.7% overshoot at the shell edge).*
      *Item 2 started 12 Dec: `tov_oscillation` example and `benchmarks/tools/tov_frequency.py`; runs queued on the farm
      (Cowling h = 0.5 to t = 1000, h = 0.25 to t = 600; Z4c h = 0.5 to t = 1000). Targets for this star (K = 100, Γ = 2,
      ρ_c = 1.28e-3), as cited in arXiv:1011.3010 sec. 3: F-mode 2.706 kHz in Cowling and 1.458 kHz in full GR (mode
      calculations); that paper's 3D measurements 2.684(40) and 1.440(50) kHz.*
      *Item 4 done 12 Dec: run-file format 2 has `[initial_data] kind = "tov"` (k, gamma, rho_c, rho_atm; one level,
      star at the centre; the box must hold 1.2 × the isotropic radius), `[evolution] cowling`, and the observer `fluid`
      (t, ρ_c, ρ_max, rest mass, α_c) into the HDF5 output; `run_with` has a fluid branch with its own checkpoints (grid,
      conserved and primitive variables): a resumed star run equals a straight one bit for bit (test, coupled and
      Cowling); `nr-run check` describes star files; nr-run passes the feature through.*
      *Item 2, first result 12 Dec (Cowling, h = 0.5, n = 49, to t = 1000, spectrum from t = 50): F = 2.567 kHz (reference
      2.706, −5.1%), H1 = 4.271 kHz; central density drifts +3.7% over the run, rest mass −0.1%. Low frequencies are
      expected at this resolution (16 points across the radius); h = 0.25 decides the convergence.*
      *Coupled to Z4c (h = 0.5, to t = 1000): F = 1.457 kHz (reference 1.458), H1 = 3.598 kHz; stable, rest mass to 0.1%.
      Caution: better agreement than the Cowling run at the same grid, and the window's frequency resolution is 0.21 kHz
      (peaks interpolated): needs the convergence series before it counts as validated.*
      *Convergence 12 Dec (spectra from t = 50; Cowling to t = 1000 except h = 0.25 to 600):
      Cowling F = 2.567 / 2.624 / 2.686 kHz at h = 0.5 / 0.375 / 0.25 (reference 2.706: −5.1%, −3.0%, −0.7%);
      Cowling H1 = 4.271 / 4.362 / 4.463 (reference 4.547: −1.8% at h = 0.25); monotone, about first order (the
      star's surface limits it; a three-point extrapolation gives 2.77 and 4.61, +2.5% and +1.5%, fragile with
      this frequency uncertainty). Coupled to Z4c: F = 1.457 / 1.472 kHz at h = 0.5 / 0.375 (reference 1.458:
      −0.1%, +1.0%). At the finest grids both within 1% of the mode calculations, comparable to the 3D codes of
      the literature (2.684 and 1.440 kHz in arXiv:1011.3010). TOV equilibrium (item 1): ρ_c drift to t = 20 of
      3.2% / 1.8% / 1.24% at h = 0.5 / 0.25 / 0.125 (coupled): converging, below first order (surface).*
      *Added by the user 12 Dec: CCZ4 cross-check, the same star with CCZ4 (κ₁ = 0.02 as Z4c), h = 0.5 to t = 1000 queued.*
      *CCZ4 cross-check done 12 Dec: F = 1.439 kHz (Z4c 1.457, reference 1.458, 3D codes 1.440 ± 0.050), H1 3.608 (Z4c 3.598);
      ρ_c equal to 1e-5 at t = 10; both stable to t = 1000, rest mass to 0.1% (CCZ4 drifts slightly less: max |Δρ_c| 12.2%
      against 14.6%). The formulations agree within the truncation error of this grid.*
## Log
- 12 Dec 2026, 20:46: 7j hyperboloidal evolution added (user, from the first literature digest).
- 12 Dec 2026, 20:19: roadmap extended (user): excision, characteristic matching, complex scalar and vector fields, modified gravity, tracers, and section 7 (DG, generalized harmonic, boundaries, elliptic solver, task-based parallelism, refinement criteria, cosmology, 3D output, Python).
- 12 Dec 2026, 19:31: roadmap extended (user): several box chains, waveforms, horizon spin, spectral binary data, CCE, fluid numerics, EOS, fluids with refinement, BNS data import, neutrino transport; 3b, 3c ticked.
- 12 Dec 2026, 17:09: 0.5 (B): moving boxes in run files (follow), bit for bit on the GPU (GR3).
- 12 Dec 2026, 16:46: 0.5 (C): device = "gpu" for black-hole and flat run files, bit for bit with every observer (GR2).
- 12 Dec 2026, 16:41: 0.5 (A): mesh refinement on the GPU, bit for bit (GR1), 40-50x the processor for two punctures.
- 12 Dec 2026, 16:13: GPU survey on RunPod (user): 18 more cards, V100 to B200, all 16 tests bit for bit on each; 24 models in total; about $10.
- 12 Dec 2026, 15:52: 0.5 scope decided (user): GPU mesh refinement, moving boxes in run files, device = gpu for all runs, horizon finder fix; 0.6 the binary.
- 12 Dec 2026, 14:07: RELEASE 0.4.0 published (the fluid on the GPU, CUDA and HIP, device = "gpu" for stars, MI300X tested), tag v0.4.0.
- 12 Dec 2026, 13:52: 0.4 items 2 and 5: MI300X bit for bit (3z-b done); run files with device = "gpu" for stars (GF3).
- 12 Dec 2026, 13:26: 0.4 items 1 and 3: the fluid on the GPU, bit for bit (GF1, GF2; example output identical), ~40× the laptop.
- 12 Dec 2026, 12:53: bookkeeping: 2h, 3x-d, 3y-1, 5b closed (done earlier).
- 12 Dec 2026, 12:51: RELEASE 0.3.0 published (neutron stars, AMD GPUs, Blackwell fix, A100/H100/RTX 5090/RX 9070 XT tested), tag v0.3.0.
- 12 Dec 2026, 12:36: 3x-b/3x-c done: HIP backend passes all GP tests bit for bit on the RX 9070 XT after a stack fix (inlining); HIP goes into 0.3 (user's condition met).
- 12 Dec 2026, 12:11: 0.3 CCZ4 cross-check: the star with CCZ4 agrees with Z4c (F 1.439 vs 1.457 kHz); 0.3 ready to publish.
- 12 Dec 2026, 09:48: RELEASE 0.2.2 (user): all five crates, README links absolute; tag v0.2.2 on branch release-0.2.2; main at 0.2.2.
- 12 Dec 2026, 09:24: RELEASE 0.2.1 (user): numerical-relativity-gpu only, the NVRTC architecture fallback for RTX 50-series; tag v0.2.1 on branch release-0.2.1.
- 12 Dec 2026, 09:18: 3z-c parked as nice to have (user): Azure quota blocked; users can report Windows Server results.
- 12 Dec 2026, 08:53: 0.3 items 1–2: TOV and F-mode convergence recorded (Cowling F −0.7% at h = 0.25, coupled +1.0% at h = 0.375).
- 12 Dec 2026, 08:15: 3z-a done: A100, H100, RTX 5090 pass all GP tests bit for bit; Blackwell NVRTC bug found and fixed.
- 12 Dec 2026, 08:10: Azure: budget alert set, A100 quota (24 vCPU) and regional cores (32) requested in Sweden Central.
- 12 Dec 2026, 02:58: F-mode coupled to Z4c, h = 0.5: 1.457 kHz (reference 1.458).
- 12 Dec 2026, 02:41: RELEASE 0.2.0 published (numerical-relativity, -tensor, -gpu, -pump, nr-run), tag v0.2.0.
- 12 Dec 2026, 02:40: 2e done (head-on: common horizon from t = 6, final M_irr 0.9987, E_rad 9.08e-4 M); 3y-3 ticked; 6x closed.
- 12 Dec 2026, 01:56: F-mode, Cowling h = 0.5: 2.567 kHz (reference 2.706); h = 0.25 pending.
- 12 Dec 2026, 01:25: 0.3 item 4: TOV stars in run files (kind tov, cowling, fluid observer, checkpoints).
- 12 Dec 2026, 01:19: 0.3 item 2: TOV oscillation runs queued; targets 2.706 kHz (Cowling), 1.458 kHz (full GR).
- 12 Dec 2026, 01:07: 0.3 item 3: shock tube confirmed against an exact Riemann solver (v* = 0.71399).
- 12 Dec 2026, 01:06: 0.3 scope decided (user): fluids on the CPU on uniform grids, HIP if tested; fluid GPU port in 0.4.
- 12 Dec 2026, 01:00: benchmark matrix with the paper's settings complete (Z4c, CCZ4; ρ = 1, 2, 4; ρ = 4 via nr-farm on the
  GPU machine's CPU): all gauge waves pass with 4th-order convergence (weak ones over all 1000 crossings; strong ones
  with a slowly converging late-time part, the growing gauge mode); damped Z4c passes the strong gauge wave too (the
  paper: crashes); expanding Gowdy fails at t = 20 (literature: ~30 for all schemes). 1e, 1f, 1g ticked: 1f resolved
  as weak dissipation (constraint growth gone with σ = 1) plus a slicing effect (uniform lapse collapse with small
  constraints under 1+log, consistent with Cao & Hilditch's "no blow-up").
- 11 Dec 2026, 23:49: 3w planned (user): overlap the initial-data solve with the GPU evolution, then CTT on the GPU.
- 11 Dec 2026, 23:17: coupled TOV at h = 0.25: drift 3.2% → 1.8% (order ≈ 0.8, surface-limited).
- 11 Dec 2026, 23:15: 3y-4 done: nr-farm migrate (checkpoint migration, tested); cancel stops the whole process group. Publication dry run of all release crates passes.
- 11 Dec 2026, 23:11: the GPU machine joined the network; GPU production restarted from the frozen tag (the two Windows points skipped); CPU production queue held for the farm jobs.
- 11 Dec 2026, 22:47: user approved publishing 0.2 once the ρ = 4 runs and the head-on rerun are done.
- 11 Dec 2026, 22:44: 3z planned: data-centre GPUs tested by renting cloud instances.
- 11 Dec 2026, 22:37: 0.2 scope decided: CCZ4 in, HIP out, fluids 0.3; estimate 14–15 Dec.
- 11 Dec 2026, 21:45: horizon finder: common horizon validated against an independent solver (sep 0.5); threshold is 0.766 in our units; Newton fallback.
- 11 Dec 2026, 21:01: nr-farm Windows workers, tested on the GPU machine's Windows side.
- 11 Dec 2026, 20:42: 3y-2 portable maths tried (checksums identical Linux/Windows) and dropped by user decision.
- 11 Dec 2026, 20:30: 2e first head-on run (E_rad 9.1e-4 M at R = 10); common-horizon failure diagnosed (unstable flow for l ≳ 3).
- 11 Dec 2026, 20:16: 1f with σ = 1: no constraint blow-up; uniform lapse collapse remains (slicing effect).
- 11 Dec 2026, 20:08: nr-farm: priorities, dependencies, cancel, retry.
- 11 Dec 2026, 19:52: 3y-3 nr-farm first version (push model; local end-to-end test).
- 11 Dec 2026, 19:33: 1g CCZ4/Z4cc on the GPU, bit for bit with the CPU (GP3, RTX 4090 under Windows).
- 11 Dec 2026, 19:19: 1g decisive: damped CCZ4 with the paper's dissipation (σ = 1) passes the A = 0.1 gauge wave to t = 1000.
- 11 Dec 2026, 18:53: 3y-1 Headscale server up on the laptop (own relay, certificate, DNS updater); laptop joined.
- 11 Dec 2026, 18:53: CCZ4 gauge wave lasts 5–10× longer than Z4c, not yet 1000; gauge-wave growth analysed (continuum mode + numerical part without dissipation).
- 11 Dec 2026, 17:58: 3y distributed computing planned (design note; Headscale, SSH keys only).
- 11 Dec 2026, 17:51: 1g CCZ4/Z4cc implemented on the CPU; agrees with Z4c to round-off where the Z4 constraints hold.
- 11 Dec 2026, 17:41: 1g CCZ4 option planned (design note from the paper's LaTeX source); gauge-wave growth-rate scan started.
- 11 Dec 2026, 17:03: 5b-2 full coupling (fluid stress-energy into Z4c); coupled TOV star in equilibrium.
- 11 Dec 2026, 16:44: CUDA on Windows 11 tested on iconia (all GP tests); device layer 3x-a verified; device table updated.
- 11 Dec 2026, 16:14: 3x-b HIP backend written (compiles, untested on hardware); gpu/test_on_amd.sh; NR_REQUIRE_GPU.
- 11 Dec 2026, 15:59: AMD GPUs (3x) added to the roadmap; device table `gpu/devices.json` on the Package page.
- 11 Dec 2026, 15:28: 1f: driver coefficient 1 does not cure the lapse collapse; κ₁ = 0 runs queued.
- 11 Dec 2026, 15:04: iconia stopped (15:00, late) and powered off after copying the results. GPU checks of main on
  the free card: 13 pass, 1 ignored; GP3 bitwise for harmonic lapse and shift, Gamma driver coefficient 1, χ below
  the floor (items 2b, 1b+); GP13 built-in scalar field GPU = CPU, in-core = out-of-core (5a). Resolution series
  analysed (study results README).
- 11 Dec 2026, 13:41: driver option corrected to coefficient 1 (Cao & Hilditch); 1f scans requeued.
- 11 Dec 2026, 13:32: 1f: the puncture-gauge failure is a uniform lapse collapse (1+log).
- 11 Dec 2026, 13:28: 5b-1 (relativistic fluid, 1D, flat). GPU checks prepared for tonight (GP3).
- 11 Dec 2026, 13:20: 6x-e (format-2 checkpoints).
- 11 Dec 2026, 13:01: expanding Gowdy fails early and worse at higher ρ; joined to 1f.
- 11 Dec 2026, 12:49: 2c interim (convergent mass until t ≈ 16, then a boundary effect); 1f opened.
- 11 Dec 2026, 12:47: 1c/1d done (matrix complete; Verification updated; one open problem).
- 11 Dec 2026, 12:34: 6x-c (format-2 runner, nr-run dispatch).
- 11 Dec 2026, 12:20: 6x-a/b (HDF5 output, format-2 parser).
- 11 Dec 2026, 12:08: 5a done (built-in scalar field).
- 11 Dec 2026, 12:05: 2f done (moving refinement boxes, puncture tracking).
- 11 Dec 2026, 11:47: Gowdy testbeds (both directions); queued after the matrix.
- 11 Dec 2026, 11:00: harmonic shift and the shifted gauge wave; queued after the matrix.
- 11 Dec 2026, 08:50: B8 fixed (spin-weighted harmonics); head-on example ready; repository restructured (studies/, benchmarks/); benchmark queue restarted from benchmarks/.
- 11 Dec 2026, 07:02: 3a done (fixed mesh refinement on the CPU).
- 11 Dec 2026, 05:44: 2d done (apparent-horizon finder).
- 11 Dec 2026, 05:35: 2a complete (Bowen–York); 2b: χ floor, shell constraint monitor, puncture example.
- 11 Dec 2026, 05:16: 2a (Brill–Lindquist part) done; step-1 matrix running in the background.
- 11 Dec 2026, 05:10: 1b done (testbed runner, nr-run testbed, puncture-gauge option).
- 11 Dec 2026, 04:54: 1a done (rectangular periodic boxes, whole-box constraint monitor).
- 11 Dec 2026: log started; specification of the AwA tests checked against the 2004 paper.
