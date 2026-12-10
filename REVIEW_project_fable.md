# Project review by Claude Fable 5.2, 10 Dec 2026

Scope: the whole repository at commit `4201873` — plan v2.77, the four crates, the Phase D
runner and queue scripts, the analysis tools, the result CSVs, the documentation tree.
It follows `REVIEW_fable.md` (same day), which covered the Komar code and the rate-1.5 question;
points made there are not repeated unless their status changed.

Review only. Nothing committed, pushed, deployed or run on iconia; no reminders created.
The only file written is this one.

How it was done:
- I read myself: the plan (all of it), `pump.rs`, `spectral.rs` (first half), `phase_c.rs`,
  `phase_d.rs`, `examples/phase_d.rs`, `z4c.rs` (equations), `z4c_grid.rs` (all non-test code),
  `maxwell.rs`, `phase_d_ladder.py`, the queue scripts, and ran read-only scripts over the
  result CSVs (numbers in section A).
- Four sub-reviews (same model, read-only) covered `tensor-core`, the `gpu` crate against the
  CPU code, the remaining `solver` modules, and docs/tools/scripts. Their findings are marked
  **[sub]**; I re-checked the ones marked **[sub, checked]** against the code. The others I have
  not verified.
- Not done: no run of the GPU tests (no CUDA here), no new simulations, `linear.rs` physics read
  only through its tests, `phase_b.rs` not read.
- Tests: see section E (status at the time of writing).

---

## Summary

The engineering is careful and the core equations check out. The main risks are in the
experimental design and in how results are summarised, not in the right-hand sides.

1. **The pulses of later turns arrive strongly defocused (A1).** Every packet starts at t = 0
   with the same waist σ = 0.8, set back by its firing time. A packet with kσ = 3.35 has a
   Rayleigh range of only 1.34, so a packet that travels 14 before reaching the centre is about
   ten times wider there. In the K = 6 run the light's angular momentum inside r = 2 falls from
   2.4e-3 (turn 1) to 1.3e-4 (turn 6). "K turns" is therefore not K repetitions of one turn,
   and "levels off after three turns" has a trivial candidate explanation.
2. **The strongest runs end with half the light still inside (A2).** At ε ≈ 0.27–0.29 the light
   lingers about 10 time units longer than in the linear run; 36–55% of J0 is still inside the
   ADM sphere at t_end, and the "late" window starts while light is still inside r = 2.
3. **The persistence statistic is a signed mean of an oscillation (A3).** The quoted
   "late |ν|/ε ≤ 0.003" is |mean ν|. The late RMS is 0.01–0.03 and the late maximum up to 0.09
   (8% of the pumping peak, against a 10% criterion). In r05 it *rises* from t ≈ 20 to the end
   of the run. H3 still looks refuted, but with a much thinner margin than the plan states.
4. **The light's own angular momentum is not conserved by the grid (A4).** In the linear
   (flat-space Maxwell) runs L_z grows by 0.9% per time unit at h = 0.149 (13% in the K = 3
   run), about four times the energy loss the plan tracks. It converges at about h⁴.
5. **Run provenance can be silently wrong (C1–C3)**: a result CSV can be paired with a run-file
   copy it was not produced from, a truncated CSV can count as finished, and a checkpoint resumes
   under changed parameters. Two starts of one queue share checkpoints with no lock (C4).
6. **The ladder tool does not compute the statistic the v2.77 decision rule is written in**
   (per-turn RMS), and the gauge comparison declared "required" cannot be specified in a run
   file (`harmonic` has no key) (D1, A8).
7. Core code: no error found in the Z4c right-hand side, the conformal Ricci tensor, the Maxwell
   coupling, the EM matter terms, the initial-data scalings or the GPU port (B, F).
   "191 tests pass" on the laptop means 181 real tests; the 10 GPU tests return early (E1).

---

## A. Science and experimental design

### A1. Later pulses are defocused: the turns are not equal (most important)

`PumpProtocol::shots` (`simulation/src/pump.rs:257`) places packet n at
`centre = pos − d·t_n` with the same Gaussian envelope for every n. So each packet has its
waist at its *starting* position, not at its emitter or at closest approach.

- A Gaussian amplitude envelope e^{−r²/σ²} with σ = 0.8 and k = 2π/1.5 = 4.19 has Rayleigh
  range z_R = kσ²/2 = 1.34. After a path z the transverse width is σ√(1 + (z/z_R)²).
- Path from the start to the closest approach is t_n + 2.83:

| Protocol | Packet | Path | Width at the centre |
|---|---|---|---|
| baseline, K = 1 | first / last | 2.8 / 5.1 | 1.9 / 3.1 |
| K = 3, Δt = 0.75 | last | 11.1 | 6.7 |
| K = 3, Δt = 0.5 (r05) | last | 8.3 | 5.0 |
| K = 6, Δt = 0.5 (k6r05) | last | 14.3 | 8.6 |

  The plan's own check fits: |P|/U = 0.92 at kσ = π means the plane-wave components spread over
  about ±23°.
- Measured in the existing linear runs (EM angular momentum inside r = 2, maximum per turn):

| Run | Turn 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| lin_k6r05 | 2.37e-3 | 2.04e-3 | 9.3e-4 | 4.3e-4 | 2.2e-4 | 1.3e-4 |
| lin_r05 (K = 3) | 2.37e-3 | 2.05e-3 | 9.2e-4 | | | |
| lin_k3 (Δt = 0.75) | 1.71e-3 | 1.03e-3 | 3.0e-4 | | | |

  At r = 1 the fall is steeper (1.6e-4 to 8.6e-6 over six turns). Grid dissipation cannot
  explain this (EM energy loss is below 1% in these runs). The turn windows are mine
  (one pattern period, starting half an interval before the first closest approach).

Consequences:
- **Multi-turn conclusions are weaker than stated.** "H3 refuted for K = 2, 3, 6" tests a pump
  whose later turns deliver a small fraction of the first turn's light to the centre. Sustained
  pumping with equal turns has not been tested.
- **"The growth stops after three turns, one ring crossing time"** (plan, k6r05 paragraph):
  turns 4–6 put 5–18% of turn 1's L_z into r = 2. A levelling-off is expected from that alone.
- **ν does not follow the light inside the sphere.** In r05 the RMS of ν/ε per 2-unit window
  peaks at t = 8–10 (0.84), when L_z(2) has already fallen tenfold from its maximum at t = 2–6.
  Whatever ν is, it lags the local light content; that deserves a sentence in the analysis.
- **Phase B and Phase C/D do not run the same train.** Phase B injects every packet 2.5σ before
  its emitter (equal packets). The plan's "for free propagation this is the same train" (Phase C
  design, item 1) is not right for n > 0.
- **The picture of the machine is off.** With widths of 1.9–3.1 at the centre even in the
  baseline, "misses the centre by b = 1" and the σ-circles of the snapshot figure describe the
  centroids only. ε = U_total/R overstates the strength at the centre for K > 1.

Fix, cheap: the magnetic field is already built in Fourier space. Give each packet its waist at
the emitter (or at closest approach) and back-propagate it by t_n with the exact vacuum phase
e^{+i|q|t_n} per mode before summing; the starting data then contain converging packets. The box
must hold the wider initial packets (`phase_d --check` should print the real extent). A larger
kσ helps too but costs resolution.

What I did not do: run a propagation test. The estimate and the CSV numbers agree in order of
magnitude; a direct test (one packet, measure its second moment at the emitter for t_n = 0 and
t_n = 10) would settle it in minutes on the laptop.

### A2. The strongest runs are not finished at t_end

From the CSVs (L_z in the curved measure, J0 = `adm_jz` at t = 0):

| Run | ε | α_min | L_z(R_ADM)/J0 at t_end | L_z(2)/J0 late | Linear partner |
|---|---|---|---|---|---|
| k3_eps1e-1 | 0.29 | 0.47 | 0.55 at t = 30 | 0.008 at t = 24, 0.001 at 28 | below 1e-4 after t = 16 |
| r05_eps1e-1 | 0.27 | 0.39 | 0.36 at t = 26 | 0.03 at t = 16, below 1e-3 at 20 | zero after t = 12 |
| k6r05_eps3e-2 | 0.16 | | 0.14 (mean of the last 2 units) | | |

- The light leaves about 6–10 time units later than in the linear run. That is itself a clear
  nonlinear effect (lapse and Shapiro delay at M/r ≈ 0.1–0.3) and is not reported in the plan.
- The persistence window is computed from flat travel times (`phase_d_ladder.py:199`). For
  k3 at ε = 0.29 it starts at t = 21.2, when L_z(2) is still about 2% of J0. The storage S
  subtracts L_z, so the verdict is not obviously wrong, but "one crossing time after pumping" is
  not what is being judged at these strengths.
- The runs end before the light has left the ADM sphere, so nothing can be said about what
  remains afterwards at ε ≳ 0.15. The H3 criterion "at every tested ε up to ε_max ≈ 0.1" is met
  only if those points are rerun longer (or the claim is limited to ε ≲ 0.1).
- At these strengths the finite-radius ADM integrals drift by 8–22% before the light leaves
  (M/M0 up to 1.08, J/J0 up to 1.22 in k3_eps1e-1), so they cannot serve as conserved references.

### A3. The "nothing persists" numbers are signed means

`phase_d_ladder.py:256,259` uses `mean = sum(late)/len(late)` and tests `abs(mean)`. The plan's
notation table says "late mean |ν|". ν is a zero-mean oscillation (previous review), so the
signed mean hides it. Recomputed at r = 2 (same windows as the tool):

| Ladder | ε | pump RMS ν/ε | late \|mean\|/ε | late RMS/ε | late max/ε |
|---|---|---|---|---|---|
| baseline | 1e-4 … 1e-2 | 0.57–0.65 | 0.001 | 0.010–0.011 | 0.040 |
| k3 | 0.006 | 0.25 | 0.0002 | 0.012 | 0.039 |
| r05 | 0.0028, 0.0055 | 0.44, 0.42 | 0.003 | 0.033 | 0.093 |
| k6r05 | 0.011 | 0.13 | 0.0001 | 0.023 | 0.055 |

- The late RMS is the same in units of ε at every weak ε (baseline: 0.0109, 0.0108, 0.0109,
  0.0100). So it is a second-order signal, not noise.
- In r05_eps1e-3 it is not a decaying tail. RMS of ν/ε in 2-unit windows: 0.008, 0.006, 0.002,
  0.002 for t = 12–20, then 0.031, 0.028, 0.049 for t = 20–26, rising to the end of the run.
  Σ_ref rises with it (9e-5 to 1.5e-3). The timing suggests something returning from the outer
  boundary (half-width 14); I have not verified that.
- Against the tool's own 10% rule, the late maximum in r05 is 8% of the pumping peak (0.093 of
  1.14). The 3×floor test I did not recompute.

So the statement to make is: after pumping, ν/ε falls to about 0.002 RMS (r05, t = 16–20), a
factor 200–400 below its pumping value; later a second-order signal of unknown origin reappears.
Suggested: report late RMS and maximum, end the window at the first possible boundary return, and
run the box test for r05 (only the baseline has one).

### A4. EM angular momentum drifts by several per cent in the linear code

In flat-space Maxwell L_z of free packets is conserved exactly. In the linear partner runs,
L_z inside the ADM sphere, before any packet reaches it:

| Run | h | L_z/L_z(0) | EM energy/U0 |
|---|---|---|---|
| lin_k3 | 0.149 | 1.041, 1.075, 1.105 at t = 4, 8, 12 | 0.992, 0.985, 0.977 |
| lin_r05 | 0.11 | 1.015, 1.028, 1.038 | 0.998, 0.996, 0.993 |

Maximum over each run (this includes the moment the packets cross the sphere, so it is an upper
bound): 1.20 (h = 0.2), 1.074 (0.149), 1.033 (0.12), 1.003 (0.075, rate-2 grid). The ratios
are close to h⁴.

- This is the largest first-order discretisation error I found, about four times the energy
  loss, and the plan does not mention it. J_ADM at finite radius drifts along with it
  (J/J0 = 1.13 at t = 12 in lin_k3).
- It cancels in ν only to the extent that both codes share it and the ε_ref subtraction holds.
  It bears directly on Σ_ref, the "code difference" that ν is carved out of.
- Worth a line in the plan next to the EM energy budget, and worth understanding (anisotropic
  dispersion of a diffracting packet is my guess, not checked). With converging packets (A1)
  the size will change.

### A5. What "storage" was actually tested

- The falsification criteria define storage inside "a sphere of radius R_s enclosing the
  array". It is measured at r = 1, 2, inside the ring, because the sharp volume cut-off through
  the packets raises the floor at r = 3. Angular momentum held between r = 2 and the ring, or
  just outside it, is not covered.
- On the ADM sphere the late residual J/J0 (last two time units, L_z ≈ 0) is +0.027 in the
  baseline linear run and +0.014 in the weak nonlinear runs; −0.03 against +0.06 in r05;
  +0.08 against +0.05 in k3. These are first-order errors of several per cent in both codes, so
  the enclosing-sphere criterion can only be tested to that accuracy.
- Only angular momentum is tested. H3 also names energy; D6 (nonlinear energy budget) is still
  open, and no quasi-local energy storage is measured.
- This does not overturn the result. It should be stated as: no storage of angular momentum
  inside r ≤ 2, weak to moderate ε, with the caveats of A1–A3.

### A6. Constraints are not monitored in production

The plan lists ‖H‖, ‖M_i‖, ‖D_iE^i‖, ‖D_iB^i‖ "monitored at every output". The samples carry
only the RMS of Θ inside the ADM sphere (`phase_c.rs:296-303`). Θ is damped and propagates, and
says nothing about the momentum constraint, which is exactly the term that separates S_K from
S_V. `Z4cGrid::divergence_in_ball` exists but is not called by the runner; there is no
Hamiltonian or momentum constraint norm function at all (`rhs_at_t0` is used in tests only).
Suggested: add ‖H‖, ‖M‖ and ∫√γ φ^iM_i/8π inside each inner sphere to the samples; the last one
is the residual of the identity J_K = L_z + S_V directly.

### A7. Gate C: second-order convergence in a fourth-order code

The offsets between the two codes shrink at order 1.4–2.4 (plan, "Gate C at three
resolutions"), and Gate C is declared passed on a Richardson limit at that order. Every operator
is fourth order (sphere interpolation included). The plan does not say where second order comes
from. Candidates: the runs are not in the asymptotic regime at 7.5–15 points per wavelength; the
NewRad band; the missing start taper in the FFI (A9). Until that is identified, "converges to
zero within 1%" rests on an assumed order. A4 is a fourth-order counter-example in the same data,
so the EM transport is not the culprit.

### A8. The required gauge comparison cannot be run

Plan v2.77 makes a gauge comparison "a required step". `Z4cParams::harmonic` has no run-file key
(`phase_d.rs:123-180`; the only use in `simulation/src` is the baseline literal at
`phase_c.rs:80`). Available from run files: `eta`, `evolve_lapse`, `evolve_shift`. Note also that
the lapse boundary speed is √2 on CPU and GPU even for harmonic slicing
(`z4c_grid.rs:362`) **[sub, checked]**. No gauge-variation run is in `queue_cycles.sh`.

### A9. Smaller points

- **FFI taper at the end only** (`phase_c.rs:321-333`). Ψ₄ at t = 0 is not zero (near field of
  the packets), so the periodic DFT sees a jump at the wrap-around. It largely cancels in the
  nonlinear/linear ratio; absolute band energies are affected.
- **Frozen discrete divergence.** E is divergence-free spectrally, not for the 4th-order
  stencil. With central differences div(curl) = 0 exactly, so the initial discrete div E (about
  0.1% of k|E| for a chord 20° off the axis, my estimate) stays where the packets started, as a
  static field. Later packets of the same emitter pass through it. Small, shared by both codes at
  first order; recording ‖div E‖ (A6) would bound it.
- **No divergence cleaning** in `maxwell.rs`, although the plan's architecture table says
  "with divergence cleaning".
- **det γ̃ = 1 and tr Ã = 0 are never re-imposed** (CPU and GPU agree on this **[sub]**).
  Standard practice enforces both after each step. Harmless in tests; unknown at ε = 0.3.
- **No check that the train fits the box.** `PumpProtocol::extent()` is never called;
  the DFT is periodic, so a packet near the edge wraps around silently. `--check` prints the
  extent for a human to compare.
- **Points per wavelength.** kσ = 3.35 makes the packet broadband (wavelengths from about 1.0
  to 2.5); at h = 0.149 the short end has 7 points.

---

## B. Core code: what was checked and found correct

By reading and re-deriving, not numerically:
- `z4c_rhs` against Bernuzzi–Hilditch: χ, γ̃, K̂ (with κ₁(1−κ₂)αΘ and 4πα(S+ρ)), Ã (trace-free
  part, Lie terms), Θ (−κ₁(2+κ₂)Θ, −8πρ), Γ̃ (all terms, −2ακ₁(Γ̃−Γ̃_d), −16παγ̃^{ij}S_j),
  1+log with K̂, integrated Gamma-driver, frozen-field mask.
- `ricci_conformal`: index structure of R̃_ij and R^χ_ij.
- Stencils in `z4c_grid.rs`: d1, d2 (mixed as product), upwind, KO with σ/(64h).
- `maxwell_rhs`, `em_matter`: √γ in S_i, lowering, αK terms, Lie terms.
- `initial_grid`: K_ij = ψ⁻²Ā_ij, E = Ē/ψ⁶, consistent with the CTT scalings in the plan.
- `run_linear` image: h_μν from h̄_μν, K_ij = −½(ḣ_ij − ∂_ih_0j − ∂_jh_0i), α = 1 − ½h_00.
- `WavePacket::energy`: closed form re-derived.
- Komar, S_V, L_z: as in the previous review.

Findings in the core code:
- **B1.** `phase_c.rs:50-52` doc comment is stale ("copied back after every step", "bitwise the
  same as the CPU") **[sub, checked]**.
- **B2.** `write_outputs` still decides on Komar columns from the first sample's length
  (previous review, F5); together with C3 a resume can drop or mix columns.
- **B3.** The linear image sets ∂_ih_0j to zero on the outermost layer and to 2nd order one cell
  in (`phase_c.rs:740-746`). Fine for spheres well inside the box; undocumented.

### Other solver modules **[sub]**

No sign or prefactor error was found in any formula the production pipeline uses (ADM
equations, stencils, Sommerfeld and NewRad, sphere quadrature, Ψ₄ and its fluxes, FFI, Poynting
and TT fluxes, CTT scalings, Poisson solver; Gaussian units throughout). Findings:

- **B4. CTT data are wrong in the outermost layers** **[sub, checked in the code]**.
  `d1_scalar` (`initial_data.rs:79-83`) returns 0 within two cells of the box faces, so
  W = V − ¼∇U loses its ∇U term there, Ā_ij is zero on those layers and contaminated on the next
  two. K_ij then has a jump and a momentum-constraint violation at the outer boundary at t = 0.
  The size is not measured (Ā is small there). Test I3 looks only at |x| ≤ 2. Related: ∇²U = ∂_iV^i
  has a 1/r² source, but `solve_free_space` assumes compact support. Worth printing the momentum
  residual on layers 0–5 once; an error entering from the boundary at t = 0 is what the ADM-mass
  drift studies kept finding.
- **B5. Ψ₄ uses the vacuum Weyl formula** (`psi4.rs:19`), while the light crosses the extraction
  spheres. The omitted term is (E·m̄)² + (B·m̄)², quadratic in the field like the signal itself;
  it vanishes for a purely outgoing transverse wave but not for near-zone field. The plan knows
  this for the full spheres; for the caps it is assumed negligible, not measured. Sampling
  (E·m̄)² + (B·m̄)² on the caps once would settle it.
- **B6. Unconverged solves pass silently** **[sub, checked]**. The four
  `solve_free_space(…, 1e-13, 20_000)` calls in `initial_data.rs` discard the residual and the
  iteration count, and the fixed-point loop exits at `max_iter` without a flag. A warning or an
  assert costs nothing.
- **B7. Initial data are not bitwise reproducible across thread counts** **[sub, checked]**:
  the CG dot product is a rayon `sum()` (`poisson.rs:67-69`). Runs on the laptop and on iconia
  start from data that differ at round-off. The plan's "bitwise identical" statements hold for
  the evolution, not from the run file.
- **B8. `spin_weighted_ylm` has the wrong sign for odd m** (`psi4.rs:124-139`; checked
  numerically by the sub-review: ₋₂Y₂₁(0.7) = −0.3586 against +0.3586). The test covers m = 0, 2
  and orthonormality, which is blind to sign. `psi4_mode` is used only in tests; fluxes are
  unaffected. Fix before any mode decomposition is reported.
- **B9. Legacy code.** `newton.rs`, `residual.rs`, and the ADM evolution (`grid.rs`, `adm.rs`,
  3000 lines) are used only by `bench.rs` and one cross-check test; `MatterGrid` is unreachable
  from the public API; `bench.rs` times the ADM path, not Z4c. Several of the weakest tests are
  in this code (momentum constraint tested on flat space only; `rk4_convergence_order` tests an
  RK4 written inside the test).

---

## C. Runner and queues (operational risk)

- **C1. Stale CSV with a new run-file copy** **[sub, checked]**. `run_spec` overwrites
  `<results>/<name>.run` (`phase_d.rs:323`) before the "already done" test (`:335`). Edit a run
  file, re-queue, and the old CSV is now described by the new parameters. The ladder tool reads
  exactly these copies for its comparability check.
- **C2. A truncated CSV counts as finished** **[sub, checked]**. The checkpoint is removed at
  the end of `run_until` (`phase_c.rs:658`), then `write_outputs` creates the CSV non-atomically
  (`phase_d.rs:221`). A kill in between (the daily stop) leaves a partial or empty CSV and no
  checkpoint: "already done, skipped", and the run is lost. Fix: write to a temporary file and
  rename, and remove the checkpoint after the outputs are on disk.
- **C3. Checkpoints do not record the configuration** **[sub, checked]**. Resume checks only the
  grid size and the step count (`phase_c.rs:564,578`). A changed amplitude, κ₁, η, eps_ko,
  radpower, `komar`, `sample_every`, integrator or device resumes without complaint. Fix: store
  the run-file text (or a hash) in the checkpoint and refuse a mismatch.
- **C4. No lock.** Starting a queue twice gives two processes on the same checkpoint, CSVs and
  GPU. This is the failure the restart protocol guards against by hand. `flock -n` on a lock
  file in the queue scripts (or in `run_spec`, per job) would make a double start harmless.
- **C5. A parse error stops the whole queue** **[sub, checked]**. `RunSpec::read(...)` panics at
  `examples/phase_d.rs:25`, outside the `catch_unwind` at `:38`, and files are parsed one at a
  time, so a bad key late in the list shows after hours. It has happened
  (`run_cycles.log`: "unknown key integrator" **[sub]**). Fix: parse all files first, or run
  `--check` at the top of the scripts.
- **C6.** The binary's git commit is not recorded in logs or CSVs **[sub]**. With C1 and C3 this
  means a result cannot be tied to code and parameters after the fact.
- **C7.** 16 + 24 rayon threads on 32 hardware threads when both queues run **[sub]**. `main`
  returns 0 with failed points. Both queues append to the same summary files without a lock.
- **C8.** A blown-up point keeps its checkpoint (non-finite states are refused) and is retried on
  every restart **[sub, suspected]**.

---

## D. Analysis tools

- **D1. The tool still reports per-turn peaks.** `phase_d_ladder.py:283` takes max |ν| per turn.
  The v2.77 decision rule is written in per-turn RMS. The numbers in the plan were produced
  outside the tool; the rule should be applied by code that is in the repository.
- **D2. Persistence uses the signed mean** (A3). Print late RMS and maximum as well.
- **D3. "H3 refuted" is printed when there is nothing to judge** **[sub, checked]**: an empty
  late window or no non-reference point leaves `persisting` empty (`:258, :299-307`).
- **D4. Windows assume flat travel times and narrow packets** (A1, A2). The turn windows are
  centred on closest approach at the axis and are not shifted for radius r **[sub]**.
- **D5. The comparability check is incomplete** **[sub, checked]** (`:137`): it omits
  `integrator`, `t_end`, `adm_radius` (which sets J0), `n_theta`, `eps_ko`, `kappa1`, `eta`,
  `sample_every`, `radii`, `cap_cos`.
- **D6.** With `SK`/`SV` the linear partner's S is still subtracted (previous review, F3). The
  message at `:295` names the wrong output file for those modes **[sub]**.
- **D7.** Runs without a CSV are dropped silently; only the count in the header shows it
  **[sub]**.
- **D8. Other tools [sub]:** `phase_b_report.py` hard-codes log(7/5) although the `_radii` runs
  use other spheres, and mixes rows of different radii (it prints C_K = 15 and 143 for
  `k2_radii`, `k3_radii`); `compare_integrators.py` pairs rows by index with no time check;
  `phase_c_gatec.py` hard-codes R = 3 and the amplitudes and takes the first block if a rerun
  was appended.

---

## E. Tests

- **E1. The count.** 192 `#[test]`, one ignored: tensor-core 66, solver 98, simulation 18,
  gpu 10 **[sub]**. All 10 GPU tests return early without a CUDA device
  (`gpu/src/lib.rs:292` and nine more), so a laptop run exercises 181. The plan's
  "Current state" table still says 66 + 94 + 12.
- **E2. My local run.** `cargo test --release` was started at 19:22 on the laptop (6 threads,
  nice 10) and had not finished when this file was written. Result: see the note at the end.
- **E3. Nothing tests the GPU driver path** **[sub]**: R3 and the checkpoint-resume test run with
  `gpu = false`; GPU resume, the download on sample steps and LSRK through `run_until` are
  covered only by the manual example `phase_c_gpucheck`.
- **E4. "Bitwise" tests assert tolerances** **[sub]**: GP3, GP5 at 1e-13 relative, GP6 and GP9a at
  1e-12 absolute. Tight enough to catch a wrong term, but not what the plan says.
- **E5. Tests that cannot fail [sub]:** `schwarzschild_riemann_antisymmetry` (antisymmetric by
  construction), `symmetry_arbitrary_input` (symmetric by construction), and the +Γ branch of
  `covariant_derivative` is never run with non-zero Γ. No Riemann component is compared with a
  known value (Kretschmann 48M²/r⁶ would do). All curvature tests use diagonal metrics.
- **E6. A lesson already paid for.** The Kreiss–Oliger bug (dissipation 10⁵ times too weak, all
  tests green) is the same class as F1 of the previous review: a quantity tested only where any
  value passes. Two candidates of that class remain: the L_z drift (A4) has no test, and the
  packet's shape at its emitter (A1) has no test.

---

## F. GPU port **[sub]**

- No term, coefficient, stencil, boundary treatment or parameter differs between the `.cu`
  kernels and the CPU code; every `Z4cParams` field and `eps_ko` reach the kernels; LSRK
  coefficients equal Carpenter–Kennedy exactly (checked with rationals).
- Latent hazards, not reached by the runner: `GpuZ4c::rhs`/`step_rk4` in a low-storage mode
  write into a 1-element buffer (`lib.rs:492, 553-595`); no check that nf is 22 or 28 or that
  n > 6; `sample_sphere` after `step_lsrk` without `weyl()` reads the work array.
- The GPU linear code fixes the source to electromagnetic and the current to zero; by design,
  but a time-dependent source would need the LSRK stage times, which are not implemented.
- Dead kernels `gt_inverse`, `gamma_tilde` in `linear.cu`.

## G. tensor-core **[sub]**

- No mathematical error found (Christoffel, Riemann, Ricci, Einstein, analytic ∂Γ, covariant
  derivative).
- The production pipeline does not use this crate. Only the ADM reference path (`adm.rs`,
  `grid.rs`, `residual.rs`, `newton.rs`) does, plus one cross-check test in `z4c_grid.rs`.
  All of `ops.rs`, `raise_index`, `lower_index`, `covariant_derivative` are used only by their
  own tests.
- `invert_metric_into_scratch`, the variant in the ADM hot loop, has no test; the pivoting branch
  is never triggered. The singularity threshold is absolute (1e-14) and a NaN passes it.
- `invert_metric_into` documents "no heap allocation" and a parameter it does not have.

## H. Plan, documentation, repository

- **H1. The plan's abstract is the abstract of v1.** It says the current plan "cannot yet answer
  the scientific question" and does not state any result. A reader of the first page does not
  learn that H3 is provisionally refuted.
- **H2. Stale parts of the plan:** test counts (E1); "112 of the repository's 159 commits" (there
  are 179); "M10 … faster pumping running, 60%"; "Recommended next steps" (items 1–2 are done);
  the Phase D design line "each point at three resolutions and two domain sizes" against what was
  run (baseline only).
- **H3. Context docs describe a design that no longer exists [sub]:** AAD/`Number`/tape
  (`06_references`, `04_conventions/testing.md`, `performance.md`, `numerical_methods.md`),
  ADM as "current" and "decision pending" (`evolution_formulations.md`), file names that do not
  exist (`style.md`), `07_progress/status.md` missing, test count 172 in
  `running_on_another_machine.md`. Small physics slips: A_μ sign, "6 physical degrees of
  freedom", RK4 local error order, the pattern's rotation frequency.
- **H4. The toolchain is not pinned** **[sub, checked]**: `rust-toolchain.toml` says `nightly`
  with no date; the working pin (April 2026 nightly plus a hand-added Enzyme library) exists only
  in prose. A `rustup update` can break the build and with it reproducibility.
- **H5.** No root README, licence or CI. Generated files are tracked (`graphify-out/`, run
  logs). Private LAN addresses, a user name and the sudoers detail are in tracked docs
  **[sub]**: harmless while the repos are private, to be removed before any publication.
- **H6.** The handover says the plan is "now v2.77" and the next is v2.78: correct now.

---

## Suggested order

1. **A1**: one-packet test of the width at the emitter; if confirmed, converging packets and a
   rerun of at least `r05` weak points and `k6r05`. This changes what the queued `r05f`/`r05c`
   runs mean, so it is worth deciding before more GPU time goes into the current protocol.
2. **C2, C4, C5**: three small changes that remove the ways a queue can lose or duplicate work.
   C1, C3, C6 next (provenance).
3. **D1, D2, A3**: put RMS statistics into the tool; restate the late-time numbers.
4. **A2**: rerun the two strongest points with a longer t_end, or limit the claim to ε ≲ 0.1;
   report the delayed escape of the light.
5. **A6, A4**: constraint norms and the EM L_z budget in the samples.
6. **A8**: a `harmonic` (or general gauge) key, then the gauge run.
7. **H1, H2**: abstract and stale tables of the plan.

## Note on the test run

Not finished at the time of writing. If this line is still here, the result was not added.
