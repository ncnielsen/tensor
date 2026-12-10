# Review by Claude Fable 5.2, 10 Dec 2026

Scope: HANDOVER.md, results README from "Pump rate 1.5×" on, plan paragraphs "Komar check" and
"six turns" (v2.76), commit f8eb8f9, and whether the queued runs decide the open question.
Review only: nothing committed, pushed, deployed or run on iconia; no reminders created.
The only file I wrote is this one. I ran no tests and no builds; the numbers in section 1 come
from a read-only script over the existing CSVs (it wrote nothing).

## Summary

1. **The existing data already argue against the "leaky store" reading.** ν at r = 2 is a
   zero-mean oscillation at the pulse rate, not a filling store. What grows turn by turn is its
   amplitude, and the subtracted code difference has the same shape (section 1).
2. **The Komar and S_V code is correct as far as reading and re-deriving can tell** (signs,
   factors, index placement, the identity). But **no test exercises S_V with a non-zero expected
   value**, so its sign and the 1/16π are untested (section 2).
3. **The decision tree is missing a branch.** "Physical vs numerical" should be three-way:
   numerical / converged but gauge-dependent / invariant. r05f tests only the first split. The
   leading-order S_V is bilinear in first-order fields, which makes it gauge-dependent at the
   order of the signal, and also gives a cheap gauge test with code that already exists
   (sections 3 and 4).
4. r2g/r2c do not discriminate. r05f has only two resolutions and one weak-ε point (section 4).

## 1. What the existing r05 and k6r05 data show (most important)

The README and plan tabulate the peak of |ν| per turn. The signed series tells more. ν/ε at
r = 2, in windows of one turn (2 time units):

| run | window | mean | min | max | sign changes |
|---|---|---|---|---|---|
| r05_eps1e-3 | t 2–4 | +0.008 | −0.219 | +0.237 | 8 |
| | t 6–8 | −0.093 | −1.135 | +0.935 | 8 |
| | t 8–10 | −0.010 | −1.239 | +1.137 | 8 |
| | t 10–12 | +0.018 | −0.790 | +0.833 | 8 |
| k6r05_eps2e-3 | t 8–10 | −0.014 | −0.266 | +0.243 | 8 |
| | t 12–14 | −0.009 | −0.292 | +0.304 | 8 |
| | t 14–16 | +0.003 | −0.293 | +0.277 | 8 |

- **The mean per turn is 1–2% of the peak** (one window reaches 8%). ν swings symmetrically
  about zero, four cycles per turn, i.e. once per pulse (interval 0.5).
- A store that "fills until outflow balances inflow" would have a one-signed, slowly varying
  content. This has none. The growth and the plateau are those of an oscillation amplitude.
  I would withdraw the "leaky store" wording in the README and plan v2.76, or restrict it to
  "the amplitude levels off after one ring crossing time".
- **The subtracted reference Σ(ε_ref) is the same kind of signal and is larger.** At linear
  order J(r) = L_z(r) exactly (flat φ is Killing), so Σ_ref is pure first-order discretisation
  error. In r05 its per-turn peak is 1.4, 4.1, 3.9, 5.6, 6.4, 5.3 ×1e-3 of J0: it too grows
  about 4.7× through the pump. Peak ν at ε = 0.0028 is 3.4e-3, about half of that.
- Within each turn, ν(t) is fitted by a·Σ_ref(t) + b·dΣ_ref/dt with R² = 0.91–1.00 during
  pumping (0.98–1.00 in the turns where ν is large). The coefficients grow through the pump and
  then hold (r05: a ≈ −100 to −135, b ≈ −14 to −19; k6: a ≈ −120, b ≈ −5 to −10). Read as
  Σ(ε, t) ≈ (1 + aε)·Σ_ref(t + bε): the nonlinear run shows the same error pattern, scaled and
  shifted in time by an amount ∝ ε. An ε-proportional delay or rescaling of the pulses
  (lapse, shift) acting on a first-order error pattern produces exactly an "ε² effect".
  - Caution on my own fit: a signal and its derivative span any sinusoid of the same frequency,
    so high R² proves only that ν has the spectrum of the error pattern. It is suggestive, not
    a proof.
  - aε ≈ −0.3 at ε = 0.0028 and ≈ −0.7 at 0.0055, so "saturation above ε ≈ 0.01" is where
    aε reaches −1. That fits ν being bounded by the size of the error pattern itself.
- **Sampling.** `sample_every = 4` gives Δt = 0.109, about 4.6 samples per 0.5 cycle. Peak
  values are under-sampled (my guess: 10–20% jitter). r05 and k6r05 sample at slightly different
  times (0.109375 vs 0.109756), which may be part of the 35% turn-1 mismatch. An RMS per turn
  is more robust than a peak.
- **Prior.** The baseline transient went −3.3, −1.7, −1.1 for h = 0.2, 0.149, 0.12 (continuum
  ≈ −0.1). The baseline K = 3 run (h = 0.149) and r05 (h = 0.11) are also at different
  resolutions, so "levels off at the baseline rate, grows at rate 1.5" compares across h.

None of this proves the transient is numerical. It does mean the burden is on the physical
reading, and that peak |ν| is the wrong summary statistic.

## 2. Code review of f8eb8f9

Checked by derivation and by reading; not checked numerically.

**Correct:**
- Identity. Contract D_j(K^ij − γ^ij K) = 8πS^i + M^i with φ_i and integrate:
  ∮(K_ij − Kγ_ij)φ^i s^j dA = 8π∫√γ S_iφ^i + ½∫√γ (K^ij − Kγ^ij)(L_φγ)_ij + ∫√γ φ^iM_i.
  Dividing by 8π gives J_K = L_z + S_V + residual with the factor 1/16π and a plus sign. ✓
- Trace term: s_i ∝ n_i as a covector, so φ^i s_i = 0 exactly on a coordinate sphere. ✓
- s^j dA = √γ γ^jk n_k dA_flat. ✓ (`komar_angular_momentum_z`: `k[i,j]·ginv[j,l]·phi[i]·x[l]/r·sqrtg`.)
- `adm_point`: γ = γ̃/χ, K_ij = Ã_ij/χ + γ_ij K/3, K = K̂ + 2Θ, consistent with
  `adm_angular_momentum_z` and with ∂_t γ̃ = −2αÃ (the sign convention the constraint needs). ✓
- Lie derivative: ∂_aγ_ij = ∂_aγ̃_ij/χ − γ_ij ∂_aχ/χ ✓; `dphi(i,k)` = ∂_iφ^k with (1,0) → −1,
  (0,1) → +1 ✓; the two γ·∂φ terms have the right index order ✓.
- K^ij raising, off-diagonal weight 2 in the contraction, `ktr * ginv[c]` ✓.
- L_z (`phase_c.rs:282`): `em_matter` returns S_i with one √γ (Levi-Civita tensor) and the
  volume element supplies the second, χ^(−3/2). That is the L_z the identity needs. ✓
- Same sharp cut-off `r2 <= r*r` for L_z and S_V ✓. Column names match the ladder tool ✓.
  Run-file round trip tested ✓.

**Findings:**

- **F1 (worth fixing). S_V is never tested against a non-zero value.** At t = 0 it vanishes
  because L_φγ ∝ γ and K is trace-free; in the Bowen–York test L_φγ = 0. Both tests pass for
  any sign, any prefactor, and most index mistakes. Note that *every* conformally flat,
  trace-free configuration gives S_V = 0, also with a non-spherical ψ. Two ways to get a real test:
  - Manufactured: γ = ψ⁴δ with an off-axis ψ, K_ij = ψ⁻²K̃_ij + ⅓γ_ij K with a chosen K(x).
    Then S_V = −(1/2π)∫ψ⁶ K φ^k∂_k ln ψ d³x, which an independent quadrature can evaluate.
  - Identity on a shell: take the axisymmetric Bowen–York test data in stretched coordinates
    (e.g. x → 1.2x, so φ = (−y, x, 0) is no longer Killing). The momentum constraint still
    holds, so J_K(r₂) − J_K(r₁) = S_V(r₂) − S_V(r₁). The shell avoids the puncture.
- **F2 (wording). S − S_K is not constraint violation.** The production S uses the flat
  normal, flat area and the trace term. Its difference from S_K is a legitimate second-order
  bilinear (K⁽¹⁾ × h⁽¹⁾), not an error. So the reading has three parts:
  S = S_V + (S_K − S_V: constraint residual + quadrature mismatch) + (S − S_K: measure term).
  The README's "absent from S_V → constraint violation" skips the third part. The plan has it
  right for S_K − S_V.
- **F3 (analysis). The ladder tool with `SV` subtracts the linear partner's S from S_V.**
  S_lin is the linear code's own constraint error (±1.5e-3 of J0); S_V contains no such term.
  It cancels in ν, so ν is unaffected, but the printed σ for `SV` is not meaningful.
  More important: S_V is exactly bilinear in (K, L_φγ), so it has **no first-order part, not
  even a numerical one**. It needs neither the linear partner nor the reference subtraction.
  The clean test is: is S_V(t)/J0² the same curve for ε_ref, 0.0028 and 0.0055? The ε_ref run
  is not a zero for S_V; it carries the full signal, scaled down.
- **F4 (minor).** S_K − S_V also contains the mismatch between the sphere quadrature and the
  staircase volume cut-off. For L_z that mismatch is ∝ J0 and cancels against the reference.
  The staircase does not converge smoothly, so don't expect a clean order from r05f in these.
- **F5 (minor).** `write_outputs` decides on Komar columns from the first sample only
  (`len == 3·ni`). A run resumed from a checkpoint written without `komar` would silently drop
  the columns. I did not check whether the checkpoint validates the config. Not relevant to the
  current queue if r05k and r05f start fresh.
- **F6 (trivial).** HANDOVER section 2 says the plan is "now v2.75"; it is v2.76.

## 3. The physics argument

- **Leading-order S_V is fixed by the linear solution.** S_V⁽²⁾ = (1/16π)∫(K⁽¹⁾ij − K⁽¹⁾δ^ij)
  (L_φh⁽¹⁾)_ij. No second-order field enters. Consequences:
  - "Each turn passes through spacetime already twisted by the earlier ones" is not what this
    term describes. It is the overlap (cross terms) of the first-order fields of the pulses
    that are inside the sphere at the same time. No back-reaction is needed.
  - Overlap predicts the plateau: the amplitude grows until the earliest pulses' fields have
    left, one crossing time 2R = 6. That is 3 turns at interval 0.5 (seen), 2 turns at 0.75
    (the baseline's 0.35, 0.54, 0.64 fits), 4 turns at 0.375.
  - A truncation error "fed by the same flow" predicts the same plateau, as the README says.
    So the plateau does not discriminate, and neither does the "laser" picture gain from it.
- **Gauge.** K⁽¹⁾ changes under a change of slicing and h⁽¹⁾ under a spatial coordinate
  change, so S_V⁽²⁾ (and S, S_K on a coordinate sphere) are gauge-dependent at the order of
  the signal, not as a small correction. The plan mentions this as a "next lever"; I would
  promote it to a required branch. A transient that converges with resolution is not yet
  physical: it can be a property of 1+log slicing and the Gamma-driver shift.
- What is invariant: the late-time statement (nothing remains; H3 refuted) and anything read
  at large radius (ADM J, radiated fluxes). Those conclusions don't depend on any of this.
- If a physical statement about the transient is wanted, it needs an observable, e.g. the
  precession of a gyroscope at the centre relative to distant references, rather than a
  quasi-local J.

## 4. Do the remaining runs decide?

| Run | Decides? | Comment |
|---|---|---|
| r05k | Partly | Use it as in F3: S_V/J0² against ε, unsubtracted, signed, with the per-turn mean. If S_V is small and smooth while S keeps its zero-mean oscillation, the oscillation is in the residual and measure terms: numerical. |
| r05f | Numerical vs converged only | Two resolutions (0.11, 0.085; ratio 1.29). Unambiguous only if ν barely changes or shrinks ≥ 1.7×. In between, the extrapolated value depends on the assumed order. Only one weak-regime point (eps2e-3) besides the reference; eps1e-2 and eps1e-1 are in the saturated regime. |
| r2g / r2c | No | Overlap and fed truncation error both predict stronger growth at rate 2, with a plateau only after 4 turns (K = 3 will not reach it). Useful as the integrator cross-check only. |

**Missing, in order of value for cost:**

1. **Free, today:** re-read r05 and k6r05 with signed ν, per-turn mean and RMS, and Σ_ref
   alongside (section 1).
2. **Cheap gauge and code cross-check:** record S_V on the linear run's Z4c image. The gate
   `cfg.komar && self.curved_em` in `phase_c.rs:261` excludes the linear code. The linear code
   is in Lorenz gauge and has different truncation error; the nonlinear code is 1+log with
   Gamma-driver. If S_V/J0² agrees between the two, the leading-order transient is robust
   across two gauges and two codes. If not, it is gauge or error. I have not checked how the
   image is built (whether its K and γ are accurate to the order needed); that needs a look first.
3. **A third resolution for r05:** the weak point and the reference at h = 0.149. It costs
   about a third of an h = 0.11 run and gives a three-point convergence series, as the baseline had.
4. **A gauge variation of the nonlinear run** (`harmonic = true`, or a different η) at the
   weak point, if 2 is inconclusive.
5. **Write the pass criteria down before r05f finishes**: which change in the RMS of ν counts
   as "stays" and which as "shrinks".
6. Optional: `sample_every = 2` for the weak points, so the 0.5-period oscillation is resolved.

One queue remark, for the session that owns iconia: if GPU time is short, r05f's eps1e-2 and
eps1e-1 points are the ones that add least to the open question.
