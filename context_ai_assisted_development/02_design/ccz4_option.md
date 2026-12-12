# CCZ4 as an option next to Z4c (design note, 11 Dec 2026)

**Why.** On the "Apples with Apples" gauge wave in the specified gauge (harmonic slicing, zero shift),
Daverio, Dirian & Mitsou (2018, arXiv:1810.12346, sec. 6.1, A = 0.1) found that every scheme crashes
except damped CCZ4: BSSN first, then undamped CCZ4, Z4cc and Z4c (damped or not). Our Z4c fails the same
test (A = 0.1 at t ≈ 20–30; A = 0.01 at t ≈ 400–500), consistent with them. The underlying cause is a
continuum property of the gauge: the gauge wave in harmonic coordinates has exponentially growing,
constraint-satisfying perturbations (Babiuc, Szilágyi & Winicour 2006, gr-qc/0511154).

**What.** Daverio et al. write CCZ4, Z4cc and Z4c as one system with switches s, c ∈ {0, 1} (their
eqs. in sec. 2; source read from the arXiv LaTeX, not a paraphrase): CCZ4 = (0, 1), Z4cc = (1, 1),
Z4c = (1, 0). c = 1 keeps the "covariant" Z̃^i terms (Z̃^i = (Γ̂^i − Γ̃^i)/2), s = 0 evolves the true K
instead of K̂ = K − 2Θ and changes the Θ terms.

**Design.**
- `Z4cParams` gains `scheme: Scheme` (`Z4c` default, `Ccz4`, `Z4cc`), off by default: the default path is
  the existing `z4c_rhs`, bit for bit (regression gate as for every option).
- A new `z4_sc_rhs(u, d, adv, matter, params, s, c)` implements the general system. Storage is unchanged:
  for s = 0 it computes ∂_t K and ∂_t Θ by the paper's formulas and returns ∂_t K̂ = ∂_t K − 2 ∂_t Θ.
  The slicing uses K − 2(1 − s)Θ = K̂ in both cases, so the lapse equation is the same.
- Cross-check built in: `z4_sc_rhs` with (s, c) = (1, 0) must equal `z4c_rhs` to round-off at every point
  of a generic (random, smooth) state. This tests every shared term.
- Damping: the paper has one κ with −κΘ in the Θ equation; Alic et al. 2012 (arXiv:1106.2254) and our Z4c
  have −κ₁(2 + κ₂)Θ. Settle the factor against Alic et al. before coding, and document which κ the
  comparison with Daverio et al. uses (their damped runs: κ = 1/L = 1).
- Matter: the paper's system is vacuum (an S_ij appears only as a placeholder). First version: vacuum,
  with an assertion; the matter terms of Alic et al. afterwards.
- GPU: the same in `z4c.cu` behind the flags word, verified bit for bit at the next GPU window.

**Tests.** (1) the (1, 0) cross-check; (2) robust stability and linear wave in CCZ4 mode; (3) 4th-order
convergence on the gauge wave; (4) decisive: gauge wave A = 0.1, specified gauge, damped CCZ4, to
t = 1000 at ρ = 1, 2, 4, against Daverio et al.

## Decision, 12 Dec 2026: no BSSN

The user decided not to add BSSN as a scheme: Z4c/CCZ4 cover its uses with better constraint behaviour;
its only advantage, like-for-like comparison with published BSSN runs, does not justify it now.
