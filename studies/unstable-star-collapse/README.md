# Study 2: collapse and migration of an unstable neutron star

**Question.** A neutron star beyond the maximum mass of its equilibrium sequence is unstable. Disturbed,
it either *migrates* to the stable star with the same rest mass, expanding and oscillating violently, or
*collapses* to a black hole. How does each happen, how fast, and what black hole forms? Both are standard
tests of general-relativistic hydrodynamics (Font et al. 2002, Phys. Rev. D 65, 084024; Baiotti et al. 2005,
Phys. Rev. D 71, 024035), here run with the package's fluid coupled to Z4c on the GPU, every result
reproducible bit for bit.

**The stars** (polytrope K = 100, Γ = 2, units G = c = M☉ = 1; `cargo run --release -p numerical-relativity
--example tov_sequence`):

| | central density | M | rest mass | areal radius |
|---|---|---|---|---|
| maximum mass | 3.182·10⁻³ | 1.6373 | 1.7986 | |
| unstable star (the test's) | 7.993·10⁻³ | 1.4476 | 1.5354 | 5.838 |
| stable star, same rest mass | 1.347·10⁻³ | 1.4247 | 1.5354 | 9.485 |

The migration releases at most M_unstable − M_stable = 0.023 as kinetic and thermal energy and radiation.

**Plan**

1. *Equilibrium sequence* — done (above), agreeing with the literature (maximum mass 1.637).
2. *Migration:* the unstable star, disturbed only by truncation error, on a box large enough for the expanded
   star; the central density against time, its oscillation about the stable star's 1.347·10⁻³ and the
   damping by shock heating at the surface; three resolutions.
3. *Collapse:* the same star with its pressure lowered by a fraction of a percent: lapse collapse, the
   apparent horizon's appearance and mass, the fraction of the rest mass outside it; needs a horizon observer
   for star runs and a pressure perturbation in run files.
4. *Comparison and convergence* with the published results; guide section and website page.

**Runs** in `runs/`, results in `results/`.
