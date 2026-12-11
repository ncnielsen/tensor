# Standard benchmarks

The community "Apples with Apples" testbeds (Alcubierre et al., *Toward standard testbeds for
numerical relativity*, Class. Quantum Grav. 21, 589 (2004)) compare evolution codes on simple
problems with known answers: a periodic channel x ∈ [0, 1) of 50ρ points, ρ = 1, 2, 4, run for
1000 crossing times. `nr-run` runs all of them as specified:

| Test | Data | Gauge (as specified) | Time step | What it checks |
|---|---|---|---|---|
| `robust-stability` | flat space + noise ±10⁻¹⁰/ρ² in every field | harmonic slicing, zero shift | dx/2 | no exponential growth |
| `linear-wave` | γ_yy = 1 + b, γ_zz = 1 − b, b = 10⁻⁸ sin 2π(x − t) | lapse 1, zero shift | dx/4 | error against the exact wave |
| `gauge-wave-0.01`, `gauge-wave-0.1` | flat space in coordinates with H = 1 + A sin 2π(x − t) | harmonic slicing, zero shift | dx/4 | error, constraints, crash time |
| `gowdy-expanding` | polarized Gowdy cosmology from t = 1 | exact lapse t^(−1/4)e^(λ/4) prescribed, zero shift | dx/4 | relative error of γ, crash time |
| `gowdy-collapsing` | the same toward the singularity, from the 20th zero of J₀(2πt) | harmonic slicing from lapse 1, zero shift | dx/4 | relative error of γ, constraints |
| `shifted-gauge-wave-0.01`, `-0.1` | the same with a shift: ds² = −H dt² + 2(H−1)dt dx + (2−H)dx² + …, H = 1 − A sin 2π(x − t) | harmonic slicing, harmonic shift | dx/4 | error, constraints, crash time |

```sh
nr-run testbed gauge-wave-0.01 --rho 1,2,4 --t-end 1000 --every 10 --out results
nr-run testbed robust-stability --gauge puncture --ko 0.02 --kappa1 0.02 --out results
```

Options:
- `--gauge puncture` replaces the specified gauge with 1+log slicing and the Gamma driver;
  `--gauge puncture-ch` uses the driver coefficient 1, as Cao & Hilditch (Phys. Rev. D 85, 124032,
  2012) ran Z4c.
- `--scheme z4c|ccz4|z4cc` chooses the formulation (default Z4c; see below).
- `--ko` sets the Kreiss–Oliger dissipation σ, normalised as σ/(64 dx) times the 7-point stencil
  (sixth difference), the normalisation of Daverio et al.; stable for 0 ≤ σ ≤ 2/C with Courant factor C.
- `--kappa1` sets the constraint damping κ₁.

## Settings that matter

The dissipation strength decides several of these tests. With weak dissipation (σ = 0.02) the
gauge waves fail: the harmonic gauge wave has growing, constraint-satisfying modes of the equations
themselves (Babiuc, Szilágyi & Winicour 2006), and with too little dissipation a numerical instability
grows on top, faster at higher resolution. The comparison paper of Daverio, Dirian & Mitsou
(arXiv:1810.12346) uses σ = 1 for the gauge waves and σ = 0.05 for Gowdy, with κ = 1:

```sh
nr-run testbed gauge-wave-0.1 --rho 1,2 --t-end 1000 --ko 1 --kappa1 1 --scheme ccz4 --out results
```

With these settings the A = 0.01 gauge wave converges at 4th order to t = 1000 with Z4c and CCZ4, and
the A = 0.1 gauge wave passes with damped CCZ4 (as in the paper) and, at ρ ≥ 2, with damped Z4c.
`benchmarks/runs/testbeds/run_paper_settings.sh` runs the whole matrix this way.

## CCZ4 and Z4cc

`Z4cParams::scheme` (run files: `[gauge] scheme = "ccz4"`) selects the covariant conformal Z4 system
(CCZ4, Alic et al. 2012) or the hybrid Z4cc (Daverio et al.) instead of Z4c. All three evolve the same
variables, so initial data, output and the GPU layout are the same; they differ in the constraint terms
they keep. Where the Z4 constraints hold (Θ = 0, Γ̂ = Γ̃) they give the Z4c right-hand side to
round-off, and they damp Θ and Z at the rates of the damped Z4 equations (both are tests in the
repository). Damping follows Alic et al.: −κ₁(2 + κ₂)Θ in the Θ equation.

Each run writes `<test>_<gauge>_rho<ρ>.csv` with columns
`t, H_linf, H_l2, M_linf, M_l2, error, alpha_min, alpha_max`, and a `.provenance.txt` file with
the settings. A run that becomes non-finite stops and reports the time: the paper's "or until
the code crashes". The data vary along x only, so the channel is one point wide in y and z.
This gives bit-for-bit the results of the specified 3 × 3 cross-section (a test in the
repository proves it).

From the library: `numerical_relativity::testbeds::{Testbed, TestbedRun, run}`.

## Results

The results, compared with the published Z4c results, are on
[Verification](https://numericalsolution.com/verification.html#benchmarks). The full matrix is run by
`benchmarks/runs/testbeds/run_all.sh` and summarised by `benchmarks/tools/testbeds.py`.
