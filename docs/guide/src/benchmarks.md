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
- `--gauge puncture` replaces the specified gauge with 1+log slicing and the Gamma driver, as
  Cao & Hilditch (Phys. Rev. D 85, 124032, 2012) ran Z4c.
- `--ko` sets the Kreiss–Oliger dissipation σ.
- `--kappa1` sets the Z4c constraint damping.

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
