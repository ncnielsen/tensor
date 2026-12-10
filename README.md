# Numerical relativity in Rust

An open-source numerical-relativity code: the Einstein–Maxwell equations in the Z4c
formulation, evolved on one GPU (and beyond its memory), with every GPU result checked
bit for bit against the CPU code.

- **Website:** <https://numericalsolution.com>
  - capabilities, an honest comparison with established codes, the roadmap, and the flagship study.
- **Research plan (PDF):** <https://numericalsolution.com/papers/spacetime_tornado_plan.pdf>
- **Licence:** MIT OR Apache-2.0, at your option.

> Status: being prepared for its first release (0.1) on crates.io. The API, run-file
> format and output columns may still change until then.

## What it does today

- **Evolution.** Einstein–Maxwell evolution: Z4c with 1+log lapse and Gamma-driver shift, electromagnetic fields as the source.
  - Constraint-satisfying initial data (conformal thin sandwich).
  - Sommerfeld/NewRad outer boundaries, 4th-order finite differences, Kreiss–Oliger dissipation.
- **GPU.** CUDA via `cudarc`; kernels are compiled at run time, so building needs no CUDA.
  - The whole evolution runs on one card.
  - Out-of-core mode streams the state through the card from main memory, for grids larger than its memory.
  - Results are bit for bit identical to the in-core and CPU paths.
- **Linear partner.** Maxwell plus linearised gravity (Lorenz gauge) on the same starting data, so the genuinely nonlinear part of every result can be isolated.
- **Measurements.**
  - Ψ₄ on extraction spheres, with radiated energy and angular momentum (fixed-frequency integration).
  - ADM mass and angular momentum.
  - The light's angular momentum, and Komar and Killing-defect measures of the angular momentum held by spacetime.
- **Runs.** One text file per run; checkpoints for pausing and resuming; a low-storage Runge–Kutta integrator.
- **Tests.** Convergence, exact-solution and bit-for-bit GPU tests. The GPU tests run only where a CUDA device is present.

It does **not** yet evolve black holes, use mesh refinement, or run on several GPUs or a
cluster. Those are on the roadmap. The Einstein Toolkit, SpECTRE and GRChombo do all of these today.

## Building

The default build uses stable Rust:

```sh
git clone https://github.com/ncnielsen/tensor
cd tensor
cargo test --release            # GPU tests are skipped without a CUDA device
cargo run --release -p simulation --example phase_d -- --check simulation/runs/phase_d/r05_eps2e-3.run
```

A run file describes:
- the pump: emitters, ring radius, impact parameter, turns, interval, wavelength, width, amplitude, polarisation, tilt, focus;
- the grid: h, half-width, t_end, dissipation;
- the measurements: extraction radii, inner spheres, ADM radius;
- the execution: `gpu`, `integrator = lsrk`, `out_of_core`.

`phase_d` runs the nonlinear code and its linear partner and writes the time series and a
summary as CSV.

### GPU

With an NVIDIA GPU and its driver (plus the NVRTC library), set `gpu = true`. Add
`integrator = lsrk` to halve the memory. For grids larger than the card, add
`out_of_core = auto`; the state then lives in pinned host memory, about 770 bytes per grid point.

### Legacy and autodiff parts (nightly)

Two workspace crates need nightly Rust with Enzyme:
- `tensor-core`: tensor algebra with exact derivatives through Enzyme autodiff.
- `legacy` (never published): the earlier ADM evolution, a Newton solver and Enzyme residuals, kept as a cross-check of the Z4c code.

The production code uses neither.

```sh
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly test -p tensor-core -p legacy
```

## Workspace

| Crate | Contents |
|---|---|
| `solver` | Z4c and Maxwell evolution, linear code, initial data, boundaries, sphere quadrature, Ψ₄ and fluxes, measurements |
| `gpu` | CUDA kernels and the GPU evolution (in-core, low-storage, out-of-core) |
| `simulation` | Pump protocols, the Phase B–D runners, run files, checkpoints |
| `tensor-core` | Tensor algebra and curvature with Enzyme autodiff (nightly; not used by production) |
| `legacy` | Earlier ADM evolution, Newton solver, Enzyme residuals; cross-check and benchmark (nightly; not published) |

Analysis tools (Python, standard library only) are in `simulation/tools/`; results and
their write-ups are in `simulation/results/`.

## Citing

See `CITATION.cff`. A DOI will be added with the first release.

## Contributing

Issues and pull requests are welcome. Unless you state otherwise, any contribution you
intentionally submit for inclusion in this work, as defined in the Apache-2.0 licence, is
dual licensed as above, without additional terms or conditions.
