# Numerical relativity in Rust

An open-source numerical-relativity code: the Einstein–Maxwell equations in the Z4c
formulation, evolved on the CPU or a GPU (also beyond the GPU's memory), with every GPU result checked
bit for bit against the CPU code.

- **Website:** <https://numericalsolution.com>
  - capabilities, an honest comparison with established codes, the roadmap, the programme, and the studies (the first: spacetime pumping).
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

## Install and run

```sh
cargo install nr-run                     # after the first release; until then: cargo build --release -p nr-run
nr-run check my_run.toml                 # parse, report grid, train and box
nr-run run --out results my_run.toml     # run (resumable: rerun the same command after a stop)
nr-run convert old.run                   # older key = value files → old.toml
```

A run file (TOML) describes the experiment:

```toml
format = 1

[pump]                      # light pulses fired from a ring of emitters
amplitude = 0.042426
cycles = 3
interval = 0.5
focus = "emitter"

[grid]
h = 0.11
half = 18.6
t_end = 26.0

[gauge]
lapse = "1+log"             # or "harmonic", "frozen"
shift = "gamma-driver"      # or "frozen"

[observe]
inner_radii = [1.0, 2.0]
komar = true

[run]
codes = ["nonlinear", "linear"]
gpu = true
integrator = "lsrk"
out_of_core = "auto"        # for grids larger than the GPU
```

Results: a time series per code (`<name>.csv`, `lin_<name>.csv`), `summary.csv`,
`ffi_summary.csv`, the run file, and `<name>.provenance.txt` (version, git commit, run file).

## Using the library

```rust
use numerical_relativity::simulation::{ConstraintNorms, CpuZ4c, Gauge, Integrator, Simulation};
use numerical_relativity::z4c_grid::{Z4cBoundary, Z4cGrid};

let mut grid = Z4cGrid::new_with_maxwell(65, 0.2, Z4cBoundary::Sommerfeld);
grid.fill_from_adm(|x| (/* γ_ij */ [1.0, 0.0, 0.0, 1.0, 0.0, 1.0], /* K_ij */ [0.0; 6], /* α */ 1.0, /* β */ [0.0; 3]));
let evolver = CpuZ4c::new(grid, Gauge::default(), Integrator::Rk4, 0.1);
let mut sim = Simulation::new(Box::new(evolver), 5.0, 0.25);
sim.observe(Box::new(ConstraintNorms::new(4.0)));
sim.run(|line| println!("{line}"))?;
```

Your own matter implements `numerical_relativity::matter::Matter` (stress-energy and
evolution on the curved slice); to run it on the GPU, implement
`numerical_relativity_gpu::GpuMatter` (CUDA C device functions) and check it with
`numerical_relativity_gpu::verify_matter`. The repository's test
`solver/tests/user_matter_scalar_field.rs` is a complete example.

### GPU

With an NVIDIA GPU, its driver and the NVRTC library, set `gpu = true` (run files) or use the
evolvers in `numerical_relativity_gpu::evolvers`. `integrator = "lsrk"` halves the memory;
`out_of_core = "auto"` keeps the state in pinned host memory (about 770 bytes per grid point)
for grids larger than the card. All GPU paths equal the CPU code bit for bit.

### Nightly parts

Everything builds on stable Rust. The tensor crate's `autodiff` feature (Enzyme) and the
unpublished `legacy` crate (the earlier ADM evolution) need nightly Rust with Enzyme:

```sh
RUSTFLAGS="-Zautodiff=Enable" cargo +nightly test -p numerical-relativity-tensor --features autodiff -p legacy
```

## Workspace

| Crate | Contents |
|---|---|
| `numerical-relativity` (`solver/`) | Z4c and Maxwell evolution, matter interface, linear code, initial data, boundaries, measurements, constraints, `Simulation` |
| `numerical-relativity-gpu` (`gpu/`) | CUDA backend: in-core, low-storage, out-of-core; user matter on the GPU |
| `numerical-relativity-pump` (`studies/spacetime-pumping/`) | Light-pump experiments: pulse trains, runners, run files (TOML) |
| `numerical-relativity-tensor` (`tensor-core/`) | Tensor algebra and curvature; finite differences or Enzyme |
| `nr-run` (`nr-run/`) | The command-line program |
| `legacy` | Earlier ADM evolution and Newton solver (nightly; not published) |

Analysis tools (Python, standard library only) are in `studies/spacetime-pumping/tools/`; results and
their write-ups are in `studies/spacetime-pumping/results/`.

## Citing

See `CITATION.cff`. A DOI will be added with the first release.

## Contributing

Issues and pull requests are welcome. Unless you state otherwise, any contribution you
intentionally submit for inclusion in this work, as defined in the Apache-2.0 licence, is
dual licensed as above, without additional terms or conditions.
