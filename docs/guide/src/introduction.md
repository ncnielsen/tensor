# Introduction

**numerical-relativity** is an open-source numerical-relativity code in Rust. It evolves
Einstein's equations, in the Z4c formulation, coupled to matter. It runs on the CPU, on one
NVIDIA GPU, or out-of-core for grids larger than the GPU's memory.

What it does today:

- **Evolution:** Z4c with 1+log or harmonic slicing and a Gamma-driver shift, on uniform 3D
  grids, with 4th-order finite differences, Kreiss–Oliger dissipation, and radiative
  (Sommerfeld/NewRad) outer boundaries.
- **Matter:** coupled through its stress-energy. The electromagnetic field (Maxwell on the
  curved slice) is built in. You can add your own matter, such as a scalar field or a fluid,
  in Rust for the CPU and in CUDA C for the GPU.
- **A linear partner:** Maxwell plus linearised gravity on the same starting data, to isolate
  what is genuinely nonlinear.
- **Initial data:** solved for Einstein's constraints (the conformal thin-sandwich method)
  for given electromagnetic fields, or set analytically.
- **Measurements:**
  - gravitational waves (Ψ₄ on spheres, radiated energy and angular momentum);
  - ADM mass and angular momentum;
  - Komar angular momentum and quasi-local storage;
  - the Hamiltonian and momentum constraints.
- **Running:** one TOML file per run, the `nr-run` program, and checkpoints that make every
  run resumable.
- **Checking:** every GPU path equals the CPU code bit for bit, and a test suite with
  convergence and exact-solution tests backs the physics.

What it does **not** do yet:
- black holes (puncture evolution, horizon finders);
- mesh refinement;
- several GPUs or clusters.

For those, the established codes (the Einstein Toolkit, SpECTRE, GRChombo) are the tools
today. The [roadmap](https://numericalsolution.com/roadmap.html) shows the planned order.

The code grew out of one research question: can a rotating pattern of light pump rotation
into spacetime? That study runs on the same public interface, in the crate
`numerical-relativity-pump`, and is described at
[numericalsolution.com](https://numericalsolution.com).

## The crates

| Crate | Contents |
|---|---|
| [`numerical-relativity`](https://docs.rs/numerical-relativity) | The core: evolution, matter, initial data, measurements, `Simulation` |
| [`numerical-relativity-gpu`](https://docs.rs/numerical-relativity-gpu) | CUDA backend: in-core, low-storage, out-of-core; user matter on the GPU |
| [`numerical-relativity-pump`](https://docs.rs/numerical-relativity-pump) | The light-pump experiments and run files |
| [`numerical-relativity-tensor`](https://docs.rs/numerical-relativity-tensor) | Tensor algebra and curvature (finite differences, or Enzyme autodiff) |
| [`nr-run`](https://crates.io/crates/nr-run) | The program |

Licence: MIT OR Apache-2.0. Source: <https://github.com/ncnielsen/tensor>.
