# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (0.x: breaking changes bump the minor version).

## [Unreleased]

Preparation for the first release (0.1.0).

### Added
- **Crates renamed** for publication: `numerical-relativity` (core), `numerical-relativity-gpu`,
  `numerical-relativity-pump`, `numerical-relativity-tensor`; new `nr-run` (the program).
- **`Matter` trait** (stress-energy and evolution on the curved slice); Maxwell built in.
  User matter runs on the CPU and, with `GpuMatter` (CUDA device functions), on the GPU,
  in-core and out-of-core; `verify_matter` checks CUDA against Rust.
- **`Simulation`** with `Evolver` (CPU and GPU, in-core and out-of-core, Z4c and linear)
  and `Observer` traits; checkpoints store the configuration and refuse a mismatch.
- **Constraint monitor**: Hamiltonian and momentum constraints and the Komar-identity
  residual (`Z4cGrid::constraints`, `ConstraintNorms`).
- **TOML run files** (format 1) and `nr-run run | check | convert`; older `key = value`
  files are read and converted losslessly. `harmonic` slicing selectable.
- **Provenance** file per result (version, git commit, run file); atomic writes.
- `jacobian_fd4` (4th-order finite-difference Jacobian) in the tensor crate.
- `LICENSE`, `LICENSE-MIT` and `LICENSE-APACHE`: dual licence MIT OR Apache-2.0.
- `README.md`, `CITATION.cff`, this changelog.
- Out-of-core GPU evolution, emitter-focused pump trains, Komar and Killing-defect storage.

### Changed
- Checkpoints (version 3) are removed only after the results are written.
- The default build uses **stable** Rust, the tensor crate included. The earlier ADM evolution, Newton solver and
  Enzyme residuals moved from `solver` into a separate, unpublished `legacy` crate, so
  `solver` no longer depends on `tensor-core`. `tensor-core` and `legacy` need nightly
  with Enzyme; production uses neither.
- Shared package metadata (licence, repository, homepage, keywords) in the workspace.
- `phase_d --check` refuses emitter-focused trains that do not fit the box, and exits
  non-zero on any failure.
