# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (0.x: breaking changes bump the minor version).

## [Unreleased]

Preparation for the first release (0.1.0).

### Added
- `LICENSE`, `LICENSE-MIT` and `LICENSE-APACHE`: dual licence MIT OR Apache-2.0.
- `README.md`, `CITATION.cff`, this changelog.
- Out-of-core GPU evolution (`out_of_core = auto | <planes>`), for the nonlinear and the
  linear code: bit for bit equal to in-core, pipelined over three CUDA streams.
- Emitter-focused pump trains (`focus = emitter`), built in Fourier space with exact
  back-propagation.
- Komar angular momentum and Killing-defect storage on the inner spheres (`komar = true`).

### Changed
- The default build uses **stable** Rust. The earlier ADM evolution, Newton solver and
  Enzyme residuals moved from `solver` into a separate, unpublished `legacy` crate, so
  `solver` no longer depends on `tensor-core`. `tensor-core` and `legacy` need nightly
  with Enzyme; production uses neither.
- Shared package metadata (licence, repository, homepage, keywords) in the workspace.
- `phase_d --check` refuses emitter-focused trains that do not fit the box, and exits
  non-zero on any failure.
