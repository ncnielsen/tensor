# What the tests guarantee

`cargo test --release` runs about 170 tests; the GPU tests run where a CUDA device is found.
The main kinds:

**Exact solutions and convergence**
- Gravitational and electromagnetic plane waves, the Teukolsky quadrupole wave, and a
  gauge wave: errors fall at the scheme's 4th order.
- The constraint monitor: on exact data (Schwarzschild, Bowen–York) H and M converge at
  4th order, and real violations are detected.
- A scalar field as user matter reproduces the exact spherical wave.
- The Komar angular momentum equals the spin of Bowen–York data within 0.1%, and the
  Killing-defect storage of those data vanishes, as it must, within 0.1% of the spin.
- The Schwarzschild Kretschmann scalar 48M²/r⁶ is reproduced to 3 × 10⁻⁸.

**Bit for bit**
- Every GPU path (RK4, low-storage, out-of-core; Z4c, Maxwell, the linear code, user matter,
  the Weyl fields, the sphere samples) equals the CPU code exactly, with 0 differing values.
- A run halted at a checkpoint and resumed equals the straight run.
- The study's runners, rebuilt on the public API, reproduce the earlier results byte for
  byte.

**Robustness**
- Checkpoint rotation: a blown-up state is refused, a damaged file falls back to `.prev`,
  and a different configuration is refused.
- Run files: round trips, lossless conversion of all repository run files, and errors for
  unknown keys and sections.

An independent review of the code and analysis is recorded in the repository
(`REVIEW_fable.md`, `REVIEW_project_fable.md`).
