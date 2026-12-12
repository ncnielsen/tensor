# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (0.x: breaking changes bump the minor version).

## [Unreleased]

### Added
- `nr-farm` published: a run farm that sends independent runs (code by commit from a git repository) to the
  machines that are free over SSH and brings the results back; Linux and Windows workers, CPU lists and low
  priority for shared machines, dependencies, priorities, cancel, retry and checkpoint migration. Guide chapter
  "Running on several machines". The VPN scripts in `farm/vpn/` take the server name and contact as settings.

## [0.4.0] — 2026-12-12

Neutron stars on the GPU: the perfect fluid in CUDA and HIP, alone or coupled to Z4c, equal to the processor bit
for bit on NVIDIA and AMD cards and about 40 times faster than eight processor threads; `device = "gpu"` for
stars in run files. The AMD Instinct MI300X joins the tested cards.

### Added
- The perfect fluid on the GPU (CUDA and HIP): `GpuFluid` on a fixed spacetime and `GpuFluidZ4c` coupled to Z4c,
  equal to `Fluid3d` and `FluidZ4c` bit for bit (tests GF1, GF2); the coupling goes through the matter interface
  of the Z4c kernels, which are unchanged. Example `tov_oscillation_gpu` (output identical to `tov_oscillation`);
  about 40 times faster than eight processor threads on an RTX 4090.
- Run files: `[evolution] device = "gpu"` evolves a star on the GPU (nr-run), with the same output and
  checkpoints as on the processor, bit for bit (test GF3). The GPU fluid supports the NewRad boundary.

### Tested (GPU)
- AMD Instinct MI300X (rented): all GPU tests, the fluid included, bit for bit; Z4c 6.3 ns per point.

## [0.3.0] — 2026-12-12

Neutron stars and AMD GPUs. A relativistic perfect fluid coupled to Einstein's equations, with TOV stars in run
files, validated against the exact shock tube and the published oscillation frequencies (within 1%); the AMD
backend (HIP), tested bit for bit on a Radeon RX 9070 XT; new cards tested: A100, H100, RTX 5090.

### Added: neutron stars (the perfect fluid)
- A relativistic perfect fluid coupled to Einstein's equations: the Valencia formulation, PLM reconstruction with
  the MC limiter, the HLLE Riemann solver, third-order TVD Runge–Kutta, a Γ-law equation of state, an atmosphere
  (`fluid3d`, with the 1D special-relativistic solver `fluid` for the Riemann tests). The fluid's stress-energy is
  the source of Z4c (`Z4cGrid::set_source`); `FluidZ4c` advances both together. On the processor, one grid level.
- TOV stars: `fluid3d::Tov` (integrated from the centre, isotropic coordinates); in run files
  `[initial_data] kind = "tov"` (k, gamma, rho_c, rho_atm), `[evolution] cowling` (the spacetime fixed), the
  observer `fluid` (t, central and maximum density, rest mass, central lapse); checkpoints, bit-for-bit resume.
- Example `tov_oscillation` and `benchmarks/tools/tov_frequency.py` (the radial modes);
  `benchmarks/tools/srhd_riemann_exact.py` (the exact special-relativistic Riemann solution).
- Validation: the Martí & Müller shock tube against the exact solution; the TOV star in equilibrium, converging
  (central density drift to t = 20: 3.2%, 1.8%, 1.24% at h = 0.5, 0.25, 0.125); the radial F-mode within 1% of
  the mode calculations at the finest grids (spacetime fixed 2.686 kHz against 2.706; coupled 1.472 against 1.458).
  The coupled star with CCZ4 agrees with Z4c (F-mode 1.439 against 1.457 kHz at h = 0.5).
  Guide chapter "Neutron stars: the perfect fluid".

### Changed
- The feature `unstable-fluids` is no longer needed (the fluid code is always built); it remains as an empty
  feature so that existing build commands keep working.

### Tested (GPU)
- Rented data-centre and new cards (roadmap 3z), all GP tests passing bit for bit: A100 SXM 80 GB, H100 SXM
  80 GB, RTX 5090. Z4c right-hand side, n = 149: 8.8, 4.6 and 9.4 ns per point. New script
  `gpu/test_on_cuda.sh` for Linux machines with an NVIDIA driver (fetches NVRTC if missing).

### Added: AMD GPUs
- The HIP backend (`numerical-relativity-gpu`, feature `hip`): the same kernels on AMD cards through ROCm, the
  runtime and hipRTC loaded at run time (the crate still builds without ROCm). Tested on a Radeon RX 9070 XT
  (RDNA4, Ubuntu 26.04, ROCm 7.1 from the Ubuntu archive): all GP tests bit for bit against the processor.
  Script `gpu/test_on_amd.sh`.

### Fixed (GPU)
- HIP: the low-storage Runge–Kutta stage was corrupted on AMD because a non-inlined device function overflowed
  the default stack without an error; the function is inlined now (CUDA results unchanged, re-tested).

## [0.2.2] — 2026-12-12

All five crates; no code changes.

### Fixed
- The links in the README on the crates.io pages (to the changelog, the study, the benchmarks and the citation
  file) gave 404: crates.io resolves relative links against each crate's folder. They are absolute now.

## [0.2.1] — 2026-12-12

Only `numerical-relativity-gpu` changes; the other crates stay at 0.2.0 and pick it up automatically.

### Fixed
- GPU (CUDA): a card newer than the loaded NVRTC library failed to compile its kernels, e.g. every RTX 50-series
  card (Blackwell, sm_120) with NVRTC 12.4 ("invalid value for --gpu-architecture"). The backend now falls back
  to the newest architecture NVRTC knows, and the driver translates the code for the card. Results are unchanged
  bit for bit: all GPU tests pass on an RTX 5090 with NVRTC 12.4 (fallback) and 12.8 (native).

## [0.2.0] — 2026-12-12

Standard benchmarks with CCZ4 as an option next to Z4c, black holes (punctures, horizons, a head-on collision), fixed mesh refinement on the CPU, and run-file format 2 with HDF5 output.

### Added
- **Standard benchmarks**: the "Apples with Apples" testbeds (robust stability, linear wave, gauge
  wave) in `numerical_relativity::testbeds` and `nr-run testbed`; periodic boxes of any shape
  (`Z4cGrid::new_box`) and a whole-box constraint monitor (`periodic_constraints`).
- **Black holes**: Brill–Lindquist and Bowen–York puncture data (`punctures`), an apparent-horizon
  finder (`horizon`), `CHI_FLOOR` for punctures (CPU and GPU), constraints in a shell.
- **Fixed mesh refinement** (`refinement`, CPU): nested levels, Berger–Oliger RK4; levels move in whole
  parent cells (`shift_level`, `follow`) and punctures are tracked along −β (`track`).
- **Built-in scalar field** (`matter::ScalarField`; on the GPU via `numerical_relativity_gpu::SCALAR_FIELD_CUDA`,
  bit for bit).
- Examples `schwarzschild_puncture`, `schwarzschild_refined`, `head_on`.
- **Harmonic shift** (`Z4cParams::harmonic_shift`, `Shift::Harmonic`; CPU and GPU) and the shifted gauge
  wave testbed (`shifted-gauge-wave-A`), converging at 4th order.
- **Gowdy testbeds** (`gowdy-expanding` with the exact lapse prescribed, `gowdy-collapsing` with
  harmonic slicing): all "Apples with Apples" tests of the 2004 specification now run.
- **CCZ4 and Z4cc** as options next to Z4c (`Z4cParams::scheme`, run-file `[gauge] scheme`,
  `nr-run testbed --scheme`), with matter, on CPU and GPU (bit for bit). Where the Z4 constraints hold they
  equal Z4c to round-off; they damp the constraints at the damped-Z4 rates. With the comparison paper's
  dissipation, damped CCZ4 passes the strong gauge wave to t = 1000.
- Gamma driver with coefficient 1 (`Z4cParams::driver_unit`; testbed gauge `puncture-ch`).
- Stress-energy from outside for matter evolved by its own scheme (`Z4cGrid::set_source`), and the
  lapse and shift with derivatives at a point (`Z4cGrid::gauge_with_derivatives`).
- GPU: the CUDA interface behind one module (`device`); `NR_REQUIRE_GPU=1` turns a missing GPU into an
  error instead of skipped tests; tested on Windows 11 as well as Linux (`gpu/test_on_windows.ps1`); a
  table of supported GPUs (`gpu/devices.json`).

### Added (run files)
- **Run-file format 2** (`runfile`, `runner`): grids and centred refinement levels, flat and puncture
  initial data, gauge, evolution and observers (constraints, ADM, horizon, track, Ψ₄), with output to one
  HDF5 file (`output::RunOutput`, pure-Rust `hdf5-pure`). `nr-run check|run` read both formats.
  Checkpoints every 15 minutes; a resumed run equals an uninterrupted one bit for bit.

### Fixed
- `spin_weighted_ylm` had the wrong sign for odd m (review B8); now the Goldberg sum, tested
  against the closed forms of all ₋₂Y₂m.

### Changed
- **Breaking:** `Z4cParams` has new fields `harmonic_shift`, `driver_unit` and `scheme`; `Shift` a new
  variant `Harmonic`.
- Repository layout: study 1 (crate `numerical-relativity-pump`) in `studies/spacetime-pumping/`,
  package benchmarks in `benchmarks/`.

## [0.1.0] — 2026-12-11

The first release, published on crates.io.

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
