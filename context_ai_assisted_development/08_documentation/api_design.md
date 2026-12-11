# API design for release 0.1 (draft for review)

**Status:** reviewed 10 Dec 2026. The user answered the open questions (section 7), and implementation may start on branch `api-0.1`.
**Scope:** the public API of the `numerical-relativity` crates before their first release.

The numerics (stencils, Z4c and Maxwell right-hand sides, constraint solver, GPU kernels,
out-of-core streaming, measurements) **do not change**. Every existing test is kept, and
one regression requirement holds throughout: runs set up through the new API produce the
same CSV as today's runner, bit for bit.

---

## 1. Goals and non-goals

**Goals**
1. Someone who is not us can set up and run their own simulation from the docs, without
   editing solver code.
2. New physics plugs in through traits (matter sources, initial data, measurements), the
   way Cactus modules plug in through shared interfaces (`ADMBase`, `TmunuBase`), but in
   one language and without a framework.
3. One evolution type with a choice of backend (CPU / GPU / GPU out-of-core) instead of
   three separate types.
4. Typed, named field access, with the fast raw arrays still available.
5. Errors as `Result`s, not panics, at the public boundary.
6. The pump experiments become an ordinary user of this API, in their own crate. That
   proves the API is general.

**Not in 0.1** (roadmap): mesh refinement, several GPUs or MPI, black holes, and HDF5 output
(0.2, decided). **User-defined physics must run on the GPU in 0.1** (decided); see 3.3.

---

## 2. Crates and names

| Crate | Was | Contents | Builds on |
|---|---|---|---|
| `numerical-relativity` | `solver` | grid, state, systems (Z4c, Maxwell, linearised gravity), initial data, gauges, boundaries, integrators, observers, the `Simulation` builder, CPU backend | stable |
| `numerical-relativity-gpu` | `gpu` | CUDA backend (in-core, low-storage, out-of-core) for the built-in systems; plugs into `Simulation` | stable (CUDA at run time) |
| `numerical-relativity-pump` | `simulation` | light pulses, pump trains, the pump-experiment presets, the pump sections of run files | stable |
| `nr-run` | `phase_d` example | the program: reads TOML run files, runs queues, converts old run files (own crate, decided) | stable |
| `numerical-relativity-tensor` | `tensor-core` | tensor algebra and curvature; derivatives analytic or finite-difference by default, Enzyme via the `autodiff` feature | stable (feature: nightly + Enzyme) |
| `legacy` | — | earlier ADM evolution, Newton solver, Enzyme residuals | nightly, **not published** |

The library names follow the crate names, so code says `use numerical_relativity::…`.
The GPU backend is a separate crate, so the core crate never depends on CUDA, and it is
enabled through a `gpu` feature of `numerical-relativity` that re-exports it.

---

## 3. Core concepts

### 3.1 Grid

```rust
pub struct UniformGrid { /* n, h, centred cube */ }
impl UniformGrid {
    pub fn new(n: usize, h: f64) -> Self;
    pub fn from_half_width(half: f64, h: f64) -> Self;     // as run files do today
    pub fn coord(&self, i: usize) -> f64;
    pub fn point(&self, i: [usize; 3]) -> [f64; 3];
}
```

There is one grid type in 0.1. A `GridHierarchy` (mesh refinement) comes later behind the
same `Grid` trait, used by systems and observers only through point and stencil access.

### 3.2 Fields and state

A **field schema** names the fields a system evolves. The **state** owns the data in a
declared layout: point-major on the CPU, field-major on the GPU.

```rust
pub struct FieldSchema { /* ordered (name, tensor kind) list */ }
pub struct State { /* schema, grid, storage, layout */ }

impl State {
    pub fn get(&self, p: [usize; 3], f: Field) -> f64;     // typed, checked
    pub fn set(&mut self, p: [usize; 3], f: Field, v: f64);
    pub fn view<V: FieldView>(&self, p: [usize; 3]) -> V;  // e.g. Z4cPoint { chi, gamma_t, ... }
    pub fn raw(&self) -> &[f64];                           // fast path, documented layout
}
```

`Field` is a newtype obtained from the schema (`Z4c::CHI`, `Maxwell::E[0]`, …), so a wrong
index is impossible for the built-in systems. Today's constants (`Z_GT`, `Z_E`) stay
internal.

### 3.3 Systems and matter

A **system** is a set of evolved fields with their right-hand side and boundary treatment.

```rust
pub trait System: Send + Sync {
    fn schema(&self) -> &FieldSchema;
    fn rhs(&self, state: &State, t: f64, out: &mut [f64]);  // interior + boundary
    fn boundary(&self) -> &Boundary;
}
```

Gravity couples to **matter** through the stress-energy tensor, as `TmunuBase` does in
Cactus:

```rust
pub trait Matter: Send + Sync {
    fn schema(&self) -> &FieldSchema;                       // its own evolved fields (may be empty)
    fn stress_energy(&self, at: &PointContext) -> StressEnergy;   // ρ, S_i, S_ij, S in the 3+1 split
    fn rhs(&self, at: &PointContext, out: &mut [f64]);      // its own evolution on the curved slice
}
```

Built-ins:
- `Z4c<M: Matter>`, with `Z4c::vacuum()` and `Z4c::with(Maxwell)`.
- `Maxwell` (curved-space 3+1 Maxwell).
- `NoMatter`.
- `LinearGravity`: Maxwell plus linearised gravity in Lorenz gauge, the linear partner.

**User-defined physics on the GPU (decided: required in 0.1).** The GPU code compiles its
CUDA source at run time (NVRTC), so user code can be spliced in. A `Matter` (or `System`)
may provide a GPU part:

```rust
pub trait GpuMatter: Matter {
    /// CUDA C device functions with a fixed, documented signature:
    ///   __device__ void matter_stress_energy(const MatterPoint* m, StressEnergy* out);
    ///   __device__ void matter_rhs(const MatterPoint* m, const Derivs* d, double* out);
    /// where MatterPoint gives the matter fields, the 3-metric, lapse, shift and extrinsic
    /// curvature at the point, and Derivs their first and second derivatives.
    fn cuda_source(&self) -> &str;
}
```

- **How it runs:** the backend inserts that source into the Z4c kernel, compiled with `--fmad=false` as today, and sizes the state for the extra fields. In-core and out-of-core work unchanged, because the slab code is already generic in the number of fields.
- **Verification is part of the API.** `numerical_relativity::gpu::verify_matter(&matter, &state)` evaluates the right-hand side once on the CPU (the Rust implementation) and once on the GPU (the CUDA source), and reports the largest difference. This is the check that our own GPU tests GP3–GP11 apply to the built-in physics. The docs ask users to run it in their tests.
- **The cost:** users write their physics twice, in Rust for the CPU and in CUDA C for the GPU. A code generator that writes both from one description (as the Einstein Toolkit's Kranc and NRPy+ do) is on the roadmap for 0.2+.
- **The fixed 28-field limit goes:** the GPU kernels take the field count as a parameter, so matter can bring any number of fields.
- A `Matter` without a GPU part still runs on the CPU. On the GPU backend it is refused when the simulation is built, never mid-run.

### 3.4 Gauge, boundary, integrator

```rust
pub struct Gauge { pub lapse: Lapse, pub shift: Shift, pub damping: Z4cDamping }
pub enum Lapse { OnePlusLog, Harmonic, Frozen }
pub enum Shift { GammaDriver { eta: f64 }, Frozen }
pub enum Boundary { Sommerfeld, NewRad { power: f64 } }
pub enum Integrator { Rk4, LowStorageRk4 }
```

`Lapse::Harmonic` becomes reachable from run files, which unblocks the gauge test that
review item A8 asked for.

### 3.5 Initial data

```rust
pub trait InitialData {
    fn fill(&self, grid: &UniformGrid, state: &mut State) -> Result<InitialDataReport>;
}
```

Built-ins:
- `Flat`.
- `AdmData::from_fn(|x| (gamma, k, alpha, beta))`: today's `fill_from_adm`.
- `ConstraintSolve::with_em(fields)`: the constraint solve (CTT with momentum) for given electromagnetic data.
- Analytic test data for the benchmarks: gauge wave, linear wave, Teukolsky wave.

`InitialDataReport` carries the solver's iterations and residual (review B6: no more
silent non-convergence).

### 3.6 Backend and the simulation

```rust
pub enum Backend { Cpu { threads: Option<usize> }, Gpu, GpuOutOfCore { slab: Slab } }

let mut sim = Simulation::builder()
    .grid(UniformGrid::from_half_width(14.0, 0.11))
    .system(Z4c::with(Maxwell).gauge(Gauge::default()).boundary(Boundary::NewRad { power: 4.0 }))
    .initial_data(ConstraintSolve::with_em(pump.fields(&grid)))
    .integrator(Integrator::LowStorageRk4)
    .backend(Backend::Gpu)
    .dt_factor(0.25)
    .observe(Psi4Spheres::new([8.0, 9.0]).caps(0.8))
    .observe(AdmIntegrals::at(12.0))
    .observe(InnerAngularMomentum::at([1.0, 2.0]).komar(true))
    .output(CsvSink::new("results/run"))
    .checkpoint_every(Duration::from_secs(900), "results/run.ckpt")
    .build()?;

sim.run_until(26.0)?;                  // or sim.step()? / sim.state()? for custom loops
```

- `Simulation` owns the state and the backend. `state()` downloads lazily.
- Checkpoints store the full configuration and refuse a mismatch on resume (review C3).
- `Simulation::linear_partner(&self)` builds the matching `LinearGravity` run on the same
  initial data, which is what our runner does today.

### 3.7 Observers and output

```rust
pub trait Observer {
    fn cadence(&self) -> Cadence;                           // every step, every k steps, at times
    fn needs(&self) -> Needs;                               // Weyl on spheres, full state, …
    fn observe(&mut self, view: &ObserveView, t: f64, out: &mut Record);
    fn finish(&mut self, out: &mut Record) {}               // e.g. FFI fluxes at the end
}
```

`needs()` lets the GPU backend do what it does today: sample the Weyl fields on spheres on
the card every step, and download the full state only on sampling steps.

Built-ins, all from today's measurements:
- `Psi4Spheres`: power, torque, caps, and fixed-frequency integration of the fluxes.
- `AdmIntegrals`.
- `InnerAngularMomentum`: J_z, L_z, S, plus Komar and S_V.
- `EmEnergy`.
- `ConstraintNorms`: new, review A6. Hamiltonian, momentum and ∫φ·M.

Sinks: `CsvSink` (today's columns, a schema version in the header, and the run config plus
git commit written alongside, review C6). Writes are atomic (review C2). `Hdf5Sink` comes later.

### 3.8 Errors

`numerical_relativity::Error`, with variants for: invalid configuration, unsupported on
this backend, GPU (driver or memory), initial data did not converge, I/O, and a blow-up
(non-finite state, at step k). Panics stay only for internal bugs.

---

## 4. The pump crate and the program `nr-run`

- **`numerical-relativity-pump`:** `WavePacket`, `PumpProtocol`, `Focus` and `train_fields`
  as today, plus `PumpExperiment` (nonlinear run, linear partner, ladder bookkeeping). It
  is built only on the public API of `numerical-relativity`.
- **Run files move to TOML** (decided) with `format = 1`, in sections `[pump]`, `[grid]`, `[gauge]`,
  `[observe]`, `[run]`. Each section maps one to one onto the builder. `nr-run` also reads
  today's `key = value` files (format 0) and can convert them (`nr-run convert`), so all
  existing run files and results stay reproducible.
- **`nr-run` is its own crate** (decided; the name is free on crates.io). It depends on `numerical-relativity`, `-gpu` and `-pump`.
- **`nr-run` commands:** `run <file>…` (resumable queue, lock, `--out <dir>`), `check
  <file>…` (parse everything first, report extents and memory), `convert <file>…`.

---

## 5. `numerical-relativity-tensor` on stable

- **A derivative trait:**
  `trait MetricDerivatives { fn partials(&self, x) -> [[f64; 16]; 4] }`.
  Implementations: `Analytic` (user-supplied), `FiniteDifference { order: 4 | 6, h }`, and
  `Enzyme` (feature `autodiff`, nightly).
- **The curvature pipeline** (Christoffel → Riemann → Ricci → Einstein) takes any
  `MetricDerivatives`.
- **Tests:** they run with finite differences against analytic Schwarzschild and FLRW
  results (tolerances set by the difference order); the Enzyme tests stay, behind the
  feature.
- **Review E5:** tests that cannot fail are fixed (an antisymmetry checked on data that is
  antisymmetric by construction, …), and a Kretschmann test (48M²/r⁶) is added.

---

## 6. Process and safety

- **The refactor happens on a branch `api-0.1`.** `main` stays as it is, so the running
  experiment queue on iconia, its Friday rebuild, and today's run files and binaries keep
  working until the branch is merged.
- **Order of work** (each step verified before the next):
  1. Crate renames and the grid, state and schema types.
  2. `System`/`Matter` around the existing right-hand sides (CPU).
  3. `Simulation` builder, CPU backend; regression test: the same CSV as today's runner, bit for bit.
  4. GPU and out-of-core backends behind `Backend`; the same bitwise test on iconia.
  5. Observers and sinks (constraint norms new); checkpoints with configuration.
  6. Pump crate and `nr-run`, TOML run files and the converter.
  7. `numerical-relativity-tensor` with finite-difference derivatives.
  8. rustdoc for the whole public API, examples, then `cargo publish --dry-run`.
- **Step 4b:** user-defined `GpuMatter`: splice the CUDA source in, make the field count dynamic, add `verify_matter`. Test with a massless scalar field written as user code, with CPU and GPU agreeing to round-off, out-of-core included.
- **Estimate:** 4–7 sessions (the GPU support for user physics adds about two). Step 3's bitwise regression is the gate: nothing merges
  without it.

---

## 7. Decisions on the open questions (user, 10 Dec 2026)

1. **Run files: TOML**, with `format = 1`. Old `key = value` files are read as format 0 and can be converted.
2. **HDF5: 0.2.** 0.1 writes CSV.
3. **User-defined physics on the GPU: required in 0.1.** Users supply CUDA C device functions alongside the Rust implementation, with a built-in CPU-vs-GPU verification (section 3.3).
4. **Field names: Rust style**, with a table mapping them to Einstein Toolkit names (section 8).
5. **`nr-run` in its own crate.**

## 8. Field names and their Einstein Toolkit counterparts

Checked 11 Dec 2026 against the thorns' `interface.ccl` files (McLachlan `ML_BSSN`, `ML_CCZ4`;
`TmunuBase`), from the Einstein Toolkit repositories on Bitbucket.
ADMBase holds the physical 3+1 variables shared by all thorns. The conformal variables are
those of the McLachlan thorns (ML_BSSN / ML_CCZ4), which use the same decomposition with
different letters.

| Ours (Rust) | Meaning | Einstein Toolkit |
|---|---|---|
| `chi` | conformal factor χ = (det γ)^(−1/3) | ML: `phi` (a different function of det γ; ML_BSSN declares `phi` only) |
| `gamma_t[6]` | conformal metric γ̃_ij | ML: `gt11 gt12 gt13 gt22 gt23 gt33` |
| `khat` | K̂ = K − 2Θ | ML_BSSN: `trK` (BSSN has no Θ); ML_CCZ4: `trK`, with `Theta` evolved separately |
| `a_t[6]` | trace-free conformal extrinsic curvature Ã_ij | ML: `At11 … At33` |
| `theta` | Z4 constraint variable Θ | ML_CCZ4: `Theta` |
| `gamma_hat[3]` | conformal connection Γ̃^i | ML: `Xt1 Xt2 Xt3` |
| `alpha` | lapse α | ADMBase: `alp` (ML: `alpha`) |
| `beta[3]` | shift β^i | ADMBase: `betax betay betaz` (ML: `beta1 beta2 beta3`) |
| derived `gamma[6]` | physical metric γ_ij | ADMBase: `gxx gxy gxz gyy gyz gzz` |
| derived `k[6]` | extrinsic curvature K_ij | ADMBase: `kxx kxy kxz kyy kyz kzz` |
| `e[3]`, `b[3]` | electric and magnetic field | no common interface; thorn-specific |
| `StressEnergy` | ρ, S_i, S_ij, S | TmunuBase: `eTtt eTtx eTty eTtz eTxx eTxy eTxz eTyy eTyz eTzz` (4-tensor; ρ = n^μ n^ν T_μν etc.) |
| `ConstraintReport` | Hamiltonian H, momentum M_i | ML: `H`, `M1 M2 M3` |
| Ψ₄ on spheres | Weyl scalar | WeylScal4: `Psi4r Psi4i`, Multipole |

---

## 9. Progress on branch `api-0.1` (worktree `~/git/tensor-api`)

| Step | Status | Commit |
|---|---|---|
| 1. Crate renames | done; 94 stable tests | 824beb1 |
| 2a. `Matter` trait, Maxwell through it (CPU) | done; bit-identical (GP5/GP6) | b5d2382 |
| 2b. User matter through the public trait (scalar field, exact wave, order 3.6) | done | b852a8d |
| 4b. User matter on the GPU (`GpuMatter`, `verify_matter`, `MATTER_NF`) | done; GP13 CPU = GPU = out-of-core bit for bit | bc804f9 |
| 3. `Simulation` + `Evolver` + `Observer` + checkpoints (v3: configuration stored, mismatch refused) | done; pump runners rebuilt on it; regression gate passed: CSVs byte-identical to `main` on CPU, GPU RK4, GPU LSRK and out-of-core | (this commit) |
| 4. GPU evolvers (in-core and out-of-core, Z4c and linear) | done, with restore from checkpoints | (this commit) |
| 5. Constraint monitor (`Z4cGrid::constraints`, `ConstraintNorms` observer; H and M converge at order 4.2 / 4.0), atomic CSV and run-file writes, provenance files with the build commit, checkpoint removed only after outputs (reviews A6, C1, C2, C6) | done | (this commit) |
| 6. Pump crate on the public API (runners on `Simulation`); `nr-run` crate (`run`, `check`, `convert`; parses all files before running, review C5); TOML run files (format 1) read through the same parser as format 0, all 124 repository run files convert losslessly; `harmonic` gauge key (review A8) | done; a TOML file run by `nr-run` gives CSVs byte-identical to `main` | (this commit) |
| 7. `numerical-relativity-tensor` on stable: Enzyme behind the `autodiff` feature, 4th-order finite differences (`jacobian_fd4`) by default; Kretschmann test (48M²/r⁶ to 3e-8) and pair-symmetry test (review E5) | done; stable 58 tests, nightly with Enzyme 67 + legacy | (this commit) |
| 8. Crate docs (rustdoc builds with warnings as errors), README and CHANGELOG for the new layout, Einstein Toolkit table checked against the thorns' `interface.ccl`, `cargo publish --dry-run` | done; 159 stable tests; dry run packages and verifies all five crates | (this commit) |

**Design refinement found while building step 3.** The GPU crate depends on the core, so the
core cannot name GPU types. The builder therefore works through an `Evolver` trait, one per
system and backend:
- `step`, which advances the state;
- `sync_host`, which brings the host view up to date on sample steps;
- Weyl preparation and Ψ₄ sampling on registered spheres;
- an EM-field accessor for observers.

The core implements `CpuZ4c` (Z4c plus any `Matter`, RK4 or low-storage RK) and `CpuLinear`.
The GPU crate implements `GpuZ4c`, `GpuZ4cOutOfCore`, `GpuLinear` and `GpuLinearOutOfCore`.
The user chooses with `.evolver(...)`. Observers always see a `Z4cGrid` view; for the
linear code that view is the Z4c image.

## 10. Run files, format 2 (proposal for 0.2, 11 Dec 2026, for the user's review)

Today `nr-run run` understands one kind of run: the spacetime-pumping study's light-pulse trains
(format 1). For a general package a run file must describe any evolution the library can do. The
proposal keeps format 1 working unchanged (read by the study crate) and adds format 2.

```toml
format = 2

[grid]                         # one level, or several with [[grid.level]]
spacing = 0.5                  # coarsest spacing h0
points = 49                    # per side (n ≡ 1 mod 4 for refined levels)
levels = 3                     # nested boxes, spacing halved each; centred, or on the punctures
boundary = "radiative"         # "radiative" (Sommerfeld/NewRad) or "periodic"

[initial_data]                 # exactly one kind
kind = "punctures"             # "punctures", "flat", "gauge-wave", ..., or a study's kind
[[initial_data.puncture]]
mass = 0.5
position = [0.0, 0.0, 1.0]
momentum = [0.0, 0.0, 0.0]     # Bowen–York if momentum or spin is non-zero
spin = [0.0, 0.0, 0.0]

[matter]                       # optional
kind = "maxwell"               # or "none"; user matter only through the library

[gauge]                        # as format 1, plus shift = "harmonic"
lapse = "1+log"
shift = "gamma-driver"
initial_lapse = "pre-collapsed"

[evolution]
t_end = 60.0
courant = 0.25
integrator = "rk4"             # or "lsrk"
dissipation = 0.1
backend = "cpu"                # "gpu", "gpu-out-of-core" (refined levels: CPU until roadmap 3b)

[[observe]]                    # any number of observers
kind = "constraints"           # "constraints", "adm", "psi4", "horizon", "track"
every = 1.0                    # in time units
radius = 4.0                   # kind-specific keys
```

Design points:
- **Library first:** each section maps to a library type (`Gauge`, `Integrator`, evolvers,
  observers), so a run file never does what the library cannot.
- **Studies:** the pumping study registers its initial-data kind (`kind = "pump-train"` with the
  format-1 `[pump]` keys), so its runs move to format 2 without losing format-1 files.
- **Outputs:** one CSV per observer, the provenance file and atomic writes, as now.
- **Checks:** `nr-run check` reports grid sizes, memory, the levels' nesting and whether each
  observer fits its level, before any compute.

Decisions (user, 11 Dec 2026):
1. **Format 2 is part of 0.2.**
2. **One HDF5 file per run** for the observers' output, as planned. To check before building: the HDF5
   crates link the C library; choose a build that keeps `cargo install nr-run` free of system
   prerequisites if possible (report the options to the user).
3. Moving boxes in run files: pros and cons discussed with the user (11 Dec). Recommendation:
   centred boxes in 0.2, with the format shaped so that following is additive (an optional
   `follow` on a `[[grid.box]]` table), added with multi-box levels (one box per puncture), which
   binaries need anyway. **Decided (user, 11 Dec 2026): as recommended.**

**HDF5 (checked 11 Dec 2026):** `hdf5-metno` with the `static` feature compiles the C library from source
(needs CMake and a C compiler; no MPI in static mode). `hdf5-pure` is pure Rust (MIT, no C, no build
script), writes datasets, groups, attributes and compression, and claims interoperability with h5py and
the C library. Recommendation: `hdf5-pure`, with a test that reads our files with h5py, and the version
pinned (it is young and changes fast). To confirm with the user.

## 11. Fluids: a flux-conservative matter interface (proposal for roadmap 5b, for the user's review)

The `Matter` trait is pointwise: each point gets its fields and their centred first derivatives. That
suits smooth fields (Maxwell, scalar fields). A fluid forms shocks, and the established method
(high-resolution shock capturing in the Valencia formulation) needs values at cell faces: states
reconstructed from neighbouring points, a Riemann solver at each face, and flux differences. That
cannot be expressed pointwise, so fluids get a second interface. Gravity still sees them only through
their stress-energy, so the coupling to Z4c is unchanged.

**Split of responsibilities.** The package owns the numerics; a model provides only the physics.

| Package (all models) | Model (`ConservativeMatter` trait) |
|---|---|
| Reconstruction to cell faces (PLM with MC limiter first; PPM and WENO5 later) | Conserved ↔ primitive variables (con2prim) with an atmosphere/floor policy |
| Metric at faces (4th-order interpolation) | Flux vector in direction i, given primitives and metric |
| Riemann solver (HLLE first) and flux differencing into the right-hand side | Characteristic speeds (λ₋, λ₊) in direction i |
| Source terms evaluated at points, added to the right-hand side | Geometric source terms (need metric derivatives) |
| No Kreiss–Oliger dissipation on these fields | Stress-energy ρ, S_i, S_ij, S for Z4c (as `Matter`) |
| CPU and GPU kernels (same order of operations, bit for bit) | CUDA device functions with fixed names, as for `GpuMatter` |

**First model: the perfect fluid** (Valencia: D, S_i, τ; primitives ρ₀, v^i, ε, p), with an
equation-of-state trait: Γ-law and polytrope first, tabulated later.

**Tests, in order:**
1. Special-relativistic shock tubes on flat space (Martí & Müller problems, exact solutions): order 1 at
   the shock, order 2 in smooth parts.
2. A TOV star on a fixed spacetime (Cowling): stays in equilibrium; radial oscillation frequencies vs
   published values.
3. A TOV star with the full Einstein equations: equilibrium and frequencies again; mass conserved.
4. Later: migration of an unstable star; magnetohydrodynamics (ideal GRMHD, divergence cleaning or
   constrained transport) as a separate step.

**Open questions for the user:**
1. Reconstruction: start with PLM (robust, 2nd order) and add PPM/WENO5 later, or start higher-order?
2. Equation of state for the first release with fluids: Γ-law and polytrope only?
3. Release: fluids in 0.3 (after 0.2 with black holes and run files), or later?
