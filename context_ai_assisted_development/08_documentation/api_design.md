# API design for release 0.1 (draft for review)

**Status:** draft, 10 Dec 2026. Waiting for the user's review; no code has changed yet.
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

**Not in 0.1** (roadmap): mesh refinement, several GPUs or MPI, black holes, HDF5 output
(possibly 0.2), and user-written GPU kernels (user-defined physics runs on the CPU only).

---

## 2. Crates and names

| Crate | Was | Contents | Builds on |
|---|---|---|---|
| `numerical-relativity` | `solver` | grid, state, systems (Z4c, Maxwell, linearised gravity), initial data, gauges, boundaries, integrators, observers, the `Simulation` builder, CPU backend | stable |
| `numerical-relativity-gpu` | `gpu` | CUDA backend (in-core, low-storage, out-of-core) for the built-in systems; plugs into `Simulation` | stable (CUDA at run time) |
| `numerical-relativity-pump` | `simulation` | light pulses, pump trains, the pump-experiment presets, run files, the program `nr-run` | stable |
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

User-defined `Matter` (a scalar field, say) runs on the CPU backend. The GPU backend
reports `Unsupported` for systems it has no kernels for, at build time and not mid-run.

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
- **Run files move to TOML** with `format = 1`, in sections `[pump]`, `[grid]`, `[gauge]`,
  `[observe]`, `[run]`. Each section maps one to one onto the builder. `nr-run` also reads
  today's `key = value` files (format 0) and can convert them (`nr-run convert`), so all
  existing run files and results stay reproducible.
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
- **Estimate:** 3–5 sessions. Step 3's bitwise regression is the gate: nothing merges
  without it.

---

## 7. Open questions for review

1. **Run files:** TOML (proposed: standard, typed, sections), or keep `key = value`?
2. **HDF5 output:** in 0.1 (adds a C library dependency) or 0.2 (proposed)?
3. **User-defined physics on the GPU:** is CPU-only acceptable for 0.1 (proposed)?
4. **Field naming:** Rust-style names (`gamma_t`, `a_t`, `khat`), with a table in the docs
   mapping them to Cactus `ADMBase` names (`gxx`, `kxx`, `alp`, `betax`) for readers coming
   from the Einstein Toolkit (proposed)?
5. **Where `nr-run` lives:** in the pump crate (proposed for 0.1), or as a separate CLI
   crate once non-pump presets exist?
