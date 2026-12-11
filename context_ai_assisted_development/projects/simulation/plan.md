---
status: active
created: 2026-04-11
updated: 2026-06-17
---

# Project: Simulation

## Goal

Simulate a spacetime tornado using EM sources on the ADM grid. Implements the
electromagnetic stress-energy tensor, matter coupling to the ADM evolution, and
the end-to-end simulation runner.

## Architecture — Option B (generic matter interface in solver, EM physics in simulation)

```
tensor-core/   (math: tensors, metric, curvature)
    ↑
solver/        (numerics: ADM types, grid, RK4, FD operators)
    ↑               ↑ adds AdmMatter + matter-coupled RHS
simulation/    (physics: Faraday tensor, EM stress-energy, tornado sources, runner)
```

The solver gets a generic `AdmMatter` type and a matter-coupled RHS function.
The simulation crate owns all EM-specific physics (Faraday tensor, stress-energy,
tornado sources). The flat FD pipeline and RK4 machinery stay private to the
solver; the simulation crate consumes the clean `AdmMatter` interface.

## Dependencies

Depends on:
- Tensor library (tensor-core project) — core types, operations, curvature pipeline
- Solver project — ADM types, grid, time-stepping, `AdmMatter` interface

## Implementation Plan

### Step 1 — `AdmMatter` type (solver crate, `adm.rs`)

```rust
/// 3+1 projections of T_{μν} that couple to the ADM evolution.
/// Plain-data struct — the solver consumes it; the simulation crate produces it.
/// No EM-specific knowledge here — works for any stress-energy.
pub struct AdmMatter {
    pub rho: f64,           // energy density  (n^μ n^ν T_{μν})
    pub j: [f64; 3],        // momentum density  (-γ_i^μ n^ν T_{μν})
    pub s_ij: [f64; 9],     // spatial stress  (γ_i^μ γ_j^ν T_{μν}), row-major i*3+j
    pub s_trace: f64,       // γ^{ij} S_{ij}
}
```

### Step 2 — `MatterGrid` type + matter-coupled stepper (solver crate, `grid.rs`)

```rust
/// One AdmMatter per interior grid point, flat storage.
/// Layout: same indexing as AdmGrid — `((ix*n+iy)*n+iz) * MATTER_FIELDS + field`.
pub struct MatterGrid { ... }

/// RK4 step with matter source terms.
/// `matter_fn(&AdmGrid, f64) -> &MatterGrid` is called at each RK4 substep so
/// matter is recomputed for the perturbed metric (physically correct: T_{μν}
/// depends on g_{μν} which changes between substeps).
pub fn adm_step_rk4_with_source(
    grid: &mut AdmGrid,
    matter_fn: &dyn Fn(&AdmGrid, f64) -> MatterGrid,
    t: f64,
    dt: f64,
    gauge: Gauge,
    order: FdOrder,
    eps_ko: f64,
)
```

The K evolution gains one term (from `adm_decomposition.md` eq. for ∂_t K_{ij}):

```text
∂_t K_{ij} = (vacuum terms) − 8π α (S_{ij} − ½ γ_{ij} (S − ρ))
```

This adds ~5 lines to the existing flat `k_dot` loop in `vacuum_rhs`.

### Step 3 — Matter-coupled constraint (solver crate, `adm.rs`)

```rust
/// Hamiltonian constraint with matter: H = R + K² − K_{ij}K^{ij} − 16πρ
pub fn hamiltonian_constraint_with_matter(
    state: &AdmState,
    matter: &AdmMatter,
    christoffel: &Christoffel,
    christoffel_deriv: &ChristoffelDerivative,
) -> f64
```

### Step 4 — Simulation crate setup

- `studies/spacetime-pumping/Cargo.toml` — depends on `tensor-core` and `solver` (path deps)
- Add `simulation` to workspace `Cargo.toml` members
- `studies/spacetime-pumping/src/lib.rs` — module declarations
- Does NOT need `#![feature(autodiff)]` (EM pipeline is all algebraic, no Enzyme)

### Step 5 — Electromagnetic physics (simulation crate, `em.rs`)

```rust
/// F_{μν} = ∂_μ A_ν − ∂_ν A_μ via central FD on the analytic 4-potential.
/// Returns flat [f64; 16], row-major μ*4+ν.
pub fn faraday(a_at: &dyn Fn(&[f64; 4]) -> [f64; 4], coords: &[f64; 4], h: f64) -> [f64; 16]

/// T^{EM}_{μν} = (1/4π)(F_{μα} F_ν^α − ¼ g_{μν} F_{αβ} F^{αβ}).
/// All inputs/outputs flat [f64; 16].
pub fn em_stress_energy(f: &[f64; 16], g4: &[f64; 16], g4_inv: &[f64; 16]) -> [f64; 16]

/// Assemble g_{μν} and g^{μν} from ADM variables.
/// g_{00} = -α² + β_k β^k,  g_{0i} = β_i,  g_{ij} = γ_{ij}
/// g^{00} = -1/α²,  g^{0i} = β^i/α²,  g^{ij} = γ^{ij} - β^i β^j/α²
pub fn build_4d_metric(
    gamma: &[f64; 9], gamma_inv: &[f64; 9], alpha: f64, beta: [f64; 3],
) -> ([f64; 16], [f64; 16])
```

**Tests:** uniform B-field → known T_{μν}; F antisymmetric; T trace-free; T symmetric.

### Step 6 — Tornado sources (simulation crate, `source.rs`)

```rust
/// Single Gaussian magnetic flux tube along z-axis.
/// A_z(x,y) = amplitude · exp(−((x−x₀)² + (y−y₀)²) / (2σ²))
/// A_t = A_x = A_y = 0
pub struct EmSource { x0, y0, amplitude, sigma }

impl EmSource {
    pub fn potential_at(&self, coords: &[f64; 4]) -> [f64; 4]
}

/// Ring of N emitters with rotating activation.
/// active_index(t) = floor(t / period) mod N
pub struct TornadoArray { emitters: Vec<EmSource>, period: f64 }

impl TornadoArray {
    pub fn potential_at(&self, coords: &[f64; 4], t: f64) -> [f64; 4]
}
```

**Tests:** single vortex B-field matches analytic gradient; tornado activation
rotates to the correct emitter.

### Step 7 — Matter projection (simulation crate, `matter.rs`)

```rust
/// Project T_{μν} onto ADM matter variables using n^μ = (1/α, −β^i/α).
/// Geodesic simplification: ρ=T_{00}, j_i=−T_{0i}, S_{ij}=T_{ij}.
pub fn project_matter(
    t4d: &[f64; 16], gamma: &[f64; 9], gamma_inv: &[f64; 9],
    alpha: f64, beta: [f64; 3],
) -> AdmMatter

/// Full EM pipeline at every interior point:
/// A_μ → F_{μν} (FD) → T^{EM}_{μν} (algebraic) → AdmMatter (projection)
pub fn matter_grid_from_sources(
    sources: &TornadoArray, grid: &AdmGrid, t: f64, fd_h: f64,
) -> MatterGrid
```

**Tests:** geodesic projection matches T_{00}/T_{0i}/T_{ij}; energy density
positive for Gaussian source.

### Step 8 — Simulation runner (simulation crate, `runner.rs`)

```rust
pub struct TornadoConfig {
    pub n: usize, pub h: f64, pub dt: f64, pub steps: usize,
    pub array: TornadoArray, pub gauge: Gauge, pub order: FdOrder, pub eps_ko: f64,
}

pub struct TornadoSnapshot { pub step: usize, pub t: f64, pub hamiltonian_l2: f64, ... }

pub fn run_tornado(config: &TornadoConfig) -> Vec<TornadoSnapshot>
```

- Flat initial data (γ = I, K = 0, α = 1, β = 0)
- RK4 multi-step with matter source recomputed each substep
- Snapshots at configurable interval
- CSV output via `print_summary` / `to_csv`

**Tests:** short run completes without NaN; constraint stays bounded; snapshot
count matches expected.

### Step 9 — Integration tests (simulation crate, `tests/`)

- Matter-coupled flat space: K grows from EM source (energy injection)
- Constraint monitoring: H stays bounded over short run
- End-to-end: `run_tornado` produces parseable CSV

## Implementation Order

```
Step:  1 → 2 → 3   (solver crate)
              ↓
       4 → 5 → 6 → 7 → 8 → 9   (simulation crate)
```

Steps 1-3 add the generic matter interface to the solver.
Steps 4-9 build the simulation crate on top.

## Key Design Decisions

1. **Matter recomputed at each RK4 substep.** The EM source depends on the
   metric (via the 4D metric assembly and stress-energy projection). During
   RK4, the intermediate states have perturbed metrics, so `adm_step_rk4_with_source`
   takes a `matter_fn` closure that recomputes matter from the current grid state.

2. **4-potential is prescribed, not evolved.** A_μ is given analytically
   (Gaussian flux tube). F_{μν} comes from FD on A_μ. The EM source does not
   obey dynamical Maxwell equations — it is a fixed external source.

3. **Flat `[f64; N]` arrays throughout the simulation crate.** Same convention
   as the solver's flat pipeline. F_{μν} = `[f64; 16]`, T_{μν} = `[f64; 16]`,
   g_{μν} = `[f64; 16]` — all stack arrays, zero heap allocations.

4. **Geodesic slicing first.** The matter projection simplifies to
   ρ = T_{00}, j_i = −T_{0i}, S_{ij} = T_{ij} when α = 1, β = 0. The
   general-lapse/shift projection is implemented but tested on geodesic first.

5. **No Enzyme in the simulation crate.** The EM pipeline is all algebraic
   (products of F, g, g⁻¹). F_{μν} uses FD, not autodiff. The simulation
   crate compiles on stable Rust (but depends on solver which needs nightly).

6. **Simulation as an example first, binary later.** Start with
   `studies/spacetime-pumping/examples/tornado.rs` (run via `cargo run --example`). Promote
   to `src/bin/tornado.rs` if CLI argument parsing is needed.

## Derivative Strategy Summary

| What | Method | Location |
|------|--------|----------|
| ∂_k γ_{ij}, ∂_k K_{ij} | FD (2nd or 4th order) | solver grid.rs |
| ∂_l Γ^i_{jk} | FD-of-FD (2nd) or analytic (4th) | solver grid.rs |
| F_{μν} = ∂_μ A_ν − ∂_ν A_μ | FD on analytic A_μ | simulation em.rs |
| T^{EM}_{μν} | algebraic (no derivatives) | simulation em.rs |
| AdmMatter projection | algebraic | simulation matter.rs |

## Open Questions

- Should `MatterGrid` store all 4 fields (ρ, j, S_{ij}, S) or just the fields
  the K evolution needs (S_{ij}, S, ρ)? j_i is needed for the momentum
  constraint, not the evolution. Store all 4 for diagnostics.
