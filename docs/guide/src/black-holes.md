# Black holes and mesh refinement

> **Status: in development** (version 0.2, on `main`, not yet on crates.io). The pieces below are
> tested individually, and the first black-hole evolutions are running. The interfaces may
> still change.

## Initial data: punctures

`numerical_relativity::punctures` provides conformally flat black-hole data for the
moving-puncture method:

- **Brill–Lindquist** (`brill_lindquist`): black holes at rest, γ_ij = ψ⁴δ_ij with
  ψ = 1 + Σ mₐ/(2rₐ) and K_ij = 0. These data satisfy both constraints exactly away from the
  punctures.
- **Bowen–York** (`BowenYorkData::solve`): black holes with momentum P and spin S. The
  extrinsic curvature is the Bowen–York solution. The conformal factor is ψ = 1 + Σ m/(2r) + u,
  with u from the puncture equation, solved by fixed-point iteration of the 4th-order Poisson
  solver.

```rust
use numerical_relativity::punctures::{BowenYork, BowenYorkData, InitialLapse, staggered};
use numerical_relativity::z4c_grid::{Z4cBoundary, Z4cGrid};

let (n, h) = (97, 1.0 / 6.0);
let p = vec![BowenYork { mass: 1.0, position: staggered([0.0; 3], h), momentum: [0.0; 3], spin: [0.0, 0.0, 0.2] }];
let data = BowenYorkData::solve(p, n, h, 1e-12)?;
let mut g = Z4cGrid::new(n, h, Z4cBoundary::Sommerfeld);
g.fill_from_adm(data.adm(InitialLapse::PreCollapsed));
```

- **Positions:** keep punctures off grid points. `staggered` moves a position half a cell off
  the grid.
- **Lapse:** the pre-collapsed lapse α = ψ⁻² spares the gauge the initial collapse.
- **Checks:** for these data the Hamiltonian and momentum constraints converge at 4th order
  away from the punctures, and the Komar angular momentum equals S.

## Evolution: the moving-puncture gauge

The default `Z4cParams` are the moving-puncture gauge:
- 1+log slicing, ∂ₜα = −2αK̂ + βⁱ∂ᵢα;
- the Gamma driver, ∂ₜβⁱ = ¾Γ̃ⁱ − ηβⁱ + βʲ∂ⱼβⁱ, with η = 2;
- constraint damping κ₁ = 0.02.

The conformal factor χ = ψ⁻⁴ vanishes at a puncture. The right-hand side uses
max(χ, `CHI_FLOOR` = 10⁻⁶), which leaves everything above that unchanged.

## Mesh refinement

`numerical_relativity::refinement::Refined` evolves nested boxes:
- **Geometry:** concentric cubes, each with half its parent's spacing and n ≡ 1 (mod 4) points.
  The coarsest level has the outer radiative boundary.
- **Time stepping (Berger–Oliger):** a level takes two steps per parent step.
- **Interfaces:** a level's boundary band is filled from its parent at every Runge–Kutta stage
  (4th-order Lagrange in space, quadratic in time). The parent takes the child's values where
  they overlap.

```rust
use numerical_relativity::refinement::{nested_cubes, Refined};
use numerical_relativity::punctures::{brill_lindquist, InitialLapse, Puncture};

let mut r = Refined::new(nested_cubes(49, 0.5, 3)); // h = 0.5, 0.25, 0.125
r.fill_from_adm(brill_lindquist(vec![Puncture { mass: 1.0, position: [0.0625; 3] }], InitialLapse::PreCollapsed));
for _ in 0..320 {
    r.step(0.125, &Default::default(), 0.1); // coarse dt; finer levels take 2^l steps
}
```

A pulse crossing a refinement interface agrees with a uniform fine grid, converging at 4th
order. Refinement runs on the CPU for now; the GPU version is next on the roadmap.

## Apparent horizons

`numerical_relativity::horizon::find_horizon(grid, centre, r0, settings)` finds the outermost
surface of zero expansion around `centre`. Start it outside the horizon, with radius `r0`.
- **Method:** the surface is star-shaped and expanded in spherical harmonics up to `l_max`; a
  simplified fast flow finds it.
- **Result:** the area, the irreducible mass √(A/16π), the mean coordinate radius, and the
  residual expansion, a measure of the accuracy.

For Schwarzschild data it recovers the mass to 3 × 10⁻⁵, converging at 4th order.

## Examples

```sh
cargo run --release -p numerical-relativity --example schwarzschild_refined -- 49 0.5 3 40 2
cargo run --release -p numerical-relativity --example head_on -- 65 0.5 4 2.0 60 1 10
```

- `schwarzschild_refined` evolves one black hole and prints the lapse, the constraints outside
  the horizon, and the horizon mass and radius.
- `head_on` collides two equal black holes from rest. It finds the individual and common
  horizons, and extracts Ψ₄ and the radiated energy.
