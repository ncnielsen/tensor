# Using the library

A simulation is an **evolver** (a system on a backend), advanced in time, with **observers**
measuring it.

```rust
use numerical_relativity::simulation::{ConstraintNorms, CpuZ4c, Gauge, Integrator, Simulation};
use numerical_relativity::z4c_grid::{Z4cBoundary, Z4cGrid};

fn main() -> Result<(), numerical_relativity::simulation::Error> {
    // 1. The grid and its initial data: here a small lapse perturbation of flat space.
    let mut grid = Z4cGrid::new(65, 0.2, Z4cBoundary::Sommerfeld);
    grid.set_radpower(Some(4.0)); // NewRad outer boundary
    grid.fill_from_adm(|x| {
        let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        let alpha = 1.0 + 0.01 * (-r2).exp();
        // γ_ij (xx, xy, xz, yy, yz, zz), K_ij, lapse, shift
        ([1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0; 6], alpha, [0.0; 3])
    });

    // 2. The evolver: Z4c on the CPU, 1+log slicing, Gamma driver, RK4, KO dissipation 0.1.
    let evolver = CpuZ4c::new(grid, Gauge::default(), Integrator::Rk4, 0.1);

    // 3. The simulation: to t = 4 with dt = 0.25 h; measure the constraints inside r = 4.
    let mut sim = Simulation::new(Box::new(evolver), 4.0, 0.25);
    sim.observe(Box::new(ConstraintNorms::new(4.0)));
    sim.run(|line| println!("{line}"))?;
    Ok(())
}
```

## Evolvers

| Evolver | Crate | System, backend |
|---|---|---|
| `simulation::CpuZ4c` | core | Z4c + the grid's matter, CPU, RK4 or low-storage RK |
| `simulation::CpuLinear` | core | Linear Maxwell + gravity, CPU |
| `evolvers::GpuZ4cEvolver` | gpu | Z4c + matter on the GPU, RK4 or low-storage |
| `evolvers::OutOfCoreZ4cEvolver` | gpu | Z4c + matter out-of-core (low-storage) |
| `evolvers::GpuLinearEvolver` | gpu | Linear code on the GPU |
| `evolvers::OutOfCoreLinearEvolver` | gpu | Linear code out-of-core |

Observers always see the geometry as a `Z4cGrid` view; for the linear code that is its Z4c
image.

## Observers

Implement `simulation::Observer`:

- **`observe`** is called every step with a `View`: the grid, the electromagnetic field,
  t, dt, and whether the full state is current (`sample_step`). It also gets a function
  that returns Ψ₄ on any sphere listed by `spheres()`. On the GPU, Ψ₄ is sampled on the card.
- **`checkpoint_state`** and **`restore`** make your observer resumable.

Built in:

- `ConstraintNorms`: the Hamiltonian and momentum constraints.
- The study's recorder, in the pump crate.

## Checkpoints

```rust
use numerical_relativity::simulation::CheckpointConfig;
sim.checkpoint(CheckpointConfig {
    path: "run.ckpt".into(),
    minutes: 15.0,
    config: my_config_text,   // a resume under a different configuration is refused
    meta: vec![],
}, &mut |l| println!("{l}"))?;
sim.run(|l| println!("{l}"))?;
// write your results, then:
numerical_relativity::simulation::remove_checkpoint(std::path::Path::new("run.ckpt"));
```

A checkpoint is written atomically, and the previous one is kept as `.prev`. A state that
has blown up (NaN or infinity) is never written. Remove the checkpoint only after your
results are on disk; then a kill at any moment loses nothing.

## Measurements on a grid

`Z4cGrid` methods:

| Method | Measures |
|---|---|
| `adm_mass(r, n_theta)` | ADM mass on a sphere |
| `adm_angular_momentum_z(r, n_theta)` | ADM angular momentum |
| `komar_angular_momentum_z(r, n_theta)` | Komar angular momentum |
| `killing_defect_storage(&radii)` | The Killing-defect storage S_V |
| `constraints(r)` | Hamiltonian and momentum constraints, and the Komar residual |
| `weyl_fields()` | The Weyl fields E_ij, B_ij |

`psi4::sample_psi4` gives Ψ₄ on a sphere; `psi4::Psi4Flux` and `psi4::ffi_flux` give the
radiated energy and angular momentum. The full API is on
[docs.rs](https://docs.rs/numerical-relativity).
