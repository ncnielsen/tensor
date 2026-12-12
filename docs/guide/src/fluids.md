# Neutron stars: the perfect fluid

*Planned for release 0.3; on `main` behind the feature `unstable-fluids`. On the processor, on one grid
level; the GPU follows in 0.4, mesh refinement with fluids later.*

A relativistic perfect fluid, coupled to Einstein's equations: the matter of neutron stars.

## Equations and numerics

The fluid is evolved in the Valencia formulation (Banyuls, Font, Ibáñez, Martí & Miralles 1997):
conserved variables, densitized by √γ,

- D = √γ ρW (rest mass),
- S_j = √γ ρhW² v_j (momentum),
- τ = √γ (ρhW² − p) − D (energy without rest mass),

with ρ the rest-mass density, v^i the velocity measured by the Eulerian observer, W = 1/√(1 − v_iv^i)
and h = 1 + ε + p/ρ. Their fluxes and the geometric source terms (lapse, shift and metric gradients,
the extrinsic curvature) follow from ∇_μT^{μν} = 0.

- **Equation of state:** a Γ-law gas, p = (Γ − 1)ρε; stars start on the polytrope p = Kρ^Γ.
- **Shock capturing:** second-order PLM reconstruction of (ρ, v^i, p) with the MC limiter, the HLLE
  approximate Riemann solver with the characteristic speeds on the curved slice, third-order TVD
  Runge–Kutta in time.
- **Primitive variables** are recovered from the conserved ones by Newton's method on the pressure.
- **Atmosphere:** outside the star a floor density `rho_atm`; cells within a factor 100 of it are reset
  to a cold atmosphere at rest.
- **Coupling:** the fluid's stress-energy (ρ, S_i, S_ij) is the source of Z4c (`Z4cGrid::set_source`);
  fluid and spacetime advance together with one Runge–Kutta step (`fluid3d::FluidZ4c`). With
  `cowling = true` the spacetime stays fixed.

## A star in a run file

```toml
format = 2
[grid]
spacing = 0.5
points = 49            # the box must hold 1.2 times the star's isotropic radius
[initial_data]
kind = "tov"
k = 100.0
gamma = 2.0
rho_c = 1.28e-3
rho_atm = 1e-10
[evolution]
t_end = 1000.0
cowling = false        # true: the spacetime stays fixed
[[observe]]
kind = "fluid"         # t, rho_c, rho_max, rest_mass, alpha_c
every = 1.0
[[observe]]
kind = "constraints"
every = 10.0
```

`nr-run check` describes the file; `nr-run run` writes the series into one HDF5 file and checkpoints
as for every run (a resumed star run equals an uninterrupted one bit for bit). Build `nr-run` with
`--features unstable-fluids` until 0.3.

The star is the solution of the Tolman–Oppenheimer–Volkoff equations, integrated from the centre and
transformed to isotropic coordinates (`fluid3d::Tov`). For the standard test star (K = 100, Γ = 2,
ρ_c = 1.28 × 10⁻³, units G = c = M_☉ = 1) it gives a gravitational mass 1.400, an areal radius 9.586 and a
rest mass 1.506, as published.

## Checks

| Test | Result |
|---|---|
| 1D shock tube (Martí & Müller, problem 1) | shell velocity 0.719 on a coarse grid against the exact 0.7139903 (`benchmarks/tools/srhd_riemann_exact.py`) |
| 3D solver on flat space against the 1D solver | equal to 1.5 × 10⁻¹⁵ |
| Smooth flow | 2nd-order convergence |
| TOV star, spacetime fixed, to t = 20 | central density within 0.22% (h = 0.5), rest mass to 3 × 10⁻⁵ |
| TOV star coupled to Z4c, to t = 20 | central density within 3.2% (h = 0.5) and 1.8% (h = 0.25): it converges, at about first order, which the star's surface limits |
| Radial oscillation (F-mode) | see below |

**Oscillation frequencies.** The truncation error excites the star's radial modes; their frequencies
are a standard test. Example `tov_oscillation` records the central density, and
`benchmarks/tools/tov_frequency.py` takes the spectrum:

```sh
cargo run --release -p numerical-relativity --features unstable-fluids --example tov_oscillation -- cowling 49 0.5 1000 1 > cowling.txt
python3 benchmarks/tools/tov_frequency.py cowling.txt 50
```

Reference values for this star: F-mode 2.706 kHz with the spacetime fixed, 1.458 kHz coupled to
Einstein's equations. At h = 0.5 the fixed-spacetime F-mode comes out at 2.567 kHz (5% low, as expected
with 16 points across the star's radius); the results at finer resolution follow here.
