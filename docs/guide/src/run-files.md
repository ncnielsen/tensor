# Run-file reference

A run file is TOML with `format = 1` and five sections. Units: G = c = 1, so lengths and
times are in the same unit L (for example, L = 1 m). Defaults are the baseline protocol of
the study.

## `[pump]`: the light pulses

The pump fires light pulses from emitters on a ring in the plane z = 0, one after another,
so the firing pattern rotates.

| Key | Default | Meaning |
|---|---|---|
| `amplitude` | required | Field amplitude A of each pulse; the strength ε = U/R grows as A² |
| `emitters` | 4 | Number of emitters N on the ring |
| `ring_radius` | 3.0 | Ring radius R |
| `impact_parameter` | 1.0 | Distance b by which each pulse misses the axis (sets its angular momentum) |
| `cycles` | 1 | Number of turns K (N·K pulses) |
| `interval` | 0.75 | Time between consecutive pulses; one turn takes N·interval |
| `wavelength` | 1.5 | Wavelength of the light |
| `width` | 0.8 | Gaussian width σ of each pulse |
| `polarisation` | `"linear"` | `"linear"`, `"circular+"`, `"circular-"`, `"spin-aligned"`, `"spin-anti"` (the last two need a tilt) |
| `tilt_degrees` | 0.0 | Out-of-plane angle; even emitters fire up, odd ones down |
| `focus` | `"start"` | Where each pulse has its waist: `"start"` (its position at t = 0) or `"emitter"` (so every turn reaches the centre alike) |

## `[grid]`

| Key | Default | Meaning |
|---|---|---|
| `h` | wavelength/10 | Target grid spacing; the actual spacing makes the point count odd |
| `half` | 11.0 | Half-width of the cubic box |
| `t_end` | 24.0 | End time |
| `eps_ko` | 0.05 | Kreiss–Oliger dissipation strength |
| `radpower` | 4.0 | Fall-off power of the NewRad boundary correction; `"none"` for plain Sommerfeld |
| `sample_every` | 4 | Full-state measurements every k steps (and on the last) |

The time step is dt = h/4.

## `[gauge]`

| Key | Default | Meaning |
|---|---|---|
| `lapse` | `"1+log"` | `"1+log"`, `"harmonic"` or `"frozen"` |
| `shift` | `"gamma-driver"` | `"gamma-driver"` or `"frozen"` |
| `kappa1`, `kappa2` | 0.02, 0.0 | Z4c constraint damping |
| `eta` | 2.0 | Gamma-driver damping |

## `[observe]`

| Key | Default | Meaning |
|---|---|---|
| `radii` | [8.0, 9.0] | Gravitational-wave extraction spheres |
| `n_theta` | 12 | Gauss–Legendre nodes in θ on each sphere (2·n_theta in φ) |
| `cap_cos` | 0.5 | Polar caps: \|cos θ\| > cap_cos (the pulses never cross them) |
| `adm_radius` | 9.5 | Sphere for the ADM integrals and the volume measures |
| `inner_radii` | [1.0, 2.0] | Small spheres for angular momentum and storage |
| `komar` | false | Also record the Komar angular momentum and the Killing-defect storage |

All radii must lie at least 1 inside the box.

## `[run]`

| Key | Default | Meaning |
|---|---|---|
| `codes` | `["nonlinear"]` | `"nonlinear"` and/or `"linear"` |
| `gpu` | false | Evolve on the GPU |
| `integrator` | `"rk4"` | `"rk4"` or `"lsrk"` (low-storage, GPU only) |
| `out_of_core` | off | `"auto"` or a number of x-planes per slab (GPU + lsrk) |
| `checkpoint_minutes` | 15.0 | Interval between checkpoints |

## Older run files

Files in the older `key = value` form (format 0) are read as before, with the same keys
unsectioned (`evolve_lapse`, `harmonic` and `evolve_shift` instead of `lapse`/`shift`).
Convert them with:

```sh
nr-run convert old.run      # writes old.toml
```

The conversion is lossless: both files give the same configuration.
