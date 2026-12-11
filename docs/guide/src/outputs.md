# Output reference

## The time series: `<name>.csv` and `lin_<name>.csv`

One row per sample (every `sample_every` steps). The linear partner's file has the same
columns; for it, the geometry is the Z4c image of the linearised metric.

| Column | Meaning |
|---|---|
| `t` | Time |
| `adm_mass`, `adm_jz` | ADM mass and angular momentum about z, on the ADM sphere |
| `theta_rms` | RMS of the Z4c constraint variable Θ inside the ADM sphere |
| `alpha_min` | Smallest lapse on the grid (1 = flat; small values mean strong gravity) |
| `em_energy` | Electromagnetic energy inside the ADM sphere, (1/8π)∫(E² + B²) |
| `jz_r<r>` | Angular momentum about z on the inner sphere r (ADM form, flat measure) |
| `P_R<R>`, `T_R<R>` | Radiated power dE/dt and torque dJ_z/dt on extraction sphere R |
| `Pcap_R<R>`, `Tcap_R<R>` | The same over the polar caps only |
| `lz_r<r>` | The light's own angular momentum inside r (inner spheres, then the ADM sphere) |
| `S_r<r>` | Storage: angular momentum held by spacetime itself, S = J_z − L_z |
| `jk_r<r>` | (`komar = true`) Komar angular momentum, with the curved normal and area |
| `SK_r<r>` | (`komar`) Komar storage, J_K − L_z |
| `SV_r<r>` | (`komar`) Killing-defect storage: free of constraint violation by construction |

The identity J_K = L_z + S_V + (constraint residual) links the last three: S_K − S_V is
the constraint residual plus quadrature effects.

## `summary.csv`

One line per run and extraction radius:

```
name, n, h, amplitude, M_ctt, radius, E_rad, J_rad, E_caps, J_caps, seconds
```

- `M_ctt`: the ADM mass of the initial data.
- `E_rad`, `J_rad`: radiated energy and angular momentum (time-domain integration of Ψ₄).
- `E_caps`, `J_caps`: the same over the polar caps only.
- `seconds`: wall time.

## `ffi_summary.csv`

The radiated energy and angular momentum from fixed-frequency integration of the stored Ψ₄
series. It is more robust against slow drifts than the time-domain sums. One line per run,
cut-off frequency ω₀ and radius:

```
name, omega0, radius, E_ffi, J_ffi, E_caps_ffi, J_caps_ffi
```

## `<name>.run` and `<name>.provenance.txt`

- `<name>.run` is the run file as read, with every value explicit.
- `<name>.provenance.txt` records the program version, the git commit it was built from
  (`-modified` if the source had uncommitted changes) and the run file.

Every file is written atomically: it is complete or absent, never half-written.
