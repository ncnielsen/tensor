# Units, conventions and names

## Units

- **G = c = 1, with a free length unit L.** All lengths and times are in units of L. For
  L = 1 m: one unit of time is 3.34 ns, of mass 1.35 × 10²⁷ kg, of energy 1.21 × 10⁴⁴ J.
- **Gaussian electromagnetic units:** the energy density of the field is (E² + B²)/8π.
- **The strength of a pump:** ε = U/R, the light's total energy over the ring radius.
  Nonlinear effects scale as ε².

## The 3+1 split and Z4c

The 3+1 split uses lapse α, shift β^i, spatial metric γ_ij and extrinsic curvature K_ij.
The evolved Z4c variables are:
- χ = (det γ)^(−1/3);
- γ̃_ij = χ γ_ij;
- K̂ = K − 2Θ;
- Ã_ij = χ(K_ij − γ_ij K/3);
- Θ;
- Γ̃^i;
- α and β^i.

Matter fields follow them at every grid point.

## Names, and their Einstein Toolkit counterparts

Checked against the thorns' `interface.ccl` files (McLachlan `ML_BSSN` and `ML_CCZ4`,
`ADMBase`, `TmunuBase`).

Every quantity has a symbol (as in the equations) and a name in the code: a field index
constant in `numerical_relativity::z4c` for evolved variables, otherwise the function or struct
field that provides it.

| Symbol | In the code | Meaning | Einstein Toolkit |
|---|---|---|---|
| χ | `Z_CHI` | conformal factor (det γ)^(−1/3) | `phi` (a different function of det γ) |
| γ̃_ij | `Z_GT` (6 components) | conformal metric | `gt11 … gt33` |
| K̂ | `Z_KHAT` | K − 2Θ | `trK` |
| Ã_ij | `Z_AT` (6) | trace-free conformal extrinsic curvature | `At11 … At33` |
| Θ | `Z_THETA` | Z4 constraint variable | `Theta` (ML_CCZ4) |
| Γ̃^i | `Z_GAM` (3) | conformal connection | `Xt1 Xt2 Xt3` |
| α | `Z_ALPHA` | lapse | `alp` (ADMBase); `alpha` (ML) |
| β^i | `Z_BETA` (3) | shift | `betax betay betaz` (ADMBase); `beta1 …` (ML) |
| γ_ij, K_ij | `Z4cGrid::adm_with_derivatives` (derived) | physical metric, extrinsic curvature | `gxx … gzz`, `kxx … kzz` (ADMBase) |
| ρ, S_i, S_ij, S | `StressEnergy { rho, s_i, s_ij, s }` | matter's stress-energy in the 3+1 split | `eTtt eTtx … eTzz` (TmunuBase, the 4-tensor) |
| H, M_i | `ConstraintReport { hamiltonian_rms, momentum_rms }` | Hamiltonian, momentum constraints | `H`, `M1 M2 M3` |
| Ψ₄ | `psi4::sample_psi4` | Weyl scalar on a sphere | `Psi4r`, `Psi4i` (WeylScal4) |

## Grid

- **Cell-centred cubic grid:** n points per side (n odd), coordinates
  x_i = (i − (n − 1)/2)·h.
- **Boundary band:** the outermost 3 planes on each face form the radiative boundary band.
- **Ordering:** symmetric tensors are stored as (xx, xy, xz, yy, yz, zz).
