# Your own matter

Gravity sees matter only through its stress-energy in the 3+1 split: ρ, S_i, S_ij and
S. A matter model provides that, plus its own evolution equations on the curved slice.

A massless scalar field is built in: `numerical_relativity::matter::ScalarField` (CPU) with
its CUDA in `numerical_relativity_gpu::SCALAR_FIELD_CUDA` (GPU, bit for bit). The rest of this
chapter shows how to write your own model.

## On the CPU: the `Matter` trait

```rust
use numerical_relativity::matter::{Matter, MatterDerivs, MatterPoint, StressEnergy};

struct ScalarField; // fields: φ, Π, Ψ_x, Ψ_y, Ψ_z

impl Matter for ScalarField {
    fn name(&self) -> &str { "scalar-field" }
    fn field_names(&self) -> &[&'static str] { &["phi", "pi", "psi_x", "psi_y", "psi_z"] }
    fn stress_energy(&self, p: &MatterPoint) -> StressEnergy {
        // p.fields (this model's fields), p.gamma (γ_ij), p.alpha, p.beta, p.ktr (K), p.x
        todo!()
    }
    fn rhs(&self, p: &MatterPoint, d: &MatterDerivs, out: &mut [f64]) {
        // d.dgamma (∂_k γ_ij), d.dalpha, d.dbeta, d.dfields[f][k] = ∂_k of field f
        todo!()
    }
}
```

Then:

```rust
let grid = Z4cGrid::new_with_matter(n, h, Z4cBoundary::Sommerfeld, std::sync::Arc::new(ScalarField));
```

The matter fields are stored after the 22 Z4c fields at every point. Only first
derivatives are provided, so write second-order equations in first-order form.
`radiative(f)` sets a field's outer-boundary data (asymptotic value and speed; by default
it falls off to 0 at the speed of light).

A complete, tested example is in the repository:
[`solver/tests/user_matter_scalar_field.rs`](https://github.com/ncnielsen/tensor/blob/main/solver/tests/user_matter_scalar_field.rs).
At weak amplitude the scalar field reproduces the exact spherical wave
φ = [F(t − r) − F(t + r)]/r, converging at 4th order.

## On the GPU: `GpuMatter`

The GPU kernels are compiled at run time, and your matter's CUDA C is compiled in with them.
Implement `GpuMatter` by returning device functions with these exact signatures:

```c
__device__ void matter_stress_energy(const MatterPoint* p, Matter* out);
__device__ void matter_rhs(const MatterPoint* p, const MatterDerivs* d, double* out);
__device__ void matter_radiative(int f, double* asym, double* speed);
```

- `MatterPoint` has `f` (your fields), `gamma[6]`, `alpha`, `beta[3]`, `ktr` and `x[3]`.
- `MatterDerivs` has `dgamma[3][6]`, `dalpha[3]`, `dbeta[3][3]`, and `df[field][3]`.
- `Matter` (the output) has `rho`, `s_i[3]`, `s_ij[6]` and `s`.

The same struct is used in-core and out-of-core.

```rust
use numerical_relativity_gpu::{GpuMatter, verify_matter};

impl GpuMatter for ScalarField {
    fn cuda_source(&self) -> String { include_str!("scalar_field.cu").to_string() }
}

// in your tests: CPU and GPU right-hand sides on a test state
let (max_diff, scale) = verify_matter(&ScalarField, &grid, &params, eps_ko)?;
assert!(max_diff <= 1e-12 * scale);
```

Kernels are compiled without fused multiply-add. If your CUDA performs the same operations
in the same order as your Rust, CPU and GPU agree bit for bit, as they do for the built-in
Maxwell and for the repository's scalar-field test (GPU test GP13). Write the physics in
both languages, and let `verify_matter` keep them in step.

A model without `GpuMatter` runs on the CPU. A GPU evolver refuses it when the simulation
is built, never mid-run.
