//! # numerical-relativity
//!
//! Numerical relativity in Rust: the Einstein equations in the Z4c formulation (1+log
//! lapse, Gamma-driver shift) on uniform 3D grids, coupled to matter through its
//! stress-energy, with constraint-satisfying initial data, radiative outer boundaries and
//! the standard measurements.
//!
//! - **Evolution:** [`z4c_grid::Z4cGrid`] (fourth-order finite differences,
//!   Kreiss–Oliger dissipation, Sommerfeld/NewRad boundaries); [`linear`] is Maxwell plus
//!   linearised gravity, the linear partner of a run.
//! - **Matter:** [`matter::Matter`], with [`matter::Maxwell`] built in. Your own matter
//!   (a scalar field, a fluid) implements the trait; on the GPU it also supplies CUDA
//!   device functions (`numerical_relativity_gpu::GpuMatter`).
//! - **Running:** [`simulation::Simulation`] advances an [`simulation::Evolver`] (CPU here,
//!   GPU in `numerical-relativity-gpu`) with [`simulation::Observer`]s and checkpoints.
//! - **Measuring:** Ψ₄ on spheres and radiated energy and angular momentum ([`psi4`],
//!   [`sphere`]); ADM mass and angular momentum, Komar angular momentum and quasi-local
//!   storage, and the Hamiltonian and momentum constraints (methods of [`z4c_grid::Z4cGrid`]).
//! - **Initial data:** [`initial_data`]: the conformal constraint solve for given
//!   electromagnetic fields.
//!
//! Units: G = c = 1 (Gaussian electromagnetic units).
//!
//! ## Names, and their Einstein Toolkit counterparts
//!
//! | Here | Meaning | Einstein Toolkit (McLachlan `ML_BSSN`/`ML_CCZ4`, `ADMBase`, `TmunuBase`) |
//! |---|---|---|
//! | χ (`Z_CHI`) | conformal factor (det γ)^(−1/3) | `phi` (a different function of det γ) |
//! | γ̃_ij (`Z_GT`) | conformal metric | `gt11 … gt33` |
//! | K̂ (`Z_KHAT`) | K − 2Θ | `trK` |
//! | Ã_ij (`Z_AT`) | trace-free conformal extrinsic curvature | `At11 … At33` |
//! | Θ (`Z_THETA`) | Z4 constraint variable | `Theta` (ML_CCZ4) |
//! | Γ̃^i (`Z_GAM`) | conformal connection | `Xt1 Xt2 Xt3` |
//! | α (`Z_ALPHA`), β^i (`Z_BETA`) | lapse, shift | `alp`, `betax …` (ADMBase); `alpha`, `beta1 …` (ML) |
//! | γ_ij, K_ij (derived) | physical metric, extrinsic curvature | `gxx … gzz`, `kxx … kzz` (ADMBase) |
//! | [`matter::StressEnergy`] | ρ, S_i, S_ij, S | `eTtt eTtx … eTzz` (TmunuBase, the 4-tensor) |
//! | [`z4c_grid::ConstraintReport`] | Hamiltonian, momentum constraints | `H`, `M1 M2 M3` |
//!
//! What it does not do yet: black holes, mesh refinement, several GPUs. See
//! <https://numericalsolution.com> for the roadmap.


pub mod boundary;
pub mod flux;
/// Relativistic perfect fluid, 1D special relativity (work in progress for 0.3; feature `unstable-fluids`).
#[cfg(feature = "unstable-fluids")]
pub mod fluid;
/// Relativistic perfect fluid on a curved slice, coupled to Z4c; TOV stars (work in progress for 0.3;
/// feature `unstable-fluids`).
#[cfg(feature = "unstable-fluids")]
pub mod fluid3d;
pub mod horizon;
pub mod initial_data;
pub mod linear;
pub mod matter;
pub mod output;
pub mod maxwell;
pub mod poisson;
pub mod psi4;
pub mod punctures;
pub mod radiation;
pub mod refinement;
pub mod runfile;
pub mod runner;
pub mod simulation;
pub mod sphere;
pub mod testbeds;
pub mod z4c;
pub mod z4c_grid;
