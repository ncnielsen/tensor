#![cfg_attr(feature = "legacy", feature(autodiff))]
#![allow(unused_features)]

#[cfg(feature = "legacy")]
pub mod adm;
pub mod boundary;
pub mod flux;
#[cfg(feature = "legacy")]
pub mod grid;
pub mod initial_data;
pub mod linear;
pub mod maxwell;
#[cfg(feature = "legacy")]
pub mod newton;
pub mod poisson;
pub mod psi4;
pub mod radiation;
#[cfg(feature = "legacy")]
pub mod residual;
pub mod sphere;
pub mod z4c;
pub mod z4c_grid;
