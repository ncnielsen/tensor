//! # numerical-relativity-tensor
//!
//! Tensor algebra and curvature for general relativity: tensors of any rank, metric
//! inverse, Christoffel symbols, Riemann, Ricci and Einstein tensors, covariant
//! derivatives. Metric derivatives come from analytic expressions, 4th-order finite
//! differences ([`deriv::jacobian_fd4`], stable Rust), or Enzyme automatic
//! differentiation with the `autodiff` feature (nightly Rust with Enzyme).
#![cfg_attr(feature = "autodiff", feature(autodiff))]
#![allow(unused_features)]

pub mod tensor;
pub mod ops;
pub mod metric;
pub mod deriv;
pub mod christoffel;
pub mod covariant;
pub mod curvature;
