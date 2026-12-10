#![cfg_attr(feature = "autodiff", feature(autodiff))]
#![allow(unused_features)]

pub mod tensor;
pub mod ops;
pub mod metric;
pub mod deriv;
pub mod christoffel;
pub mod covariant;
pub mod curvature;
