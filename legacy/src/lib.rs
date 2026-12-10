//! The earlier ADM evolution (`adm`, `grid`), the Newton solver and the Enzyme residuals.
//! Not used by the production code; kept as a cross-check (test `z4c_agrees_with_adm`)
//! and for the benchmark. Needs nightly Rust with Enzyme:
//! `RUSTFLAGS="-Zautodiff=Enable" cargo +nightly test -p legacy`.
#![feature(autodiff)]
#![allow(unused_features)]

pub mod adm;
pub mod grid;
pub mod newton;
pub mod residual;
