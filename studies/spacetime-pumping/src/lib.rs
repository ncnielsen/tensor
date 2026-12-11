//! # numerical-relativity-pump
//!
//! The light-pump experiments ("can spacetime be pumped?") built on the public API of
//! `numerical-relativity`: light-pulse trains ([`pump`]), the nonlinear and linear runners
//! on `Simulation` ([`phase_c`]), run files and results ([`phase_d`], [`runfile`]). The
//! program `nr-run` (its own crate) reads TOML run files and runs them.

/// The git commit this crate was built from (`-modified` with uncommitted changes), or "unknown".
pub const GIT_COMMIT: &str = match option_env!("NR_GIT_COMMIT") { Some(c) => c, None => "unknown" };

pub mod phase_b;
pub mod phase_c;
pub mod phase_d;
pub mod runfile;
pub mod pump;
pub mod spectral;
