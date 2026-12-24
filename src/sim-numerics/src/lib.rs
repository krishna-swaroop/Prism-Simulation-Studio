//! Numerics shared by the simulation engines:
//!
//! - [`sparse`]: complex symmetric sparse matrices, their factorisation and
//!   block solves.
//! - [`dense`] and [`matrix`]: small dense solves.
//! - [`network`] and [`touchstone`]: S, Y and Z data and the Touchstone
//!   reader.
//! - [`vfit`]: rational fitting (vector fitting) and passivity.

pub mod dense;
pub mod matrix;
pub mod network;
pub mod sparse;
pub mod touchstone;
pub mod vfit;

pub use num_complex::Complex64;
