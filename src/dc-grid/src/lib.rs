//! `dc-grid`: DC IR drop on a budget-driven rectilinear cut-cell grid.
//!
//! Pipeline: [`board_model::planes`] builds per-(slice, net)
//! copper from the analytic materialization; [`mesh`] cuts it on one
//! shared background grid sized
//! by [`grid`] and [`budget`]; [`material`] resolves each slice's
//! coefficient; [`network`] and [`circuit`] stamp and solve the nodal
//! system through a [`solve`] backend; [`post`] derives fields; [`report`]
//! and [`vtu`] write results; [`checks`] judges them.

pub mod adapt;
pub mod budget;
pub mod cache;
pub mod checks;
pub mod circuit;
pub mod cover;
pub mod cutcell;
pub mod engine;
pub mod error;
pub mod grid;
pub mod locate;
pub mod material;
pub mod mesh;
pub mod network;
pub mod ports;
pub mod post;
pub mod rails;
pub mod raster;
pub mod refine;
pub mod regulate;
pub mod report;
pub mod settings;
pub mod solve;
pub mod sources;
pub mod vias;
pub mod vtu;

// The synthetic boards the integration tests use, under the crate's outside name.
#[cfg(test)]
extern crate self as dc_grid;
#[cfg(test)]
#[path = "../tests/support/cases.rs"]
#[allow(dead_code, reason = "the unit tests use one case")]
mod cases;
