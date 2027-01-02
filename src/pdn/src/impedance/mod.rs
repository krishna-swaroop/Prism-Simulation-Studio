//! PDN impedance analysis on a stored port matrix.
//!
//! The copper is solved once with a port at every site ([`extraction`]);
//! parts are attached to that matrix per frequency ([`attach`]), which is
//! exact for linear parts, so every part choice is a dense solve of the
//! loaded sites, not a new field solve. [`evaluate`] does it over the
//! sweep with each part's contribution and removal; [`target`] and
//! [`peaks`] judge the curves. [`extraction::Extraction::finer`] adds the
//! frequencies between the solved ones.

pub mod attach;
pub mod evaluate;
pub mod extraction;
pub mod findings;
mod finer;
pub mod modes;
pub mod peaks;
pub mod target;
pub mod tolerance;

pub use sim_numerics::Complex64;
