//! Part models for the PDN products: the impedance of a
//! capacitor, bead or regulator over frequency, built from the setup's
//! `AcDeviceModel` and the bytes of its files. Knows nothing of boards: the
//! analysis attaches these impedances to an extracted port matrix.
//!
//! - [`table`]: Touchstone samples, mounted shunt-through or series-through.
//! - [`spice`]: a two-terminal R/L/C subcircuit.
//! - [`vrm`]: the regulator tiers 1–5.
//! - [`buck`]: a step-down converter from its power stage and control loop.
//! - [`derate`]: capacitance against DC bias and temperature, from tables.
//! - [`model`]: one part's model of any kind, its id and its impedance.

pub mod buck;
pub mod derate;
pub mod model;
pub mod spice;
pub mod table;
pub mod vrm;

pub use model::{Conditions, Files, Model, Part, PartScale};
pub use sim_numerics::Complex64;
