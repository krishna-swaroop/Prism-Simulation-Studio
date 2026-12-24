//! What a power rail does over frequency and in time, answered from one
//! stored port matrix: the copper is solved once, by the impedance engine,
//! with a port at every part and load.
//!
//! - [`parts`]: capacitors, beads and regulators as impedances.
//! - [`impedance`]: parts attached to the matrix, targets, margins, causes.
//! - [`decoupling`]: what each capacitor is worth and the cheapest set.
//! - [`transient`]: droop for load steps, the worst pattern, ripple.

pub mod decoupling;
pub mod impedance;
pub mod parts;
pub mod transient;
