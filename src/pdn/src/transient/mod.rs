//! Voltage in time from port impedances.
//!
//! The impedance engine gives `Z(f)` at every load. This library fits it
//! with a rational function and answers in closed form. Only a
//! converter at its limits is marched in time:
//!
//! - [`model`]: the fit of all entries on common poles, what it assumed
//!   below the first sample, and its passivity.
//! - [`edge`]: the smooth edges the loads' jumps reach the board through.
//! - [`response`]: the drop for a given piecewise-linear load current.
//! - [`converter`]: what step-down converters deliver when a response asks
//!   more of them than their switches can give.
//! - [`worst`]: the largest drop any allowed current can cause, that
//!   current, and which resonance is to blame.
//! - [`ripple`]: the current each capacitor carries under a periodic load.

pub mod converter;
pub mod edge;
pub mod model;
mod modes;
pub mod response;
pub mod ripple;
pub mod worst;

pub use sim_numerics::Complex64;
