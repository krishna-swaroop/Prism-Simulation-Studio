//! Constants of the board model.

/// Vacuum permeability, H/m.
pub const MU0: f64 = 4e-7 * std::f64::consts::PI;
/// Vacuum permittivity, F/m.
pub const EPS0: f64 = 8.854_187_812_8e-12;
/// Copper conductivity (assumed; the DC engine's default).
pub use prism_geometry::gaps::DEFAULT_COPPER_CONDUCTIVITY_S_PER_M as COPPER_SIGMA;
/// Barrel plating when the bundle records none, m (assumed; the DC engine's
/// default).
pub const PLATING_M: f64 = 25e-6;
