//! The engine's mesh parameters, in one place: the root cell, how deep the
//! quadtree may refine and what makes a cell split, and the size of the
//! boundary-element panels. A level is 1 at a root cell and grows by one
//! per halving. Finer settings cost cells (and so unknowns and time) and
//! resolve narrow copper, pads and their offsets better. Below them, the
//! physical constants and what is assumed of a board that does not say.

/// Side of a root cell, m.
pub const ROOT_CELL: f64 = 1.5e-3;
/// Deepest level any criterion may refine to (inclusive: a cell at this
/// level may still split).
pub const MAX_LEVEL: u8 = 8;
/// Pad isolation: this many pad centres of one net in a cell refine, up to
/// [`ISOLATE_CAP`].
pub const ISOLATE_PADS: usize = 2;
pub const ISOLATE_CAP: u8 = 1;
/// Pad offset: a pad centre further than this times the pad's diameter from
/// the cell centre refines while its net fills less than
/// [`OFFSET_FILL_BELOW`] of the cell, up to [`OFFSET_CAP`].
pub const PAD_OFFSET: f64 = 0.5;
pub const OFFSET_FILL_BELOW: f64 = 0.9;
pub const OFFSET_CAP: u8 = 6;
/// Boundary-element panels are at most this times the smaller side of the
/// half-cell long.
pub const BEM_PANEL: f64 = 0.2;
/// The half-cell solve's outline strays from the copper by at most this
/// times the half-cell's smaller side ([`crate::tidy::simplify`]).
pub const BEM_OUTLINE: f64 = 0.01;
/// Boundary edges shorter than this times the smaller side are dropped.
pub const BEM_CLEANUP: f64 = 1e-5;

// ---- physics (standard) ----

/// Vacuum permeability, H/m.
pub const MU0: f64 = 4e-7 * std::f64::consts::PI;
/// Vacuum permittivity, F/m.
pub const EPS0: f64 = 8.854_187_812_8e-12;
/// Speed of light in vacuum, m/s.
pub const C0: f64 = 299_792_458.0;

// ---- copper (assumed; the DC engine's defaults) ----

pub use prism_geometry::gaps::DEFAULT_COPPER_CONDUCTIVITY_S_PER_M as COPPER_SIGMA;
/// Barrel plating when the bundle records none, m (assumed; the DC engine's
/// default).
pub const PLATING_M: f64 = 25e-6;

// ---- geometry and mesh ----

/// Copper holes below this hydraulic diameter are left out, m.
pub const MIN_HOLE: f64 = 0.2e-3;
