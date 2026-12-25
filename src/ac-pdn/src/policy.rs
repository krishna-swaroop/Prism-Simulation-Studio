//! Every constant of the model, with where it comes from.

pub use pi_board::policy::{COPPER_SIGMA, EPS0, MU0, PLATING_M};

/// Copper of one net on a slice is a plane from this extent (m): the smallest
/// zone fill that carries a cavity. Smaller copper belongs to the pad path.
pub const MIN_PLANE_SIZE: f64 = 3.048e-3;
/// Voids narrower than this (m) are filled.
pub const MIN_HOLE: f64 = 0.2e-3;
/// Posts of one gap closer than this many sizes get a finer mesh between them.
pub const CLOSE_FACTOR: f64 = 3.0;
/// Elements across the clear distance of a close pair.
pub const CLOSE_ELEMENTS: f64 = 3.0;
/// Plane thickness where the stack-up states none (m).
pub const COPPER_THICKNESS: f64 = 35e-6;
/// Growth of the mesh size with distance from a size source.
pub const GRADING: f64 = 0.35;
/// The largest clearance closed round a port barrel (m).
pub const CLOSE_MAX: f64 = 1.5e-3;
