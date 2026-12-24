//! Quasi-static loop-inductance and AC current-sharing engine,
//! partial element equivalent circuit method.
//!
//! - [`kernel`]: self and mutual partial inductance of the elements (bars,
//!   zero-thickness sheet cells, filaments, via barrels), sim-adr-0021.
//! - [`network`]: branches, their partial inductances and the loop basis.
//! - [`dcmesh`]: the network of a `dc-grid` cut-cell mesh of a board.
//! - [`multiport`]: a network whose circuit closes only through its ports,
//!   with the skin effect of its sheets, solved once per frequency.
//! - [`hotloop`]: a converter's commutation loop from pads and nets.
//! - [`region`]: the copper around a loop, cropped and meshed to a budget.
//! - [`stage`]: a power stage on that copper: switches driven, capacitors
//!   and candidate vias as terminations, so questions about parts are
//!   answered from one solve (sim-adr-0025).
//! - [`trace`]: current density on the copper and the loop's path.

pub mod dcmesh;
pub mod hotloop;
pub mod kernel;
pub mod multiport;
pub mod network;
pub mod region;
pub mod stage;
pub mod trace;

pub use kernel::{
    Axis, Bar, Barrel, Element, Evaluation, FAR_TARGET, KernelError, MU0, Method, Q_FAR, evaluate,
    evaluate_exact, evaluate_far_field,
};
