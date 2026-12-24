//! Decoupling capacitor selection on a stored port matrix: which parts do
//! nothing, the best next single move, and the cheapest part set that meets
//! every load's impedance target with the cost/margin trade-off.
//!
//! The board is solved once with a port on every site ([`problem`]). Parts
//! are attached to that matrix ([`loaded`]), each load is judged against its
//! target ([`score`]), placed parts are ranked ([`rank`]), a user's own
//! changes are tried ([`moves`]), and part sets are searched ([`optimise`]).
//!
//! This is a pure library: no I/O, no board model, no worker code.

pub mod loaded;
pub mod moves;
pub mod optimise;
pub mod problem;
pub mod rank;
pub mod score;

pub use sim_numerics::Complex64;
