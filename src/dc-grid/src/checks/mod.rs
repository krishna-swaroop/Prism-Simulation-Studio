//! Questions answered from a finished DC grid solve.
//!
//! Every module is a pure function of a [`crate::engine::Run`] and, where
//! ids are needed, its [`sim_contracts::SimSetup`]. Nothing is solved or
//! meshed again. Limits are always the caller's; what has no limit is
//! [`verdict::Verdict::Unjudged`].
//!
//! The answers are only as good as the solve: show
//! [`crate::engine::Run::warnings`] (converters that did not settle,
//! dropped copper) next to them.

pub mod budget;
mod circuit;
pub mod fixes;
pub mod hotspots;
pub mod limits;
pub mod verdict;
pub mod vias;
