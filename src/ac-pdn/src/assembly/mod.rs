//! Multilayer assembly: gap pieces and constraints, plane-edge and transfer terms, ports and barrels.

pub mod blocks;
pub mod constraint;
pub mod core;
pub mod edges;
pub mod holes;
pub mod ports;
pub mod rims;
pub mod slots;
pub mod transfer;
pub mod via;

pub use blocks::*;
pub use constraint::*;
pub use core::*;
pub use ports::*;
