//! `board-thermal`: board and part temperatures, steady and over time, on a
//! layered finite volume.
//!
//! [`engine`] runs a `thermal` analysis of a setup: heat from the power
//! tree ([`parts`]), slice [`materials`], the board's [`environment`] and [`mounts`], a
//! [`model`] refined until its temperatures settle, the DC coupling
//! ([`electro`]), the phases of an analysis [`over_time`], and the result's
//! [`report`], [`findings`] and [`fields`].
//!
//! Under it:
//!
//! - [`stack`] reads the stack rows: every conductor and dielectric slice,
//!   and solder mask where the stack gives it a thickness.
//! - [`board`] gathers what the mesh needs from the bundle's geometry: the
//!   board outline with its cut-outs and the copper of every net per
//!   conductor row, through `board-model`.
//! - [`mesh`] builds one quadtree over the whole outline with the DC
//!   engine's lattice, refinement tree and background cut, and computes per
//!   cell and conductor row the copper area fraction `f` and per cell side
//!   the face coverage `e`.
//! - [`rules`] holds the local conductance formulas that read
//!   those coverages; [`assemble`] makes them a system.

pub mod adaptive;
pub mod assemble;
pub mod board;
pub mod boundary;
pub mod components;
pub mod dcmap;
pub mod direct;
pub mod electro;
pub mod engine;
pub mod environment;
pub mod error;
pub mod fields;
pub mod findings;
pub mod heating;
pub mod leaves;
pub mod materials;
pub mod mesh;
pub mod model;
pub mod mounts;
pub mod network;
pub mod over_time;
pub mod parts;
pub mod record;
pub mod report;
pub mod rules;
pub mod settings;
pub mod stack;
pub mod steady;
pub mod transient;

pub use error::ThermalError;
