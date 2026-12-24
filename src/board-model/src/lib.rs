//! `board-model`: the board geometry every engine shares, derived from the
//! analytic materialization inside a `.prism` bundle.
//!
//! [`lower`] turns analytic shapes into polygons; [`poly`] holds the
//! polygon booleans; [`stack`] reads the conductor slices; [`planes`]
//! builds the per-(slice, net) copper with its contacts and plated barrels
//! into a [`model::BoardModel`]. That is what `dc-grid` uses.
//!
//! For the engines that need the shapes as they are: [`arcs`] lowers a
//! shape to boundaries of tagged line and arc edges ([`curve`]);
//! [`classify`] sorts every operation into its geometry class; [`fill`]
//! resolves zone fills into regions with explicit holes.

pub mod arcs;
pub mod classify;
pub mod curve;
pub mod fill;
pub mod index;
pub mod lower;
pub mod model;
pub mod planes;
pub mod poly;
pub mod stack;

/// Nanometres per metre: bundle coordinates are integer nanometres.
pub const NM_PER_M: f64 = 1e9;
