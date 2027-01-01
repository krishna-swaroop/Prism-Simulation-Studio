//! The planes as closed sheets with the field of everything that is missing.
//!
//! Every copper layer of a rail is taken as closed, from the top one to the
//! bottom one and past the board's outline. Between two of them is a cavity
//! with one voltage `V`. Wherever a layer has no copper of the rail or its
//! reference (a hole, a slot, the split between two nets, the outside of the
//! board, an outer layer beside its pours) it has a tangential field `E`
//! instead, which is zero on copper. Then
//!
//! - in each cavity `∇V = E_upper − E_lower − Z_ser J`;
//! - the flux through the missing copper is the curl of `E`, and its field on
//!   both sides, less the part that is even over a cavity's height and so in
//!   `V` already, has a closed form ([`field`]).
//!
//! One mesh serves all layers and follows every copper edge ([`plan`]), with
//! `V` linear and `E` the lowest edge elements on it: a gradient that `E`
//! takes from `V` costs nothing, so pieces of copper at different voltages, a
//! part across the gap between two pours or a pad inside a hole need no
//! terms of their own.

mod dense;
pub mod field;
pub mod layers;
pub mod plan;
pub mod reduced;
mod rim;
pub mod system;
