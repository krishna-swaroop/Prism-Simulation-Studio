//! `ac-pdn`: impedance of a board's power network from the field between its
//! planes.
//!
//! Every pair of planes that face each other is a cavity: one potential per
//! plane on second-order elements, a background mesh the copper cuts exactly.
//! Barrels and ports join the planes at their circles. One sparse direct
//! solve per frequency.
//!
//! - [`kernel`]: the mesh, exact copper regions, integrals over cut elements,
//!   small cuts tied to their neighbours.
//! - [`material`], [`policy`]: a gap's weights; every constant.
//! - [`aperture`]: what a hole does that is narrow against the plane spacing.
//! - [`assembly`]: the planes' system, edges, barrels, coupling through thin
//!   planes, port vectors.
//! - [`board`]: planes, barrels and ports of a rail from the design bundle.
//! - [`padpath`]: from the pads to the first plane.
//! - [`steady`], [`flux`], [`slow`]: the copper as a circuit, for direct
//!   current and the frequencies above it.
//! - [`solve`]: the sweep; [`rail`]: one rail end to end.

#![allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::type_complexity,
    reason = "numerical kernels written close to the mathematics"
)]

pub mod aperture;
pub mod assembly;
pub mod board;
pub mod flux;
pub mod kernel;
pub mod material;
pub mod padpath;
pub mod pads;
pub mod perforation;
pub mod policy;
pub mod rail;
pub mod sheet;
pub mod slow;
pub mod solve;
pub mod steady;
pub mod terms;
