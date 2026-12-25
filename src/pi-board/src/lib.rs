//! From the design bundle to the board model the impedance engines solve:
//! planes and gaps with their materials, pads and pins, barrels, tracks and
//! ports.

pub mod copper;
pub mod curve;
pub mod distant;
pub mod fillers;
pub mod layers;
pub mod material;
pub mod outline;
pub mod padports;
pub mod pieces;
pub mod pins;
pub mod policy;
pub mod rail;
pub mod shape;
pub mod sheets;
pub mod source;

use crate::material::Stack;
use curve::Pt;

/// A pair of conductors (stack indices, top first) that face each other
/// where nothing of the analysis lies between, and the material between
/// their facing surfaces.
#[derive(Clone, Debug)]
pub struct Gap {
    pub upper: usize,
    pub lower: usize,
    pub stack: Stack,
}

/// One barrel section: a conductor of radius `r` (m) at `centre` (m) that
/// joins the conductors `upper` and `lower` over `length` (m).
#[derive(Clone, Copy, Debug)]
pub struct Stitch {
    pub upper: usize,
    pub lower: usize,
    pub centre: Pt,
    pub r: f64,
    pub length: f64,
    /// Whether the via is plane-connected (a pour of its net touches the
    /// barrel) at this section's shallower and deeper end; the
    /// multiport blocks are cut there.
    pub planes: [bool; 2],
}
