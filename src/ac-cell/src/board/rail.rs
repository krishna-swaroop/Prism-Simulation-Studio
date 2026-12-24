//! What a run asks of a board and what it gets: the rails and their
//! reference net ([`RailNets`]), the named ports ([`PortGroup`]) and the
//! model of their copper ([`RailModel`]). Several rails share one model.
//! Plating thickness comes from the bundle, else
//! it is 25 µm (the DC engine's default).

use super::shape::Conductor;
use super::{Gap, Stitch};
use std::collections::BTreeMap;

pub(crate) const NM: f64 = 1e-9;
pub use crate::policy::PLATING_M;

/// The analysed copper, its barrels and its ports.
pub struct RailModel {
    /// `(slice, net)` of each conductor, top first.
    pub layers: Vec<(String, String)>,
    pub conductors: Vec<Conductor>,
    pub gaps: Vec<Gap>,
    /// Every pin's pad, one record per pad and slice ([`super::pins`]).
    pub pins: Vec<super::pins::PinPad>,
    /// Every drilled padstack slot on an analysed layer, with its finished
    /// drill ([`super::pins::drills`]).
    pub drills: Vec<super::pins::Drill>,
    pub stitches: Vec<Stitch>,
    /// Each port's pads.
    pub pad_ports: Vec<super::padports::PadPort>,
    /// How many barrels state no plating and take [`PLATING_M`].
    pub plating_assumed: usize,
}

/// Barrel data per hole: finished radius and plating (m).
pub(crate) type Holes = BTreeMap<u32, (f64, Option<f64>)>;

/// One named port: the pads it takes in.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PortGroup {
    pub name: String,
    pub pads: PadSet,
}

/// The pads of a [`PortGroup`] (their copper on the rail net).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum PadSet {
    /// These pads, as `REFDES.PAD`.
    Pads(Vec<String>),
    /// Every pad of this component.
    Component(String),
}

impl PadSet {
    pub(crate) fn has(&self, pad: &str) -> bool {
        match self {
            Self::Pads(ps) => ps.iter().any(|p| p == pad),
            Self::Component(r) => pad.split('.').next() == Some(r.as_str()),
        }
    }
}

/// The nets a rail model analyses.
#[derive(Clone, Copy, Debug)]
pub struct RailNets<'a> {
    /// Rails with ports; several give the multiport over all of them, so the
    /// coupling through the shared reference is in the result.
    pub rails: &'a [String],
    pub reference: &'a str,
}
