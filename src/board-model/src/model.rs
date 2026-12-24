//! The engine's board model: copper planes per (conductor slice, net), the
//! pads and via lands on them, and plated barrels between slices. It is
//! built from a bundle by [`crate::planes`] or directly by tests.

use crate::poly::{Rect, Region};

/// What a contact region belongs to.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ContactKind {
    /// A component pad, keyed `REFDES.PAD`.
    Pad(String),
    /// The land of a plated hole on one slice, by hole operation index.
    Via(u32),
}

/// A pad or via land on one plane, nanometres.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Contact {
    pub kind: ContactKind,
    pub region: Region,
    pub bounds: Rect,
}

/// One copper operation's lowered shape, for labelling fragments.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OperationShape {
    pub index: u32,
    pub region: Region,
    pub bounds: Rect,
    /// The plated hole this operation belongs to: it shares the hole's
    /// `source_uid` (a via's land, a through-hole pad's copper).
    #[serde(default)]
    pub hole: Option<u32>,
    /// The operation is a zone fill.
    #[serde(default)]
    pub zone_fill: bool,
}

/// The copper of one net on one conductor slice, nanometres.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Plane {
    pub slice_key: String,
    pub net_key: String,
    pub copper: Region,
    pub bounds: Rect,
    pub contacts: Vec<Contact>,
    pub operations: Vec<OperationShape>,
}

/// What a plated hole belongs to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HoleSource {
    #[default]
    Via,
    /// The hole of a plated through-hole pad.
    Pad,
}

impl HoleSource {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Via => "via",
            Self::Pad => "pad",
        }
    }
}

/// Barrel properties a via class sets; without one the run-wide plating applies.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BarrelElectrics {
    /// Via class id.
    pub class: String,
    /// Plating thickness, metres; `None` falls back to the run-wide choice.
    pub plating_m: Option<f64>,
    /// Plating resistivity with the temperature factor; `None` for the run's.
    pub plating_resistivity_ohm_m: Option<f64>,
    /// Conductive core resistivity with the temperature factor.
    pub fill_resistivity_ohm_m: Option<f64>,
}

/// A plated hole joining its lands on consecutive conductor slices.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Barrel {
    /// Hole operation index.
    pub hole: u32,
    pub net_key: String,
    /// Conductor slices the plating spans, in stack order, after any
    /// back-drill has removed plating.
    pub slices: Vec<String>,
    /// Conductor slices the drill spans, in stack order.
    pub drilled: Vec<String>,
    pub source: HoleSource,
    /// The bundle marks the hole filled.
    pub filled: bool,
    /// Set from the hole's via class.
    pub electrics: Option<BarrelElectrics>,
    /// Finished hole radius, metres.
    pub radius_m: f64,
    /// Plating thickness the bundle records, metres.
    pub plating_m: Option<f64>,
    /// A thin ring just outside the drill wall (nanometres): the copper
    /// that meets the plating, for the annular-ring contact.
    pub wall: Option<Contact>,
}

/// A conductor slice of the stack.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ConductorSlice {
    pub key: String,
    /// Stack thickness, metres; `None` when the stackup does not give it.
    pub thickness_m: Option<f64>,
    /// Depth of the slice's mid-plane below the top of the board body, metres.
    pub mid_depth_m: f64,
}

/// Everything the engines need from the board.
#[derive(Clone, Debug, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct BoardModel {
    pub conductors: Vec<ConductorSlice>,
    pub planes: Vec<Plane>,
    pub barrels: Vec<Barrel>,
}

impl BoardModel {
    #[must_use]
    pub fn conductor(&self, key: &str) -> Option<&ConductorSlice> {
        self.conductors.iter().find(|slice| slice.key == key)
    }
}
