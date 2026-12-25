//! What a run reads of the board, from an open bundle.

use super::pins::Footprints;
use board_model::model::ConductorSlice;
use prism_bundle::EngineBundle;
use prism_geometry::Geometry;

/// What a run reads of the board, once.
pub struct Board<'a> {
    pub geometry: Geometry<'a>,
    /// The conductor slices, top first.
    pub stack: Vec<ConductorSlice>,
    /// The parts' pads, when the bundle carries them.
    pub pads: Option<Footprints>,
}

impl<'a> Board<'a> {
    /// # Errors
    /// A bundle without readable geometry, or a stack without depths.
    pub fn of(bundle: &'a EngineBundle<'_>) -> Result<Self, String> {
        let geometry = bundle.geometry().map_err(|e| e.to_string())?;
        let stack = board_model::stack::conductors(&geometry).map_err(|e| e.to_string())?;
        let pads = super::pins::footprints(&geometry);
        Ok(Self {
            geometry,
            stack,
            pads,
        })
    }
}
