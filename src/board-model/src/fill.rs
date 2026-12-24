//! Zone-fill resolution.
//!
//! The materializer stores each filled polygon as one planar region whose
//! outer contour is straight segments and whose `holes` list is empty:
//! KiCad keeps fills fractured, each hole cut into the outline through a
//! zero-width bridge. Older boards also carry a round offset of half the
//! zone's minimum thickness. Resolving a fill applies its offset and
//! unions the fractured outline, so the bridges vanish and every hole
//! becomes its own contour.

use crate::lower::{self, LowerError};
use crate::poly::{self, Region};
use prism_geometry::model::{Affine2D, Shape2d, SurfaceOperation};

/// A zone fill as a region with explicit holes, board-frame nanometres.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ResolvedFill {
    /// Surface operation index.
    pub index: u32,
    pub slice_key: String,
    pub net_key: Option<String>,
    /// The offset that was applied, nanometres.
    pub offset_nm: Option<i32>,
    /// Polygons (outer ring first, then holes), interiors disjoint.
    pub region: Region,
}

/// The fill `shape` placed by `affine`, its fractured outline unioned into
/// polygons with holes, then offset by `offset_nm` (grown when positive,
/// eroded when negative, round corners). Arcs and offsets are within
/// `tolerance` nanometres.
pub fn resolve(
    shape: &Shape2d,
    affine: &Affine2D,
    offset_nm: Option<i32>,
    tolerance: f64,
) -> Result<Region, LowerError> {
    let region = lower::lower(shape, affine, tolerance)?;
    Ok(match offset_nm {
        Some(offset) => poly::offset(&region, f64::from(offset), tolerance)?,
        None => region,
    })
}

/// [`resolve`] for a zone-fill surface operation.
pub fn resolve_surface(
    surface: &SurfaceOperation,
    tolerance: f64,
) -> Result<ResolvedFill, LowerError> {
    let offset_nm = surface.offset_nm.as_ref().map(|o| o.0);
    Ok(ResolvedFill {
        index: surface.index,
        slice_key: surface.slice_key.clone(),
        net_key: surface.net_key.clone(),
        offset_nm,
        region: resolve(&surface.shape, &surface.affine, offset_nm, tolerance)?,
    })
}
