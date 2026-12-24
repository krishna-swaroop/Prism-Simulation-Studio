//! Stack access: the conductor slices of the materialization's stack, in
//! stack order, with thickness and mid-plane depth.

use crate::NM_PER_M;
use crate::model::ConductorSlice;
use crate::planes::PlaneError;
use prism_geometry::Geometry;
use prism_geometry::model::SliceRole;

/// Conductor slices in stack order, with thickness and mid-plane depth.
pub fn conductors(geometry: &Geometry<'_>) -> Result<Vec<ConductorSlice>, PlaneError> {
    let depths = prism_geometry::units::body_slice_depths_m(geometry.stack())
        .map_err(|error| PlaneError::Geometry(error.to_string()));
    let mut slices: Vec<_> = geometry
        .stack()
        .slices
        .iter()
        .filter(|s| s.role == SliceRole::Conductor)
        .collect();
    slices.sort_by_key(|s| s.order);
    let depths = depths.ok();
    Ok(slices
        .into_iter()
        .map(|slice| {
            let depth = depths
                .as_ref()
                .and_then(|d| d.iter().find(|d| d.key == slice.key))
                .map_or(0.0, |d| (d.top_depth_m + d.bottom_depth_m) / 2.0);
            ConductorSlice {
                key: slice.key.clone(),
                thickness_m: slice.thickness_nm.as_ref().map(|t| t.0 as f64 / NM_PER_M),
                mid_depth_m: depth,
            }
        })
        .collect())
}

/// Conductor slice keys from `start` to `end` inclusive, in stack order;
/// empty when either key is not a conductor slice.
#[must_use]
pub fn span(conductors: &[ConductorSlice], start: &str, end: &str) -> Vec<String> {
    let position = |key: &str| conductors.iter().position(|c| c.key == key);
    match (position(start), position(end)) {
        (Some(a), Some(b)) => conductors[a.min(b)..=a.max(b)]
            .iter()
            .map(|c| c.key.clone())
            .collect(),
        _ => Vec::new(),
    }
}
