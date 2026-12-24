//! Nanometre to SI metre conversion, done once on load (sim-adr-0009).
//!
//! The frame does not change: X points right and Y points down, as in
//! KiCad. Nothing here flips Y. Z is not stored; [`body_slice_depths_m`]
//! derives it from the ordered slice thicknesses.

use crate::GeometryError;
use crate::model::{NmBounds, SliceRole, Stack};

/// Metres per nanometre.
const METRES_PER_NM: f64 = 1e-9;

/// A nanometre length in metres.
#[must_use]
pub fn nm_to_m(nm: impl Into<i64>) -> f64 {
    // i64 to f64 is exact for every 32-bit board coordinate and for any
    // length below 2^53 nm (about 9000 km).
    (nm.into() as f64) * METRES_PER_NM
}

/// Board-frame bounds in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundsM {
    /// Smallest X.
    pub min_x_m: f64,
    /// Smallest Y.
    pub min_y_m: f64,
    /// Largest X.
    pub max_x_m: f64,
    /// Largest Y.
    pub max_y_m: f64,
}

/// Bounds in metres.
#[must_use]
pub fn bounds_m(bounds: &NmBounds) -> BoundsM {
    BoundsM {
        min_x_m: nm_to_m(*bounds.min_x_nm),
        min_y_m: nm_to_m(*bounds.min_y_nm),
        max_x_m: nm_to_m(*bounds.max_x_nm),
        max_y_m: nm_to_m(*bounds.max_y_nm),
    }
}

/// Depth range of one body slice, measured down from the top surface of
/// the board body (the top of the first conductor or dielectric slice).
#[derive(Clone, Debug, PartialEq)]
pub struct SliceDepth {
    /// Slice key.
    pub key: String,
    /// Depth of the slice's top face, metres.
    pub top_depth_m: f64,
    /// Depth of the slice's bottom face, metres.
    pub bottom_depth_m: f64,
}

/// Depths of the conductor and dielectric slices, in stack order. Mask,
/// paste, silkscreen, and flex-only roles sit on or beside the body and
/// are not included. Fails when a body slice has no thickness, because a
/// missing thickness is never guessed.
pub fn body_slice_depths_m(stack: &Stack) -> Result<Vec<SliceDepth>, GeometryError> {
    let mut slices: Vec<_> = stack
        .slices
        .iter()
        .filter(|slice| matches!(slice.role, SliceRole::Conductor | SliceRole::Dielectric))
        .collect();
    slices.sort_by_key(|slice| slice.order);
    let mut depth_nm: i64 = 0;
    let mut depths = Vec::with_capacity(slices.len());
    for slice in slices {
        let thickness = slice
            .thickness_nm
            .as_ref()
            .ok_or_else(|| GeometryError::UnknownThickness(slice.key.clone()))?;
        let top = depth_nm;
        depth_nm = depth_nm.saturating_add(**thickness);
        depths.push(SliceDepth {
            key: slice.key.clone(),
            top_depth_m: nm_to_m(top),
            bottom_depth_m: nm_to_m(depth_nm),
        });
    }
    Ok(depths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Nm;

    #[test]
    fn converts_without_flipping() {
        assert!((nm_to_m(1_000_000) - 1e-3).abs() < 1e-18);
        assert_eq!(nm_to_m(-5), -5e-9);
        let bounds = bounds_m(&NmBounds {
            min_x_nm: Nm(-1),
            min_y_nm: Nm(-2),
            max_x_nm: Nm(3),
            max_y_nm: Nm(4),
        });
        assert_eq!(bounds.max_y_m, 4e-9);
    }
}
