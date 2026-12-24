//! The form records of a cell's metal per net and region.

use super::*;

/// The form record of one net's metal in one region of a cell: the net's
/// whole metal in the region as one piece, however many contours it has.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Form {
    /// Signed area, holes subtracted, capped at the region's area (nm²).
    pub area: f64,
    /// Extents of the non-hole contours along x and y (nm).
    pub size: [f64; 2],
    /// Non-hole contours, with no area test of its own (spikes and tiny
    /// pieces count).
    pub contours: usize,
    /// Per side (`+x, +y, −x, −y`): a stored vertex of a non-hole contour
    /// lies on or beyond the region's integer bound there.
    pub touch: [bool; 4],
}

impl Form {
    /// Whether the metal reaches all four sides of its region.
    #[must_use]
    pub fn all_sides(&self) -> bool {
        self.touch.iter().all(|&t| t)
    }
}

/// One box coordinate (nm) in whole nanometres: truncated toward zero. A
/// value within 1e-6 nm of a whole number is taken as that number, so the
/// float noise of the grid arithmetic does not move a line by 1 nm.
pub(super) fn trunc_nm(v: f64) -> f64 {
    let n = v.round();
    if (v - n).abs() < 1e-6 { n } else { v.trunc() }
}

/// `r` with its corners in whole nanometres, truncated toward zero: the
/// crossing box and comparison bounds for a region, exact in the booleans'
/// integer grid.
#[must_use]
pub fn int_box(r: &Rect) -> Rect {
    Rect {
        min_x: trunc_nm(r.min_x),
        min_y: trunc_nm(r.min_y),
        max_x: trunc_nm(r.max_x),
        max_y: trunc_nm(r.max_y),
    }
}

/// The form record of `region` (one net's metal crossed with a region)
/// against the integer bounds `b` of a region of area `cap` (nm²), or
/// `None` when its area is not above `floor` (the record gate, strict).
#[must_use]
pub fn form_of(region: &Region, b: &Rect, cap: f64, floor: f64) -> Option<Form> {
    let a: f64 = region.iter().map(poly::polygon_area).sum();
    if a.partial_cmp(&floor) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let mut touch = [false; 4];
    let mut ext: Option<Rect> = None;
    let mut contours = 0;
    for outer in region.iter().filter_map(|p| p.first()) {
        contours += 1;
        for p in outer {
            touch[0] |= p[0] >= b.max_x;
            touch[1] |= p[1] >= b.max_y;
            touch[2] |= p[0] <= b.min_x;
            touch[3] |= p[1] <= b.min_y;
            let q = Rect {
                min_x: p[0],
                min_y: p[1],
                max_x: p[0],
                max_y: p[1],
            };
            ext = Some(ext.map_or(q, |e| e.union(&q)));
        }
    }
    let e = ext?;
    Some(Form {
        area: a.min(cap),
        size: [e.max_x - e.min_x, e.max_y - e.min_y],
        contours,
        touch,
    })
}
