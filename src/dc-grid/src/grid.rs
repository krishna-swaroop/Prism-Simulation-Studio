//! The shared rectilinear background grid: pitch from the cell budget, the
//! grid descriptor, and each plane's aligned window on it.
//!
//! Lengths are metres. Integer conversions use truncation toward zero, as
//! the mesh rules specify; `as i64` on an `f64` truncates (and saturates).

/// Nominal minimum pitch at accuracy levels 0 and 1, metres.
pub const BASE_MIN_PITCH_M: f64 = 25.4e-6;

/// Which branch chose the pitch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PitchRule {
    NominalMinimum,
    Budget,
}

impl PitchRule {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NominalMinimum => "nominal-minimum",
            Self::Budget => "budget",
        }
    }
}

/// The chosen pitch and how it was chosen.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Pitch {
    pub target_m: f64,
    pub min_m: f64,
    pub pitch_m: f64,
    pub rule: PitchRule,
}

/// `25.4e-6 * 2^(-max(level - 1, 0))` metres.
#[must_use]
pub fn nominal_min_pitch_m(accuracy_level: i32) -> f64 {
    BASE_MIN_PITCH_M * 2f64.powi(-(accuracy_level - 1).max(0))
}

/// Pitch for `budget` cells over `bbox_area_m2`, the summed bounding-box
/// area of the selected planes.
#[must_use]
pub fn choose_pitch(bbox_area_m2: f64, budget: u64, accuracy_level: i32) -> Pitch {
    let target_m = (bbox_area_m2 / budget as f64).sqrt();
    let min_m = nominal_min_pitch_m(accuracy_level);
    let mut pitch_m = target_m.max(min_m);
    let estimate = (bbox_area_m2 / (pitch_m * pitch_m)).round();
    if estimate > budget as f64 {
        pitch_m = target_m;
    }
    let rule = if pitch_m == target_m {
        PitchRule::Budget
    } else {
        PitchRule::NominalMinimum
    };
    Pitch {
        target_m,
        min_m,
        pitch_m,
        rule,
    }
}

/// The shared grid: cell (ix, iy) covers
/// `[origin_x + ix*dx, origin_x + (ix+1)*dx) x [origin_y + iy*dy, ...)`.
/// Indices outside `0..nx` and `0..ny` are valid cells of the same lattice.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Descriptor {
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub dx_m: f64,
    pub dy_m: f64,
    pub nx: u64,
    pub ny: u64,
}

/// Cells along an extent: `max(1, trunc(extent / pitch + 0.5))`.
#[must_use]
pub fn cell_count(extent_m: f64, pitch_m: f64) -> u64 {
    let count = (extent_m / pitch_m + 0.5) as i64;
    u64::try_from(count.max(1)).unwrap_or(1)
}

/// Descriptor over the box `(min_x, min_y)`..`(min_x + width, min_y + height)`.
#[must_use]
pub fn descriptor(
    min_x_m: f64,
    min_y_m: f64,
    width_m: f64,
    height_m: f64,
    pitch_m: f64,
) -> Descriptor {
    let nx = cell_count(width_m, pitch_m);
    let ny = cell_count(height_m, pitch_m);
    Descriptor {
        origin_x_m: min_x_m,
        origin_y_m: min_y_m,
        dx_m: width_m / nx as f64,
        dy_m: height_m / ny as f64,
        nx,
        ny,
    }
}

/// A plane's block of cells on the shared grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Window {
    pub ix0: i64,
    pub iy0: i64,
    pub nx: i64,
    pub ny: i64,
}

/// One axis of [`align`]: the first cell and the cell count.
fn align_axis(min_m: f64, max_m: f64, origin_m: f64, pitch_m: f64) -> (i64, i64) {
    let start = ((min_m - origin_m) / pitch_m).floor() as i64 - 1;
    let end = ((max_m - origin_m) / pitch_m).ceil() as i64 + 1;
    (start, end - start)
}

/// A plane's window: the cells its bounds meet and one more on each side.
#[must_use]
pub fn align(grid: &Descriptor, min: [f64; 2], max: [f64; 2]) -> Window {
    let (ix0, nx) = align_axis(min[0], max[0], grid.origin_x_m, grid.dx_m);
    let (iy0, ny) = align_axis(min[1], max[1], grid.origin_y_m, grid.dy_m);
    Window { ix0, iy0, nx, ny }
}

impl Descriptor {
    /// The lattice of refinement level `level`: each base cell split into
    /// `2^level` by `2^level` cells. Halving is exact in binary, so a fine
    /// cell's sides land on exactly the coordinates of the coarse sides they
    /// share.
    #[must_use]
    pub fn at(&self, level: u8) -> Descriptor {
        let scale = f64::from(1u32 << level);
        Descriptor {
            dx_m: self.dx_m / scale,
            dy_m: self.dy_m / scale,
            nx: self.nx << level,
            ny: self.ny << level,
            ..*self
        }
    }

    /// Lower-left corner of cell (ix, iy), metres.
    #[must_use]
    pub fn cell_origin(&self, ix: i64, iy: i64) -> [f64; 2] {
        [
            self.origin_x_m + ix as f64 * self.dx_m,
            self.origin_y_m + iy as f64 * self.dy_m,
        ]
    }

    /// Centre of cell (ix, iy), metres.
    #[must_use]
    pub fn cell_centre(&self, ix: i64, iy: i64) -> [f64; 2] {
        [
            self.origin_x_m + (ix as f64 + 0.5) * self.dx_m,
            self.origin_y_m + (iy as f64 + 0.5) * self.dy_m,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nominal_minimum_halves_per_level_above_one() {
        assert_eq!(nominal_min_pitch_m(0), 25.4e-6);
        assert_eq!(nominal_min_pitch_m(1), 25.4e-6);
        assert_eq!(nominal_min_pitch_m(2), 12.7e-6);
        assert_eq!(nominal_min_pitch_m(4), 25.4e-6 / 8.0);
    }

    #[test]
    fn pitch_takes_the_coarser_of_target_and_minimum() {
        // 0.1 m^2 over 1e6 cells: target ~316 um, coarser than 25.4 um.
        let coarse = choose_pitch(0.1, 1_000_000, 1);
        assert_eq!(coarse.rule, PitchRule::Budget);
        assert!((coarse.pitch_m - (0.1f64 / 1e6).sqrt()).abs() < 1e-18);
        // 1 mm^2 over 2e6 cells: target ~0.7 um, finer than the minimum.
        let fine = choose_pitch(1e-6, 2_000_000, 1);
        assert_eq!(fine.rule, PitchRule::NominalMinimum);
        assert_eq!(fine.pitch_m, 25.4e-6);
        assert!(fine.target_m < fine.min_m);
    }

    #[test]
    fn descriptor_rounds_half_up_and_keeps_at_least_one_cell() {
        assert_eq!(cell_count(10.0, 4.0), 3); // 2.5 rounds up
        assert_eq!(cell_count(9.9, 4.0), 2); // 2.475 truncates
        assert_eq!(cell_count(0.0, 4.0), 1);
        assert_eq!(cell_count(1.0, 4.0), 1); // 0.75 -> 1
        let grid = descriptor(-0.01, 0.02, 0.03, 0.011, 0.004);
        assert_eq!((grid.nx, grid.ny), (8, 3));
        // dx and dy realise the extents exactly and differ from the pitch.
        assert!((grid.dx_m * 8.0 - 0.03).abs() < 1e-15);
        assert!((grid.dy_m * 3.0 - 0.011).abs() < 1e-15);
        assert!(grid.dx_m != grid.dy_m);
    }

    #[test]
    fn a_window_has_one_guard_cell_on_each_side() {
        assert_eq!(align_axis(0.0, 1.0, 0.0, 0.25), (-1, 6));
        assert_eq!(align_axis(-1.0, -0.4, 0.0, 0.25), (-5, 5));
        assert_eq!(align_axis(0.3, 0.45, 0.0, 0.25), (0, 3));
    }

    #[test]
    fn window_covers_the_plane_bounds_on_non_square_grids() {
        let grid = descriptor(-0.05, -0.02, 0.1, 0.03, 0.0013);
        let window = align(&grid, [-0.04, -0.015], [0.03, 0.009]);
        let lo = grid.cell_origin(window.ix0, window.iy0);
        let hi = grid.cell_origin(window.ix0 + window.nx, window.iy0 + window.ny);
        assert!(lo[0] <= -0.04 && lo[1] <= -0.015);
        assert!(hi[0] >= 0.03 && hi[1] >= 0.009);
    }
}
