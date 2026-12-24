//! Per-slice rasters of a fragment field on the shared background grid
//! (the `grid` discretization of sim-adr-0018). A cell's value is the
//! area-weighted mean of its fragments on that slice; where several solved
//! planes (nets) share a cell, the plane with the most copper there wins.
//!
//! On a refined mesh the raster is drawn on the lattice of one refinement
//! level ([`display_level`]): finer fragments add into the cell that holds
//! them, coarser ones into every cell their copper reaches. A coarse fragment given a
//! [`Slope`] fills its cells with its value plus its gradient times the
//! offset from its representative point, held within the values of the
//! fragment and its neighbours, instead of one flat value.

use crate::cutcell::{Fragment, NM_PER_M};
use crate::grid::Descriptor;
use crate::mesh::Mesh;
use board_model::model::BoardModel;
use board_model::poly::{self, Polygon, Rect};
use std::collections::BTreeMap;

/// One slice's block of cells, row-major from (`ix0`, `iy0`); NaN where empty.
#[derive(Clone, Debug, PartialEq)]
pub struct SliceRaster {
    pub slice_key: String,
    pub ix0: i64,
    pub iy0: i64,
    pub nx: i64,
    pub ny: i64,
    pub values: Vec<f32>,
}

/// Raster cells a refined mesh may use across all slices: about 8 MB of
/// float32 per field.
pub const MAX_RASTER_CELLS: u64 = 2_000_000;
/// Cells along either side of one slice's raster: a common GPU texture limit.
pub const MAX_RASTER_SIDE: i64 = 8_192;

/// Per cell and plane: (sum of value * area, area).
type Sums = BTreeMap<(i64, i64), BTreeMap<u32, (f64, f64)>>;

/// The finest refinement level whose raster stays within [`MAX_RASTER_CELLS`].
#[must_use]
pub fn display_level(mesh: &Mesh) -> u8 {
    let base: u64 = mesh
        .windows
        .iter()
        .map(|w| u64::try_from(w.nx * w.ny).unwrap_or(0))
        .sum();
    let side = mesh
        .windows
        .iter()
        .map(|w| w.nx.max(w.ny))
        .max()
        .unwrap_or(0);
    let mut level = 0;
    while level < mesh.refinement.max_level()
        && base.saturating_mul(4u64.pow(u32::from(level) + 1)) <= MAX_RASTER_CELLS
        && side << (level + 1) <= MAX_RASTER_SIDE
    {
        level += 1;
    }
    level
}

fn block(mesh: &Mesh, planes: &[u32], level: u8) -> (i64, i64, i64, i64) {
    let mut lo = [i64::MAX, i64::MAX];
    let mut hi = [i64::MIN, i64::MIN];
    for &p in planes {
        let w = mesh.windows[p as usize];
        lo = [lo[0].min(w.ix0), lo[1].min(w.iy0)];
        hi = [hi[0].max(w.ix0 + w.nx), hi[1].max(w.iy0 + w.ny)];
    }
    (
        lo[0] << level,
        lo[1] << level,
        (hi[0] - lo[0]) << level,
        (hi[1] - lo[1]) << level,
    )
}

/// A linear reconstruction of a fragment field.
pub struct Slope<'a> {
    gradients: &'a [[f64; 2]],
    /// Smallest and largest value over each fragment and its neighbours.
    bounds: Vec<(f64, f64)>,
}

impl<'a> Slope<'a> {
    /// The reconstruction of `values` with per-fragment `gradients`.
    #[must_use]
    pub fn new(mesh: &Mesh, values: &[f64], gradients: &'a [[f64; 2]]) -> Self {
        let bounds = (0..mesh.fragments.len())
            .map(|i| {
                std::iter::once(i)
                    .chain(mesh.neighbours[i].iter().map(|n| n.other as usize))
                    .map(|k| values[k])
                    .filter(|v| v.is_finite())
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                        (lo.min(v), hi.max(v))
                    })
            })
            .collect();
        Self { gradients, bounds }
    }

    /// Fragment `i`'s value at `point` (metres).
    fn at(&self, mesh: &Mesh, values: &[f64], i: usize, point: [f64; 2]) -> f64 {
        let here = mesh.fragments[i].point_m;
        let g = self.gradients[i];
        let v = values[i] + g[0] * (point[0] - here[0]) + g[1] * (point[1] - here[1]);
        let (lo, hi) = self.bounds[i];
        if v.is_finite() && lo <= hi {
            v.clamp(lo, hi)
        } else {
            values[i]
        }
    }
}

/// Copper this share of a cell's side beyond a cell still counts as in it:
/// outlines are chords, and what is drawn on them follows the true curves.
const EDGE_SHARE: f64 = 0.1;

/// Cells of the lattice of `level` a fragment adds into, with its area there.
fn cells_of(f: &Fragment, lattice: &Descriptor, level: u8) -> Vec<((i64, i64), f64)> {
    if f.level >= level {
        let up = f.level - level;
        return vec![((f.cell[0] >> up, f.cell[1] >> up), f.area_m2)];
    }
    let down = level - f.level;
    let n = 1i64 << down;
    let (x0, y0) = (f.cell[0] << down, f.cell[1] << down);
    let cells = (0..n).flat_map(|j| (0..n).map(move |i| (x0 + i, y0 + j)));
    match &f.outline {
        None => {
            let share = f.area_m2 / (n * n) as f64;
            cells.map(|cell| (cell, share)).collect()
        }
        Some(outline) => {
            // Clipping away a whole outline can leave a rounding error.
            let nothing = 1e-9 * lattice.dx_m * lattice.dy_m;
            cells
                .map(|cell| (cell, copper_in(outline, lattice, cell)))
                .filter(|(_, area)| *area > nothing)
                .collect()
        }
    }
}

/// The copper of `outline` in `cell` and a little around it, square metres.
fn copper_in(outline: &Polygon, lattice: &Descriptor, cell: (i64, i64)) -> f64 {
    let lo = lattice.cell_origin(cell.0, cell.1);
    let hi = lattice.cell_origin(cell.0 + 1, cell.1 + 1);
    let reached = Rect {
        min_x: lo[0] * NM_PER_M,
        min_y: lo[1] * NM_PER_M,
        max_x: hi[0] * NM_PER_M,
        max_y: hi[1] * NM_PER_M,
    }
    .grown(EDGE_SHARE * lattice.dx_m.min(lattice.dy_m) * NM_PER_M);
    poly::area_in_convex(outline, &reached.ring()) / (NM_PER_M * NM_PER_M)
}

/// Rasters of `values` (one per fragment), one per slice in stack order,
/// of `net`'s copper alone when given,
/// on the lattice of `level`.
#[must_use]
pub fn rasters(
    (model, net): (&BoardModel, Option<&str>),
    mesh: &Mesh,
    values: &[f64],
    level: u8,
    slope: Option<&Slope<'_>>,
) -> Vec<SliceRaster> {
    let mut by_slice: BTreeMap<usize, (String, Vec<u32>)> = BTreeMap::new();
    for (index, plane) in model.planes.iter().enumerate() {
        // One net's copper only, when asked for.
        if net.is_some_and(|n| n != plane.net_key) {
            continue;
        }
        let order = model
            .conductors
            .iter()
            .position(|c| c.key == plane.slice_key)
            .unwrap_or(usize::MAX);
        let entry = by_slice
            .entry(order)
            .or_insert_with(|| (plane.slice_key.clone(), Vec::new()));
        entry.1.push(u32::try_from(index).unwrap_or(u32::MAX));
    }
    by_slice
        .into_values()
        .map(|(slice_key, planes)| raster(mesh, (values, slope), slice_key, (&planes, level)))
        .collect()
}

fn raster(
    mesh: &Mesh,
    (values, slope): (&[f64], Option<&Slope<'_>>),
    slice_key: String,
    (planes, level): (&[u32], u8),
) -> SliceRaster {
    let (ix0, iy0, nx, ny) = block(mesh, planes, level);
    let lattice = mesh.grid.at(level);
    let mut sums: Sums = BTreeMap::new();
    for (i, f) in mesh.fragments.iter().enumerate() {
        if !planes.contains(&f.plane) || !values[i].is_finite() {
            continue;
        }
        for (cell, area) in cells_of(f, &lattice, level) {
            let value = match slope {
                Some(slope) if f.level < level => {
                    slope.at(mesh, values, i, lattice.cell_centre(cell.0, cell.1))
                }
                _ => values[i],
            };
            let entry = sums
                .entry(cell)
                .or_default()
                .entry(f.plane)
                .or_insert((0.0, 0.0));
            entry.0 += value * area;
            entry.1 += area;
        }
    }
    let width = usize::try_from(nx).unwrap_or(0);
    let mut out = vec![f32::NAN; width * usize::try_from(ny).unwrap_or(0)];
    for ((cx, cy), per_plane) in sums {
        let best = per_plane
            .values()
            .copied()
            .fold((0.0, 0.0), |b, s| if s.1 > b.1 { s } else { b });
        if best.1 > 0.0 {
            let (i, j) = (
                usize::try_from(cx - ix0).unwrap_or(0),
                usize::try_from(cy - iy0).unwrap_or(0),
            );
            out[j * width + i] = (best.0 / best.1) as f32;
        }
    }
    SliceRaster {
        slice_key,
        ix0,
        iy0,
        nx,
        ny,
        values: out,
    }
}
