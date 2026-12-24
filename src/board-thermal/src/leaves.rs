//! A region cut to the leaves of the DC engine's quadtree, keeping only
//! what coverage needs: the area of the region in each leaf and the length
//! of each leaf side the region reaches.
//!
//! The background cut is `dc_grid::cutcell::base_cut` (the DC mesher's own,
//! by bisection) and split cells are clipped to their children with
//! `board_model::poly::clip_rect`, the boolean the DC cutter uses. Unlike
//! the DC cutter nothing is discarded: no area or extent cutoff, so the
//! leaf areas add up to the region's area.

use board_model::NM_PER_M;
use board_model::poly::{self, PolyError, Rect, Region};
use dc_grid::cutcell::{self, Side};
use dc_grid::grid::{self, Descriptor};
use dc_grid::refine::Refinement;
use std::collections::BTreeMap;

/// The refinement tree's plane id: the thermal mesh has one tree for all
/// rows, so every column is one stack of cells.
pub const TREE: u32 = 0;

/// A leaf, `(level, ix, iy)` on the lattice of its level.
pub type LeafKey = (u8, i64, i64);

/// What of a region lies in one leaf.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Piece {
    /// Area of the region in the leaf, m^2.
    pub area_m2: f64,
    /// Per side in [`Side`] order, length of the side the region reaches, m.
    pub side_m: [f64; 4],
    /// Separate pieces the region makes in the leaf.
    pub parts: u32,
}

/// `region` (nm) cut to every leaf of `refinement` it meets on `grid`.
///
/// # Errors
/// When a boolean fails.
pub fn cut(
    grid: &Descriptor,
    refinement: &Refinement,
    region: &Region,
) -> Result<BTreeMap<LeafKey, Piece>, PolyError> {
    let mut out = BTreeMap::new();
    let Some(bounds) = poly::region_bounds(region) else {
        return Ok(out);
    };
    let window = grid::align(
        grid,
        [bounds.min_x / NM_PER_M, bounds.min_y / NM_PER_M],
        [bounds.max_x / NM_PER_M, bounds.max_y / NM_PER_M],
    );
    for (cell, piece) in cutcell::base_cut(grid, region, &window)? {
        match piece {
            None => full(grid, refinement, (0, cell), &mut out),
            Some(region) => part(grid, refinement, (region, 0, cell), &mut out)?,
        }
    }
    Ok(out)
}

/// A cell wholly inside the region, down to its leaves.
fn full(
    grid: &Descriptor,
    refinement: &Refinement,
    (level, cell): (u8, [i64; 2]),
    out: &mut BTreeMap<LeafKey, Piece>,
) {
    let mut stack = vec![(level, cell)];
    while let Some((level, cell)) = stack.pop() {
        if refinement.is_split(TREE, level, cell) {
            stack.extend(cutcell::children(cell).map(|c| (level + 1, c)));
            continue;
        }
        let rect = cutcell::cell_rect(grid, level, cell);
        let (w, h) = (rect_width(&rect), rect_height(&rect));
        out.insert(
            (level, cell[0], cell[1]),
            Piece {
                area_m2: w * h,
                side_m: [h, h, w, w],
                parts: 1,
            },
        );
    }
}

/// A cell the region covers in part, down to its leaves.
fn part(
    grid: &Descriptor,
    refinement: &Refinement,
    start: (Region, u8, [i64; 2]),
    out: &mut BTreeMap<LeafKey, Piece>,
) -> Result<(), PolyError> {
    let mut stack = vec![start];
    while let Some((region, level, cell)) = stack.pop() {
        if !refinement.is_split(TREE, level, cell) {
            let rect = cutcell::cell_rect(grid, level, cell);
            out.insert((level, cell[0], cell[1]), leaf(&region, &rect));
            continue;
        }
        for child in cutcell::children(cell) {
            let clipped = poly::clip_rect(&region, &cutcell::cell_rect(grid, level + 1, child))?;
            if !clipped.is_empty() {
                stack.push((clipped, level + 1, child));
            }
        }
    }
    Ok(())
}

/// Area and side lengths of `region`, already clipped to `rect`.
fn leaf(region: &Region, rect: &Rect) -> Piece {
    let mut piece = Piece {
        parts: u32::try_from(region.len()).unwrap_or(u32::MAX),
        ..Piece::default()
    };
    for polygon in region {
        piece.area_m2 += poly::polygon_area(polygon) / (NM_PER_M * NM_PER_M);
        let sides = cutcell::side_intervals(polygon, rect);
        for side in Side::ALL {
            piece.side_m[side as usize] += sides[side as usize]
                .iter()
                .map(|i| i[1] - i[0])
                .sum::<f64>();
        }
    }
    piece
}

fn rect_width(rect: &Rect) -> f64 {
    (rect.max_x - rect.min_x) / NM_PER_M
}

fn rect_height(rect: &Rect) -> f64 {
    (rect.max_y - rect.min_y) / NM_PER_M
}
