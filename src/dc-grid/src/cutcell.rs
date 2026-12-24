//! Cut cells: a plane's copper intersected with the background cells of
//! its window.
//!
//! The plane is clipped by recursive bisection of the window, so each
//! boolean only sees the copper of its own block. A block whose copper is
//! the whole block becomes full cells without further clipping. A single
//! cell whose copper is not the whole cell yields one fragment per
//! disjoint piece. A cell the [`Refinement`] splits is cut again as four
//! cells of the next level, down to the leaves.

use crate::grid::{Descriptor, Window};
use crate::refine::Refinement;
use board_model::poly::{self, PolyError, Polygon, Rect, Region};

/// Nanometres per metre.
pub const NM_PER_M: f64 = board_model::NM_PER_M;
/// Boundary fragments with less area are discarded (m^2).
pub const AREA_CUTOFF_M2: f64 = 1e-12;
/// Boundary fragments whose bounding box is narrower than this along
/// either axis are discarded (m).
pub const MIN_EXTENT_M: f64 = 1e-7;
/// An edge lies on a cell side when both ends are this close to it (nm).
/// Booleans snap to whole nanometres, so two nanometres is enough.
const SIDE_TOLERANCE_NM: f64 = 2.0;

/// Cell sides, in the order the direction classes use: 0 and 1 are the X
/// class, 2 and 3 the Y class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Side {
    /// -X.
    Left = 0,
    /// +X.
    Right = 1,
    /// -Y.
    Low = 2,
    /// +Y.
    High = 3,
}

impl Side {
    pub const ALL: [Side; 4] = [Side::Left, Side::Right, Side::Low, Side::High];

    #[must_use]
    pub fn opposite(self) -> Side {
        match self {
            Side::Left => Side::Right,
            Side::Right => Side::Left,
            Side::Low => Side::High,
            Side::High => Side::Low,
        }
    }

    /// Cell index offset of the neighbour across this side.
    #[must_use]
    pub fn offset(self) -> [i64; 2] {
        match self {
            Side::Left => [-1, 0],
            Side::Right => [1, 0],
            Side::Low => [0, -1],
            Side::High => [0, 1],
        }
    }

    /// Whether the side is crossed along X.
    #[must_use]
    pub fn is_x(self) -> bool {
        matches!(self, Side::Left | Side::Right)
    }
}

/// Intervals along a side, metres, sorted and disjoint.
pub type Intervals = Vec<[f64; 2]>;

/// Where a fragment's copper meets its cell's sides.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Sides {
    /// A full cell: every side is fully copper.
    Full,
    /// A boundary fragment: per side, in [`Side`] order.
    Cut(Box<[Intervals; 4]>),
}

/// One electrical piece of copper inside one background cell.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Fragment {
    pub plane: u32,
    /// Refinement level of the fragment's cell; 0 is the background grid.
    pub level: u8,
    /// Cell index in the lattice of `level` ([`Descriptor::at`]).
    pub cell: [i64; 2],
    pub area_m2: f64,
    /// Area centroid, metres.
    pub centroid_m: [f64; 2],
    /// Representative point the stencil and gradients use, metres.
    pub point_m: [f64; 2],
    /// Copper outline in nanometres; `None` for a full cell.
    pub outline: Option<Polygon>,
    pub sides: Sides,
}

/// Counts from cutting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CutStats {
    pub full_cells: u64,
    pub boundary_fragments: u64,
    pub dropped_by_area: u64,
    pub dropped_by_extent: u64,
}

impl CutStats {
    pub fn add(&mut self, other: &CutStats) {
        self.full_cells += other.full_cells;
        self.boundary_fragments += other.boundary_fragments;
        self.dropped_by_area += other.dropped_by_area;
        self.dropped_by_extent += other.dropped_by_extent;
    }
}

/// Outcome of the degenerate-fragment tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    Yes,
    DropArea,
    DropExtent,
}

/// The area cutoff first, then the minimum extent; the two thresholds are
/// separate tests with separate counts.
#[must_use]
pub fn keep(area_m2: f64, extent_x_m: f64, extent_y_m: f64) -> Keep {
    if area_m2 < AREA_CUTOFF_M2 {
        Keep::DropArea
    } else if extent_x_m < MIN_EXTENT_M || extent_y_m < MIN_EXTENT_M {
        Keep::DropExtent
    } else {
        Keep::Yes
    }
}

/// Total length shared by two sorted interval lists.
#[must_use]
pub fn overlap(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    let mut total = 0.0;
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let low = a[i][0].max(b[j][0]);
        let high = a[i][1].min(b[j][1]);
        if high > low {
            total += high - low;
        }
        if a[i][1] < b[j][1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    total
}

fn merge(mut intervals: Intervals) -> Intervals {
    intervals.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut merged: Intervals = Vec::with_capacity(intervals.len());
    for interval in intervals {
        match merged.last_mut() {
            Some(last) if interval[0] <= last[1] => last[1] = last[1].max(interval[1]),
            _ => merged.push(interval),
        }
    }
    merged
}

/// Copper intervals of `outline` on each side of `cell` (nm in, metres out).
#[must_use]
pub fn side_intervals(outline: &Polygon, cell: &Rect) -> [Intervals; 4] {
    let mut sides: [Intervals; 4] = Default::default();
    for ring in outline {
        for (index, a) in ring.iter().enumerate() {
            if let Some((side, interval)) = on_side(*a, ring[(index + 1) % ring.len()], cell) {
                sides[side as usize].push(interval);
            }
        }
    }
    sides.map(|intervals| merge(intervals.into_iter().filter(|i| i[1] > i[0]).collect()))
}

/// The cell side an edge lies on, and its extent along that side (metres).
fn on_side(a: [f64; 2], b: [f64; 2], cell: &Rect) -> Option<(Side, [f64; 2])> {
    let near = |value: f64, line: f64| (value - line).abs() <= SIDE_TOLERANCE_NM;
    let along_y = [a[1].min(b[1]) / NM_PER_M, a[1].max(b[1]) / NM_PER_M];
    let along_x = [a[0].min(b[0]) / NM_PER_M, a[0].max(b[0]) / NM_PER_M];
    let candidates = [
        (Side::Left, 0, cell.min_x, along_y),
        (Side::Right, 0, cell.max_x, along_y),
        (Side::Low, 1, cell.min_y, along_x),
        (Side::High, 1, cell.max_y, along_x),
    ];
    candidates
        .into_iter()
        .find(|&(_, axis, line, _)| near(a[axis], line) && near(b[axis], line))
        .map(|(side, _, _, interval)| (side, interval))
}

/// A block of cells.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Block {
    pub(crate) ix0: i64,
    pub(crate) iy0: i64,
    pub(crate) nx: i64,
    pub(crate) ny: i64,
}

/// Cuts one plane on the shared grid.
/// A split cell's child as cut: no copper, wholly copper, or its piece.
#[derive(Clone, Debug, PartialEq)]
pub enum Child {
    Empty,
    Full,
    Part(Region),
}

/// One plane's cut children of split cells, by (level, cell).
pub type ChildCache = std::collections::HashMap<(u8, [i64; 2]), Child>;

pub struct Cutter<'g> {
    grid: &'g Descriptor,
    plane: u32,
    refinement: &'g Refinement,
    pub fragments: Vec<Fragment>,
    pub stats: CutStats,
}

impl<'g> Cutter<'g> {
    #[must_use]
    pub fn new(grid: &'g Descriptor, plane: u32, refinement: &'g Refinement) -> Self {
        Self {
            grid,
            plane,
            refinement,
            fragments: Vec::new(),
            stats: CutStats::default(),
        }
    }

    fn split(&self, level: u8, cell: [i64; 2]) -> bool {
        self.refinement.is_split(self.plane, level, cell)
    }

    /// Cuts from a plane's background-grid cut (see [`base_cut`]), which
    /// refinement does not change, taking split cells' children from `cache` and
    /// adding the ones it cuts. A child's piece depends only on its parent's
    /// piece and its own rectangle, so successive refinements of one plane
    /// (which only ever add splits) clip each child once.
    pub fn cut_from_cached(
        &mut self,
        base: &BaseCut,
        cache: &mut ChildCache,
    ) -> Result<(), PolyError> {
        for (cell, piece) in base {
            match piece {
                None => self.full_cell(0, *cell),
                Some(region) => self.cell(region.clone(), 0, *cell, cache)?,
            }
        }
        Ok(())
    }

    /// One partly covered cell: its pieces, or its four children when split.
    fn cell(
        &mut self,
        region: Region,
        level: u8,
        cell: [i64; 2],
        cache: &mut ChildCache,
    ) -> Result<(), PolyError> {
        let mut stack = vec![(region, level, cell)];
        while let Some((region, level, cell)) = stack.pop() {
            if !self.split(level, cell) {
                let rect = cell_rect(self.grid, level, cell);
                self.leaf(&region, &rect, level, cell);
                continue;
            }
            for child in children(cell) {
                let key = (level + 1, child);
                let piece = match cache.get(&key) {
                    Some(piece) => piece.clone(),
                    None => {
                        let piece = self.child(&region, level + 1, child)?;
                        cache.insert(key, piece.clone());
                        piece
                    }
                };
                match piece {
                    Child::Empty => {}
                    Child::Full => self.full_cell(level + 1, child),
                    Child::Part(clipped) => stack.push((clipped, level + 1, child)),
                }
            }
        }
        Ok(())
    }

    /// `region`'s piece of child `cell` at `level`.
    fn child(&self, region: &Region, level: u8, cell: [i64; 2]) -> Result<Child, PolyError> {
        let rect = cell_rect(self.grid, level, cell);
        let clipped = poly::clip_rect(region, &rect)?;
        Ok(if clipped.is_empty() {
            Child::Empty
        } else if is_full(&clipped, &rect) {
            Child::Full
        } else {
            Child::Part(clipped)
        })
    }

    /// A cell wholly copper: one full fragment, or full leaves when split.
    fn full_cell(&mut self, level: u8, cell: [i64; 2]) {
        if self.split(level, cell) {
            for child in children(cell) {
                self.full_cell(level + 1, child);
            }
            return;
        }
        let lattice = self.grid.at(level);
        let centre = lattice.cell_centre(cell[0], cell[1]);
        self.fragments.push(Fragment {
            plane: self.plane,
            level,
            cell,
            area_m2: lattice.dx_m * lattice.dy_m,
            centroid_m: centre,
            point_m: centre,
            outline: None,
            sides: Sides::Full,
        });
        self.stats.full_cells += 1;
    }

    fn leaf(&mut self, region: &Region, rect: &Rect, level: u8, cell: [i64; 2]) {
        for polygon in region {
            let area_m2 = poly::polygon_area(polygon) / (NM_PER_M * NM_PER_M);
            let Some(bounds) = poly::polygon_bounds(polygon) else {
                continue;
            };
            let extent = [
                (bounds.max_x - bounds.min_x) / NM_PER_M,
                (bounds.max_y - bounds.min_y) / NM_PER_M,
            ];
            match keep(area_m2, extent[0], extent[1]) {
                Keep::DropArea => self.stats.dropped_by_area += 1,
                Keep::DropExtent => self.stats.dropped_by_extent += 1,
                Keep::Yes => self.push_boundary(polygon, rect, (level, cell), area_m2),
            }
        }
    }

    fn push_boundary(
        &mut self,
        polygon: &Polygon,
        rect: &Rect,
        (level, cell): (u8, [i64; 2]),
        area_m2: f64,
    ) {
        let centroid_nm = poly::polygon_centroid(polygon).unwrap_or([
            (rect.min_x + rect.max_x) / 2.0,
            (rect.min_y + rect.max_y) / 2.0,
        ]);
        let centroid_m = [centroid_nm[0] / NM_PER_M, centroid_nm[1] / NM_PER_M];
        self.fragments.push(Fragment {
            plane: self.plane,
            level,
            cell,
            area_m2,
            centroid_m,
            point_m: centroid_m,
            outline: Some(polygon.clone()),
            sides: Sides::Cut(Box::new(side_intervals(polygon, rect))),
        });
        self.stats.boundary_fragments += 1;
    }
}

/// The four cells of the next level inside `cell`.
#[must_use]
pub fn children(cell: [i64; 2]) -> [[i64; 2]; 4] {
    let [x, y] = [cell[0] * 2, cell[1] * 2];
    [[x, y], [x + 1, y], [x, y + 1], [x + 1, y + 1]]
}

fn nm_rect(lo: [f64; 2], hi: [f64; 2]) -> Rect {
    Rect {
        min_x: (lo[0] * NM_PER_M).round(),
        min_y: (lo[1] * NM_PER_M).round(),
        max_x: (hi[0] * NM_PER_M).round(),
        max_y: (hi[1] * NM_PER_M).round(),
    }
}

/// A block of base cells in nanometres.
pub(crate) fn block_rect(grid: &Descriptor, block: &Block) -> Rect {
    nm_rect(
        grid.cell_origin(block.ix0, block.iy0),
        grid.cell_origin(block.ix0 + block.nx, block.iy0 + block.ny),
    )
}

/// Cell `cell` of level `level` in nanometres.
#[must_use]
pub fn cell_rect(grid: &Descriptor, level: u8, cell: [i64; 2]) -> Rect {
    let lattice = grid.at(level);
    nm_rect(
        lattice.cell_origin(cell[0], cell[1]),
        lattice.cell_origin(cell[0] + 1, cell[1] + 1),
    )
}

/// Whether a region is exactly the rectangle (up to nanometre snapping).
/// A plane's copper on the background grid: every covered cell with its
/// piece of copper, `None` where the copper covers it whole.
pub type BaseCut = Vec<([i64; 2], Option<Region>)>;

/// `copper` (nm) cut to the background cells of `window` by bisection, so
/// each boolean stays small: a large plane costs about its outline, not its
/// bounding box times its outline.
pub fn base_cut(grid: &Descriptor, copper: &Region, window: &Window) -> Result<BaseCut, PolyError> {
    let block = Block {
        ix0: window.ix0,
        iy0: window.iy0,
        nx: window.nx,
        ny: window.ny,
    };
    let mut out = Vec::new();
    let mut stack = vec![(poly::clip_rect(copper, &block_rect(grid, &block))?, block)];
    while let Some((region, block)) = stack.pop() {
        if region.is_empty() {
            continue;
        }
        let rect = block_rect(grid, &block);
        if is_full(&region, &rect) {
            for iy in block.iy0..block.iy0 + block.ny {
                for ix in block.ix0..block.ix0 + block.nx {
                    out.push(([ix, iy], None));
                }
            }
        } else if block.nx == 1 && block.ny == 1 {
            out.push(([block.ix0, block.iy0], Some(region)));
        } else {
            for half in halves(&block).into_iter().rev() {
                let clipped = poly::clip_rect(&region, &block_rect(grid, &half))?;
                stack.push((clipped, half));
            }
        }
    }
    Ok(out)
}

pub(crate) fn is_full(region: &Region, rect: &Rect) -> bool {
    let [polygon] = region.as_slice() else {
        return false;
    };
    if polygon.len() != 1 {
        return false;
    }
    let perimeter = 2.0 * ((rect.max_x - rect.min_x) + (rect.max_y - rect.min_y));
    let Some(bounds) = poly::polygon_bounds(polygon) else {
        return false;
    };
    let close = |a: f64, b: f64| (a - b).abs() <= SIDE_TOLERANCE_NM;
    close(bounds.min_x, rect.min_x)
        && close(bounds.max_x, rect.max_x)
        && close(bounds.min_y, rect.min_y)
        && close(bounds.max_y, rect.max_y)
        && (poly::polygon_area(polygon) - rect.area()).abs() <= perimeter * SIDE_TOLERANCE_NM
}

pub(crate) fn halves(block: &Block) -> [Block; 2] {
    if block.nx >= block.ny {
        let left = block.nx / 2;
        [
            Block { nx: left, ..*block },
            Block {
                ix0: block.ix0 + left,
                nx: block.nx - left,
                ..*block
            },
        ]
    } else {
        let low = block.ny / 2;
        [
            Block { ny: low, ..*block },
            Block {
                iy0: block.iy0 + low,
                ny: block.ny - low,
                ..*block
            },
        ]
    }
}

impl Fragment {
    /// Lower-left and upper-right corners of the fragment's cell, metres.
    #[must_use]
    pub fn corners(&self, grid: &Descriptor) -> [[f64; 2]; 2] {
        let lattice = grid.at(self.level);
        [
            lattice.cell_origin(self.cell[0], self.cell[1]),
            lattice.cell_origin(self.cell[0] + 1, self.cell[1] + 1),
        ]
    }

    /// The background cell the fragment lies in.
    #[must_use]
    pub fn base_cell(&self) -> [i64; 2] {
        // Arithmetic shift: floor division, so negative indices stay correct.
        [self.cell[0] >> self.level, self.cell[1] >> self.level]
    }

    /// Copper intervals on `side`, metres.
    #[must_use]
    pub fn intervals(&self, side: Side, grid: &Descriptor) -> Intervals {
        match &self.sides {
            Sides::Cut(sides) => sides[side as usize].clone(),
            Sides::Full => {
                let [lo, hi] = self.corners(grid);
                if side.is_x() {
                    vec![[lo[1], hi[1]]]
                } else {
                    vec![[lo[0], hi[0]]]
                }
            }
        }
    }

    /// Coordinate of a side's line, metres.
    #[must_use]
    pub fn side_line(&self, side: Side, grid: &Descriptor) -> f64 {
        let [lo, hi] = self.corners(grid);
        match side {
            Side::Left => lo[0],
            Side::Right => hi[0],
            Side::Low => lo[1],
            Side::High => hi[1],
        }
    }

    /// The fragment's outline in nanometres, a cell rectangle when full.
    #[must_use]
    pub fn outline_nm(&self, grid: &Descriptor) -> Polygon {
        match &self.outline {
            Some(outline) => outline.clone(),
            None => {
                let [lo, hi] = self.corners(grid);
                vec![
                    Rect {
                        min_x: lo[0] * NM_PER_M,
                        min_y: lo[1] * NM_PER_M,
                        max_x: hi[0] * NM_PER_M,
                        max_y: hi[1] * NM_PER_M,
                    }
                    .ring(),
                ]
            }
        }
    }
}
