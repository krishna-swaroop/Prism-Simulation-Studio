//! The board-wide thermal mesh: one quadtree over the whole
//! board outline, shared by every stack row, so each leaf is a column of
//! cells, one per row.
//!
//! Cells are the DC engine's: the lattice is a `dc_grid::grid::Descriptor`,
//! the tree is `dc_grid::refine::Refinement`, 2:1 balanced by its own
//! `balance`. Unlike the DC mesh, cells are not cut along copper edges:
//! only the outline and its cut-outs bound a cell. A cell keeps the board
//! area inside it and, per side, the board length along that side.
//!
//! Per cell and conductor row the mesh keeps the copper area and, per side,
//! the copper length along the side, both exact for the lowered geometry
//! (no sampling). From them:
//!
//! - `f`, the copper area fraction: copper area over the cell's board area;
//! - `e`, the face coverage of a side: copper length along the side over
//!   the side's board length.
//!
//! A side counts copper that reaches it from inside the cell, so copper
//! whose edge runs exactly along a cell side counts for the cell holding
//! the copper and not for its neighbour. The conductance across a face reads
//! each side's own `e`, which then puts copper on one half of the
//! link and laminate on the other, as it is.

use crate::board::ThermalBoard;
use crate::error::ThermalError;
use crate::leaves::{self, LeafKey, Piece, TREE};
use crate::stack::RowKind;
use board_model::NM_PER_M;
use board_model::poly::Region;
use dc_grid::adapt::{MAX_LEVEL, MIN_CELL_M};
use dc_grid::cutcell::{self, Side};
use dc_grid::grid::Descriptor;
use dc_grid::refine::Refinement;
use rayon::prelude::*;
use std::collections::HashMap;

/// Copper contrast refinement: a cell whose coverage
/// on a row lies between these fractions ...
pub const CONTRAST_BAND: [f64; 2] = [0.10, 0.90];
/// ... and differs from a neighbour's on that row by more than this is split.
pub const CONTRAST_JUMP: f64 = 0.50;
/// Largest level difference across a side: the DC engine's 2:1 balance.
pub const MAX_JUMP: u8 = dc_grid::adapt::DEFAULT_MAX_JUMP;

/// One leaf column.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Cell {
    pub level: u8,
    /// Index on the lattice of `level` ([`Descriptor::at`]).
    pub cell: [i64; 2],
    /// Board area inside the cell, m^2.
    pub area_m2: f64,
    /// Per side in [`Side`] order, board length along the side, m.
    pub face_m: [f64; 4],
}

/// Copper of one conductor row over the cells.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RowCoverage {
    /// Index into [`ThermalMesh::rows`].
    pub row: usize,
    /// Per cell, copper area, m^2.
    pub copper_m2: Vec<f64>,
    /// Per cell and side, copper length along the side, m.
    pub copper_face_m: Vec<[f64; 4]>,
    /// Per cell, the separate pieces its copper is in: with two or more, a gap
    /// runs through the cell that its one temperature cannot show.
    #[serde(default)]
    pub parts: Vec<u32>,
    /// Copper area that fell outside every cell (beyond the outline), m^2.
    pub outside_m2: f64,
}

/// The thermal mesh.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ThermalMesh {
    pub grid: Descriptor,
    pub refinement: Refinement,
    pub rows: Vec<crate::stack::Row>,
    pub cells: Vec<Cell>,
    /// One entry per conductor row, in row order.
    pub coverage: Vec<RowCoverage>,
    /// Board area of the outline, m^2.
    pub board_area_m2: f64,
}

/// A neighbour across one side of a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Neighbour {
    pub cell: usize,
    /// The neighbour's level minus this cell's (-1, 0 or 1 under 2:1 balance).
    pub jump: i8,
}

impl Neighbour {
    /// The length of the face `cell` shares with this neighbour across `side`,
    /// where the pair is this cell's to link and the outline leaves any of it.
    /// Each pair comes up once: equal cells from the lower index, a
    /// coarse-fine pair from the coarse cell.
    #[must_use]
    pub fn shared_face_m(&self, mesh: &ThermalMesh, cell: usize, side: Side) -> Option<f64> {
        let across = mesh.cells[self.cell].face_m[side.opposite() as usize];
        let length = match self.jump {
            0 if self.cell > cell => mesh.cells[cell].face_m[side as usize].min(across),
            1 => across,
            _ => return None,
        };
        (length > 0.0).then_some(length)
    }
}

impl ThermalMesh {
    /// The mesh of `board` on a given lattice.
    ///
    /// # Errors
    /// When the outline is empty or a boolean fails.
    pub fn build(
        board: &ThermalBoard,
        grid: Descriptor,
        refinement: Refinement,
    ) -> Result<Self, ThermalError> {
        let board_pieces = leaves::cut(&grid, &refinement, &board.outline)?;
        if board_pieces.is_empty() {
            return Err(ThermalError::NoOutline);
        }
        let index: HashMap<LeafKey, usize> = board_pieces
            .keys()
            .enumerate()
            .map(|(i, k)| (*k, i))
            .collect();
        let cells: Vec<Cell> = board_pieces
            .iter()
            .map(|(&(level, ix, iy), piece)| Cell {
                level,
                cell: [ix, iy],
                area_m2: piece.area_m2,
                face_m: piece.side_m,
            })
            .collect();
        // Each row by itself, in order: the same on any number of threads.
        let conductors = board.rows.iter().enumerate();
        let conductors: Vec<usize> = conductors
            .filter(|(_, r)| r.kind == RowKind::Conductor)
            .map(|(row, _)| row)
            .collect();
        let none = Region::new();
        let covered = |&row: &usize| {
            let copper = board.copper.get(row).unwrap_or(&none);
            let pieces = leaves::cut(&grid, &refinement, copper)?;
            Ok(row_coverage(row, cells.len(), &index, &pieces))
        };
        let coverage: Result<Vec<RowCoverage>, ThermalError> =
            conductors.par_iter().map(covered).collect();
        let coverage = coverage?;
        Ok(Self {
            grid,
            board_area_m2: cells.iter().map(|c| c.area_m2).sum(),
            refinement,
            rows: board.rows.clone(),
            cells,
            coverage,
        })
    }

    /// The coverage of row `row`, when it is a conductor row.
    #[must_use]
    pub fn row_coverage(&self, row: usize) -> Option<&RowCoverage> {
        self.coverage.iter().find(|c| c.row == row)
    }

    /// Copper area fraction `f` of `cell` on conductor row `row`; zero for
    /// rows without copper.
    #[must_use]
    pub fn area_fraction(&self, row: usize, cell: usize) -> f64 {
        let area = self.cells[cell].area_m2;
        match self.row_coverage(row) {
            Some(c) if area > 0.0 => (c.copper_m2[cell] / area).clamp(0.0, 1.0),
            _ => 0.0,
        }
    }

    /// Face coverage `e` of `side` of `cell` on conductor row `row`.
    #[must_use]
    pub fn face_coverage(&self, row: usize, cell: usize, side: Side) -> f64 {
        let length = self.cells[cell].face_m[side as usize];
        match self.row_coverage(row) {
            Some(c) if length > 0.0 => {
                (c.copper_face_m[cell][side as usize] / length).clamp(0.0, 1.0)
            }
            _ => 0.0,
        }
    }

    /// Deepest level whose cells are still at least the DC engine's
    /// smallest cell.
    #[must_use]
    pub fn level_limit(&self) -> u8 {
        let pitch = self.grid.dx_m.min(self.grid.dy_m);
        let mut level = 0;
        while level < MAX_LEVEL && pitch / f64::from(1u32 << (level + 1)) >= MIN_CELL_M {
            level += 1;
        }
        level
    }
}

fn row_coverage(
    row: usize,
    cells: usize,
    index: &HashMap<LeafKey, usize>,
    pieces: &std::collections::BTreeMap<LeafKey, Piece>,
) -> RowCoverage {
    let mut out = RowCoverage {
        row,
        copper_m2: vec![0.0; cells],
        copper_face_m: vec![[0.0; 4]; cells],
        parts: vec![0; cells],
        outside_m2: 0.0,
    };
    for (key, piece) in pieces {
        match index.get(key) {
            Some(&i) => {
                out.copper_m2[i] = piece.area_m2;
                out.copper_face_m[i] = piece.side_m;
                out.parts[i] = piece.parts;
            }
            None => out.outside_m2 += piece.area_m2,
        }
    }
    out
}

/// The cells of `level + 1` inside `cell` that touch its `side`.
fn children_on(cell: [i64; 2], side: Side) -> [[i64; 2]; 2] {
    let [x, y] = [cell[0] * 2, cell[1] * 2];
    match side {
        Side::Left => [[x, y], [x, y + 1]],
        Side::Right => [[x + 1, y], [x + 1, y + 1]],
        Side::Low => [[x, y], [x + 1, y]],
        Side::High => [[x, y + 1], [x + 1, y + 1]],
    }
}

/// Leaf lookup and side neighbours.
pub struct Neighbours {
    index: HashMap<LeafKey, usize>,
    /// The level of the smallest leaf.
    pub deepest: u8,
}

impl Neighbours {
    #[must_use]
    pub fn new(mesh: &ThermalMesh) -> Self {
        Self {
            index: mesh
                .cells
                .iter()
                .enumerate()
                .map(|(i, c)| ((c.level, c.cell[0], c.cell[1]), i))
                .collect(),
            deepest: mesh.cells.iter().map(|c| c.level).max().unwrap_or(0),
        }
    }

    /// The cell at `key`, when it is a leaf of the mesh.
    #[must_use]
    pub fn find(&self, key: LeafKey) -> Option<usize> {
        self.index.get(&key).copied()
    }

    /// The leaves across `side` of `cell`: one of the same or the next
    /// coarser level, or the finer ones touching it. Empty off the board.
    #[must_use]
    pub fn across(&self, mesh: &ThermalMesh, cell: usize, side: Side) -> Vec<Neighbour> {
        let Cell { level, cell: c, .. } = mesh.cells[cell];
        let [ox, oy] = side.offset();
        let n = [c[0] + ox, c[1] + oy];
        if let Some(j) = self.find((level, n[0], n[1])) {
            return vec![Neighbour { cell: j, jump: 0 }];
        }
        if let Some(j) = level
            .checked_sub(1)
            .and_then(|up| self.find((up, n[0] >> 1, n[1] >> 1)))
        {
            return vec![Neighbour { cell: j, jump: -1 }];
        }
        children_on(n, side.opposite())
            .iter()
            .filter_map(|k| self.find((level + 1, k[0], k[1])))
            .map(|j| Neighbour { cell: j, jump: 1 })
            .collect()
    }
}

/// Cells to split by the copper contrast indicator: on some
/// conductor row the cell's coverage lies within [`CONTRAST_BAND`] and a
/// neighbour's differs by more than [`CONTRAST_JUMP`]. Cells at the level
/// limit are left out.
#[must_use]
pub fn contrast_marks(mesh: &ThermalMesh) -> Vec<usize> {
    contrast_marks_at(mesh, (CONTRAST_BAND, CONTRAST_JUMP))
}

/// [`contrast_marks`] with its own coverage band and jump.
#[must_use]
pub fn contrast_marks_at(mesh: &ThermalMesh, ([low, high], jump): ([f64; 2], f64)) -> Vec<usize> {
    let near = Neighbours::new(mesh);
    let limit = mesh.level_limit();
    (0..mesh.cells.len())
        .filter(|&i| mesh.cells[i].level < limit)
        .filter(|&i| {
            mesh.coverage.iter().any(|c| {
                let f = mesh.area_fraction(c.row, i);
                (low..=high).contains(&f)
                    && Side::ALL.iter().any(|&side| {
                        near.across(mesh, i, side)
                            .iter()
                            .any(|n| (mesh.area_fraction(c.row, n.cell) - f).abs() > jump)
                    })
            })
        })
        .collect()
}

/// `mesh`'s tree with `cells` split once and balanced 2:1.
#[must_use]
pub fn split(mesh: &ThermalMesh, cells: &[usize]) -> Refinement {
    let mut refinement = mesh.refinement.clone();
    for &i in cells {
        let c = &mesh.cells[i];
        refinement.split(TREE, c.level, c.cell);
    }
    refinement.balance(MAX_JUMP);
    refinement
}

/// Area of a cell on its lattice, ignoring the outline, m^2 (nanometre
/// rounded, as the cut is).
#[must_use]
pub fn nominal_area(grid: &Descriptor, cell: &Cell) -> f64 {
    let rect = cutcell::cell_rect(grid, cell.level, cell.cell);
    (rect.max_x - rect.min_x) * (rect.max_y - rect.min_y) / (NM_PER_M * NM_PER_M)
}
