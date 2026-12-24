//! Adaptive in-plane refinement of the thermal mesh. Each pass
//! marks cells with three indicators and splits them once (2:1 balanced):
//!
//! 1. Source resolution: a cell overlapping a component footprint is split
//!    until the footprint spans at least `min_cells_across_footprint` cells
//!    across its short side; a cell (column) holding more than
//!    `source_power_fraction` of the total heat is split.
//! 2. Solution: the recovered-gradient jump. Per cell, row and axis, the
//!    face gradients on either side, `g_+ = (T_+ - T) / d_+` and
//!    `g_- = (T - T_-) / d_-`, differ by `|g_+ - g_-|`; times the cell
//!    width this is a temperature, the local error scale of the
//!    second-order scheme (a Zienkiewicz–Zhu-type jump). Cells above
//!    `gradient_tolerance_k` are split.
//! 3. Copper contrast ([`crate::mesh::contrast_marks`]), once: only on
//!    cells of the base lattice.
//!
//! Cells at the level limit (the DC engine's smallest cell) are not split.
//! The run stops when no cell is marked, after `max_passes`, or before a
//! pass would take the mesh past `max_cells`.

use crate::assemble::BoardNetwork;
use crate::mesh::{self, Neighbours, ThermalMesh};
use dc_grid::cutcell::Side;
use dc_grid::refine::Refinement;
use std::collections::BTreeSet;

/// What drives refinement.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AdaptSettings {
    pub max_passes: usize,
    /// No pass is taken that would go past this many cells (columns).
    pub max_cells: usize,
    /// Footprints span at least this many cells across their short side.
    pub min_cells_across_footprint: usize,
    /// Split a column holding more than this share of the heat; `None` off.
    pub source_power_fraction: Option<f64>,
    /// Split where the recovered-gradient jump exceeds this, K; `None` off.
    pub gradient_tolerance_k: Option<f64>,
    /// Split a cell whose copper is in separate pieces when more than this
    /// share of the heat crosses it; `None` off.
    #[serde(default)]
    pub bridge_fraction: Option<f64>,
    /// Copper-contrast refinement.
    pub contrast: bool,
    /// Bulk marking of the gradient indicator: refine the cells carrying
    /// this share of its squared total each pass; `None` marks every cell
    /// above the tolerance.
    #[serde(default)]
    pub bulk_fraction: Option<f64>,
}

/// What a solve on a mesh gives the indicators.
pub struct Solved<'a> {
    pub net: &'a BoardNetwork,
    /// Node temperatures, C.
    pub temperature_c: &'a [f64],
    /// Node heat, W.
    pub heat_w: &'a [f64],
    /// Component footprints, metres: [min x, min y, max x, max y].
    pub footprints: &'a [[f64; 4]],
}

/// The nominal rectangle of `cell`, metres.
fn rect(mesh: &ThermalMesh, cell: usize) -> [f64; 4] {
    let c = &mesh.cells[cell];
    let g = mesh.grid.at(c.level);
    let x = g.origin_x_m + c.cell[0] as f64 * g.dx_m;
    let y = g.origin_y_m + c.cell[1] as f64 * g.dy_m;
    [x, y, x + g.dx_m, y + g.dy_m]
}

fn overlaps(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// Cells too coarse for the footprints they overlap.
#[must_use]
pub fn footprint_marks(mesh: &ThermalMesh, footprints: &[[f64; 4]], per_side: usize) -> Vec<usize> {
    (0..mesh.cells.len())
        .filter(|&i| {
            let r = rect(mesh, i);
            let size = (r[2] - r[0]).max(r[3] - r[1]);
            footprints.iter().any(|f| {
                let short = (f[2] - f[0]).min(f[3] - f[1]);
                overlaps(&r, f) && size * per_side.max(1) as f64 > short * (1.0 + 1e-9)
            })
        })
        .collect()
}

/// Columns holding more than `fraction` of the total heat.
#[must_use]
pub fn power_marks(mesh: &ThermalMesh, s: &Solved<'_>, fraction: f64) -> Vec<usize> {
    let total: f64 = s.heat_w.iter().map(|q| q.abs()).sum();
    if total <= 0.0 {
        return Vec::new();
    }
    (0..mesh.cells.len())
        .filter(|&i| {
            let column: f64 = (0..s.net.rows)
                .map(|r| s.heat_w[s.net.node(r, i)].abs())
                .sum();
            column > fraction * total
        })
        .collect()
}

/// Cells that carry more than `fraction` of the total heat along a row on
/// which their copper is in separate pieces. Such a cell has copper on
/// opposite sides and one temperature, so heat crosses the gap in it as if it
/// were copper, and the smooth field that gives hides it from
/// [`gradient_marks`].
#[must_use]
pub fn bridge_marks(mesh: &ThermalMesh, s: &Solved<'_>, fraction: f64) -> Vec<usize> {
    let total: f64 = s.heat_w.iter().map(|q| q.abs()).sum();
    if total <= 0.0 {
        return Vec::new();
    }
    let cells = s.net.cells;
    let nodes = cells * s.net.rows;
    // Half of what enters and leaves each node along its row.
    let mut crossing = vec![0.0; nodes];
    for link in &s.net.network.links {
        if link.a < nodes && link.b < nodes && link.a / cells == link.b / cells {
            let t = s.temperature_c;
            let q = 0.5 * (link.conductance_w_per_k * (t[link.a] - t[link.b])).abs();
            crossing[link.a] += q;
            crossing[link.b] += q;
        }
    }
    let mut out = BTreeSet::new();
    for row in &mesh.coverage {
        let gap = (0..cells).filter(|&c| row.parts.get(c).is_some_and(|&n| n > 1));
        out.extend(gap.filter(|&c| crossing[s.net.node(row.row, c)] > fraction * total));
    }
    out.into_iter().collect()
}

/// Mean temperature across `side` of cell `i` on `row`, and the distance
/// between the centres; `None` on a board edge.
fn across(
    mesh: &ThermalMesh,
    near: &Neighbours,
    s: &Solved<'_>,
    (i, row, side): (usize, usize, Side),
) -> Option<(f64, f64)> {
    let n = near.across(mesh, i, side);
    if n.is_empty() {
        return None;
    }
    let width = |c: usize| {
        let g = mesh.grid.at(mesh.cells[c].level);
        if side.is_x() { g.dx_m } else { g.dy_m }
    };
    let t = n
        .iter()
        .map(|x| s.temperature_c[s.net.node(row, x.cell)])
        .sum::<f64>()
        / n.len() as f64;
    Some((t, 0.5 * (width(i) + width(n[0].cell))))
}

/// Per cell, the largest recovered-gradient jump over its rows and axes, K.
#[must_use]
pub fn gradient_indicators(mesh: &ThermalMesh, s: &Solved<'_>) -> Vec<f64> {
    let near = Neighbours::new(mesh);
    (0..mesh.cells.len())
        .map(|i| {
            let lattice = mesh.grid.at(mesh.cells[i].level);
            let mut eta = 0.0f64;
            for row in 0..s.net.rows {
                let t = s.temperature_c[s.net.node(row, i)];
                for (lo, hi) in [(Side::Left, Side::Right), (Side::Low, Side::High)] {
                    let (Some((tl, dl)), Some((th, dh))) = (
                        across(mesh, &near, s, (i, row, lo)),
                        across(mesh, &near, s, (i, row, hi)),
                    ) else {
                        continue;
                    };
                    let width = if lo.is_x() {
                        lattice.dx_m
                    } else {
                        lattice.dy_m
                    };
                    eta = eta.max(((th - t) / dh - (t - tl) / dl).abs() * width);
                }
            }
            eta
        })
        .collect()
}

/// Cells whose recovered-gradient jump exceeds `tolerance_k` on any row.
#[must_use]
pub fn gradient_marks(mesh: &ThermalMesh, s: &Solved<'_>, tolerance_k: f64) -> Vec<usize> {
    gradient_indicators(mesh, s)
        .iter()
        .enumerate()
        .filter(|&(_, &eta)| eta > tolerance_k)
        .map(|(i, _)| i)
        .collect()
}

/// Bulk (Dörfler, 1996) marking: the fewest cells, largest first, whose
/// squared indicators make up `theta` of the total, among those above
/// `tolerance_k` (cells within the tolerance are never marked).
#[must_use]
pub fn bulk_marks(eta: &[f64], theta: f64, tolerance_k: f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..eta.len()).filter(|&i| eta[i] > tolerance_k).collect();
    order.sort_by(|&a, &b| eta[b].total_cmp(&eta[a]));
    let total: f64 = eta.iter().map(|e| e * e).sum();
    let mut sum = 0.0;
    let mut out = Vec::new();
    for i in order {
        if sum >= theta * total {
            break;
        }
        sum += eta[i] * eta[i];
        out.push(i);
    }
    out
}

/// Every cell the indicators mark on `mesh`, less those at the level limit.
#[must_use]
pub fn marks(mesh: &ThermalMesh, s: &Solved<'_>, settings: &AdaptSettings) -> Vec<usize> {
    let mut out: BTreeSet<usize> =
        footprint_marks(mesh, s.footprints, settings.min_cells_across_footprint)
            .into_iter()
            .collect();
    if let Some(f) = settings.source_power_fraction {
        out.extend(power_marks(mesh, s, f));
    }
    if let Some(tol) = settings.gradient_tolerance_k {
        match settings.bulk_fraction {
            Some(theta) => out.extend(bulk_marks(&gradient_indicators(mesh, s), theta, tol)),
            None => out.extend(gradient_marks(mesh, s, tol)),
        }
    }
    if let Some(f) = settings.bridge_fraction {
        out.extend(bridge_marks(mesh, s, f));
    }
    if settings.contrast {
        // Split once: only cells still at the base level.
        out.extend(
            mesh::contrast_marks(mesh)
                .into_iter()
                .filter(|&i| mesh.cells[i].level == 0),
        );
    }
    let limit = mesh.level_limit();
    out.into_iter()
        .filter(|&i| mesh.cells[i].level < limit)
        .collect()
}

/// The refinement for the next pass, or `None` when nothing is marked or
/// the split would pass `max_cells` (each split cell adds three).
#[must_use]
pub fn next(
    mesh: &ThermalMesh,
    s: &Solved<'_>,
    settings: &AdaptSettings,
) -> (Option<Refinement>, usize) {
    let marked = marks(mesh, s, settings);
    if marked.is_empty() || mesh.cells.len() + 3 * marked.len() > settings.max_cells {
        return (None, marked.len());
    }
    (Some(mesh::split(mesh, &marked)), marked.len())
}
