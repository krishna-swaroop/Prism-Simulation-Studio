//! The board's thermal network on a [`ThermalMesh`]: one node per (cell,
//! row), in-plane conductances across cell faces, vertical conductances
//! between rows of a column, plated barrels between the conductor rows
//! they span, top and bottom surfaces and heat capacity.
//!
//! Node `row * cells + cell`. Extra nodes (component junctions and cases)
//! are appended after the board nodes by [`crate::components`].

use crate::board::{ThermalBarrel, ThermalBoard};
use crate::error::ThermalError;
use crate::leaves;
use crate::mesh::{Neighbours, ThermalMesh};
use crate::network::{Face, Network, Surface};
use crate::rules;
use crate::stack::RowKind;
use dc_grid::cutcell::Side;
use std::f64::consts::PI;

/// How copper and the row's base material mix in a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Mixing {
    /// In-plane conductivity across a face from the copper share of that
    /// face (`e`), through-plane from the area share (`f`).
    FaceCoverage,
    /// Both from the copper area share of the cell (`f`): one isotropic
    /// conductivity per cell and row.
    AreaFraction,
}

/// Thermal properties of a row's non-copper material.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Base {
    /// In-plane conductivity, W/(m K).
    pub k_xy: f64,
    /// Through-plane conductivity, W/(m K).
    pub k_z: f64,
    /// Volumetric heat capacity, J/(m^3 K).
    pub rho_c: f64,
}

/// Material data the assembly reads.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Materials {
    /// Copper conductivity, W/(m K).
    pub copper_k: f64,
    /// Copper volumetric heat capacity, J/(m^3 K).
    pub copper_rho_c: f64,
    /// Per row, the slice's own copper; empty: [`Self::copper_k`] and
    /// [`Self::copper_rho_c`] on every row. The barrels' plating always takes
    /// those two.
    #[serde(default)]
    pub copper: Vec<Base>,
    /// Per row, the base material (laminate, resin between copper, mask).
    pub base: Vec<Base>,
    /// Barrel plating thickness where the bundle gives none, m.
    pub plating_m: f64,
    /// Conductivity of a filled hole's core, W/(m K); `None` leaves the
    /// core out.
    pub fill_k: Option<f64>,
    pub mixing: Mixing,
}

impl Materials {
    /// The copper of `row`.
    #[must_use]
    pub fn copper_on(&self, row: usize) -> Base {
        self.copper.get(row).copied().unwrap_or(Base {
            k_xy: self.copper_k,
            k_z: self.copper_k,
            rho_c: self.copper_rho_c,
        })
    }
}

/// The assembled board network and how to find its nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct BoardNetwork {
    pub network: Network,
    pub cells: usize,
    pub rows: usize,
    /// Per barrel, the cells its wall runs through with their share of the
    /// wall (empty off the mesh). Not the cell at its centre: once cells are
    /// smaller than the drill that one holds no copper, and the hole would
    /// come loose from its lands.
    pub barrel_cells: Vec<Vec<(usize, f64)>>,
}

impl BoardNetwork {
    /// Node of (`row`, `cell`).
    #[must_use]
    pub fn node(&self, row: usize, cell: usize) -> usize {
        row * self.cells + cell
    }
}

/// Builds the network of `board` on `mesh`.
///
/// # Errors
/// When a boolean fails.
pub fn assemble(
    board: &ThermalBoard,
    mesh: &ThermalMesh,
    materials: &Materials,
) -> Result<BoardNetwork, ThermalError> {
    let cells = mesh.cells.len();
    let rows = mesh.rows.len();
    let mut out = BoardNetwork {
        network: Network::new(cells * rows),
        cells,
        rows,
        barrel_cells: Vec::new(),
    };
    let near = Neighbours::new(mesh);
    for row in 0..rows {
        in_plane(&mut out, mesh, materials, &near, row);
        capacity(&mut out, mesh, materials, row);
    }
    for row in 1..rows {
        vertical(&mut out, mesh, materials, row);
    }
    surfaces(&mut out, mesh, materials, &near);
    out.barrel_cells = board
        .barrels
        .iter()
        .map(|b| barrel_cells(mesh, &near, b))
        .collect::<Result<_, _>>()?;
    for (barrel, cells) in board.barrels.iter().zip(out.barrel_cells.clone()) {
        for cell in cells {
            stamp_barrel(&mut out, (mesh, materials), barrel, cell);
        }
    }
    Ok(out)
}

/// In-plane conductivity of `side` of `cell` on `row`.
fn k_side(mesh: &ThermalMesh, m: &Materials, row: usize, cell: usize, side: Side) -> f64 {
    let base = m.base[row].k_xy;
    if mesh.rows[row].kind != RowKind::Conductor {
        return base;
    }
    let share = match m.mixing {
        Mixing::FaceCoverage => mesh.face_coverage(row, cell, side),
        Mixing::AreaFraction => mesh.area_fraction(row, cell),
    };
    rules::face_conductivity(share, m.copper_on(row).k_xy, base)
}

/// Through-plane conductivity of `cell` on `row`.
pub(crate) fn k_z(mesh: &ThermalMesh, m: &Materials, row: usize, cell: usize) -> f64 {
    let base = m.base[row].k_z;
    if mesh.rows[row].kind != RowKind::Conductor {
        return base;
    }
    rules::conductor_kz(mesh.area_fraction(row, cell), m.copper_on(row).k_z, base)
}

/// Cell width across `side` (the distance between opposite sides), m.
fn width(mesh: &ThermalMesh, cell: usize, side: Side) -> f64 {
    let level = mesh.grid.at(mesh.cells[cell].level);
    if side.is_x() { level.dx_m } else { level.dy_m }
}

/// The fine cells (node, two-point conductance from the coarse cell) across
/// one hanging face.
struct HangingFace {
    fine: Vec<(usize, f64)>,
}

fn in_plane(
    out: &mut BoardNetwork,
    mesh: &ThermalMesh,
    m: &Materials,
    near: &Neighbours,
    row: usize,
) {
    let t = mesh.rows[row].thickness_m;
    let mut positive = vec![0.0f64; out.network.nodes];
    let mut faces = Vec::new();
    for (i, side) in (0..out.cells).flat_map(|i| Side::ALL.map(|side| (i, side))) {
        let mut face = HangingFace { fine: Vec::new() };
        for n in near.across(mesh, i, side) {
            let Some(length) = n.shared_face_m(mesh, i, side) else {
                continue;
            };
            let g = rules::in_plane_conductance(
                t,
                length,
                (0.5 * width(mesh, i, side), k_side(mesh, m, row, i, side)),
                (
                    0.5 * width(mesh, n.cell, side),
                    k_side(mesh, m, row, n.cell, side.opposite()),
                ),
            );
            let (a, b) = (out.node(row, i), out.node(row, n.cell));
            out.network.link(a, b, g);
            if g.is_finite() && g > 0.0 {
                positive[a] += g;
                positive[b] += g;
                if n.jump == 1 {
                    face.fine.push((b, g));
                }
            }
        }
        if face.fine.len() > 1 {
            faces.push(face);
        }
    }
    hanging(&mut out.network, &faces, &positive);
}

/// The fine-to-fine corrections of every hanging face, as the DC engine
/// makes them (`dc_grid::mesh::Hanging`): the coarse cell couples to the
/// conductance-weighted mean of its fine neighbours, exact for a linear
/// field, by a negative coupling `-g_k g_l / sum(g)` between each pair of
/// fine cells. Summed over the faces a node borders, the corrections take
/// at most `dc_grid::network::HANGING_CORRECTION_SHARE` of its positive
/// in-plane conductance; each face keeps one scale, the smallest its nodes
/// allow, so it stays a weighted mean.
fn hanging(net: &mut crate::network::Network, faces: &[HangingFace], positive: &[f64]) {
    let share = dc_grid::network::HANGING_CORRECTION_SHARE;
    let mut raw = vec![0.0f64; positive.len()];
    let mut pairs: Vec<Vec<(usize, usize, f64)>> = Vec::with_capacity(faces.len());
    for face in faces {
        let total: f64 = face.fine.iter().map(|f| f.1).sum();
        let mut out = Vec::new();
        for (k, &(a, ga)) in face.fine.iter().enumerate() {
            for &(b, gb) in &face.fine[k + 1..] {
                let g = ga * gb / total;
                raw[a] += g;
                raw[b] += g;
                out.push((a, b, g));
            }
        }
        pairs.push(out);
    }
    let allowed = |u: usize| {
        if raw[u] > 0.0 {
            (share * positive[u] / raw[u]).min(1.0)
        } else {
            1.0
        }
    };
    for face in pairs {
        let scale = face
            .iter()
            .flat_map(|&(a, b, _)| [allowed(a), allowed(b)])
            .fold(1.0f64, f64::min)
            .max(0.0);
        for (a, b, g) in face {
            net.correct(a, b, scale * g);
        }
    }
}

fn vertical(out: &mut BoardNetwork, mesh: &ThermalMesh, m: &Materials, row: usize) {
    let (upper, lower) = (&mesh.rows[row - 1], &mesh.rows[row]);
    for cell in 0..out.cells {
        let g = rules::vertical_conductance(
            mesh.cells[cell].area_m2,
            (upper.thickness_m, k_z(mesh, m, row - 1, cell)),
            (lower.thickness_m, k_z(mesh, m, row, cell)),
        );
        let (a, b) = (out.node(row - 1, cell), out.node(row, cell));
        out.network.link(a, b, g);
    }
}

fn capacity(out: &mut BoardNetwork, mesh: &ThermalMesh, m: &Materials, row: usize) {
    let t = mesh.rows[row].thickness_m;
    let copper = m.copper_on(row).rho_c;
    for cell in 0..out.cells {
        let f = mesh.area_fraction(row, cell);
        let rho_c = f * copper + (1.0 - f) * m.base[row].rho_c;
        let node = out.node(row, cell);
        out.network.capacity_j_per_k[node] = mesh.cells[cell].area_m2 * t * rho_c;
    }
}

/// Top and bottom faces of every column, and board edges where a cell side
/// has no neighbour.
fn surfaces(out: &mut BoardNetwork, mesh: &ThermalMesh, m: &Materials, near: &Neighbours) {
    let last = out.rows - 1;
    for cell in 0..out.cells {
        let area = mesh.cells[cell].area_m2;
        for (row, face) in [(0, Face::Top), (last, Face::Bottom)] {
            let t = mesh.rows[row].thickness_m;
            out.network.surfaces.push(Surface {
                node: out.node(row, cell),
                face,
                area_m2: area,
                emissivity: None,
                own: None,
                inner_w_per_k: rules::half_row_conductance(area, t, k_z(mesh, m, row, cell)),
            });
        }
        for side in Side::ALL {
            let length = mesh.cells[cell].face_m[side as usize];
            if length <= 0.0 || !near.across(mesh, cell, side).is_empty() {
                continue;
            }
            for row in 0..out.rows {
                let t = mesh.rows[row].thickness_m;
                let k = k_side(mesh, m, row, cell, side);
                out.network.surfaces.push(Surface {
                    node: out.node(row, cell),
                    face: Face::Edge,
                    area_m2: length * t,
                    emissivity: None,
                    own: None,
                    inner_w_per_k: k * length * t / (0.5 * width(mesh, cell, side)),
                });
            }
        }
    }
}

/// The leaf holding `point` (metres), if any.
#[must_use]
pub fn locate(mesh: &ThermalMesh, near: &Neighbours, point: [f64; 2]) -> Option<usize> {
    for level in 0..=near.deepest {
        let lattice = mesh.grid.at(level);
        let ix = ((point[0] - lattice.origin_x_m) / lattice.dx_m).floor() as i64;
        let iy = ((point[1] - lattice.origin_y_m) / lattice.dy_m).floor() as i64;
        if let Some(cell) = near.find((level, ix, iy)) {
            return Some(cell);
        }
    }
    None
}

/// Plating annulus (and core) conductance of a barrel over `length_m`.
#[must_use]
pub fn barrel_conductance(barrel: &ThermalBarrel, m: &Materials, length_m: f64) -> f64 {
    let t = barrel.plating_m.unwrap_or(m.plating_m);
    let r = barrel.radius_m;
    let mut area_k = m.copper_k * PI * ((r + t) * (r + t) - r * r);
    if barrel.filled
        && let Some(k) = m.fill_k
    {
        area_k += k * PI * r * r;
    }
    area_k / length_m
}

/// The cells `barrel`'s wall runs through with their share of it.
///
/// # Errors
/// When a boolean fails.
pub fn barrel_cells(
    mesh: &ThermalMesh,
    near: &Neighbours,
    barrel: &ThermalBarrel,
) -> Result<Vec<(usize, f64)>, ThermalError> {
    let pieces = leaves::cut(&mesh.grid, &mesh.refinement, &barrel.wall)?;
    let mut out: Vec<(usize, f64)> = pieces
        .iter()
        .filter_map(|(key, piece)| Some((near.find(*key)?, piece.area_m2)))
        .filter(|w| w.1 > 0.0)
        .collect();
    let total: f64 = out.iter().map(|w| w.1).sum();
    out.iter_mut().for_each(|w| w.1 /= total);
    Ok(out)
}

/// Links `barrel`'s plating down one cell of its wall, through every row it
/// spans and not only from copper to copper: it touches the laminate all the
/// way, and under a hot pad much of its heat leaves there. (Left out, a part
/// on a via in its pad read 7 % too hot against `tests/convergence.rs`.)
fn stamp_barrel(
    out: &mut BoardNetwork,
    (mesh, m): (&ThermalMesh, &Materials),
    barrel: &ThermalBarrel,
    (cell, share): (usize, f64),
) {
    let (Some(first), Some(last)) = (barrel.rows.first(), barrel.rows.last()) else {
        return;
    };
    for upper in first.0..last.0 {
        let length = 0.5 * (mesh.rows[upper].thickness_m + mesh.rows[upper + 1].thickness_m);
        let g = share * barrel_conductance(barrel, m, length);
        let (a, b) = (out.node(upper, cell), out.node(upper + 1, cell));
        out.network.link(a, b, g);
    }
}
