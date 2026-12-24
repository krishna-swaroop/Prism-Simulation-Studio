//! Between the DC mesh and the thermal network: each DC fragment's
//! Joule power goes to the thermal cells of its row by overlap area, and
//! each fragment's temperature is the overlap-weighted mean of the same
//! cells, so the mapping both ways uses one set of weights. Barrel powers
//! go to the thermal nodes at the hole on the two rows each segment joins,
//! half to each; a barrel's temperature is the mean over its spanned rows.
//!
//! The weights of a fragment sum to one, so the mapped power equals the DC
//! engine's per-fragment power exactly (to rounding).

use crate::assemble::{BoardNetwork, locate};
use crate::board::ThermalBoard;
use crate::error::ThermalError;
use crate::leaves;
use crate::mesh::{Neighbours, ThermalMesh};
use board_model::model::BoardModel;
use board_model::poly::Region;
use dc_grid::circuit::{BarrelSegment, ResistivityScale};
use dc_grid::cutcell;
use dc_grid::mesh::Mesh;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// The weights between one DC mesh and one thermal network.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DcMap {
    /// Per DC fragment, (thermal node, weight); weights sum to one. Empty
    /// for a fragment on a slice that is not a thermal row or off the mesh.
    pub fragment: Vec<Vec<(usize, f64)>>,
    /// Per hole, the thermal nodes at its wall on its spanned rows, with
    /// their share of it.
    pub barrel: BTreeMap<u32, Vec<(usize, f64)>>,
    /// Per (hole, slice key), the thermal nodes at the wall there, with their
    /// share of it.
    pub land: BTreeMap<(u32, String), Vec<(usize, f64)>>,
    /// Fragments that found no thermal cell.
    pub unmapped: usize,
}

/// Weights for `dc` (cut on `model`'s planes) onto `net` over `mesh`.
///
/// # Errors
/// When a boolean fails.
pub fn build(
    board: &ThermalBoard,
    mesh: &ThermalMesh,
    net: &BoardNetwork,
    (dc, model): (&Mesh, &BoardModel),
) -> Result<DcMap, ThermalError> {
    let near = Neighbours::new(mesh);
    let row_of: BTreeMap<&str, usize> = mesh
        .rows
        .iter()
        .enumerate()
        .map(|(i, r)| (r.key.as_str(), i))
        .collect();
    let weights = |fragment: &cutcell::Fragment| {
        let plane = model.planes.get(fragment.plane as usize);
        let row = plane.and_then(|p| row_of.get(p.slice_key.as_str()));
        let Some(&row) = row else {
            return Ok(Vec::new());
        };
        let cells = fragment_weights(mesh, &near, dc, fragment)?;
        Ok(cells
            .into_iter()
            .map(|(c, w)| (net.node(row, c), w))
            .collect())
    };
    let fragment: Result<Vec<Vec<(usize, f64)>>, ThermalError> =
        dc.fragments.par_iter().map(weights).collect();
    let mut out = DcMap {
        fragment: fragment?,
        ..DcMap::default()
    };
    out.unmapped = out.fragment.iter().filter(|w| w.is_empty()).count();
    for (barrel, cells) in board.barrels.iter().zip(&net.barrel_cells) {
        if cells.is_empty() {
            continue;
        }
        let per_row = 1.0 / barrel.rows.len() as f64;
        let mut whole = Vec::with_capacity(cells.len() * barrel.rows.len());
        for &(r, _) in &barrel.rows {
            let land: Vec<(usize, f64)> = cells.iter().map(|&(c, w)| (net.node(r, c), w)).collect();
            whole.extend(land.iter().map(|&(n, w)| (n, w * per_row)));
            out.land
                .insert((barrel.hole, mesh.rows[r].key.clone()), land);
        }
        out.barrel.insert(barrel.hole, whole);
    }
    Ok(out)
}

/// The thermal cells under one fragment with their share of its area.
fn fragment_weights(
    mesh: &ThermalMesh,
    near: &Neighbours,
    dc: &Mesh,
    fragment: &cutcell::Fragment,
) -> Result<Vec<(usize, f64)>, ThermalError> {
    let rect = cutcell::cell_rect(&dc.grid, fragment.level, fragment.cell);
    let corner = |x: f64, y: f64| locate(mesh, near, [x / 1e9, y / 1e9]);
    let inset = 1.0;
    let corners = [
        corner(rect.min_x + inset, rect.min_y + inset),
        corner(rect.max_x - inset, rect.min_y + inset),
        corner(rect.min_x + inset, rect.max_y - inset),
        corner(rect.max_x - inset, rect.max_y - inset),
    ];
    if let Some(first) = corners[0]
        && corners.iter().all(|c| *c == Some(first))
    {
        return Ok(vec![(first, 1.0)]);
    }
    let region: Region = match &fragment.outline {
        Some(polygon) => vec![polygon.clone()],
        None => vec![vec![rect.ring()]],
    };
    let pieces = leaves::cut(&mesh.grid, &mesh.refinement, &region)?;
    let mut weights: Vec<(usize, f64)> = pieces
        .iter()
        .filter_map(|(key, piece)| Some((near.find(*key)?, piece.area_m2)))
        .filter(|&(_, a)| a > 0.0)
        .collect();
    let total: f64 = weights.iter().map(|w| w.1).sum();
    if total > 0.0 {
        weights.iter_mut().for_each(|w| w.1 /= total);
        return Ok(weights);
    }
    // A sliver with no area inside the board: its representative point.
    Ok(locate(mesh, near, fragment.point_m)
        .map(|c| vec![(c, 1.0)])
        .unwrap_or_default())
}

impl DcMap {
    /// Node heat from per-fragment powers and barrel segment powers, W.
    #[must_use]
    pub fn heat(
        &self,
        nodes: usize,
        fragment_w: &[f64],
        barrels: &[(BarrelSegment, f64)],
    ) -> (Vec<f64>, f64) {
        let mut q = vec![0.0; nodes];
        let mut lost = 0.0;
        for (weights, &p) in self.fragment.iter().zip(fragment_w) {
            // Shares below one (power routed off the board's cells) are lost.
            lost += p * (1.0 - weights.iter().map(|w| w.1).sum::<f64>());
            for &(node, w) in weights {
                q[node] += p * w;
            }
        }
        for (segment, p) in barrels {
            let ends = [
                self.land
                    .get(&(segment.hole, segment.upper_slice_key.clone())),
                self.land
                    .get(&(segment.hole, segment.lower_slice_key.clone())),
            ];
            match ends {
                [Some(a), Some(b)] => {
                    for &(node, w) in a.iter().chain(b) {
                        q[node] += 0.5 * p * w;
                    }
                }
                _ => lost += p,
            }
        }
        (q, lost)
    }

    /// Per-fragment and per-barrel temperatures from node temperatures.
    #[must_use]
    pub fn temperatures(&self, node_c: &[f64], fallback_c: f64) -> (Vec<f64>, BTreeMap<u32, f64>) {
        let fragment = self
            .fragment
            .iter()
            .map(|weights| {
                if weights.is_empty() {
                    fallback_c
                } else {
                    weights.iter().map(|&(n, w)| w * node_c[n]).sum()
                }
            })
            .collect();
        let barrel = self
            .barrel
            .iter()
            .map(|(&hole, nodes)| {
                let mean = nodes.iter().map(|&(n, w)| w * node_c[n]).sum();
                (hole, mean)
            })
            .collect();
        (fragment, barrel)
    }
}

/// Resistivity factors `rho(T) / rho(T_ref_run)` for the DC solve:
/// `(1 + a (T - T0)) / (1 + a (T_run - T0))`, with `T_run` the board
/// temperature the DC engine's slice resistivities already hold.
#[must_use]
pub fn scale(
    (fragment_c, barrel_c): (&[f64], &BTreeMap<u32, f64>),
    coefficient_per_k: f64,
    reference_c: f64,
    run_c: f64,
) -> ResistivityScale {
    let base = 1.0 + coefficient_per_k * (run_c - reference_c);
    let factor = |t: f64| ((1.0 + coefficient_per_k * (t - reference_c)) / base).max(1e-3);
    ResistivityScale {
        fragment: fragment_c.iter().map(|&t| factor(t)).collect(),
        barrel: barrel_c.iter().map(|(&h, &t)| (h, factor(t))).collect(),
    }
}
