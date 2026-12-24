//! Component heat sources and their compact models.
//!
//! A component's footprint is the bounding box of its pads on the row that
//! holds most of them (its mounting side); its weights are the box's
//! overlap with the thermal cells of that row.
//!
//! - Pads: the power enters evenly over the pads on the mounting side, where
//!   the part is soldered. The laminate between pads takes none: a tenth of a
//!   watt into 0.2 mm of bare laminate would read as a hot spot of a hundred
//!   kelvin that no part makes.
//! - Uniform: the power spreads over the footprint by area, laminate too.
//! - Two-resistor: a junction node takes the power; `1/theta_jb` joins it
//!   to its soldered pads (split by area), `1/theta_jc` to a case node, and a
//!   heatsink adds `1/theta_sa` from the case to ambient.
//! - Pad-resolved: a junction node joined to each pad group's cells
//!   through that group's resistance, split by pad area, and to a case node
//!   when the model has a `theta_jc`.
//!
//! A case faces the air with its body's outer face and sides; without a body
//! size, with the box round its pads and no sides.
//!
//! A part's own heat capacity is half on its case and half on the metal it is
//! built on: at the junction, or in a pad-resolved model on the pads the
//! junction is best joined to, since a tab or exposed pad is soldered to them.

use crate::assemble::BoardNetwork;
use crate::board::ThermalBoard;
use crate::error::ThermalError;
use crate::leaves;
use crate::mesh::{Neighbours, ThermalMesh};
use crate::mounts::Covered;
use crate::network::{CaseFace, Face, Surface};
use board_model::NM_PER_M;
use board_model::poly::{self, Rect, Region};

/// A component's thermal model.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CompactModel {
    Pads,
    Uniform,
    TwoResistor {
        theta_jc_k_per_w: f64,
        theta_jb_k_per_w: f64,
        theta_sa_k_per_w: Option<f64>,
    },
    PadResolved {
        /// (pad keys `REFDES.PAD`, resistance K/W).
        groups: Vec<(Vec<String>, f64)>,
        theta_jc_k_per_w: Option<f64>,
    },
}

impl CompactModel {
    /// Whether the part has a case that faces the air.
    #[must_use]
    pub fn has_case(&self) -> bool {
        match self {
            Self::TwoResistor { .. } => true,
            Self::PadResolved {
                theta_jc_k_per_w, ..
            } => theta_jc_k_per_w.is_some(),
            Self::Pads | Self::Uniform => false,
        }
    }
}

/// The size of a part's body, m; `[x, y]` as it sits on the board.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Body {
    pub size_m: [f64; 2],
    pub height_m: f64,
}

/// Power dissipated in one component.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HeatSource {
    pub component: String,
    pub power_w: f64,
    pub model: CompactModel,
    /// Emissivity of the case; `None`: that of the board face under it.
    #[serde(default)]
    pub emissivity: Option<f64>,
    /// Heat capacity of the part itself; see the module on where it is.
    #[serde(default)]
    pub heat_capacity_j_per_k: f64,
    /// Size of the body; `None`: the box round the pads, and no sides.
    #[serde(default)]
    pub body: Option<Body>,
}

/// Where a source sits in the network.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Placed {
    pub component: String,
    pub row: usize,
    /// Footprint box, metres: [min x, min y, max x, max y].
    pub footprint_m: [f64; 4],
    /// (node, share of the footprint area).
    pub footprint: Vec<(usize, f64)>,
    pub junction: Option<usize>,
    pub case: Option<usize>,
    /// The board surface the case takes out of the air: (node, m^2).
    pub shade: Vec<(usize, f64)>,
    /// Where the power goes: (node, share), shares summing to one.
    pub heat: Vec<(usize, f64)>,
}

/// Adds `sources` to `net` and returns where each went and the node heat.
///
/// # Errors
/// [`ThermalError::Input`] for a component without pads on the mesh.
pub fn place(
    board: &ThermalBoard,
    mesh: &ThermalMesh,
    net: &mut BoardNetwork,
    sources: &[HeatSource],
) -> Result<Vec<Placed>, ThermalError> {
    let near = Neighbours::new(mesh);
    let mut out = Vec::with_capacity(sources.len());
    for source in sources {
        let pads = board.pads.get(&source.component).ok_or_else(|| {
            ThermalError::Input(format!("component {} has no pads", source.component))
        })?;
        let row = mounting_row(pads);
        let on_row: Vec<&(usize, String, Region)> = pads.iter().filter(|p| p.0 == row).collect();
        let bounds = poly::region_bounds(&on_row.iter().flat_map(|p| p.2.clone()).collect())
            .ok_or_else(|| {
                ThermalError::Input(format!("component {} has empty pads", source.component))
            })?;
        let footprint = weights(mesh, &near, net, row, &vec![vec![bounds.ring()]])?;
        if footprint.is_empty() {
            return Err(ThermalError::Input(format!(
                "component {} lies off the board",
                source.component
            )));
        }
        let mut placed = Placed {
            component: source.component.clone(),
            row,
            footprint_m: [bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y]
                .map(|v| v / NM_PER_M),
            footprint,
            junction: None,
            case: None,
            shade: Vec::new(),
            heat: Vec::new(),
        };
        let soldered = soldered(board, row, &on_row)?;
        let metal = stamp(
            mesh,
            &near,
            net,
            (source, &mut placed),
            (&on_row, &soldered, &bounds),
        )?;
        let top = placed.case.or(placed.junction).map(|n| vec![(n, 1.0)]);
        for (node, share) in metal.iter().chain(top.as_ref().unwrap_or(&metal)) {
            net.network.capacity_j_per_k[*node] += 0.5 * share * source.heat_capacity_j_per_k;
        }
        out.push(placed);
    }
    Ok(out)
}

/// The pads' bounding box on the part's mounting row, with that row; `None`
/// for a part without pads.
#[must_use]
pub fn footprint(pads: &[(usize, String, Region)]) -> Option<(usize, Region)> {
    let row = mounting_row(pads);
    let on_row = pads.iter().filter(|p| p.0 == row);
    let bounds = poly::region_bounds(&on_row.flat_map(|p| p.2.clone()).collect())?;
    Some((row, vec![vec![bounds.ring()]]))
}

/// The mesh cells `region` (nm) meets, with the area in each, m^2.
///
/// # Errors
/// When a boolean fails.
pub fn areas(mesh: &ThermalMesh, region: &Region) -> Result<Vec<(usize, f64)>, ThermalError> {
    let near = Neighbours::new(mesh);
    Ok(leaves::cut(&mesh.grid, &mesh.refinement, region)?
        .iter()
        .filter_map(|(k, p)| Some((near.find(*k)?, p.area_m2)))
        .filter(|w| w.1 > 0.0)
        .collect())
}

/// Takes the board surface under each mount (`held`) and each part with a
/// case out of the air: its case faces the air there instead. A case held by a
/// heatsink (its model's or a strap) loses its heat through that alone.
pub fn cover(mesh: &ThermalMesh, net: &mut BoardNetwork, placed: &[Placed], held: &Covered) {
    let board_nodes = net.rows * net.cells;
    let mut covered = std::collections::BTreeMap::new();
    for &(face, cell, area) in held {
        *covered.entry((face, cell)).or_insert(0.0) += area;
    }
    for part in placed.iter().filter(|p| p.case.is_some()) {
        let face = outer_face(part.row, net.rows);
        for &(node, area) in &part.shade {
            *covered.entry((face, node % net.cells)).or_insert(0.0) += area;
        }
    }
    let tied: std::collections::BTreeSet<usize> = net.network.ties.iter().map(|t| t.node).collect();
    let cells = net.cells;
    net.network.surfaces.retain_mut(|s| {
        if s.node >= board_nodes {
            return !tied.contains(&s.node);
        }
        let Some(area) = covered.get(&(s.face, s.node % cells)) else {
            return true;
        };
        let open = 1.0 - (area / mesh.cells[s.node % cells].area_m2).min(1.0);
        s.area_m2 *= open;
        s.inner_w_per_k *= open;
        open > 0.0
    });
}

/// The board face nearer `row`.
pub(crate) fn outer_face(row: usize, rows: usize) -> Face {
    if 2 * row < rows {
        Face::Top
    } else {
        Face::Bottom
    }
}

/// The row with most pads; the upper one on a tie.
fn mounting_row(pads: &[(usize, String, Region)]) -> usize {
    let mut counts: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    for p in pads {
        *counts.entry(p.0).or_default() += 1;
    }
    counts
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
        .map_or(0, |(&r, _)| r)
}

/// Thermal nodes of `row` under `region` (nm), with the area in each, m^2.
fn covered(
    mesh: &ThermalMesh,
    near: &Neighbours,
    net: &BoardNetwork,
    row: usize,
    region: &Region,
) -> Result<Vec<(usize, f64)>, ThermalError> {
    Ok(leaves::cut(&mesh.grid, &mesh.refinement, region)?
        .iter()
        .filter_map(|(k, p)| Some((net.node(row, near.find(*k)?), p.area_m2)))
        .filter(|w| w.1 > 0.0)
        .collect())
}

/// Thermal nodes of `row` under `region` (nm), with area shares.
fn weights(
    mesh: &ThermalMesh,
    near: &Neighbours,
    net: &BoardNetwork,
    row: usize,
    region: &Region,
) -> Result<Vec<(usize, f64)>, ThermalError> {
    let mut out = covered(mesh, near, net, row, region)?;
    let total: f64 = out.iter().map(|w| w.1).sum();
    if total > 0.0 {
        out.iter_mut().for_each(|w| w.1 /= total);
    }
    Ok(out)
}

/// Ties the part's junction to a case that faces the air.
fn stamp_case(
    mesh: &ThermalMesh,
    near: &Neighbours,
    net: &mut BoardNetwork,
    (source, placed, junction): (&HeatSource, &mut Placed, usize),
    (theta_jc, bounds): (f64, &Rect),
) -> Result<(), ThermalError> {
    let pads_m = [bounds.max_x - bounds.min_x, bounds.max_y - bounds.min_y].map(|v| v / NM_PER_M);
    let [x, y] = source.body.map_or(pads_m, |b| b.size_m);
    let middle = [
        0.5 * (bounds.min_x + bounds.max_x),
        0.5 * (bounds.min_y + bounds.max_y),
    ];
    let half = [x, y].map(|v| 0.5 * v * NM_PER_M);
    let under = Rect {
        min_x: middle[0] - half[0],
        min_y: middle[1] - half[1],
        max_x: middle[0] + half[0],
        max_y: middle[1] + half[1],
    };
    placed.shade = covered(mesh, near, net, placed.row, &vec![vec![under.ring()]])?;
    let case = net.network.add_node();
    net.network.link(junction, case, 1.0 / theta_jc);
    let height_m = source.body.map_or(0.0, |b| b.height_m);
    let outer = (x * y, CaseFace::Outer { size_m: [x, y] });
    let sides = (2.0 * (x + y) * height_m, CaseFace::Sides { height_m });
    let face = match outer_face(placed.row, net.rows) {
        Face::Bottom => Face::CaseBottom,
        _ => Face::Case,
    };
    let exposed = [outer, sides].into_iter().filter(|s| s.0 > 0.0);
    net.network
        .surfaces
        .extend(exposed.map(|(area_m2, own)| Surface {
            node: case,
            face,
            area_m2,
            emissivity: source.emissivity,
            own: Some(own),
            inner_w_per_k: f64::INFINITY,
        }));
    placed.case = Some(case);
    Ok(())
}

/// The copper of `pads` on `row`. A pad's own outline still holds the drill
/// of a via or pin in it, and heat put there would sit in the empty hole.
fn soldered(board: &ThermalBoard, row: usize, pads: &[&PadCopper]) -> Result<Region, ThermalError> {
    let outline = poly::union(&pads.iter().flat_map(|p| p.2.clone()).collect::<Region>())?;
    // Only the copper round the part: the whole row's would be slow to cut.
    let metal = match (board.copper.get(row), poly::region_bounds(&outline)) {
        (Some(copper), Some(bounds)) => {
            poly::intersect(&outline, &poly::clip_rect(copper, &bounds)?)?
        }
        _ => Region::new(),
    };
    Ok(if metal.is_empty() { outline } else { metal })
}

/// Joins the part to the board, and gives the nodes of the metal it is built
/// on, with shares.
fn stamp(
    mesh: &ThermalMesh,
    near: &Neighbours,
    net: &mut BoardNetwork,
    (source, placed): (&HeatSource, &mut Placed),
    (pads, soldered, bounds): (&[&PadCopper], &Region, &Rect),
) -> Result<Vec<(usize, f64)>, ThermalError> {
    let (to_pads, theta_jc) = match &source.model {
        CompactModel::Pads | CompactModel::Uniform => {
            placed.heat = if matches!(source.model, CompactModel::Pads) {
                weights(mesh, near, net, placed.row, soldered)?
            } else {
                placed.footprint.clone()
            };
            for &(node, w) in &placed.heat {
                net.network.source_w[node] += source.power_w * w;
            }
            return Ok(placed.heat.clone());
        }
        CompactModel::TwoResistor {
            theta_jc_k_per_w,
            theta_jb_k_per_w,
            ..
        } => {
            let under = weights(mesh, near, net, placed.row, soldered)?;
            (vec![(under, *theta_jb_k_per_w)], Some(*theta_jc_k_per_w))
        }
        CompactModel::PadResolved {
            groups,
            theta_jc_k_per_w,
        } => {
            let under =
                |keys: &[String]| group(mesh, near, net, (source, placed.row), (pads, keys));
            let groups = groups.iter().map(|(keys, r)| Ok((under(keys)?, *r)));
            let groups = groups.collect::<Result<Vec<_>, ThermalError>>()?;
            (groups, *theta_jc_k_per_w)
        }
    };
    let junction = net.network.add_node();
    net.network.source_w[junction] += source.power_w;
    placed.heat = vec![(junction, 1.0)];
    placed.junction = Some(junction);
    for (nodes, theta) in &to_pads {
        for (node, w) in nodes {
            net.network.link(junction, *node, w / theta);
        }
    }
    if let Some(theta_jc) = theta_jc {
        stamp_case(
            mesh,
            near,
            net,
            (source, placed, junction),
            (theta_jc, bounds),
        )?;
    }
    if let CompactModel::TwoResistor {
        theta_sa_k_per_w: Some(theta),
        ..
    } = source.model
        && let Some(node) = placed.case
    {
        net.network.ties.push(crate::network::Tie {
            node,
            conductance_w_per_k: 1.0 / theta,
            // Filled with the ambient by `set_ambient`.
            temperature_c: f64::NAN,
        });
    }
    let best = to_pads.into_iter().min_by(|a, b| a.1.total_cmp(&b.1));
    Ok(match (&source.model, best) {
        (CompactModel::PadResolved { .. }, Some((nodes, _))) => nodes,
        _ => placed.heat.clone(),
    })
}

/// A pad's row, key `REFDES.PAD` and copper.
type PadCopper = (usize, String, Region);

/// The nodes under one group of a part's pads, with area shares.
fn group(
    mesh: &ThermalMesh,
    near: &Neighbours,
    net: &BoardNetwork,
    (source, row): (&HeatSource, usize),
    (pads, keys): (&[&PadCopper], &[String]),
) -> Result<Vec<(usize, f64)>, ThermalError> {
    let region: Region = pads
        .iter()
        .filter(|p| keys.contains(&p.1))
        .flat_map(|p| p.2.clone())
        .collect();
    let under = weights(mesh, near, net, row, &region)?;
    if under.is_empty() {
        return Err(ThermalError::Input(format!(
            "component {}: its thermal model names pads the board does not have: {}",
            source.component,
            keys.join(", ")
        )));
    }
    Ok(under)
}

/// Sets every tie still waiting for the ambient (heatsinks) to `ambient_c`.
pub fn set_ambient(net: &mut BoardNetwork, ambient_c: f64) {
    for tie in &mut net.network.ties {
        if tie.temperature_c.is_nan() {
            tie.temperature_c = ambient_c;
        }
    }
}
