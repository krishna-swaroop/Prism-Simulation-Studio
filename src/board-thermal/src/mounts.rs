//! What holds the board and its parts at fixed temperatures: mounts on an
//! area, screws and standoffs through holes, heatsinks and heat straps, and
//! the heat that leaves through each.

use crate::assemble::{self, Materials};
use crate::board::ThermalBoard;
use crate::components::{self, Placed};
use crate::error::ThermalError;
use crate::model::Model;
use crate::network::Face;
use crate::rules;
use crate::stack::RowKind;
use board_model::NM_PER_M;
use board_model::poly::{self, Region};
use dc_grid::rails::pad_key;
use sim_contracts::{
    HoleContact, SinkHeat, ThermalEnvironment, ThermalMount, ThermalRegion, split_ref,
};
use std::ops::Range;

/// Holes of a part within this share of its widest are as wide.
const AS_WIDE: f64 = 0.99;

/// What a [`Held`] belongs to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Holder {
    /// A mount's id.
    Mount(String),
    /// The part a heatsink or strap sits on.
    Part(String),
}

/// One mount or heatsink in the network.
#[derive(Clone, Debug, PartialEq)]
pub struct Held {
    pub by: Holder,
    pub temperature_c: f64,
    /// A heatsink in the air: held at whatever the ambient is.
    pub to_air: bool,
    /// Its ties in the network.
    pub ties: Range<usize>,
}

/// A piece of an outer face something presses on.
#[derive(Clone, Debug, PartialEq)]
pub struct Spot {
    pub face: Face,
    /// The row it touches.
    pub row: usize,
    /// nm.
    pub region: Region,
}

/// The outermost row of `face`, and its outermost copper row (another one
/// under a solder mask).
fn rows(board: &ThermalBoard, face: Face) -> (usize, usize) {
    let mut copper = (0..board.rows.len()).filter(|&r| board.rows[r].kind == RowKind::Conductor);
    match face {
        Face::Bottom => {
            let last = board.rows.len().saturating_sub(1);
            (last, copper.next_back().unwrap_or(last))
        }
        _ => (0, copper.next().unwrap_or(0)),
    }
}

/// The faces a contract `face` names; both when absent.
fn faces(given: Option<&str>) -> &'static [Face] {
    match given {
        Some("top") => &[Face::Top],
        Some(_) => &[Face::Bottom],
        None => &[Face::Top, Face::Bottom],
    }
}

fn refdes(reference: &str) -> &str {
    split_ref(reference).map_or(reference, |(_, r)| r)
}

/// The copper of `pin` on the outer faces `region` allows.
fn pad(board: &ThermalBoard, region: &ThermalRegion, pin: &str) -> Vec<Spot> {
    let key = pad_key(pin);
    let part = key.split('.').next().unwrap_or(&key);
    let mut out = Vec::new();
    for &face in faces(region.face.as_deref()) {
        let row = rows(board, face).1;
        let pads = board.pads.get(part).into_iter().flatten();
        let own = pads.filter(|p| p.0 == row && p.1 == key);
        out.extend(own.map(|p| Spot {
            face,
            row,
            region: p.2.clone(),
        }));
    }
    out
}

/// The box round a part's pads: on the copper of its own side, or on the
/// other face of the board when `region` says so.
fn under(board: &ThermalBoard, region: &ThermalRegion, part: &str) -> Option<Spot> {
    let (own, area) = components::footprint(board.pads.get(refdes(part))?)?;
    let side = components::outer_face(own, board.rows.len());
    let face = region.face.as_deref().map_or(side, |f| faces(Some(f))[0]);
    Some(Spot {
        face,
        row: if face == side {
            own
        } else {
            rows(board, face).0
        },
        region: area,
    })
}

/// The least width of a hole, m.
fn width_m(hole: &Region) -> f64 {
    poly::region_bounds(hole).map_or(0.0, |b| {
        (b.max_x - b.min_x).min(b.max_y - b.min_y) / NM_PER_M
    })
}

/// The rings a screw through `contact`'s hole presses on: straight on the
/// copper of the hole's own pad, which the solder mask leaves bare, and on the
/// board's surface elsewhere.
fn screw(
    board: &ThermalBoard,
    contact: &HoleContact,
    wrong: &dyn Fn(String) -> ThermalError,
) -> Result<Vec<Spot>, ThermalError> {
    let part = refdes(&contact.component);
    let holes = board.holes.get(part).map_or(&[][..], Vec::as_slice);
    let widest = holes.iter().map(width_m).fold(0.0, f64::max);
    if widest <= 0.0 {
        return Err(wrong(format!("part {} has no hole", contact.component)));
    }
    let ring_m = 0.5 * (contact.contact_diameter_m - widest);
    if ring_m <= 0.0 {
        return Err(wrong(format!(
            "a contact {:.2} mm wide falls through {}'s {:.2} mm hole",
            contact.contact_diameter_m * 1e3,
            contact.component,
            widest * 1e3
        )));
    }
    let tolerance = board.notes.chord_tolerance_nm;
    let ring =
        |hole: &Region| poly::difference(&poly::grow(hole, ring_m * NM_PER_M, tolerance)?, hole);
    let mut out = Vec::new();
    for hole in holes.iter().filter(|h| width_m(h) >= AS_WIDE * widest) {
        let ring = ring(hole)?;
        for &face in faces(contact.face.as_deref()) {
            let (outer, copper) = rows(board, face);
            let pads = board.pads.get(part).into_iter().flatten();
            let bare: Region = pads
                .filter(|p| p.0 == copper)
                .flat_map(|p| p.2.clone())
                .collect();
            let bare = poly::union(&bare)?;
            let pieces = [
                (copper, poly::intersect(&ring, &bare)?),
                (outer, poly::difference(&ring, &bare)?),
            ];
            out.extend(pieces.map(|(row, region)| Spot { face, row, region }));
        }
    }
    Ok(out)
}

/// Everything `mount` presses on.
///
/// # Errors
/// A pad, part or hole the board does not have, or a mount that touches
/// nothing.
pub fn spots(mount: &ThermalMount, board: &ThermalBoard) -> Result<Vec<Spot>, ThermalError> {
    let wrong = |what: String| ThermalError::Input(format!("mount {}: {what}", mount.id));
    let region = &mount.region;
    let mut out = Vec::new();
    for pin in region.pads.iter().flatten() {
        let found = pad(board, region, pin);
        if found.is_empty() {
            return Err(wrong(format!("the board has no pad {pin} on that face")));
        }
        out.extend(found);
    }
    for part in region.components.iter().flatten() {
        let found = under(board, region, part);
        out.push(found.ok_or_else(|| wrong(format!("the board has no part {part}")))?);
    }
    for contact in region.holes.iter().flatten() {
        out.extend(screw(board, contact, &wrong)?);
    }
    if let Some(points) = &region.polygon {
        let ring = points.iter().map(|p| [p.x_m * NM_PER_M, p.y_m * NM_PER_M]);
        let area = poly::union(&vec![vec![ring.collect()]])?;
        let face = faces(Some(region.face.as_deref().unwrap_or("bottom")))[0];
        out.push(Spot {
            face,
            row: rows(board, face).0,
            region: area,
        });
    }
    for spot in &mut out {
        // Not over the board's edge, nor over a hole.
        spot.region = poly::intersect(&spot.region, &board.outline)?;
    }
    out.retain(|s| !s.region.is_empty());
    if out.is_empty() {
        return Err(wrong("it touches no part of the board".into()));
    }
    Ok(out)
}

/// Area a mount takes out of the air: face, cell, m^2.
pub type Covered = Vec<(Face, usize, f64)>;

/// Holds the board at its mounts and the parts at their heatsinks: each cell
/// under a mount takes its share of the resistance and its own contact, in
/// series with half its row.
///
/// # Errors
/// A mount or heatsink on something the board does not have.
pub fn hold(
    given: &ThermalEnvironment,
    model: &mut Model,
    materials: &Materials,
) -> Result<Covered, ThermalError> {
    let mut covered = Covered::new();
    let mut held = heatsinks(model);
    for mount in given.mounts.iter().flatten() {
        let first = model.net.network.ties.len();
        let mut pieces = Vec::new();
        for spot in spots(mount, &model.board)? {
            let cells = components::areas(&model.mesh, &spot.region)?;
            pieces.extend(cells.into_iter().map(|c| (spot.face, spot.row, c)));
        }
        let total: f64 = pieces.iter().map(|p| p.2.1).sum();
        for (face, row, (cell, area)) in pieces {
            let k = assemble::k_z(&model.mesh, materials, row, cell);
            let half = rules::half_row_conductance(area, model.mesh.rows[row].thickness_m, k);
            let contact = mount.contact_k_m2_per_w.unwrap_or(0.0);
            let r = (mount.resistance_k_per_w * total + contact) / area + 1.0 / half;
            let node = model.net.node(row, cell);
            model.net.network.tie(node, 1.0 / r, mount.temperature_c);
            covered.push((face, cell, area));
        }
        held.push(Held {
            by: Holder::Mount(mount.id.clone()),
            temperature_c: mount.temperature_c,
            to_air: false,
            ties: first..model.net.network.ties.len(),
        });
    }
    for sink in given.attachments.iter().flatten() {
        let part = refdes(&sink.component);
        let placed = model.placed.iter().find(|p| p.component == part);
        let placed = placed.ok_or_else(|| {
            ThermalError::Input(format!("attachment: no part {}", sink.component))
        })?;
        let network = &mut model.net.network;
        let first = network.ties.len();
        for (node, share) in contact_nodes(placed) {
            network.tie(node, share / sink.resistance_k_per_w, sink.sink_c);
        }
        held.push(Held {
            by: Holder::Part(part.to_owned()),
            temperature_c: sink.sink_c,
            to_air: false,
            ties: first..network.ties.len(),
        });
    }
    model.held = held;
    Ok(covered)
}

/// The heatsinks to the air that parts' own models brought.
fn heatsinks(model: &Model) -> Vec<Held> {
    let part = |node| model.placed.iter().find(|p| p.case == Some(node));
    let ties = model.net.network.ties.iter().enumerate();
    ties.filter_map(|(i, tie)| {
        Some(Held {
            by: Holder::Part(part(tie.node)?.component.clone()),
            temperature_c: tie.temperature_c,
            to_air: true,
            ties: i..i + 1,
        })
    })
    .collect()
}

/// Where a strap holds a part: its case, else its junction, else the board
/// under it.
fn contact_nodes(placed: &Placed) -> Vec<(usize, f64)> {
    match placed.case.or(placed.junction) {
        Some(node) => vec![(node, 1.0)],
        None => placed.footprint.clone(),
    }
}

/// The heat out through everything `model` is held by at node temperatures
/// `t`; `name` gives a part's full reference.
#[must_use]
pub fn heat(model: &Model, t: &[f64], name: &dyn Fn(&str) -> String) -> Vec<SinkHeat> {
    let of = |h: &Held| {
        let ties = &model.net.network.ties[h.ties.clone()];
        let flow = ties
            .iter()
            .map(|x| x.conductance_w_per_k * (t[x.node] - x.temperature_c));
        let (mount, component) = match &h.by {
            Holder::Mount(id) => (Some(id.clone()), None),
            Holder::Part(part) => (None, Some(name(part))),
        };
        SinkHeat {
            mount,
            component,
            temperature_c: h.temperature_c,
            heat_w: flow.sum(),
            contact_max_c: ties.iter().map(|x| t[x.node]).fold(f64::MIN, f64::max),
        }
    };
    model.held.iter().map(of).collect()
}
