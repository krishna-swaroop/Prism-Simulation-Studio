//! A PEEC network from a `dc-grid` cut-cell mesh: the DC engine's own branches, given geometry.
//!
//! - Nodes are the mesh's unknowns: fragments, with pad and via contacts
//!   merged as the DC engine merges them.
//! - Each mesh link is a branch with the DC engine's conductance
//!   ([`dc_grid::network::conductor_branches`]), so at `f = 0` the network
//!   is the DC engine's. Its partial inductance is a zero-thickness
//!   sheet bar along the link's axis from one fragment's representative
//!   point to the other's, as wide as the shared face, at the plane's
//!   mid-depth (cut cells by their shared width and centroid distance).
//! - A refined mesh's hanging-face corrections (negative conductances
//!   between fine fragments) are resistive branches with no partial
//!   inductance.
//! - Each barrel segment ([`dc_grid::circuit::barrel_segments`]) is a tube
//!   from the finished radius out by its plating, centred on the drill
//!   wall, with the DC engine's resistance.

use crate::kernel::{Axis, Bar, Barrel, Element, KernelError};
use crate::multiport::Skin;
use crate::network::{Branch, Network};
use board_model::model::{BoardModel, ConductorSlice};
use dc_grid::circuit::{BarrelSegment, Plating, barrel_segments};
use dc_grid::cutcell::Side;
use dc_grid::mesh::Mesh;
use std::collections::BTreeMap;

/// Shorter links than this (m) get no bar (a degenerate cut cell).
const MIN_LENGTH: f64 = 1e-9;

/// The sheet bar of the link from fragment `i` across `n`, oriented so its
/// current runs along the positive axis; `None` for a degenerate link. The
/// second value tells whether the branch runs `j → i` (reversed).
fn link_bar(
    mesh: &Mesh,
    (i, n): (usize, &dc_grid::mesh::Neighbour),
    z: f64,
) -> Result<(Option<Element>, bool), KernelError> {
    let (p, q) = (
        mesh.fragments[i].point_m,
        mesh.fragments[n.other as usize].point_m,
    );
    let (axis, k, o) = if n.side.is_x() {
        (Axis::X, 0, 1)
    } else {
        (Axis::Y, 1, 0)
    };
    let reversed = q[k] < p[k];
    let (lo, hi) = if reversed { (q[k], p[k]) } else { (p[k], q[k]) };
    if hi - lo < MIN_LENGTH || n.shared_m <= 0.0 {
        return Ok((None, false));
    }
    let c = 0.5 * (p[o] + q[o]);
    let mut min = [0.0, 0.0, z];
    let mut max = [0.0, 0.0, z];
    min[k] = lo;
    max[k] = hi;
    min[o] = c - n.shared_m / 2.0;
    max[o] = c + n.shared_m / 2.0;
    Ok((Some(Bar::new(min, max, axis)?.into()), reversed))
}

/// What a network branch stands for on the board.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// Mesh link, by the fragments its positive current runs from and to,
    /// across `side` of the first one's cell.
    Link { from: u32, to: u32, side: Side },
    /// A hanging face's correction: no copper of its own.
    Correction,
    /// A barrel segment of a plated hole.
    Barrel { hole: u32 },
    /// The flat short that stands for a part between its pads.
    Part,
}

/// A network with what each of its branches is.
#[derive(Clone, Debug, Default)]
pub struct Extracted {
    pub net: Network,
    /// Per branch.
    pub origins: Vec<Origin>,
    /// Per branch, its copper's skin effect; `None` keeps the DC resistance.
    pub skins: Vec<Option<Skin>>,
}

impl Extracted {
    fn push(&mut self, branch: Branch, origin: Origin, skin: Option<Skin>) {
        self.net.branches.push(branch);
        self.origins.push(origin);
        self.skins.push(skin);
    }
}

/// Depth of each slice's sheets (m), by slice key.
pub type Depths = BTreeMap<String, f64>;

/// The face of each slice its current runs on, for a loop whose parts stand
/// on `parts`: the outermost slices' inner face, the others' face towards
/// the nearest of the parts' slices, whose return they carry.
#[must_use]
pub fn faces(model: &BoardModel, parts: &[&str]) -> Depths {
    let depth = |c: &ConductorSlice| c.mid_depth_m;
    let on = || {
        let all = model.conductors.iter();
        all.filter(|c| parts.contains(&c.key.as_str())).map(depth)
    };
    let face = |(k, c): (usize, &ConductorSlice)| {
        let far = |d: &f64| (d - c.mid_depth_m).abs();
        let nearest = on().min_by(|a, b| far(a).total_cmp(&far(b)));
        let down = match (k, nearest) {
            (0, _) => true,
            (k, _) if k + 1 == model.conductors.len() => false,
            (_, Some(d)) => d > c.mid_depth_m,
            (_, None) => false,
        };
        let half = c.thickness_m.unwrap_or(0.0) / 2.0;
        (c.key.clone(), depth(c) + if down { half } else { -half })
    };
    model.conductors.iter().enumerate().map(face).collect()
}

/// A mesh link as a branch: its fragments, bar and orientation.
struct Link {
    fragments: [u32; 2],
    /// Side of the first fragment's cell it crosses.
    side: Side,
    element: Option<Element>,
    reversed: bool,
}

/// The links in the order the DC engine builds its branches.
fn links(model: &BoardModel, mesh: &Mesh, depths: &Depths) -> Result<Vec<Link>, KernelError> {
    let height = |plane: u32| -> f64 {
        let key = &model.planes[plane as usize].slice_key;
        -depths.get(key).copied().unwrap_or(0.0)
    };
    let mut out = Vec::new();
    for (i, neighbours) in mesh.neighbours.iter().enumerate() {
        let z = height(mesh.fragments[i].plane);
        for n in neighbours.iter().filter(|n| (n.other as usize) > i) {
            if mesh.unknown_of[i] != mesh.unknown_of[n.other as usize] {
                let (element, reversed) = link_bar(mesh, (i, n), z)?;
                out.push(Link {
                    fragments: [u32::try_from(i).unwrap_or(u32::MAX), n.other],
                    side: n.side,
                    element,
                    reversed,
                });
            }
        }
    }
    Ok(out)
}

/// The tube of a barrel segment, and its plating's thickness.
fn tube(model: &BoardModel, s: &BarrelSegment, plating: &Plating) -> Option<(Element, f64)> {
    let x = model.barrels.iter().find(|x| x.hole == s.hole)?;
    let w = x.wall.as_ref()?;
    let centre = [
        (w.bounds.min_x + w.bounds.max_x) * 0.5e-9,
        (w.bounds.min_y + w.bounds.max_y) * 0.5e-9,
    ];
    let own = x.electrics.as_ref().and_then(|c| c.plating_m);
    let t = own
        .or(plating.override_thickness_m)
        .or(x.plating_m)
        .unwrap_or(plating.default_thickness_m);
    let z = |key: &str| model.conductor(key).map(|c| -c.mid_depth_m);
    let (zu, zl) = (z(&s.upper_slice_key)?, z(&s.lower_slice_key)?);
    let tube = Barrel::new(centre, [zl.min(zu), zl.max(zu)], x.radius_m, x.radius_m + t);
    Some((tube.ok()?.into(), t))
}

/// The network of a mesh, with each branch's origin and skin effect, and the sheets
/// at `depths`.
///
/// # Errors
/// A mesh or slice the network cannot stand on.
pub fn extract(
    model: &BoardModel,
    mesh: &Mesh,
    sheet_of_plane: &[f64],
    plating: &Plating,
    depths: &Depths,
) -> Result<Extracted, KernelError> {
    let dc = dc_grid::network::conductor_branches(mesh, sheet_of_plane);
    let links = links(model, mesh, depths)?;
    let mut out = Extracted::default();
    out.net.nodes = mesh.unknowns as usize;
    let sheet = |fragment: u32| {
        let plane = mesh.fragments[fragment as usize].plane as usize;
        let t = model
            .conductor(&model.planes[plane].slice_key)
            .and_then(|c| c.thickness_m)?;
        Some((t, sheet_of_plane[plane]))
    };
    for (k, b) in dc.iter().enumerate() {
        let r = 1.0 / b.conductance_s;
        let (a, z) = (b.a as usize, b.b as usize);
        let Some(link) = links.get(k) else {
            let branch = Branch {
                element: None,
                nodes: [a, z],
                r,
            };
            out.push(branch, Origin::Correction, None);
            continue;
        };
        let [i, j] = link.fragments;
        let (nodes, origin) = if link.reversed {
            let side = link.side.opposite();
            (
                [z, a],
                Origin::Link {
                    from: j,
                    to: i,
                    side,
                },
            )
        } else {
            let side = link.side;
            (
                [a, z],
                Origin::Link {
                    from: i,
                    to: j,
                    side,
                },
            )
        };
        let skin = sheet(i).map(|(t, rs)| Skin::sheet(t, rs));
        let branch = Branch {
            element: link.element,
            nodes,
            r,
        };
        out.push(branch, origin, skin);
    }
    for s in barrel_segments(model, mesh, plating) {
        let tube = tube(model, &s, plating);
        // nodes from the lower end (lower z) to the upper
        let branch = Branch {
            element: tube.map(|x| x.0),
            nodes: [s.branch.b as usize, s.branch.a as usize],
            r: 1.0 / s.branch.conductance_s,
        };
        let skin = tube.map(|(_, t)| Skin::wall(t, plating.resistivity_ohm_m));
        out.push(branch, Origin::Barrel { hole: s.hole }, skin);
    }
    Ok(out)
}
