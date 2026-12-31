//! Solution-adaptive refinement: solve, estimate where the discretization
//! error is, split those cells, and solve again.
//!
//! The indicator is a recovered-gradient (Zienkiewicz–Zhu style) estimate of
//! the energy error. On every link, the normal gradient the two-point flux
//! uses, `(V_j - V_i) / (h_i + h_j)`, is compared with the normal component
//! of the mean least-squares gradient of the two fragments. The squared
//! difference, times the link's area `shared * (h_i + h_j)` over the sheet
//! resistance, is an energy in watts; each end takes half.
//!
//! A node that holds two different pads (or two holes and no pad) is a
//! merge only coarse cells make; the fragments joining its contacts are
//! always split, whatever their indicator.
//!
//! A pad or via contact merges every fragment it touches into one node,
//! which treats the copper outside the contact as a perfect conductor. Each
//! such fragment adds its uncovered area times the squared field just
//! outside the node, over the sheet resistance, so cells around contacts
//! are refined until the merged copper is small.
//!
//! A cut fragment adds its Joule power times the share of its cell that is
//! not copper: under-resolved geometry (a trace narrower than its cells)
//! that the gradient terms cannot see.
//!
//! For one supply and one load the delivered power is `I * dV`, so the
//! energy error is the error of the drop itself. With several loads the
//! indicator still tracks the total loss, not one load's drop.
//!
//! Cells are marked by bulk (Dörfler) marking: the fewest cells, largest
//! indicator first, whose indicators add up to a fixed share of the total.
//! Optionally, families of four leaves whose indicators together are far
//! below the marking threshold are merged back into their parent. The
//! quadtree is then balanced to the allowed level jump and the board is
//! cut again.

use crate::circuit::Solution;
use crate::cutcell::Side;
use crate::error::EngineError;
use crate::mesh::{self, Mesh, MeshOptions};
use crate::post;
use crate::refine::Refinement;
use board_model::model::BoardModel;
use std::collections::{BTreeSet, HashMap};

/// Share of the total indicator the marked cells must cover.
pub const BULK_FRACTION: f64 = 0.5;
/// Cells are not split below this size, metres.
pub const MIN_CELL_M: f64 = 2e-6;
/// Deepest refinement level.
pub const MAX_LEVEL: u8 = 10;
/// Do not keep splitting over-merged contact cells once they are already at
/// or below this width (metres). Contacts still merged at 20 um physically
/// touch or overlap and cannot be separated by finer cuts; continuing to
/// [`MIN_CELL_M`] would only multiply fragments inside one merged unknown.
const OVER_MERGED_MIN_CELL_M: f64 = 20e-6;
/// A split adds about this many unknowns (four leaves replace one cell).
const UNKNOWNS_PER_SPLIT: u64 = 3;
/// Cells meeting a contact are split until no wider than this share of the
/// contact's size. How current divides between parallel vias depends on
/// these cells, and the energy indicator weighs that only by its effect on
/// the loss, so a via on a lightly loaded layer would otherwise stay in
/// cells far larger than its drill.
pub const CONTACT_CELL_SHARE: f64 = 0.5;
/// Minimum share of a plane's largest barrel current a via must carry to be
/// force-refined by `too_coarse` (cold stitching vias stay governed by the
/// energy indicator).
const ACTIVE_VIA_CURRENT_SHARE: f64 = 1e-2;
/// Maximum share of a pass's remaining split room that `too_coarse` contact
/// splits may take, so contact refinement never starves energy-indicator splits
/// or overshoots `max_unknowns`.
const CONTACT_ROOM_SHARE: u64 = 4;
/// Upper cap on any single net's normalized indicator sum (`sum(eta) / loss`),
/// preventing a single singular corner fragment (`est ~ 1000`) from starving
/// all other nets in Dörfler bulk marking.
const MAX_NET_INDICATOR: f64 = 100.0;
/// Default largest level difference across a cell side (2:1 balance).
pub const DEFAULT_MAX_JUMP: u8 = 1;
/// Successive passes whose drops must each stay within the convergence
/// tolerance. One is not enough: a pass that adds few unknowns barely moves
/// the drops, and on the exact via case such a pass read 0.5 % while 2.2 %
/// from the closed form.
pub const CONVERGED_PASSES: u32 = 2;
/// Families of four leaves are merged, smallest expected indicator first
/// (four times their total), while together they carry at most this share
/// of the total (fixed-fraction coarsening). A share, not a threshold:
/// bulk marking may take only a few singular cells, whose indicators dwarf
/// every cell that still matters, so any threshold tied to them or to the
/// mean merges too much.
pub const COARSEN_FRACTION: f64 = 0.03;
/// A split is only merged back once it has survived this many passes, so a
/// cell is not split and merged on alternate passes.
pub const COARSEN_MIN_AGE: u32 = 3;

/// Adaptive run inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// The background grid; `mesh.budget` is the starting budget.
    pub mesh: MeshOptions,
    /// Stop once a pass reaches this many unknowns.
    pub max_unknowns: u64,
    /// Solves, the first uniform one included.
    pub max_passes: u32,
    /// Stop once the relative energy-error estimate is at or below this.
    pub target_error: Option<f64>,
    /// Stop once the watched drops moved by no more than this share of the
    /// largest from one pass to the next (see [`run`]).
    pub convergence_tolerance: Option<f64>,
    pub bulk_fraction: f64,
    /// Largest level difference allowed across a cell side.
    pub max_jump: u8,
    /// Merge families of leaves whose error is far below the marked cells'.
    pub coarsen: bool,
    /// Split cells in a via wall's node until they are at most
    /// [`CONTACT_CELL_SHARE`] of the drill diameter.
    pub refine_near_vias: bool,
    /// Split cells in a pad's node until they are at most
    /// [`CONTACT_CELL_SHARE`] of the pad's narrowest side.
    pub refine_near_pads: bool,
}

impl Options {
    /// Defaults around a starting mesh and a size limit.
    #[must_use]
    pub fn new(mesh: MeshOptions, max_unknowns: u64, max_passes: u32) -> Self {
        Self {
            mesh,
            max_unknowns,
            max_passes,
            target_error: None,
            convergence_tolerance: None,
            bulk_fraction: BULK_FRACTION,
            max_jump: DEFAULT_MAX_JUMP,
            coarsen: false,
            refine_near_vias: true,
            refine_near_pads: true,
        }
    }
}

/// Why the loop stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Stop {
    TargetError,
    /// The watched drops moved less than the convergence tolerance.
    Converged,
    UnknownBudget,
    MaxPasses,
    /// Every marked cell was already at the smallest size.
    NothingToRefine,
}

impl Stop {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TargetError => "target-error",
            Self::Converged => "converged",
            Self::UnknownBudget => "unknown-budget",
            Self::MaxPasses => "max-passes",
            Self::NothingToRefine => "nothing-to-refine",
        }
    }
}

/// One solved pass.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Pass {
    pub unknowns: u64,
    pub fragments: u64,
    /// Deepest leaf level of the pass's mesh.
    pub max_level: u8,
    /// Indicator total over the copper loss, square-rooted: an estimate of
    /// the relative energy error, not a bound.
    pub relative_estimate: f64,
    /// Cells split after this pass (0 for the last).
    pub split_cells: u64,
    /// Families of four leaves merged back after this pass.
    pub merged_cells: u64,
    /// Largest change of a watched drop since the previous pass, as a share
    /// of the largest drop; `None` on the first pass or with nothing watched.
    pub max_drop_change: Option<f64>,
}

/// The final mesh and solution, and every pass.
pub struct Adapted {
    pub mesh: Mesh,
    pub solution: Solution,
    pub passes: Vec<Pass>,
    pub stop: Stop,
}

/// Per-fragment voltage from the solution.
#[must_use]
pub fn fragment_voltages(mesh: &Mesh, solution: &Solution) -> Vec<f64> {
    mesh.unknown_of
        .iter()
        .map(|&u| solution.voltages[u as usize])
        .collect()
}

/// The voltage a link's two-point flux sees at its far end: the fine
/// fragment's own, or across a hanging face the weighted mean of the fine
/// side, keyed (coarse, fine) and (fine, coarse).
fn far_values(mesh: &Mesh, voltages: &[f64]) -> HashMap<(u32, u32), f64> {
    let mut out = HashMap::new();
    for face in &mesh.hanging {
        let total: f64 = face.fine.iter().map(|f| f.1).sum();
        let mean = face
            .fine
            .iter()
            .map(|&(f, g)| g * voltages[f as usize])
            .sum::<f64>()
            / total;
        for &(f, _) in &face.fine {
            out.insert((face.coarse, f), mean);
            // From the fine side, the coarse value is shifted by the same
            // tangential offset the mean removes.
            out.insert(
                (f, face.coarse),
                voltages[face.coarse as usize] + voltages[f as usize] - mean,
            );
        }
    }
    out
}

/// Recovered-gradient error energy of the links of fragment `i`, W.
fn link_terms(
    mesh: &Mesh,
    voltages: &[f64],
    gradients: &[[f64; 2]],
    far: &HashMap<(u32, u32), f64>,
    (i, sheet): (usize, f64),
) -> f64 {
    let me = u32::try_from(i).unwrap_or(u32::MAX);
    mesh.neighbours[i]
        .iter()
        .map(|n| {
            let j = n.other as usize;
            let axis = usize::from(!n.side.is_x());
            let sign = if matches!(n.side, Side::Right | Side::High) {
                1.0
            } else {
                -1.0
            };
            let span = (n.alpha_out + n.alpha_in) * n.shared_m;
            let there = far.get(&(me, n.other)).copied().unwrap_or(voltages[j]);
            let two_point = sign * (there - voltages[i]) / span;
            let recovered = 0.5 * (gradients[i][axis] + gradients[j][axis]);
            let e = recovered - two_point;
            0.5 * e * e * n.shared_m * span / sheet
        })
        .sum()
}

/// Geometry the cell does not resolve: a cut fragment's Joule power times
/// the share of its cell that is not its copper. A trace narrower than its
/// cells forms a chain of fragments whose voltages agree with any gradient
/// fit, so the link terms miss its error; this term refines cells that cut
/// copper and carry current until the copper fills them or they are small.
fn unresolved(mesh: &Mesh, joule: &[f64], i: usize) -> f64 {
    let f = &mesh.fragments[i];
    if f.outline.is_none() {
        return 0.0;
    }
    let lattice = mesh.grid.at(f.level);
    let fill = f.area_m2 / (lattice.dx_m * lattice.dy_m);
    joule[i].max(0.0) * (1.0 - fill).clamp(0.0, 1.0)
}

/// Indicator of every fragment, watts.
#[must_use]
pub fn indicator(mesh: &Mesh, voltages: &[f64], sheet_of_plane: &[f64]) -> Vec<f64> {
    let gradients = post::gradients(mesh, voltages);
    let far = far_values(mesh, voltages);
    let joule = post::joule_power(mesh, voltages, sheet_of_plane);
    let node_field = node_fields(mesh, &gradients);
    (0..mesh.fragments.len())
        .map(|i| {
            let sheet = sheet_of_plane[mesh.fragments[i].plane as usize];
            link_terms(mesh, voltages, &gradients, &far, (i, sheet))
                + merged(mesh, &node_field, sheet, i)
                + unresolved(mesh, &joule, i)
        })
        .collect()
}

/// The energy a contact's merge hides in fragment `i`: its uncovered
/// area, at the strongest field of the neighbours outside the node. Inside
/// the merged node every fragment has one voltage, so the link terms see
/// no error there however coarse the cells are.
fn merged(mesh: &Mesh, node_field: &[f64], sheet: f64, i: usize) -> f64 {
    let area = mesh.uncovered_m2[i];
    if area <= 0.0 {
        return 0.0;
    }
    area * node_field[mesh.unknown_of[i] as usize] / sheet
}

/// Per unknown, the strongest squared field just outside it. A fragment
/// deep inside a merged node has no outside neighbour of its own.
fn node_fields(mesh: &Mesh, gradients: &[[f64; 2]]) -> Vec<f64> {
    let mut out = vec![0.0f64; mesh.unknowns as usize];
    for (i, links) in mesh.neighbours.iter().enumerate() {
        let node = mesh.unknown_of[i];
        for n in links {
            if mesh.unknown_of[n.other as usize] != node {
                let g = gradients[n.other as usize];
                let slot = &mut out[node as usize];
                *slot = slot.max(g[0] * g[0] + g[1] * g[1]);
            }
        }
    }
    out
}

/// Unknowns that hold two different pads, or two holes and no pad. Holes
/// under one pad (via-in-pad, thermal vias) are one node by design.
#[must_use]
pub fn over_merged(mesh: &Mesh) -> Vec<bool> {
    let n = mesh.unknowns as usize;
    let mut pads = vec![0u32; n];
    for unknown in mesh.pads.values().flatten() {
        pads[*unknown as usize] += 1;
    }
    let mut holes: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
    for (&(hole, _), &unknown) in &mesh.via_contacts {
        holes[unknown as usize].insert(hole);
    }
    (0..n)
        .map(|u| pads[u] >= 2 || (pads[u] == 0 && holes[u].len() >= 2))
        .collect()
}

/// Deepest level whose cells are still at least [`MIN_CELL_M`].
#[must_use]
pub fn level_limit(mesh: &Mesh) -> u8 {
    let pitch = mesh.grid.dx_m.min(mesh.grid.dy_m);
    let mut level = 0;
    while level < MAX_LEVEL && pitch / f64::from(1u32 << (level + 1)) >= MIN_CELL_M {
        level += 1;
    }
    level
}

/// What one marking step did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Marked {
    pub split: u64,
    /// Cells added by the energy indicator (excluding over-merged and
    /// contact-size splits).
    pub energy_split: u64,
    /// Whether `max_splits` cut off the energy-indicator loop before covering
    /// `bulk` of the total indicator.
    pub budget_clipped: bool,
    /// The smallest indicator among the cells marked by bulk.
    pub threshold: f64,
}

/// Unknowns of active electrical contacts: every supply, load, return anchor,
/// and every via barrel carrying at least [`ACTIVE_VIA_CURRENT_SHARE`] of the
/// largest barrel current on either of its planes.
fn active_contact_unknowns(mesh: &Mesh, solution: &Solution) -> std::collections::HashSet<u32> {
    let mut active = std::collections::HashSet::new();
    for inj in &solution.injections {
        active.insert(inj.unknown);
    }
    for s in &solution.sources.shunts {
        active.insert(s.unknown);
    }
    for s in &solution.sources.anchors {
        active.insert(s.unknown);
    }
    for b in &solution.sources.branches {
        active.insert(b.branch.a);
        active.insert(b.branch.b);
    }
    add_active_barrels(mesh, solution, &mut active);
    active
}

fn add_active_barrels(
    mesh: &Mesh,
    solution: &Solution,
    active: &mut std::collections::HashSet<u32>,
) {
    let mut max_i = 0.0f64;
    let currents: Vec<(u32, u32, f64)> = solution
        .barrels
        .iter()
        .map(|s| {
            let dv = (solution.voltages[s.branch.a as usize]
                - solution.voltages[s.branch.b as usize])
                .abs();
            let i = if dv.is_finite() {
                s.branch.conductance_s * dv
            } else {
                0.0
            };
            max_i = max_i.max(i);
            (s.branch.a, s.branch.b, i)
        })
        .collect();
    let mut plane_of_u: HashMap<u32, u32> = HashMap::new();
    for (f, &u) in mesh.unknown_of.iter().enumerate() {
        plane_of_u.entry(u).or_insert(mesh.fragments[f].plane);
    }
    let mut max_by_plane: HashMap<u32, f64> = HashMap::new();
    for &(a, b, i) in &currents {
        for u in [a, b] {
            if let Some(&pl) = plane_of_u.get(&u) {
                let slot = max_by_plane.entry(pl).or_insert(0.0);
                *slot = slot.max(i);
            }
        }
    }
    let global_floor = 1e-6 * max_i;
    let plane_max = |u: u32| {
        plane_of_u
            .get(&u)
            .and_then(|pl| max_by_plane.get(pl))
            .copied()
            .unwrap_or(0.0)
    };
    for (a, b, i) in currents {
        if i > global_floor && i >= ACTIVE_VIA_CURRENT_SHARE * plane_max(a).min(plane_max(b)) {
            active.insert(a);
            active.insert(b);
        }
    }
}

/// Fragments that meet a contact in cells wider than the contact allows.
fn too_coarse(mesh: &Mesh, (vias, pads): (bool, bool), limit: u8) -> Vec<usize> {
    (0..mesh.fragments.len())
        .filter(|&i| {
            let f = &mesh.fragments[i];
            let lattice = mesh.grid.at(f.level);
            let width = lattice.dx_m.max(lattice.dy_m);
            let feature = match (vias, pads) {
                (true, true) => mesh.via_feature_m[i].min(mesh.pad_feature_m[i]),
                (true, false) => mesh.via_feature_m[i],
                (false, true) => mesh.pad_feature_m[i],
                (false, false) => f64::INFINITY,
            };
            f.level < limit && width > CONTACT_CELL_SHARE * feature
        })
        .collect()
}

fn add_contact_splits(
    mesh: &Mesh,
    eta: &[f64],
    active: Option<&std::collections::HashSet<u32>>,
    (near, limit, max_splits): ((bool, bool), u8, u64),
    cells: &mut BTreeSet<(u32, u8, [i64; 2])>,
) {
    let mut coarse: Vec<usize> = too_coarse(mesh, near, limit)
        .into_iter()
        .filter(|&i| active.is_none_or(|set| set.contains(&mesh.unknown_of[i])))
        .collect();
    coarse.sort_by(|&a, &b| eta[b].total_cmp(&eta[a]).then(a.cmp(&b)));
    let contact_cap = (max_splits / CONTACT_ROOM_SHARE).max(1);
    let mut added = 0u64;
    for i in coarse {
        if cells.len() as u64 >= max_splits || added >= contact_cap {
            break;
        }
        let f = &mesh.fragments[i];
        if cells.insert((f.plane, f.level, f.cell)) {
            added += 1;
        }
    }
}

/// Splits the fewest cells, largest indicator first, covering `bulk` of the
/// total, at most `max_splits` of them. Returns the cells split.
pub fn mark(
    mesh: &Mesh,
    eta: &[f64],
    (bulk, max_splits, near): (f64, u64, (bool, bool)),
    refinement: &mut Refinement,
) -> Marked {
    mark_with_active(mesh, eta, None, (bulk, max_splits, near), refinement)
}

fn mark_with_active(
    mesh: &Mesh,
    eta: &[f64],
    active: Option<&std::collections::HashSet<u32>>,
    (bulk, max_splits, near): (f64, u64, (bool, bool)),
    refinement: &mut Refinement,
) -> Marked {
    let limit = level_limit(mesh);
    let mut order: Vec<usize> = (0..eta.len())
        .filter(|&i| mesh.fragments[i].level < limit)
        .collect();
    let total: f64 = order.iter().map(|&i| eta[i]).sum();
    order.sort_by(|&a, &b| eta[b].total_cmp(&eta[a]).then(a.cmp(&b)));
    let over = over_merged(mesh);
    let mut cells: BTreeSet<(u32, u8, [i64; 2])> = (0..mesh.fragments.len())
        .filter(|&i| mesh.joins[i] && over[mesh.unknown_of[i] as usize])
        .map(|i| &mesh.fragments[i])
        .filter(|f| {
            let lattice = mesh.grid.at(f.level);
            f.level < limit && lattice.dx_m.max(lattice.dy_m) > OVER_MERGED_MIN_CELL_M
        })
        .map(|f| (f.plane, f.level, f.cell))
        .collect();
    let before_energy = cells.len();
    let mut covered = 0.0;
    let mut threshold = f64::INFINITY;
    let mut budget_clipped = false;
    for &i in &order {
        if covered >= bulk * total {
            break;
        }
        if cells.len() as u64 >= max_splits {
            budget_clipped = true;
            break;
        }
        covered += eta[i];
        threshold = threshold.min(eta[i]);
        let f = &mesh.fragments[i];
        cells.insert((f.plane, f.level, f.cell));
    }
    let energy_split = (cells.len() - before_energy) as u64;
    add_contact_splits(mesh, eta, active, (near, limit, max_splits), &mut cells);
    for &(plane, level, cell) in &cells {
        refinement.split(plane, level, cell);
    }
    Marked {
        split: cells.len() as u64,
        energy_split,
        budget_clipped,
        threshold: if threshold.is_finite() {
            threshold
        } else {
            0.0
        },
    }
}

/// A split cell, `(plane, level, ix, iy)`.
pub type Family = (u32, u8, i64, i64);

/// Merges the families of four leaves with the smallest indicators,
/// carrying [`COARSEN_FRACTION`] of the total between them. A family is kept when any leaf was
/// just split, lies deeper, or joins terminals in an over-merged node.
pub fn coarsen(
    mesh: &Mesh,
    eta: &[f64],
    refinement: &mut Refinement,
    old_enough: &dyn Fn(&Family) -> bool,
) -> u64 {
    let total: f64 = eta.iter().sum();
    let (sums, blocked) = families(mesh, eta, refinement);
    let mut families: Vec<(Family, f64)> = sums
        .into_iter()
        .filter(|(key, _)| !blocked.contains(key) && old_enough(key))
        .map(|(key, sum)| (key, 4.0 * sum))
        .collect();
    families.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let (mut merged, mut carried) = (0, 0.0);
    for (key, expected) in families {
        if carried + expected > COARSEN_FRACTION * total {
            break;
        }
        carried += expected;
        merged += u64::from(refinement.unsplit(key.0, key.1, [key.2, key.3]));
    }
    merged
}

/// Indicator total per family of leaves, and the families that must stay:
/// a leaf deeper, just split, or joining terminals in an over-merged node.
fn families(
    mesh: &Mesh,
    eta: &[f64],
    refinement: &Refinement,
) -> (HashMap<Family, f64>, BTreeSet<Family>) {
    let over = over_merged(mesh);
    let mut sums: HashMap<Family, f64> = HashMap::new();
    let mut blocked: BTreeSet<Family> = BTreeSet::new();
    for (i, f) in mesh.fragments.iter().enumerate() {
        for up in 1..=f.level {
            let key = (f.plane, f.level - up, f.cell[0] >> up, f.cell[1] >> up);
            if up > 1 {
                blocked.insert(key);
            } else {
                *sums.entry(key).or_insert(0.0) += eta[i];
            }
        }
        let keep = refinement.is_split(f.plane, f.level, f.cell)
            || (mesh.joins[i] && over[mesh.unknown_of[i] as usize]);
        if keep && f.level > 0 {
            blocked.insert((f.plane, f.level - 1, f.cell[0] >> 1, f.cell[1] >> 1));
        }
    }
    (sums, blocked)
}

/// The quadtree between passes, with the pass each split was made in.
struct Tree {
    refinement: Refinement,
    born: HashMap<Family, u32>,
}

impl Tree {
    /// Marks, optionally merges, and balances after pass `now`; returns the
    /// mark record and families merged.
    fn step(
        &mut self,
        mesh: &Mesh,
        eta: &[f64],
        active: &std::collections::HashSet<u32>,
        options: &Options,
        (room, now): (u64, u32),
    ) -> (Marked, u64) {
        let marked = mark_with_active(
            mesh,
            eta,
            Some(active),
            (
                options.bulk_fraction,
                room.max(1),
                (options.refine_near_vias, options.refine_near_pads),
            ),
            &mut self.refinement,
        );
        let mut merged = 0;
        if options.coarsen {
            let born = &self.born;
            let old_enough = |f: &Family| born.get(f).is_some_and(|&b| now >= b + COARSEN_MIN_AGE);
            merged = coarsen(mesh, eta, &mut self.refinement, &old_enough);
        }
        self.refinement.balance(options.max_jump);
        for key in self.refinement.cells() {
            self.born.entry(key).or_insert(now);
        }
        let refinement = &self.refinement;
        self.born
            .retain(|key, _| refinement.is_split(key.0, key.1, [key.2, key.3]));
        (marked, merged)
    }
}

/// The indicator read against each net's own loss, and the worst net's
/// relative error estimate. A board's rails carry currents orders of
/// magnitude apart; read in watts, the high-current nets (the return, a
/// core rail) would take every split while a 50 mA rail stays coarse. Read
/// per net, each is refined toward the same relative accuracy. Nets whose
/// loss is below a millionth of the board's are held at that floor.
fn per_net(model: &BoardModel, mesh: &Mesh, eta: &[f64], joule: &[f64]) -> (Vec<f64>, f64) {
    let mut nets: Vec<&str> = Vec::new();
    let net_of_plane: Vec<usize> = model
        .planes
        .iter()
        .map(|p| {
            nets.iter()
                .position(|n| *n == p.net_key)
                .unwrap_or_else(|| {
                    nets.push(&p.net_key);
                    nets.len() - 1
                })
        })
        .collect();
    let net = |i: usize| net_of_plane[mesh.fragments[i].plane as usize];
    let mut loss = vec![0.0; nets.len()];
    let mut estimate = vec![0.0; nets.len()];
    for i in 0..mesh.fragments.len() {
        loss[net(i)] += joule[i];
        estimate[net(i)] += eta[i];
    }
    let floor = 1e-6 * loss.iter().sum::<f64>();
    let net_scale: Vec<f64> = estimate
        .iter()
        .zip(&loss)
        .map(|(&e, &l)| {
            let denom = l.max(floor).max(f64::MIN_POSITIVE);
            let raw = e / denom;
            if raw > MAX_NET_INDICATOR {
                MAX_NET_INDICATOR / e
            } else {
                1.0 / denom
            }
        })
        .collect();
    let weighted = (0..eta.len()).map(|i| eta[i] * net_scale[net(i)]).collect();
    let worst = estimate
        .iter()
        .zip(&loss)
        .filter(|(_, l)| **l > floor)
        .map(|(e, l)| (e / l).sqrt())
        .fold(0.0, f64::max);
    (weighted, worst)
}

/// The largest relative change from `before` to `after` across significant
/// drops (those above 5 % of the largest drop use their own magnitude as the
/// denominator; smaller ones use 5 % of the largest so negligible drops do not
/// stall convergence). `None` when there is nothing to compare.
fn drop_change(before: &[f64], after: &[f64]) -> Option<f64> {
    if before.len() != after.len() || after.is_empty() {
        return None;
    }
    let largest = after.iter().fold(0.0f64, |m, d| m.max(d.abs()));
    if !largest.is_finite() {
        return None;
    }
    if largest == 0.0 {
        return Some(0.0);
    }
    let floor = 0.05 * largest;
    let moved = before.iter().zip(after).fold(0.0f64, |m, (&b, &a)| {
        let denom = a.abs().max(b.abs()).max(floor);
        m.max((a - b).abs() / denom)
    });
    moved.is_finite().then_some(moved)
}

/// The per-net weighted indicator, the worst net's relative estimate and the
/// copper loss of a solved pass.
fn estimate(
    model: &BoardModel,
    mesh: &Mesh,
    solution: &Solution,
    sheet_of_plane: &[f64],
) -> (Vec<f64>, f64, f64) {
    let voltages = fragment_voltages(mesh, solution);
    let mut eta = indicator(mesh, &voltages, sheet_of_plane);
    let mut joule = post::joule_power(mesh, &voltages, sheet_of_plane);
    // Fragments of dropped floating islands have no voltage (NaN). They
    // carry no current, so they add nothing to the loss or the estimate;
    // left in, one NaN made the total loss NaN and the estimate read 0.
    for (i, v) in voltages.iter().enumerate() {
        if !v.is_finite() {
            eta[i] = 0.0;
            joule[i] = 0.0;
        }
    }
    let loss: f64 = joule.iter().sum();
    let (eta, relative_estimate) = per_net(model, mesh, &eta, &joule);
    (eta, relative_estimate, loss)
}

/// The rule that stops the loop after `pass`, short of refining further.
fn limit(options: &Options, pass: &Pass, settled: u32, done: usize) -> Option<Stop> {
    if settled >= CONVERGED_PASSES {
        Some(Stop::Converged)
    } else if options
        .target_error
        .is_some_and(|t| pass.relative_estimate <= t)
    {
        Some(Stop::TargetError)
    } else if pass.unknowns >= options.max_unknowns {
        Some(Stop::UnknownBudget)
    } else if done as u32 + 1 >= options.max_passes {
        Some(Stop::MaxPasses)
    } else {
        None
    }
}

/// Stops immediately if the refinement step produced no splits or was budget-
/// clipped within 5 % of `max_unknowns`.
fn step_stop(options: &Options, pass: &mut Pass, marked: Marked) -> Option<Stop> {
    if marked.split == 0 {
        Some(Stop::NothingToRefine)
    } else if marked.budget_clipped && pass.unknowns * 20 >= options.max_unknowns * 19 {
        pass.split_cells = 0;
        Some(Stop::UnknownBudget)
    } else {
        None
    }
}

/// Solves, estimates and refines until a stopping rule holds. `on_pass`
/// sees every solved pass.
///
/// `drops` gives, for a solved pass, the drops the answer is read from
/// (loads and converter inputs). The loop stops as converged once, for
/// [`CONVERGED_PASSES`] passes running, none of them moved by more than
/// [`Options::convergence_tolerance`] of the largest since the previous
/// pass: on real boards the energy estimate does not fall steadily with
/// refinement, while the drops users read do settle.
pub fn run(
    model: &BoardModel,
    options: &Options,
    sheet_of_plane: &[f64],
    solve: &dyn Fn(&Mesh) -> Result<Solution, EngineError>,
    drops: &dyn Fn(&Mesh, &Solution) -> Vec<f64>,
    on_pass: &mut dyn FnMut(&Mesh, &Solution, &Pass),
) -> Result<Adapted, EngineError> {
    let mut previous: Option<Vec<f64>> = None;
    let mut settled = 0u32;
    let mut prev_countable = false;
    let mut tree = Tree {
        refinement: Refinement::default(),
        born: HashMap::new(),
    };
    let mut passes: Vec<Pass> = Vec::new();
    // The planes' background cuts, made once for every pass.
    let mut cache = mesh::MeshCache::default();
    cache.defer_labels = true;
    loop {
        let mesh = mesh::build_cached(model, &options.mesh, tree.refinement.clone(), &mut cache)?;
        let solution = solve(&mesh)?;
        let (eta, relative_estimate, loss) = estimate(model, &mesh, &solution, sheet_of_plane);
        let mut pass = Pass {
            unknowns: mesh.measured_count(),
            fragments: mesh.fragments.len() as u64,
            max_level: mesh.refinement.max_level(),
            relative_estimate: if loss > 0.0 { relative_estimate } else { 0.0 },
            split_cells: 0,
            merged_cells: 0,
            max_drop_change: None,
        };
        let watched = drops(&mesh, &solution);
        pass.max_drop_change = previous
            .as_deref()
            .and_then(|before| drop_change(before, &watched));
        previous = Some(watched);
        // Only passes whose preceding step ran an unclipped energy-indicator
        // refinement count towards convergence: contact-only or budget-clipped
        // passes barely move drops and must not trigger premature stopping.
        let within = prev_countable
            && options
                .convergence_tolerance
                .zip(pass.max_drop_change)
                .is_some_and(|(t, change)| change <= t);
        settled = if within { settled + 1 } else { 0 };
        let mut marked = Marked::default();
        let stop = limit(options, &pass, settled, passes.len()).or_else(|| {
            let room = (options.max_unknowns - pass.unknowns) / UNKNOWNS_PER_SPLIT;
            if room == 0 {
                return Some(Stop::UnknownBudget);
            }
            let now = u32::try_from(passes.len()).unwrap_or(u32::MAX);
            let active = active_contact_unknowns(&mesh, &solution);
            (marked, pass.merged_cells) = tree.step(&mesh, &eta, &active, options, (room, now));
            pass.split_cells = marked.split;
            step_stop(options, &mut pass, marked)
        });
        prev_countable = marked.energy_split > 0 && !marked.budget_clipped;
        on_pass(&mesh, &solution, &pass);
        passes.push(pass);
        if let Some(stop) = stop {
            let mut mesh = mesh;
            mesh::label_operations(model, &mut mesh);
            return Ok(Adapted {
                mesh,
                solution,
                passes,
                stop,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drop_change_tracks_secondary_rails_above_five_percent_floor() {
        // Primary rail barely moved (0.1 %), secondary rail at 10 % of primary
        // moved by 10 % of itself: must report 10 %, not 1 %.
        let before = [0.1000, 0.0090];
        let after = [0.1001, 0.0100];
        let change = drop_change(&before, &after).expect("change");
        assert!(
            (change - 0.1).abs() < 1e-12,
            "secondary rail should use its own magnitude: got {change}"
        );

        // A tiny rail well below 5 % of the largest uses the 5 % floor so
        // microvolt noise does not stall convergence.
        let before_tiny = [0.1000, 0.0001];
        let after_tiny = [0.1000, 0.0002];
        let tiny_change = drop_change(&before_tiny, &after_tiny).expect("tiny");
        assert!(
            (tiny_change - 0.02).abs() < 1e-12,
            "tiny rail should be scaled by 5% of largest: got {tiny_change}"
        );
    }
}
