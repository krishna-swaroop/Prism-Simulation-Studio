//! The cut-cell mesh of a board model at one cell budget: the shared grid,
//! the fragments of every plane, their reciprocal neighbour records, the
//! pad and via contacts, and the electrical unknowns. With a
//! [`Refinement`], cells are quadtree leaves of several levels and a link
//! may cross a side shared by one coarse and two fine cells.

pub use crate::cover::Overlaps;
use crate::cover::{Cover, Sites};
use crate::cutcell::{self, CutStats, Fragment, NM_PER_M, Side};
use crate::grid::{self, Descriptor, Pitch, Window};
use crate::locate::Locator;
use crate::refine::Refinement;
use board_model::model::{BoardModel, ContactKind};
use board_model::poly::{PolyError, Rect};
use std::collections::{BTreeMap, HashMap};

/// A shared edge shorter than this does not connect two fragments (m).
pub const MIN_SHARED_EDGE_M: f64 = 1e-7;
/// Smallest geometry factor kept; smaller ones are raised to it and counted.
pub const ALPHA_FLOOR: f64 = 1e-6;

/// One direction of a link between two fragments of the same plane.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Neighbour {
    pub other: u32,
    /// Side of this fragment's cell the link crosses.
    pub side: Side,
    /// Geometry factor from this fragment to the shared edge.
    pub alpha_out: f64,
    /// Geometry factor from the other fragment to the shared edge.
    pub alpha_in: f64,
    pub shared_m: f64,
}

/// A fragment's links across one side of its cell to two or more fragments
/// of the next level: a hanging face.
///
/// A two-point flux from the coarse point to each fine point is not
/// consistent here, because the fine points sit off the coarse point's
/// normal. The coarse fragment is instead coupled to the
/// conductance-weighted mean of the fine voltages, which is exact for a
/// linear field. That coupling is the ordinary coarse-to-fine branches plus a
/// negative branch `-g_k g_l / sum(g)` between each pair of fine fragments.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Hanging {
    pub coarse: u32,
    /// Fine fragments and their geometric conductance `1 / (alpha_c + alpha_f)`.
    pub fine: Vec<(u32, f64)>,
}

/// Mesh construction inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshOptions {
    pub budget: u64,
    pub accuracy_level: i32,
    pub pads: PadAssociation,
    pub vias: ViaContact,
    pub contact: PadContact,
}

/// How a pad takes its current.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadContact {
    /// The pad is one equipotential node: a soldered pin far better
    /// conducting than the copper under it (`terminals.contact: ideal-pad`).
    Ideal,
    /// The pad's fragments stay separate unknowns and its current enters
    /// over its copper in proportion to area: a uniform normal flux, the
    /// pure Neumann condition (`terminals.contact: distributed`).
    Distributed,
}

impl PadContact {
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "ideal-pad" => Some(Self::Ideal),
            "distributed" => Some(Self::Distributed),
            _ => None,
        }
    }
}

/// Which fragments a pad's unknown takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadAssociation {
    /// Every fragment the pad touches (the mesh rules' association).
    Touch,
    /// Fragments at least half covered by the pad; if none is, the one it
    /// covers most. The pad's size then no longer grows with the pitch.
    Majority,
}

impl PadAssociation {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Touch => "touch",
            Self::Majority => "majority",
        }
    }

    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "touch" => Some(Self::Touch),
            "majority" => Some(Self::Majority),
            _ => None,
        }
    }
}

/// How a plated hole meets the copper of each slice it spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaContact {
    /// Every fragment its land touches is one node (`pad_to_barrel: ideal`).
    Land,
    /// Only fragments on the drill wall join the node; the land's spreading
    /// resistance is meshed (`pad_to_barrel: annular-ring`).
    Wall,
}

impl ViaContact {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Land => "ideal",
            Self::Wall => "annular-ring",
        }
    }

    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "ideal" => Some(Self::Land),
            "annular-ring" => Some(Self::Wall),
            _ => None,
        }
    }
}

/// The mesh.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct Mesh {
    pub grid: Descriptor,
    pub pitch: Pitch,
    pub bbox_area_m2: f64,
    pub budget: u64,
    pub windows: Vec<Window>,
    pub fragments: Vec<Fragment>,
    pub neighbours: Vec<Vec<Neighbour>>,
    pub links: u64,
    pub clamped_factors: u64,
    pub stats: CutStats,
    /// Electrical unknown of each fragment.
    pub unknown_of: Vec<u32>,
    pub unknowns: u32,
    /// Unknown of each pad (`REFDES.PAD`), `None` when it touches no fragment.
    /// With a distributed contact, the unknown the pad covers most.
    pub pads: BTreeMap<String, Option<u32>>,
    /// Each pad's unknowns with the share of its current each takes (they sum
    /// to one): the pad's own unknown alone for an ideal contact, the covered
    /// area's share per unknown for a distributed one. Empty off copper.
    pub pad_spread: BTreeMap<String, Vec<(u32, f64)>>,
    /// Pad keys (`REFDES.PAD`) that appear on more than one solved net, mapped
    /// to the sorted net keys they appear on. Terminals naming such a pad are
    /// refused instead of silently attaching to one net.
    #[serde(default)]
    pub ambiguous_pads: BTreeMap<String, Vec<String>>,
    /// Unknown of each via land, by (hole, slice).
    pub via_contacts: BTreeMap<(u32, String), u32>,
    /// Materialization operation each fragment's representative point lies in.
    pub operation_of: Vec<Option<u32>>,
    /// The quadtree the mesh was cut on; empty for a uniform grid.
    pub refinement: Refinement,
    /// Hanging faces; empty for a uniform grid.
    pub hanging: Vec<Hanging>,
    /// Per fragment, the area a contact merges into its node beyond the
    /// contact itself (m^2): copper that the merge treats as a perfect
    /// conductor. Zero for fragments in no contact.
    pub uncovered_m2: Vec<f64>,
    /// Per fragment, whether it is taken by two or more different contacts,
    /// joining them into one node.
    pub joins: Vec<bool>,
    /// Per fragment, the smallest drill diameter of a via wall it meets (m);
    /// infinite when it meets none.
    pub via_feature_m: Vec<f64>,
    /// Per fragment, the narrowest side of a pad or via land it meets (m);
    /// infinite when it meets none.
    pub pad_feature_m: Vec<f64>,
}

impl Mesh {
    /// The mesh's size as the budget and the results count it.
    #[must_use]
    pub fn measured_count(&self) -> u64 {
        u64::from(self.unknowns)
    }
}

/// Mesh failures.
#[derive(Debug, thiserror::Error)]
pub enum MeshError {
    #[error("the selected nets have no copper")]
    NoCopper,
    #[error(transparent)]
    Poly(#[from] PolyError),
}

pub(crate) fn rect_m(rect: &Rect) -> [f64; 4] {
    [
        rect.min_x / NM_PER_M,
        rect.min_y / NM_PER_M,
        rect.max_x / NM_PER_M,
        rect.max_y / NM_PER_M,
    ]
}

/// Shared grid for every plane of the model.
pub fn shared_grid(
    model: &BoardModel,
    options: &MeshOptions,
) -> Result<(Descriptor, Pitch, f64), MeshError> {
    let mut union: Option<Rect> = None;
    let mut area = 0.0;
    for plane in &model.planes {
        let [x0, y0, x1, y1] = rect_m(&plane.bounds);
        area += (x1 - x0) * (y1 - y0);
        union = Some(union.map_or(plane.bounds, |u| u.union(&plane.bounds)));
    }
    let union = union.ok_or(MeshError::NoCopper)?;
    let pitch = grid::choose_pitch(area, options.budget, options.accuracy_level);
    let [x0, y0, x1, y1] = rect_m(&union);
    Ok((
        grid::descriptor(x0, y0, x1 - x0, y1 - y0, pitch.pitch_m),
        pitch,
        area,
    ))
}

/// Fragments by `(plane, level, ix, iy)` of their leaf cell.
type CellIndex = HashMap<(u32, u8, i64, i64), Vec<u32>>;
/// Fragments by `(plane, ix, iy)` of the background cell they lie in.
pub(crate) type BaseIndex = HashMap<(u32, i64, i64), Vec<u32>>;

fn index_cells(fragments: &[Fragment]) -> (CellIndex, BaseIndex) {
    let mut cells: CellIndex = HashMap::new();
    let mut base: BaseIndex = HashMap::new();
    for (id, fragment) in fragments.iter().enumerate() {
        let id = u32::try_from(id).unwrap_or(u32::MAX);
        let [ix, iy] = fragment.cell;
        cells
            .entry((fragment.plane, fragment.level, ix, iy))
            .or_default()
            .push(id);
        let [bx, by] = fragment.base_cell();
        base.entry((fragment.plane, bx, by)).or_default().push(id);
    }
    (cells, base)
}

/// The cells of the next level inside `cell` that lie along its `side`.
fn children_on(cell: [i64; 2], side: Side) -> [[i64; 2]; 2] {
    let [x, y] = [cell[0] * 2, cell[1] * 2];
    match side {
        Side::Left => [[x, y], [x, y + 1]],
        Side::Right => [[x + 1, y], [x + 1, y + 1]],
        Side::Low => [[x, y], [x + 1, y]],
        Side::High => [[x, y + 1], [x + 1, y + 1]],
    }
}

/// Fragments in the leaves of the split cell `cell` that face `side`.
fn finer(
    key: (u32, u8, [i64; 2]),
    side: Side,
    index: &CellIndex,
    refinement: &Refinement,
    out: &mut Vec<u32>,
) {
    let (plane, level, cell) = key;
    for child in children_on(cell, side) {
        if let Some(found) = index.get(&(plane, level + 1, child[0], child[1])) {
            out.extend(found);
        } else if refinement.is_split(plane, level + 1, child) {
            finer((plane, level + 1, child), side, index, refinement, out);
        }
    }
}

/// Fragments across `side` of `fragment`'s cell: in the same-level cell,
/// in its leaves when it is split, or in the coarser leaf that contains it.
fn across(fragment: &Fragment, side: Side, index: &CellIndex, refinement: &Refinement) -> Vec<u32> {
    let [ox, oy] = side.offset();
    let next = [fragment.cell[0] + ox, fragment.cell[1] + oy];
    let (plane, level) = (fragment.plane, fragment.level);
    if let Some(found) = index.get(&(plane, level, next[0], next[1])) {
        return found.clone();
    }
    let mut out = Vec::new();
    if refinement.is_split(plane, level, next) {
        finer(
            (plane, level, next),
            side.opposite(),
            index,
            refinement,
            &mut out,
        );
        return out;
    }
    for up in 1..=level {
        if let Some(found) = index.get(&(plane, level - up, next[0] >> up, next[1] >> up)) {
            return found.clone();
        }
    }
    out
}

fn coordinate(point: [f64; 2], side: Side) -> f64 {
    if side.is_x() { point[0] } else { point[1] }
}

/// Reciprocal neighbour records across the +X and +Y sides of every cell.
fn link(
    fragments: &[Fragment],
    grid: &Descriptor,
    index: &CellIndex,
    refinement: &Refinement,
) -> (Vec<Vec<Neighbour>>, u64, u64) {
    let mut neighbours: Vec<Vec<Neighbour>> = vec![Vec::new(); fragments.len()];
    let (mut links, mut clamped) = (0u64, 0u64);
    for (a, fragment) in fragments.iter().enumerate() {
        for side in [Side::Right, Side::High] {
            let others = across(fragment, side, index, refinement);
            if others.is_empty() {
                continue;
            }
            let mine = fragment.intervals(side, grid);
            let line = fragment.side_line(side, grid);
            for b in others {
                let other = &fragments[b as usize];
                let shared_m = cutcell::overlap(&mine, &other.intervals(side.opposite(), grid));
                if shared_m < MIN_SHARED_EDGE_M {
                    continue;
                }
                let factor = |point: [f64; 2]| (coordinate(point, side) - line).abs() / shared_m;
                let (raw_ab, raw_ba) = (factor(fragment.point_m), factor(other.point_m));
                clamped += u64::from(raw_ab < ALPHA_FLOOR) + u64::from(raw_ba < ALPHA_FLOOR);
                let (ab, ba) = (raw_ab.max(ALPHA_FLOOR), raw_ba.max(ALPHA_FLOOR));
                let a32 = u32::try_from(a).unwrap_or(u32::MAX);
                neighbours[a].push(Neighbour {
                    other: b,
                    side,
                    alpha_out: ab,
                    alpha_in: ba,
                    shared_m,
                });
                neighbours[b as usize].push(Neighbour {
                    other: a32,
                    side: side.opposite(),
                    alpha_out: ba,
                    alpha_in: ab,
                    shared_m,
                });
                links += 1;
            }
        }
    }
    (neighbours, links, clamped)
}

/// Hanging faces of the linked mesh.
fn hanging_faces(fragments: &[Fragment], neighbours: &[Vec<Neighbour>]) -> Vec<Hanging> {
    let mut out = Vec::new();
    for (c, links) in neighbours.iter().enumerate() {
        let level = fragments[c].level;
        for side in Side::ALL {
            let fine: Vec<(u32, f64)> = links
                .iter()
                .filter(|n| n.side == side && fragments[n.other as usize].level > level)
                .map(|n| (n.other, 1.0 / (n.alpha_out + n.alpha_in)))
                .collect();
            if fine.len() > 1 {
                out.push(Hanging {
                    coarse: u32::try_from(c).unwrap_or(u32::MAX),
                    fine,
                });
            }
        }
    }
    out
}

type Touched = BTreeMap<(ContactKind, String, String), Vec<u32>>;

/// Per pad, the copper area (m^2) it covers on each fragment it takes.
type Covered = BTreeMap<String, Vec<(u32, f64)>>;

/// Smallest uncovered area seen per fragment; `None` outside every contact.
/// Also notes fragments taken by two or more different contacts: the
/// fragments that join contacts into one node.
struct Uncovered {
    area: Vec<Option<f64>>,
    owner: Vec<Option<ContactKind>>,
    bridging: Vec<bool>,
    via_feature: Vec<f64>,
    pad_feature: Vec<f64>,
}

impl Uncovered {
    fn new(count: usize) -> Self {
        Self {
            area: vec![None; count],
            owner: vec![None; count],
            bridging: vec![false; count],
            via_feature: vec![f64::INFINITY; count],
            pad_feature: vec![f64::INFINITY; count],
        }
    }

    /// `feature_m` is the contact's size: drill diameter for a via wall,
    /// narrowest side for a pad or land.
    fn record(
        &mut self,
        (kind, feature_m): (&ContactKind, f64),
        taken: &[(u32, f64)],
        fragments: &[Fragment],
    ) {
        for &(id, share) in taken {
            let feature = match kind {
                ContactKind::Via(_) => &mut self.via_feature[id as usize],
                ContactKind::Pad(_) => &mut self.pad_feature[id as usize],
            };
            *feature = feature.min(feature_m);
            let f = &fragments[id as usize];
            let left = f.area_m2 * (1.0 - share).max(0.0);
            let slot = &mut self.area[id as usize];
            *slot = Some(slot.map_or(left, |v| v.min(left)));
            match &self.owner[id as usize] {
                None => self.owner[id as usize] = Some(kind.clone()),
                Some(seen) => self.bridging[id as usize] |= seen != kind,
            }
        }
    }
}

/// Via wall rings on every plane of each barrel's net and span.
fn associate_walls(
    model: &BoardModel,
    sites: &Sites<'_>,
    memo: &mut Overlaps,
    touched: &mut Touched,
    uncovered: &mut Uncovered,
) -> Result<(), PolyError> {
    for barrel in &model.barrels {
        let Some(wall) = &barrel.wall else {
            continue;
        };
        let cover = Cover::new(wall, sites.grid, (1 << 63) | u64::from(barrel.hole))?;
        for (plane_id, plane) in model.planes.iter().enumerate() {
            if plane.net_key != barrel.net_key || !barrel.slices.contains(&plane.slice_key) {
                continue;
            }
            let plane_id = u32::try_from(plane_id).unwrap_or(u32::MAX);
            let taken = cover.touching(plane_id, sites, memo);
            uncovered.record((&wall.kind, 2.0 * barrel.radius_m), &taken, sites.fragments);
            touched
                .entry((
                    wall.kind.clone(),
                    plane.slice_key.clone(),
                    plane.net_key.clone(),
                ))
                .or_default()
                .extend(taken.iter().map(|t| t.0));
        }
    }
    Ok(())
}

/// Fragments each contact takes, keyed by contact.
fn associate(
    model: &BoardModel,
    sites: &Sites<'_>,
    options: &MeshOptions,
    memo: &mut Overlaps,
) -> Result<(Touched, Uncovered, Covered), PolyError> {
    let Sites {
        fragments, grid, ..
    } = sites;
    let mut touched: Touched = BTreeMap::new();
    let mut covered: Covered = BTreeMap::new();
    let mut uncovered = Uncovered::new(fragments.len());
    for (plane_id, plane) in model.planes.iter().enumerate() {
        let plane_id = u32::try_from(plane_id).unwrap_or(u32::MAX);
        for (index, contact) in plane.contacts.iter().enumerate() {
            if matches!(contact.kind, ContactKind::Via(_)) && options.vias == ViaContact::Wall {
                continue;
            }
            let key = (u64::from(plane_id) << 32) | index as u64;
            let cover = Cover::new(contact, grid, key)?;
            let taken = match (&contact.kind, options.pads) {
                (ContactKind::Pad(_), PadAssociation::Majority) => {
                    cover.majority(plane_id, sites, memo)
                }
                _ => cover.touching(plane_id, sites, memo),
            };
            let b = contact.bounds;
            let feature = (b.max_x - b.min_x).min(b.max_y - b.min_y) / NM_PER_M;
            uncovered.record((&contact.kind, feature), &taken, fragments);
            if let ContactKind::Pad(key) = &contact.kind {
                covered.entry(key.clone()).or_default().extend(
                    taken
                        .iter()
                        .map(|&(id, share)| (id, share * fragments[id as usize].area_m2)),
                );
            }
            touched
                .entry((
                    contact.kind.clone(),
                    plane.slice_key.clone(),
                    plane.net_key.clone(),
                ))
                .or_default()
                .extend(taken.iter().map(|t| t.0));
        }
    }
    if options.vias == ViaContact::Wall {
        associate_walls(model, sites, memo, &mut touched, &mut uncovered)?;
    }
    for list in touched.values_mut() {
        list.sort_unstable();
        list.dedup();
    }
    Ok((touched, uncovered, covered))
}

struct UnionFind(Vec<u32>);

impl UnionFind {
    fn find(&mut self, mut x: u32) -> u32 {
        while self.0[x as usize] != x {
            let parent = self.0[x as usize];
            self.0[x as usize] = self.0[parent as usize];
            x = parent;
        }
        x
    }

    fn join(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            let (low, high) = (ra.min(rb), ra.max(rb));
            self.0[high as usize] = low;
        }
    }
}

type Numbering = (
    Vec<u32>,
    u32,
    BTreeMap<String, Option<u32>>,
    BTreeMap<String, Vec<String>>,
    BTreeMap<(u32, String), u32>,
);

/// Pad groups take the first unknowns, then via contacts, then every
/// remaining fragment its own unknown, in fragment order.
/// Joins each contact's fragments, and every fragment of one pad across its
/// slices on the same net (never across different nets); a distributed
/// contact joins none of a pad's. Returns each pad's fragments and any pad
/// keys appearing on more than one distinct net.
fn join_contacts(
    sets: &mut UnionFind,
    touched: &Touched,
    contact: PadContact,
) -> (BTreeMap<String, Vec<u32>>, BTreeMap<String, Vec<String>>) {
    let distributed = contact == PadContact::Distributed;
    let mut join = |members: &[u32]| {
        if let Some((&first, rest)) = members.split_first() {
            rest.iter().for_each(|&m| sets.join(first, m));
        }
    };
    let mut pad_by_net: BTreeMap<(String, String), Vec<u32>> = BTreeMap::new();
    let mut pad_members: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut nets_by_pad: BTreeMap<String, std::collections::BTreeSet<String>> = BTreeMap::new();
    for ((kind, _, net), members) in touched {
        match kind {
            ContactKind::Pad(key) => {
                pad_by_net
                    .entry((key.clone(), net.clone()))
                    .or_default()
                    .extend(members);
                pad_members.entry(key.clone()).or_default().extend(members);
                nets_by_pad
                    .entry(key.clone())
                    .or_default()
                    .insert(net.clone());
            }
            ContactKind::Via(_) => join(members),
        }
    }
    if !distributed {
        pad_by_net.values().for_each(|members| join(members));
    }
    let ambiguous = nets_by_pad
        .into_iter()
        .filter(|(_, nets)| nets.len() >= 2)
        .map(|(key, nets)| (key, nets.into_iter().collect()))
        .collect();
    (pad_members, ambiguous)
}

/// A distributed contact joins no pad's fragments: only via lands merge.
fn number(count: usize, touched: &Touched, contact: PadContact) -> Numbering {
    let mut sets = UnionFind((0..u32::try_from(count).unwrap_or(u32::MAX)).collect());
    let (pad_members, ambiguous) = join_contacts(&mut sets, touched, contact);
    let mut unknown_of_root: HashMap<u32, u32> = HashMap::new();
    let mut next = 0u32;
    let mut assign = |sets: &mut UnionFind, fragment: u32| {
        let root = sets.find(fragment);
        *unknown_of_root.entry(root).or_insert_with(|| {
            next += 1;
            next - 1
        })
    };
    let pads: BTreeMap<String, Option<u32>> = pad_members
        .iter()
        .map(|(key, members)| (key.clone(), members.first().map(|&m| assign(&mut sets, m))))
        .collect();
    let mut vias = BTreeMap::new();
    for ((kind, slice, _), members) in touched {
        if let (ContactKind::Via(hole), Some(&first)) = (kind, members.first()) {
            vias.insert((*hole, slice.clone()), assign(&mut sets, first));
        }
    }
    let unknown_of: Vec<u32> = (0..u32::try_from(count).unwrap_or(u32::MAX))
        .map(|f| assign(&mut sets, f))
        .collect();
    let mut all_pads = pads;
    for (kind, _, _) in touched.keys() {
        if let ContactKind::Pad(key) = kind {
            all_pads.entry(key.clone()).or_insert(None);
        }
    }
    (unknown_of, next, all_pads, ambiguous, vias)
}

/// Each pad's share of its current per unknown; for a distributed contact
/// also points the pad at the unknown it covers most.
fn spread(
    pads: &mut BTreeMap<String, Option<u32>>,
    covered: &Covered,
    unknown_of: &[u32],
    contact: PadContact,
) -> BTreeMap<String, Vec<(u32, f64)>> {
    let mut out = BTreeMap::new();
    for (key, unknown) in pads.iter_mut() {
        let Some(own) = *unknown else {
            out.insert(key.clone(), Vec::new());
            continue;
        };
        if contact == PadContact::Ideal {
            out.insert(key.clone(), vec![(own, 1.0)]);
            continue;
        }
        let mut by_unknown: BTreeMap<u32, f64> = BTreeMap::new();
        let pieces = covered.get(key).map_or(&[][..], Vec::as_slice);
        // Slivers of no measurable area still share equally if nothing else does.
        let total: f64 = pieces.iter().map(|p| p.1).sum();
        for &(fragment, area) in pieces {
            let weight = if total > 0.0 { area } else { 1.0 };
            *by_unknown.entry(unknown_of[fragment as usize]).or_default() += weight;
        }
        let sum: f64 = by_unknown.values().sum();
        let shares: Vec<(u32, f64)> = by_unknown.into_iter().map(|(u, w)| (u, w / sum)).collect();
        *unknown = shares
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
            .map(|s| s.0);
        out.insert(key.clone(), shares);
    }
    out
}

fn label(model: &BoardModel, fragments: &[Fragment], grid: &Descriptor) -> Vec<Option<u32>> {
    let locators: Vec<Locator> = model
        .planes
        .iter()
        .map(|plane| {
            Locator::new(
                &plane.operations,
                grid.origin_y_m * NM_PER_M,
                grid.dy_m * NM_PER_M,
            )
        })
        .collect();
    fragments
        .iter()
        .map(|f| {
            let point = [f.centroid_m[0] * NM_PER_M, f.centroid_m[1] * NM_PER_M];
            locators.get(f.plane as usize).and_then(|l| l.locate(point))
        })
        .collect()
}

/// Cuts every plane of `model` on the shared grid at `options.budget`.
pub fn build(model: &BoardModel, options: &MeshOptions) -> Result<Mesh, MeshError> {
    build_refined(model, options, Refinement::default())
}

/// As [`build`], with the cells `refinement` splits cut into finer leaves.
pub fn build_refined(
    model: &BoardModel,
    options: &MeshOptions,
    refinement: Refinement,
) -> Result<Mesh, MeshError> {
    build_cached(model, options, refinement, &mut MeshCache::default())
}

/// What successive refinements of one model share: each plane's cut to the
/// background grid, which refinement leaves alone.
#[derive(Debug, Default)]
pub struct MeshCache {
    grid: Option<Descriptor>,
    base: Vec<cutcell::BaseCut>,
    /// Per plane, the cut children of every cell split so far.
    children: Vec<cutcell::ChildCache>,
    overlaps: Overlaps,
    /// Leave fragments unlabelled ([`Mesh::operation_of`] all `None`): an
    /// adaptive pass is only solved, and only the final mesh's labels are
    /// read ([`label_operations`]).
    pub defer_labels: bool,
}

impl MeshCache {
    /// Every plane's background cut, made once per grid; in parallel over
    /// planes with the `rayon` feature.
    fn fill(
        &mut self,
        grid: &Descriptor,
        model: &BoardModel,
        windows: &[Window],
    ) -> Result<(), PolyError> {
        if self.grid.as_ref() != Some(grid) || self.base.len() != model.planes.len() {
            self.grid = Some(*grid);
            self.overlaps.0.clear();
            let cut = |(plane, window): (&board_model::model::Plane, &Window)| {
                cutcell::base_cut(grid, &plane.copper, window)
            };
            let cuts: Result<Vec<_>, PolyError> = {
                use rayon::prelude::*;
                model.planes.par_iter().zip(windows).map(cut).collect()
            };
            self.base = cuts?;
            self.children = vec![cutcell::ChildCache::new(); model.planes.len()];
        }
        Ok(())
    }
}

/// Labels `mesh`'s fragments with the copper operations they lie in, for a
/// mesh built with [`MeshCache::defer_labels`].
pub fn label_operations(model: &BoardModel, mesh: &mut Mesh) {
    mesh.operation_of = label(model, &mesh.fragments, &mesh.grid);
}

/// Every plane's fragments under `refinement`, from the cuts `cache` keeps.
fn cut_planes(
    grid: &Descriptor,
    refinement: &Refinement,
    cache: &mut MeshCache,
) -> Result<(Vec<Fragment>, CutStats), PolyError> {
    // Planes are cut in parallel and join in plane order, so the mesh is
    // the same on any thread count.
    let cut =
        |(plane_id, (base, children)): (usize, (&cutcell::BaseCut, &mut cutcell::ChildCache))| {
            let mut cutter = cutcell::Cutter::new(
                grid,
                u32::try_from(plane_id).unwrap_or(u32::MAX),
                refinement,
            );
            cutter
                .cut_from_cached(base, children)
                .map(|()| (cutter.fragments, cutter.stats))
        };
    let cuts: Result<Vec<_>, PolyError> = {
        use rayon::prelude::*;
        cache
            .base
            .par_iter()
            .zip(cache.children.par_iter_mut())
            .enumerate()
            .map(cut)
            .collect()
    };
    let mut fragments = Vec::new();
    let mut stats = CutStats::default();
    for (mut plane_fragments, plane_stats) in cuts? {
        stats.add(&plane_stats);
        fragments.append(&mut plane_fragments);
    }
    Ok((fragments, stats))
}

/// As [`build_refined`], reusing what `cache` holds from earlier builds of
/// the same model and options.
pub fn build_cached(
    model: &BoardModel,
    options: &MeshOptions,
    refinement: Refinement,
    cache: &mut MeshCache,
) -> Result<Mesh, MeshError> {
    let (grid, pitch, bbox_area_m2) = shared_grid(model, options)?;
    let windows: Vec<Window> = model
        .planes
        .iter()
        .map(|plane| {
            let [x0, y0, x1, y1] = rect_m(&plane.bounds);
            grid::align(&grid, [x0, y0], [x1, y1])
        })
        .collect();
    cache.fill(&grid, model, &windows)?;
    let (fragments, stats) = cut_planes(&grid, &refinement, cache)?;
    let (index, base) = index_cells(&fragments);
    let (neighbours, links, clamped_factors) = link(&fragments, &grid, &index, &refinement);
    let hanging = hanging_faces(&fragments, &neighbours);
    let sites = Sites {
        fragments: &fragments,
        grid: &grid,
        base: &base,
    };
    let (touched, uncovered, covered) = associate(model, &sites, options, &mut cache.overlaps)?;
    let (unknown_of, unknowns, mut pads, ambiguous_pads, via_contacts) =
        number(fragments.len(), &touched, options.contact);
    let pad_spread = spread(&mut pads, &covered, &unknown_of, options.contact);
    let operation_of = if cache.defer_labels {
        vec![None; fragments.len()]
    } else {
        label(model, &fragments, &grid)
    };
    Ok(Mesh {
        grid,
        pitch,
        bbox_area_m2,
        budget: options.budget,
        windows,
        fragments,
        neighbours,
        links,
        clamped_factors,
        stats,
        unknown_of,
        unknowns,
        pads,
        pad_spread,
        ambiguous_pads,
        via_contacts,
        operation_of,
        refinement,
        hanging,
        uncovered_m2: uncovered
            .area
            .into_iter()
            .map(|v| v.unwrap_or(0.0))
            .collect(),
        joins: uncovered.bridging,
        via_feature_m: uncovered.via_feature,
        pad_feature_m: uncovered.pad_feature,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_pad_key_across_different_nets_never_merges_unknowns() {
        // Two pads sharing the same REF.PAD key on two different nets must keep
        // separate unknowns in ideal-pad mode, while slices of the same net still merge.
        let mut touched: Touched = BTreeMap::new();
        touched.insert(
            (ContactKind::Pad("J1.0".into()), "F.Cu".into(), "GND".into()),
            vec![0],
        );
        touched.insert(
            (ContactKind::Pad("J1.0".into()), "B.Cu".into(), "GND".into()),
            vec![1],
        );
        touched.insert(
            (ContactKind::Pad("J1.0".into()), "F.Cu".into(), "5V".into()),
            vec![2],
        );
        let (unknown_of, _, _, ambiguous, _) = number(3, &touched, PadContact::Ideal);
        assert_eq!(unknown_of[0], unknown_of[1], "same pad on same net merges");
        assert_ne!(
            unknown_of[0], unknown_of[2],
            "same pad key on different nets must not short together"
        );
        assert_eq!(
            ambiguous.get("J1.0"),
            Some(&vec!["5V".to_owned(), "GND".to_owned()]),
            "duplicate pad key across nets must be recorded as ambiguous"
        );
    }
}
