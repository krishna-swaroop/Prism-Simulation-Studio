//! Aggregation of small cuts and the reference.

use super::core::*;
use crate::kernel::agg;
use crate::kernel::cut::CutMesh;
use crate::kernel::poly::basis_at;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Which conductor of a group is kept as the reference when several are
/// equally well connected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Prefer {
    Upper,
    Lower,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct MlStats {
    pub slaved: usize,
    pub difference: usize,
    pub plain: usize,
    pub kept_unslaved: usize,
    /// Slaved unknowns of an unpinned group given a difference to the
    /// group's lead (their gap voltage interpolated in their own root).
    pub lead_difference: usize,
    /// Unknowns left unslaved because no gauge-consistent rows exist for
    /// their group (rows would give its members different references, so a
    /// uniform potential would not be representable).
    pub gauge_kept: usize,
    /// Groups whose first member's row was inconsistent, led by another.
    pub lead_moved: usize,
    pub rule2_fallback: usize,
    pub orphans: usize,
    pub promoted_islands: usize,
    pub attached_slivers: usize,
    /// Unknowns removed as the reference (rule 4).
    pub reference: usize,
    pub free: usize,
}

/// `x_full = C x_reduced`: per full unknown, its reduced unknowns and weights.
#[derive(Clone, Debug, Default)]
pub struct MlConstraint {
    pub rows: Vec<Vec<(u32, f64)>>,
    pub nfree: usize,
    pub stats: MlStats,
    /// Per free unknown, its full unknown.
    pub free_dof: Vec<u32>,
    /// The full unknowns removed as the reference, one per linked group.
    pub pinned: Vec<u32>,
    /// Per full unknown, its copper island: pieces joined through their
    /// unknowns, attached slivers joined to their root. The rows interpolate
    /// within an island, and the static modes are per island.
    pub island: Vec<u32>,
}

/// The root of `x` in the union-find `uf`.
fn find(uf: &mut [u32], mut x: u32) -> u32 {
    while uf[x as usize] != x {
        uf[x as usize] = uf[uf[x as usize] as usize];
        x = uf[x as usize];
    }
    x
}

/// The island of every full unknown: unknowns of one conductor joined
/// through its pieces.
fn islands(core: &Core) -> Vec<u32> {
    let mut uf: Vec<u32> = (0..core.n as u32).collect();
    for (k, cm) in core.cms.iter().enumerate() {
        for d in &cm.dofmap {
            let a = find(&mut uf, (core.off[k] + d[0] as usize) as u32);
            for &q in &d[1..] {
                let b = find(&mut uf, (core.off[k] + q as usize) as u32);
                uf[b as usize] = a;
            }
        }
    }
    (0..core.n as u32).map(|d| find(&mut uf, d)).collect()
}

/// [`MlConstraint::island`].
fn copper_islands(core: &Core, roots: &Roots) -> Vec<u32> {
    let mut island = islands(core);
    let mut uf: Vec<u32> = (0..core.n as u32).collect();
    for (k, sl) in roots.sliver.iter().enumerate() {
        for (&p, &r) in sl {
            let a = find(&mut uf, island[piece_dofs(core, k, p)[0] as usize]);
            let b = find(&mut uf, island[piece_dofs(core, k, r)[0] as usize]);
            uf[b as usize] = a;
        }
    }
    for x in &mut island {
        *x = find(&mut uf, *x);
    }
    island
}

/// Per conductor: root pieces (islands without one promoted) and
/// sliver pieces attached to a neighbouring root.
struct Roots {
    root: Vec<Vec<bool>>,
    sliver: Vec<BTreeMap<u32, u32>>,
    adj: Vec<Vec<Vec<u32>>>,
}

fn conductor_roots(core: &Core, eta: f64, stats: &mut MlStats) -> Roots {
    let mut out = Roots {
        root: Vec::new(),
        sliver: Vec::new(),
        adj: Vec::new(),
    };
    for cm in &core.cms {
        let adj = agg::adjacency(cm);
        let keep = vec![true; cm.pieces.len()];
        let mut ast = agg::AggStats::default();
        let mut slivers = Vec::new();
        let mut root = agg::roots(cm, &adj, eta, &keep, &mut ast, &mut slivers);
        let near = agg::vertex_neighbours(cm);
        let mut sl = BTreeMap::new();
        for members in slivers {
            if let Some(r) = agg::neighbour_root(cm, &near, &root, &members) {
                for m in members {
                    sl.insert(m as u32, r as u32);
                }
                stats.attached_slivers += 1;
            } else if let Some(&best) = members
                .iter()
                .max_by(|&&a, &&b| cm.pieces[a].frac.total_cmp(&cm.pieces[b].frac))
            {
                root[best] = true;
                ast.promoted_islands += 1;
            }
        }
        stats.promoted_islands += ast.promoted_islands;
        out.root.push(root);
        out.sliver.push(sl);
        out.adj.push(adj);
    }
    out
}

/// Element → (hops, root piece) reachable from `start` in conductor `k`.
fn roots_from(roots: &Roots, cm: &CutMesh, k: usize, start: &[u32]) -> BTreeMap<u32, (u32, u32)> {
    let mut dist: BTreeMap<u32, u32> = start.iter().map(|&p| (p, 0)).collect();
    let mut queue: VecDeque<u32> = start.iter().copied().collect();
    let mut found: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let note = |found: &mut BTreeMap<u32, (u32, u32)>, p: u32, h: u32| {
        let e = cm.pieces[p as usize].elem;
        let better = found.get(&e).is_none_or(|&(fh, fp)| (h, p) < (fh, fp));
        if better {
            found.insert(e, (h, p));
        }
    };
    for &p in start {
        if let Some(&r) = roots.sliver[k].get(&p) {
            note(&mut found, r, 1);
        }
    }
    while let Some(u) = queue.pop_front() {
        let h = dist[&u];
        if roots.root[k][u as usize] {
            note(&mut found, u, h);
        }
        if h >= DEPTH {
            continue;
        }
        for &v in &roots.adj[k][u as usize] {
            if let std::collections::btree_map::Entry::Vacant(slot) = dist.entry(v) {
                slot.insert(h + 1);
                queue.push_back(v);
            }
        }
    }
    found
}

/// Per full unknown: the pieces of its conductor that hold it.
fn pieces_of(core: &Core) -> Vec<Vec<u32>> {
    let mut out = vec![Vec::new(); core.n];
    for (k, cm) in core.cms.iter().enumerate() {
        for (p, d) in cm.dofmap.iter().enumerate() {
            for &x in d {
                let v: &mut Vec<u32> = &mut out[core.off[k] + x as usize];
                if v.last() != Some(&(p as u32)) {
                    v.push(p as u32);
                }
            }
        }
    }
    out
}

/// The root piece of conductor `k` in element `e`, if any.
fn root_in(core: &Core, roots: &Roots, k: usize, e: u32) -> Option<u32> {
    core.cms[k].elem_pieces[e as usize]
        .iter()
        .copied()
        .find(|&p| roots.root[k][p as usize])
}

/// Full unknowns of piece `p` of conductor `k`.
fn piece_dofs(core: &Core, k: usize, p: u32) -> [u32; 6] {
    core.cms[k].dofmap[p as usize].map(|d| (core.off[k] + d as usize) as u32)
}

struct NodeCtx<'c, 'a> {
    core: &'c Core<'a>,
    roots: &'c Roots,
    gauge: &'c Gauge,
    /// Per full unknown, its copper island ([`islands`]).
    island: &'c [u32],
    /// Unslaved unknowns at the node, ordered by (conductor, id).
    mates: Vec<u32>,
}

/// Each pinned group's reference, as the static modes see it: `None` for a
/// pin on a reference conductor (held: no mode moves it), else the pin's
/// conductor. Chosen before any row (rule 4 first), so rows can be checked.
struct Gauge {
    key: std::collections::HashMap<u32, Option<u32>>,
}

impl Gauge {
    fn new(core: &Core, pins: &BTreeSet<u32>, refs: Option<&[bool]>) -> Self {
        let key = pins
            .iter()
            .map(|&p| {
                let k = core.dof_cond[p as usize];
                let held = refs.is_some_and(|r| r.get(k as usize).copied().unwrap_or(false));
                (core.group[p as usize], (!held).then_some(k))
            })
            .collect();
        Self { key }
    }

    /// A row's gauge offset: per reference that is not held, the weight of
    /// the row's unknowns referred to it. Members of one group are
    /// consistent when their offsets agree.
    fn offset(&self, core: &Core, row: &[(u32, f64)]) -> Vec<(u32, f64)> {
        let mut out: BTreeMap<u32, f64> = BTreeMap::new();
        for &(q, w) in row {
            if let Some(Some(k)) = self.key.get(&core.group[q as usize]) {
                *out.entry(*k).or_insert(0.0) += w;
            }
        }
        out.into_iter().filter(|e| e.1.abs() > OFFSET_TOL).collect()
    }

    /// `offset` suits `d`'s own row: its group's reference when the group
    /// is pinned (none when held); a group with no pin inherits its rows'
    /// reference, which must be a single one (none, or one conductor with
    /// weight 1), never a mix.
    fn suits(&self, core: &Core, d: u32, offset: &[(u32, f64)]) -> bool {
        match self.key.get(&core.group[d as usize]) {
            Some(Some(k)) => same_offset(offset, &[(*k, 1.0)]),
            Some(None) => offset.is_empty(),
            None => match offset {
                [] => true,
                [(_, w)] => (w - 1.0).abs() <= OFFSET_TOL,
                _ => false,
            },
        }
    }
}

/// Two gauge offsets agree to this.
const OFFSET_TOL: f64 = 1e-9;

fn same_offset(a: &[(u32, f64)], b: &[(u32, f64)]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.0 == y.0 && (x.1 - y.1).abs() <= OFFSET_TOL)
}

impl NodeCtx<'_, '_> {
    /// Every root unknown with a weight lies on `d`'s copper island: a row
    /// interpolating `d` from another island (another piece of the same
    /// conductor in the element) breaks the static modes, whose value is
    /// per island.
    fn on_island(&self, d: u32, w: &[f64; 6], pk: &[u32; 6]) -> bool {
        let isl = self.island[d as usize];
        (0..6).all(|i| w[i] == 0.0 || self.island[pk[i] as usize] == isl)
    }

    /// A companion of `d` for the difference rule: an unslaved unknown `q` at
    /// the node, of another conductor and the same group, whose conductor
    /// has a root in `e` with unknowns in the same groups as `pk`.
    fn companion(&self, d: u32, e: u32, pk: &[u32; 6]) -> Option<(u32, [u32; 6])> {
        let core = self.core;
        let k = core.dof_cond[d as usize];
        for &q in &self.mates {
            let kq = core.dof_cond[q as usize];
            if kq == k || core.group[q as usize] != core.group[d as usize] {
                continue;
            }
            let Some(qp) = root_in(core, self.roots, kq as usize, e) else {
                continue;
            };
            let qk = piece_dofs(core, kq as usize, qp);
            if (0..6).all(|i| core.group[qk[i] as usize] == core.group[pk[i] as usize])
                && (0..6).all(|i| self.island[qk[i] as usize] == self.island[q as usize])
            {
                return Some((q, qk));
            }
        }
        None
    }

    fn has_companion_root(&self, e: u32) -> bool {
        self.mates.iter().any(|&q| {
            root_in(
                self.core,
                self.roots,
                self.core.dof_cond[q as usize] as usize,
                e,
            )
            .is_some()
        })
    }
}

/// Rule 2: one root element for every slaved unknown at the node when they
/// share one (fewest hops, then one where a companion conductor has a
/// root); otherwise each its nearest.
fn choose_roots(
    ctx: &NodeCtx,
    found: &BTreeMap<u32, BTreeMap<u32, (u32, u32)>>,
    stats: &mut MlStats,
) -> BTreeMap<u32, (u32, u32)> {
    let mut choice = BTreeMap::new();
    let mut common: Option<BTreeSet<u32>> = None;
    for f in found.values() {
        let keys: BTreeSet<u32> = f.keys().copied().collect();
        common = Some(match common {
            None => keys,
            Some(c) => c.intersection(&keys).copied().collect(),
        });
    }
    let common = common.unwrap_or_default();
    let score = |e: u32| {
        let hops = found.values().map(|f| f[&e].0).max().unwrap_or(0);
        (hops, u32::from(!ctx.has_companion_root(e)), e)
    };
    if let Some(e) = common.iter().copied().min_by_key(|&e| score(e)) {
        for (&d, f) in found {
            choice.insert(d, (e, f[&e].1));
        }
        return choice;
    }
    stats.rule2_fallback += 1;
    for (&d, f) in found {
        if let Some((&e, &(_, p))) = f.iter().min_by_key(|(e, (h, _))| (*h, **e)) {
            choice.insert(d, (e, p));
        }
    }
    choice
}

/// Shape weights of slaved `d` in element `e`, and the full unknowns of its
/// root piece `pr` there.
fn root_weights(core: &Core, d: u32, (e, pr): (u32, u32)) -> ([f64; 6], [u32; 6]) {
    let k = core.dof_cond[d as usize] as usize;
    let x = core.mesh.affine[e as usize].to_ref(core.mesh.node_pos(core.dof_node[d as usize]));
    (basis_at(x[0], x[1]), piece_dofs(core, k, pr))
}

/// The row of slaved `d` in a group with an unslaved member at the node: a
/// difference to that member (gap voltage interpolated, so the member's
/// reference carries over), or `None` (left unslaved) when no companion has
/// a root in `d`'s element.
fn slave_row(
    ctx: &NodeCtx,
    d: u32,
    at: (u32, u32),
    stats: &mut MlStats,
) -> Option<Vec<(u32, f64)>> {
    let (w, pk) = root_weights(ctx.core, d, at);
    if let Some((q, qk)) = ctx
        .companion(d, at.0, &pk)
        .filter(|_| ctx.on_island(d, &w, &pk))
    {
        stats.difference += 1;
        let mut row = vec![(q, 1.0)];
        row.extend((0..6).map(|i| (pk[i], w[i])));
        row.extend((0..6).map(|i| (qk[i], -w[i])));
        return Some(row);
    }
    stats.kept_unslaved += 1;
    None
}

/// Rows for the slaved members of a group with no unslaved member at the
/// node, all with one gauge offset, or `None` (all left unslaved). The
/// first member (the lead) is interpolated in its root; each other member
/// is a difference to the lead where the lead's conductor has a root in the
/// member's element over the same groups (exact by construction), else
/// interpolated plainly if its offset matches the lead's.
fn group_rows(
    ctx: &NodeCtx,
    members: &[(u32, (u32, u32))],
    stats: &mut MlStats,
) -> Option<Vec<(u32, Vec<(u32, f64)>)>> {
    // the first member whose own row is consistent leads; the others follow
    (0..members.len()).find_map(|l| {
        let mut order = members.to_vec();
        order.swap(0, l);
        let (rows, plain, lead_diff) = rows_led_by_first(ctx, &order)?;
        stats.plain += plain;
        stats.lead_difference += lead_diff;
        stats.lead_moved += usize::from(l > 0);
        Some(rows)
    })
}

/// [`group_rows`] with the first member as the lead: the rows and how many
/// are plain and lead differences.
fn rows_led_by_first(
    ctx: &NodeCtx,
    members: &[(u32, (u32, u32))],
) -> Option<(Vec<(u32, Vec<(u32, f64)>)>, usize, usize)> {
    let core = ctx.core;
    let (&(lead, lead_at), rest) = members.split_first()?;
    let (lw, lk) = root_weights(core, lead, lead_at);
    let lead_row: Vec<(u32, f64)> = (0..6).map(|i| (lk[i], lw[i])).collect();
    let lead_offset = ctx.gauge.offset(core, &lead_row);
    // the lead's row must carry the lead's own reference and island
    if !ctx.gauge.suits(core, lead, &lead_offset) || !ctx.on_island(lead, &lw, &lk) {
        return None;
    }
    let lead_isl = ctx.island[lead as usize];
    let kl = core.dof_cond[lead as usize] as usize;
    let mut out = vec![(lead, lead_row.clone())];
    let (mut plain, mut lead_diff) = (1, 0);
    for &(d, at) in rest {
        let (w, pk) = root_weights(core, d, at);
        if !ctx.on_island(d, &w, &pk) {
            return None;
        }
        let lead_root = root_in(core, ctx.roots, kl, at.0)
            .map(|qp| piece_dofs(core, kl, qp))
            .filter(|qk| {
                (0..6).all(|i| {
                    core.group[qk[i] as usize] == core.group[pk[i] as usize]
                        && ctx.island[qk[i] as usize] == lead_isl
                })
            });
        let row: Vec<(u32, f64)> = if let Some(qk) = lead_root {
            lead_diff += 1;
            let mut row = lead_row.clone();
            row.extend((0..6).map(|i| (pk[i], w[i])));
            row.extend((0..6).map(|i| (qk[i], -w[i])));
            row
        } else {
            let row: Vec<(u32, f64)> = (0..6).map(|i| (pk[i], w[i])).collect();
            if !same_offset(&ctx.gauge.offset(core, &row), &lead_offset) {
                return None;
            }
            plain += 1;
            row
        };
        out.push((d, row));
    }
    Some((out, plain, lead_diff))
}

/// Ties small cut pieces to a neighbour's unknowns and removes one unknown per linked group.
#[must_use]
pub fn constrain(core: &Core, eta: f64, prefer: Prefer) -> MlConstraint {
    constrain_with(core, eta, prefer, None)
}

/// [`constrain`] with the reference taken on `reference` conductors where a
/// group has one (`reference[k]`: conductor `k` is of the reference net),
/// as the static split needs ([`super::modes`]).
#[must_use]
pub fn constrain_ref(core: &Core, eta: f64, prefer: Prefer, reference: &[bool]) -> MlConstraint {
    constrain_with(core, eta, prefer, Some(reference))
}

fn constrain_with(core: &Core, eta: f64, prefer: Prefer, refs: Option<&[bool]>) -> MlConstraint {
    let mut stats = MlStats::default();
    let roots = conductor_roots(core, eta, &mut stats);
    let mut unsl = vec![false; core.n];
    for (k, cm) in core.cms.iter().enumerate() {
        for (p, d) in cm.dofmap.iter().enumerate() {
            if roots.root[k][p] {
                for &x in d {
                    unsl[core.off[k] + x as usize] = true;
                }
            }
        }
    }
    let holders = pieces_of(core);
    // rule 4 first: every group with a root unknown gets its pin now, so
    // the rows can be checked against the references they will have
    let early = pick_reference(core, &unsl, prefer, refs);
    let gauge = Gauge::new(core, &early, refs);
    let island = copper_islands(core, &roots);
    let mut at_node: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for d in 0..core.n {
        at_node.entry(core.dof_node[d]).or_default().push(d as u32);
    }
    let mut rows: Vec<Option<Vec<(u32, f64)>>> = vec![None; core.n];
    let mut kept = Vec::new();
    for ds in at_node.values() {
        node_rows(
            core,
            &roots,
            (&unsl, &holders),
            (ds, &gauge, &island),
            (&mut rows, &mut kept),
            &mut stats,
        );
    }
    for d in kept {
        unsl[d as usize] = true;
    }
    let mut c = reference(core, &unsl, rows, (prefer, refs, &early), stats);
    c.island = island;
    c
}

fn node_rows(
    core: &Core,
    roots: &Roots,
    (unsl, holders): (&[bool], &[Vec<u32>]),
    (ds, gauge, island): (&[u32], &Gauge, &[u32]),
    (rows, kept): (&mut [Option<Vec<(u32, f64)>>], &mut Vec<u32>),
    stats: &mut MlStats,
) {
    let slaved: Vec<u32> = ds.iter().copied().filter(|&d| !unsl[d as usize]).collect();
    if slaved.is_empty() {
        return;
    }
    stats.slaved += slaved.len();
    let mut mates: Vec<u32> = ds.iter().copied().filter(|&d| unsl[d as usize]).collect();
    mates.sort_by_key(|&q| (core.dof_cond[q as usize], q));
    let ctx = NodeCtx {
        core,
        roots,
        gauge,
        island,
        mates,
    };
    let mut found = BTreeMap::new();
    // groups with an unslaved member at the node (a root unknown, or an
    // orphan left unslaved)
    let mut held: BTreeSet<u32> = ctx.mates.iter().map(|&q| core.group[q as usize]).collect();
    for &d in &slaved {
        let k = core.dof_cond[d as usize] as usize;
        let f = roots_from(roots, &core.cms[k], k, &holders[d as usize]);
        if f.is_empty() {
            stats.orphans += 1;
            kept.push(d);
            held.insert(core.group[d as usize]);
        } else {
            found.insert(d, f);
        }
    }
    let choice = choose_roots(&ctx, &found, stats);
    // per group, its slaved members by (conductor, id)
    let mut by_group: BTreeMap<u32, Vec<(u32, (u32, u32))>> = BTreeMap::new();
    for (d, at) in choice {
        by_group
            .entry(core.group[d as usize])
            .or_default()
            .push((d, at));
    }
    for (g, mut members) in by_group {
        members.sort_by_key(|&(d, _)| (core.dof_cond[d as usize], d));
        member_rows(&ctx, (&members, held.contains(&g)), (rows, kept), stats);
    }
}

/// The rows of one group's slaved members at a node: differences to an
/// unslaved member when the group has one there (`held`), else
/// [`group_rows`]; members without a row are `kept` unslaved.
fn member_rows(
    ctx: &NodeCtx,
    (members, held): (&[(u32, (u32, u32))], bool),
    (rows, kept): (&mut [Option<Vec<(u32, f64)>>], &mut Vec<u32>),
    stats: &mut MlStats,
) {
    if held {
        for &(d, at) in members {
            match slave_row(ctx, d, at, stats) {
                Some(row) => rows[d as usize] = Some(row),
                None => kept.push(d),
            }
        }
        return;
    }
    match group_rows(ctx, members, stats) {
        Some(list) => {
            for (d, row) in list {
                rows[d as usize] = Some(row);
            }
        }
        None => {
            stats.gauge_kept += members.len();
            kept.extend(members.iter().map(|m| m.0));
        }
    }
}

/// Rule 4's choice: per linked group of the unslaved unknowns, the one held
/// by the most pieces (ties by `prefer`, then id); with `reference`, an
/// unknown of a reference conductor first, so the static modes are exact
/// ([`super::modes`]).
fn pick_reference(
    core: &Core,
    unsl: &[bool],
    prefer: Prefer,
    reference: Option<&[bool]>,
) -> BTreeSet<u32> {
    let mut degree = vec![0u32; core.n];
    for (k, cm) in core.cms.iter().enumerate() {
        for &x in cm.dofmap.iter().flatten() {
            degree[core.off[k] + x as usize] += 1;
        }
    }
    let mut best: BTreeMap<u32, (u8, u32, i64, u32)> = BTreeMap::new();
    for d in (0..core.n).filter(|&d| unsl[d]) {
        let k = i64::from(core.dof_cond[d]);
        let side = if prefer == Prefer::Upper { k } else { -k };
        let other = reference.map_or(0, |r| {
            u8::from(!r.get(core.dof_cond[d] as usize).copied().unwrap_or(false))
        });
        let key = (other, u32::MAX - degree[d], side, d as u32);
        let g = core.group[d];
        if best.get(&g).is_none_or(|b| key < *b) {
            best.insert(g, key);
        }
    }
    best.values().map(|b| b.3).collect()
}

/// Rule 4: per linked group of the unslaved unknowns, remove the
/// best-connected one (most pieces holding it; ties by `prefer`, then id);
/// then number the rest and map every row onto them. Groups pinned before
/// the rows (`early`) keep that pin; only groups whose unslaved unknowns
/// were all kept later get one now.
fn reference(
    core: &Core,
    unsl: &[bool],
    rows: Vec<Option<Vec<(u32, f64)>>>,
    (prefer, refs, early): (Prefer, Option<&[bool]>, &BTreeSet<u32>),
    mut stats: MlStats,
) -> MlConstraint {
    let pinned_groups: BTreeSet<u32> = early.iter().map(|&p| core.group[p as usize]).collect();
    let mut pinned = early.clone();
    pinned.extend(
        pick_reference(core, unsl, prefer, refs)
            .into_iter()
            .filter(|&p| !pinned_groups.contains(&core.group[p as usize])),
    );
    let mut id = vec![u32::MAX; core.n];
    let mut nfree = 0u32;
    let mut free_dof = Vec::new();
    for d in 0..core.n {
        if unsl[d] && !pinned.contains(&(d as u32)) {
            id[d] = nfree;
            nfree += 1;
            free_dof.push(d as u32);
        }
    }
    let map = |row: &[(u32, f64)]| -> Vec<(u32, f64)> {
        row.iter()
            .filter(|(f, _)| id[*f as usize] != u32::MAX)
            .map(|&(f, w)| (id[f as usize], w))
            .collect()
    };
    let rows: Vec<Vec<(u32, f64)>> = rows
        .into_iter()
        .enumerate()
        .map(|(d, r)| {
            if unsl[d] {
                map(&[(d as u32, 1.0)])
            } else {
                r.map(|r| map(&r)).unwrap_or_default()
            }
        })
        .collect();
    stats.reference = pinned.len();
    stats.free = nfree as usize;
    MlConstraint {
        rows,
        nfree: nfree as usize,
        stats,
        free_dof,
        pinned: pinned.into_iter().collect(),
        island: Vec::new(),
    }
}
