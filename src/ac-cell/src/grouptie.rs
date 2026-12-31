//! A pin group's group connections: its contacts tied in a tree.
//!
//! The contact nearest the references seeds the tree. A search from it
//! over the whole path graph finishes the contacts in some order; each
//! later contact's parent is the first contact already in the tree that a
//! search from it finishes, and it joins the tree after. Each (contact,
//! parent) pair, taken in the order of the contacts' path-graph numbers,
//! gives one connection on the loop contact → references → parent: the
//! two contacts' chains to the references less the steps they end on in
//! common, the contact's chain `+`, the parent's `−`, kept only when it
//! brings a chain no earlier connection had. Its conductance is
//! [`GROUP_FACTOR`] times the two contact layers' DC sheet conductances
//! summed.
//!
//! The path graph's numbers are those of a graph that makes its nodes as
//! its edges first ask for them: the vertical edges first, layers by
//! depth, leaves in tree order (roots by `x` then `y`, children low `x`
//! low `y`, high `x` low `y`, low `x` high `y`, high `x` high `y`, `y`
//! up), a leaf's cavities by upper net name, lower layer's depth, lower
//! net name, the upper centre asked for before the lower; then the
//! lateral edges in the same walk, per leaf by side (`+x`, `+y`, `−x`,
//! `−y`, `y` up), neighbour, net. [`ranks`] gives each centre node its
//! place in that numbering.

use crate::cells::Cells;
use crate::padport::Search;
use crate::pathgraph::{CsrGraph, Step};
use crate::structure::Structure;
use std::collections::{BTreeSet, HashMap, HashSet};

/// A group connection's conductance over its layers' sheet conductance:
/// stiff against the copper, so a pin group's contacts move together.
const GROUP_FACTOR: f64 = 1000.0;

/// The path graph, the nodes a port's path may use, the structure and the
/// stacks.
pub(crate) type Net<'a> = (
    &'a CsrGraph,
    &'a [bool],
    &'a Structure,
    &'a crate::solve::StackFn<'a>,
);

/// A group connection: its node combination and conductance, and the
/// same as step chains.
pub(crate) type GroupTie = ((Vec<(u32, f64)>, f64), crate::structure::TieSteps);

/// A chain: its steps' circuit node pairs, from the contact toward the
/// references.
type Chain = Vec<[u32; 2]>;

/// The group connections of a pin-group side's `contacts` against `refs`
/// (the other side's contacts); `rank` numbers the path graph's nodes
/// ([`ranks`]). None when a contact cannot reach the references or the
/// other contacts.
pub(crate) fn ties(
    ws: &mut Search,
    (g, ok, s, stack): Net,
    contacts: &[u32],
    refs: &[u32],
    rank: &[u64],
) -> Vec<GroupTie> {
    if contacts.len() < 2 || refs.is_empty() {
        return Vec::new();
    }
    // one search from the references gives each contact's path, turned to
    // run from the contact
    let Some(paths) = crate::padport::routes(ws, g, ok, refs, contacts) else {
        return Vec::new();
    };
    let steps: HashMap<u32, Vec<Step>> = paths
        .into_iter()
        .map(|(c, mut p)| {
            p.reverse();
            for st in &mut p {
                st.1.reverse();
            }
            (c, p)
        })
        .collect();
    let chain: HashMap<u32, Chain> = steps
        .iter()
        .map(|(&c, p)| {
            (
                c,
                p.iter().filter_map(|&(leaf, l)| s.step(leaf, l)).collect(),
            )
        })
        .collect();
    // the seed: where the shortest path from the contacts to the
    // references starts
    let Some(seed) =
        crate::padport::route(ws, g, ok, contacts, refs).and_then(|e| e.first().map(|x| x.0))
    else {
        return Vec::new();
    };
    let Some(parent) = tree(ws, (g, ok), seed, contacts) else {
        return Vec::new();
    };
    let sheet = |c: u32| steps.get(&c).map_or(0.0, |p| sheet_dc(stack, p));
    pairs(&parent, rank, &chain)
        .into_iter()
        .filter_map(|(t, p, u, v)| {
            let y = GROUP_FACTOR * (sheet(t) + sheet(p));
            let nodes = combination(&u, &v);
            (!nodes.is_empty() && y > 0.0).then_some(((nodes, y), ([u, v], y)))
        })
        .collect()
}

/// The tie tree over `contacts` from `seed`: each contact's parent, the
/// seed its own. The contacts join in the order a search from the seed
/// finishes them; each one's parent is the first contact already joined
/// that a search from it finishes. None when one is not reached.
fn tree(
    ws: &mut Search,
    (g, ok): (&CsrGraph, &[bool]),
    seed: u32,
    contacts: &[u32],
) -> Option<HashMap<u32, u32>> {
    let mut left: HashSet<u32> = contacts.iter().copied().collect();
    let mut order: Vec<u32> = Vec::with_capacity(left.len());
    ws.run(g, ok, &[seed], &mut |n| {
        if left.remove(&n) {
            order.push(n);
        }
        left.is_empty()
    })?;
    let mut parent: HashMap<u32, u32> = HashMap::from([(seed, seed)]);
    for t in order.into_iter().filter(|&t| t != seed) {
        let p = ws.run(g, ok, &[t], &mut |n| parent.contains_key(&n))?;
        parent.insert(t, p);
    }
    Some(parent)
}

/// The connections of the tree `parent`, its contacts taken in `rank`
/// order: `(contact, parent, its chain, the parent's)`, both chains less
/// the steps they end on in common. None where the two are then equal, or
/// where neither brings a chain an earlier one had not (the first new one
/// is remembered).
fn pairs(
    parent: &HashMap<u32, u32>,
    rank: &[u64],
    chain: &HashMap<u32, Chain>,
) -> Vec<(u32, u32, Chain, Chain)> {
    let mut keys: Vec<u32> = parent.keys().copied().collect();
    keys.sort_unstable_by_key(|&n| (rank.get(n as usize).copied().unwrap_or(u64::MAX), n));
    let mut seen: BTreeSet<Chain> = BTreeSet::new();
    let mut out = Vec::new();
    for t in keys {
        let Some(&p) = parent.get(&t).filter(|&&p| p != t) else {
            continue;
        };
        let (Some(a), Some(b)) = (chain.get(&t), chain.get(&p)) else {
            continue;
        };
        let (mut u, mut v) = (a.clone(), b.clone());
        while !u.is_empty() && u.last() == v.last() {
            u.pop();
            v.pop();
        }
        if u == v {
            continue;
        }
        if seen.insert(u.clone()) || seen.insert(v.clone()) {
            out.push((t, p, u, v));
        }
    }
    out
}

/// The node combination of `u` less `v`: each step `[a, b]` as
/// `V_a − V_b`.
fn combination(u: &Chain, v: &Chain) -> Vec<(u32, f64)> {
    let mut acc: std::collections::BTreeMap<u32, f64> = std::collections::BTreeMap::new();
    for (steps, sign) in [(u, 1.0), (v, -1.0)] {
        for &[a, b] in steps {
            *acc.entry(a).or_default() += sign;
            *acc.entry(b).or_default() -= sign;
        }
    }
    acc.into_iter().filter(|x| x.1 != 0.0).collect()
}

/// The DC sheet conductance (S) of the contact's layer: the first step of
/// its path's (from the contact) cavity, `1/R□` of that plane.
fn sheet_dc(stack: &crate::solve::StackFn<'_>, p: &[Step]) -> f64 {
    let Some(&(_, [a, b])) = p.first() else {
        return 0.0;
    };
    stack(a.min(b), a.max(b)).map_or(0.0, |st| {
        let r = crate::series::metal(&st, usize::from(a > b), 0.0).0.re;
        if r > 0.0 { 1.0 / r } else { 0.0 }
    })
}

/// Each leaf's place in the tree walk: roots by `i` then `j`, each node's
/// children in slot order `di + 2 dj` (`y` up). The leaves' own order
/// where the node list does not match them.
fn walk(cells: &Cells) -> Vec<usize> {
    let n = &cells.nodes;
    let mut keys: Vec<(i64, i64, Vec<u8>)> = Vec::with_capacity(cells.leaves.len());
    let mut levels: Vec<u8> = Vec::with_capacity(cells.leaves.len());
    for (x, node) in n.iter().enumerate() {
        // pre-order: a node is a leaf unless the next is its child
        if n.get(x + 1).is_some_and(|m| m.level > node.level) {
            continue;
        }
        let up = u32::from(node.level.max(1) - 1);
        let [i, j] = node.ij;
        let bit = |v: i64, d: u32| u8::from((v >> d) & 1 == 1);
        let slots = (0..up).rev().map(|d| bit(i, d) + 2 * bit(j, d)).collect();
        keys.push((i >> up, j >> up, slots));
        levels.push(node.level);
    }
    let same = levels.len() == cells.leaves.len()
        && levels.iter().zip(&cells.leaves).all(|(&l, c)| l == c.level);
    let mut by: Vec<usize> = (0..cells.leaves.len()).collect();
    if same {
        by.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
    }
    let mut pos = vec![0; by.len()];
    for (p, &k) in by.iter().enumerate() {
        pos[k] = p;
    }
    pos
}

/// The walk's side order (`+x`, `+y`, `−x`, `−y` with `y` up) as our
/// sides (`y` down); the map is its own inverse.
const SIDES: [usize; 4] = [0, 3, 2, 1];

/// The leaves across each leaf's sides in the walk's side order, each
/// side's by their walk place.
fn neighbours(
    n_leaves: usize,
    nbs: &[(usize, usize, usize, f64)],
    pos: &[usize],
) -> Vec<[Vec<usize>; 4]> {
    let mut out: Vec<[Vec<usize>; 4]> = vec![Default::default(); n_leaves];
    for &(a, sd, b, _) in nbs {
        out[a][SIDES[sd]].push(b);
        out[b][SIDES[sd + 2]].push(a);
    }
    for sides in &mut out {
        for v in sides.iter_mut() {
            v.sort_unstable_by_key(|&k| pos[k]);
        }
    }
    out
}

/// The numbering in progress: per node its number, and the next.
struct Numbers<'a> {
    rank: Vec<u64>,
    next: u64,
    centre: &'a HashMap<(usize, usize), u32>,
}

impl Numbers<'_> {
    /// Leaf `k`'s centre node on layer `l`, numbered if it is not yet.
    fn ask(&mut self, k: usize, l: usize) {
        if let Some(&n) = self.centre.get(&(k, l))
            && self.rank[n as usize] == u64::MAX
        {
            self.rank[n as usize] = self.next;
            self.next += 1;
        }
    }
}

/// Per path-graph node (`nodes` of them), a centre node's place in the
/// numbering a graph that makes its nodes on first request would give
/// (module doc); side nodes `u64::MAX`. `nets` and `slices` are each
/// layer's, the layers by depth.
pub(crate) fn ranks(
    (cells, s): (&Cells, &Structure),
    (nets, slices): (&[&str], &[&str]),
    centre: &HashMap<(usize, usize), u32>,
    nodes: usize,
    nbs: &[(usize, usize, usize, f64)],
) -> Vec<u64> {
    let mut names: Vec<&str> = Vec::new();
    for &sl in slices {
        if !names.contains(&sl) {
            names.push(sl);
        }
    }
    let depth: Vec<usize> = slices
        .iter()
        .map(|sl| names.iter().position(|x| x == sl).unwrap_or(0))
        .collect();
    let net = |l: usize| nets.get(l).copied().unwrap_or("");
    let pos = walk(cells);
    let mut leaves: Vec<usize> = (0..cells.leaves.len()).collect();
    leaves.sort_unstable_by_key(|&k| pos[k]);
    let mut num = Numbers {
        rank: vec![u64::MAX; nodes],
        next: 0,
        centre,
    };
    // the vertical edges: a leaf's cavities from its layers at this depth
    for d in 0..names.len() {
        for &k in &leaves {
            let mut entries: Vec<(&str, usize, &str, usize, usize)> = s
                .own
                .get(k)
                .into_iter()
                .flatten()
                .filter(|c| depth.get(c.upper) == Some(&d))
                .map(|c| {
                    let lower = depth.get(c.lower).copied().unwrap_or(0);
                    (net(c.upper), lower, net(c.lower), c.upper, c.lower)
                })
                .collect();
            entries.sort_unstable();
            for e in entries {
                num.ask(k, e.3);
                num.ask(k, e.4);
            }
        }
    }
    let nb = neighbours(cells.leaves.len(), nbs, &pos);
    for d in 0..names.len() {
        let mut layers: Vec<usize> = (0..depth.len()).filter(|&l| depth[l] == d).collect();
        layers.sort_unstable_by_key(|&l| net(l));
        for &k in &leaves {
            laterals(cells, (k, &nb[k]), &layers, &mut num);
        }
    }
    // nodes no edge asked for, as the contacts ask for them
    let mut rest: Vec<u32> = centre
        .values()
        .copied()
        .filter(|&n| num.rank[n as usize] == u64::MAX)
        .collect();
    rest.sort_unstable();
    for n in rest {
        num.rank[n as usize] = num.next;
        num.next += 1;
    }
    num.rank
}

/// Leaf `k`'s lateral edges on `layers` (one depth's, by net name): per
/// side, neighbour and layer where both leaves' metal reaches the shared
/// side, the centre is asked for.
fn laterals(
    cells: &Cells,
    (k, nb): (usize, &[Vec<usize>; 4]),
    layers: &[usize],
    num: &mut Numbers,
) {
    for (slot, &sd) in SIDES.iter().enumerate() {
        for &b in &nb[slot] {
            for &l in layers {
                let both = num.centre.contains_key(&(k, l)) && num.centre.contains_key(&(b, l));
                let touch = crate::network::reaches(&cells.leaves[k], l, sd)
                    && crate::network::reaches(&cells.leaves[b], l, (sd + 2) % 4);
                if both && touch {
                    num.ask(k, l);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
