//! The section network: per emitting cell and layer a centre node and four
//! inner side nodes. Each
//! cavity section has its shunt between its top centre (or the node behind
//! its adapter) and its bottom centre, and per side an arm on the section's
//! side voltage less its centre voltage. Lateral joins run from side nodes
//! to an edge node shared with the neighbour (each cell its own half). A
//! cell coarsened on a layer, leaf or not, has its side nodes shorted to
//! its ancestor's on the ancestor's box and to the edges it shares with
//! the coarsened cells across it inside (`coarsened`), its centre left
//! free. An adapter sits in a section's top-centre lead only. Ports
//! and vias are windings across the sections' centre nodes.

use crate::adapter::Barrel;
use crate::cells::Cells;
use crate::copper::Layer;
use crate::structure::{Emitters, Half, Lateral, Pair, Shunt, half_of, neighbours, plane_factor};
use board_model::poly::PolyError;
use std::collections::{HashMap, HashSet, VecDeque};

mod coarsened;

/// A section's arm toward one side: nodes `[top side, bottom side, top
/// centre (p5), bottom centre]`, on the voltage `t − b − p5 + n5`; its half
/// cell, `None` where its inductance is an open (the arm's transformer
/// stays, its `L_k` open).
pub struct Arm {
    pub nodes: [u32; 4],
    pub layers: [usize; 2],
    pub half: Option<Half>,
}

/// An adapter: nodes `[p5, top centre]`, its section's layers and its
/// bracket `ln(r2/r1)/2π − 1/8`.
pub struct Adapt {
    pub nodes: [u32; 2],
    pub layers: [usize; 2],
    pub bracket: f64,
}

/// The network beside the structure's shunts.
pub struct SectionNet {
    /// Centre node of each (emitter, layer).
    pub node4: HashMap<(usize, usize), u32>,
    /// Per emitter, the cavity pairs it emits.
    pub emitted: Vec<Vec<Pair>>,
    /// Per leaf, its coarse ancestors as emitters, outermost first.
    pub chain: Vec<Vec<usize>>,
    pub arms: Vec<Arm>,
    pub joins: Vec<Lateral>,
    pub adapters: Vec<Adapt>,
}

/// Node keys before the coarse merges (compact to reduce HashMap footprint).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Centre(u32, u16),
    Side(u32, u16, u8),
    Edge(u32, u16, u8),
    Behind(u32, u32),
    /// A tree node that is no emitter: its side and edge nodes.
    NodeSide(u32, u16, u8),
    NodeEdge(u32, u16, u8),
}

#[derive(Default)]
struct Ids {
    map: HashMap<Key, u32>,
    next: u32,
}

impl Ids {
    fn get(&mut self, k: Key) -> u32 {
        if let Some(&x) = self.map.get(&k) {
            return x;
        }
        let x = self.next;
        self.next += 1;
        self.map.insert(k, x);
        x
    }
}

/// The geometry the network reads.
pub(crate) struct Input<'a> {
    pub cells: &'a Cells,
    pub em: &'a Emitters<'a>,
    pub rank: &'a [usize],
    pub layers: &'a [Layer],
    pub barrels: &'a [Barrel],
}

/// The built network: the shunts, the leaves' contact nodes, the node
/// count and the rest.
pub struct Built {
    pub net: SectionNet,
    pub shunts: Vec<Shunt>,
    pub node: HashMap<(usize, usize), u32>,
    pub nodes: usize,
}

/// The emitter owning leaf `k`'s layer `l` for its joins: the coarsest
/// ancestor coarsened on `l`'s slice, else the leaf.
fn owner(x: &Input, k: usize, l: usize) -> usize {
    let n = x.cells.leaves.len();
    let r = x.rank[l];
    x.em.chain[k]
        .iter()
        .filter(|&&c| {
            let co = &x.cells.coarse[c];
            ((co.below | co.above) >> r) & 1 == 1
        })
        .min_by_key(|&&c| x.cells.coarse[c].cell.level)
        .map_or(k, |&c| n + c)
}

/// The emitter whose centre node is leaf `k`'s contact on `l`: the finest
/// emitter over it with a section on `l`, else its [`owner`].
fn contact_owner(x: &Input, k: usize, l: usize) -> usize {
    let n = x.cells.leaves.len();
    std::iter::once(k)
        .chain(x.em.chain[k].iter().rev().map(|&c| n + c))
        .find(|&e| {
            x.em.cavities[e]
                .iter()
                .any(|c| c.upper == l || c.lower == l)
        })
        .unwrap_or_else(|| owner(x, k, l))
}

/// The sections' shunts, arms and adapters.
type Sections = (Vec<Shunt>, Vec<Arm>, Vec<Adapt>);

fn sections(x: &Input, ids: &mut Ids) -> Result<Sections, PolyError> {
    let (mut shunts, mut arms, mut adapters) = (Vec::new(), Vec::new(), Vec::new());
    let port_index = crate::adapter::PortIndex::new(x.layers, x.barrels);
    let mut layer_r = vec![0.0f64; x.layers.len()];
    for (e, cavs) in x.em.cavities.iter().enumerate() {
        if cavs.is_empty() {
            continue;
        }
        let cell = x.em.cells[e];
        port_index.fill_cell(cell, &mut layer_r);
        for cav in cavs {
            let (t, b) = (cav.upper, cav.lower);
            let (top, bottom) = (
                ids.get(Key::Centre(e as u32, t as u16)),
                ids.get(Key::Centre(e as u32, b as u16)),
            );
            let r1 = layer_r
                .get(t)
                .copied()
                .unwrap_or(0.0)
                .max(layer_r.get(b).copied().unwrap_or(0.0));
            let bracket = if r1 > 0.0 {
                // `r2`: from the overlap less the layers between
                (cav.r2 / r1).ln() / std::f64::consts::TAU - crate::solve::ADAPTER_SECTION
            } else {
                0.0
            };
            let p5 = (bracket > crate::solve::ADAPTER_MIN).then(|| {
                let p5 = ids.get(Key::Behind(e as u32, shunts.len() as u32));
                adapters.push(Adapt {
                    nodes: [p5, top],
                    layers: [t, b],
                    bracket,
                });
                p5
            });
            for side in 0..4 {
                let half = half_of(cell, side, cav);
                arms.push(Arm {
                    nodes: [
                        ids.get(Key::Side(e as u32, t as u16, side as u8)),
                        ids.get(Key::Side(e as u32, b as u16, side as u8)),
                        p5.unwrap_or(top),
                        bottom,
                    ],
                    layers: [t, b],
                    half,
                });
            }
            shunts.push(Shunt {
                nodes: [top, bottom],
                layers: [t, b],
                area: cav.area,
                edge: cav.edge,
                p5,
            });
        }
    }
    Ok((shunts, arms, adapters))
}

/// Whether `c`'s metal on `l` reaches its side `side` (`+x, +y, −x, −y`):
/// the touch flag of the cell's whole form record (a stored vertex of a
/// non-hole contour on or beyond the box's integer bound); no record, no
/// touch.
pub(crate) fn reaches(c: &crate::cells::Cell, l: usize, side: usize) -> bool {
    c.forms
        .get(l)
        .copied()
        .flatten()
        .is_some_and(|f| f.touch[side])
}

/// The joins found so far: the laterals, and the side-node pairs merged
/// exactly.
#[derive(Default)]
struct Joins {
    laterals: Vec<Lateral>,
    ties: Vec<[u32; 2]>,
}

/// Joins owners `ox` and `oy` on layer `l` across their shared side (`sd`
/// from `ox`), each its own half to the edge node between them.
fn join_owners(
    x: &Input,
    ids: &mut Ids,
    (l, sd): (usize, usize),
    (ox, oy): (usize, usize),
    out: &mut Joins,
) {
    let level = |e: usize| x.em.cells[e].level;
    let (d, ds) = if level(oy) < level(ox) {
        (oy, sd + 2)
    } else {
        (ox, sd)
    };
    let edge = ids.get(Key::Edge(d as u32, l as u16, ds as u8));
    // every join, a distant plane's or a real layer's, needs the
    // owners' metal to reach the shared side in both (the touch
    // flags)
    if !owners_touch(x, (l, sd), (ox, oy)) {
        return;
    }
    // a distant reference is a perfect conductor: its joins are
    // exact node merges
    let perfect =
        [crate::distant::ABOVE, crate::distant::BELOW].contains(&x.layers[l].net.as_str());
    for (z, zs) in [(ox, sd), (oy, sd + 2)] {
        if perfect {
            out.ties
                .push([ids.get(Key::Side(z as u32, l as u16, zs as u8)), edge]);
        } else if let Some(k) = plane_factor(x.em.cells[z], zs, l) {
            out.laterals.push(Lateral {
                nodes: [ids.get(Key::Side(z as u32, l as u16, zs as u8)), edge],
                layer: l,
                k,
            });
        }
    }
}

/// The lateral joins between owners, and the side-node pairs the coarse
/// merges tie.
fn joins(x: &Input, ids: &mut Ids, nb: &[(usize, usize, usize, f64)]) -> Joins {
    let mut out = Joins::default();
    let mut seen: HashSet<(u32, u32, u16)> = HashSet::new();
    for &(a, sd, b, _) in nb {
        let (ca, cb) = (&x.cells.leaves[a], &x.cells.leaves[b]);
        for (l, (ra, rb)) in ca.copper.iter().zip(&cb.copper).enumerate() {
            if ra.is_empty() || rb.is_empty() {
                continue;
            }
            let (ox, oy) = (owner(x, a, l), owner(x, b, l));
            // one owner's interior sides are the coarsened cells' shorts
            if ox != oy && seen.insert((ox as u32, oy as u32, l as u16)) {
                join_owners(x, ids, (l, sd), (ox, oy), &mut out);
            }
        }
    }
    out
}

/// Whether owners `ox` and `oy`'s metal on `l` both reach their shared
/// side (`sd` from `ox`).
fn owners_touch(x: &Input, (l, sd): (usize, usize), (ox, oy): (usize, usize)) -> bool {
    reaches(x.em.cells[ox], l, sd) && reaches(x.em.cells[oy], l, sd + 2)
}

/// Union-find root of `v`.
fn find(uf: &mut [u32], mut v: u32) -> u32 {
    while uf[v as usize] != v {
        uf[v as usize] = uf[uf[v as usize] as usize];
        v = uf[v as usize];
    }
    v
}

/// Each leaf's contact node on each layer it holds.
fn leaf_nodes(x: &Input, ids: &mut Ids) -> HashMap<(usize, usize), u32> {
    let mut out = HashMap::new();
    for (k, c) in x.cells.leaves.iter().enumerate() {
        for l in (0..c.copper.len()).filter(|&l| !c.copper[l].is_empty()) {
            let e = contact_owner(x, k, l);
            out.insert((k, l), ids.get(Key::Centre(e as u32, l as u16)));
        }
    }
    out
}

/// The nodes with the ties merged, renumbered densely in the order of
/// their first member.
struct Merged {
    uf: Vec<u32>,
    /// Per union-find root, its new number.
    dense: Vec<u32>,
    /// How many there are.
    nodes: usize,
}

impl Merged {
    fn new(ids: &Ids, ties: &[[u32; 2]]) -> Self {
        let mut uf: Vec<u32> = (0..ids.next).collect();
        for &[p, q] in ties {
            let (a, b) = (find(&mut uf, p), find(&mut uf, q));
            uf[a.max(b) as usize] = a.min(b);
        }
        let mut dense = vec![u32::MAX; uf.len()];
        let mut nodes = 0;
        for v in 0..uf.len() as u32 {
            let r = find(&mut uf, v) as usize;
            if dense[r] == u32::MAX {
                dense[r] = nodes as u32;
                nodes += 1;
            }
        }
        Self { uf, dense, nodes }
    }

    /// The new number of node `v`.
    fn of(&mut self, v: u32) -> u32 {
        self.dense[find(&mut self.uf, v) as usize]
    }
}

/// The network of `x`.
///
/// # Errors
/// A polygon boolean fails.
pub(crate) fn build(x: &Input) -> Result<Built, PolyError> {
    let mut ids = Ids::default();
    let (mut shunts, mut arms, mut adapters) = sections(x, &mut ids)?;
    let nb = neighbours(x.cells);
    let Joins {
        laterals: mut joins,
        mut ties,
    } = joins(x, &mut ids, &nb);
    drop(nb);
    ties.extend(coarsened::shorts(x, &mut ids));
    let mut node = leaf_nodes(x, &mut ids);
    // the coarse merges: exact node unions
    let mut merged = Merged::new(&ids, &ties);
    drop(ties);
    let mut m = |v: u32| merged.of(v);
    for s in &mut shunts {
        s.nodes = s.nodes.map(&mut m);
        s.p5 = s.p5.map(&mut m);
    }
    arms.iter_mut().for_each(|a| a.nodes = a.nodes.map(&mut m));
    adapters
        .iter_mut()
        .for_each(|a| a.nodes = a.nodes.map(&mut m));
    joins.iter_mut().for_each(|j| j.nodes = j.nodes.map(&mut m));
    for v in node.values_mut() {
        *v = m(*v);
    }
    let node4 = ids
        .map
        .into_iter()
        .filter_map(|(k, v)| match k {
            Key::Centre(e, l) => Some(((e as usize, l as usize), m(v))),
            _ => None,
        })
        .collect();
    let nodes = merged.nodes;
    drop(merged);
    let n = x.cells.leaves.len();
    let net = SectionNet {
        node4,
        emitted: x
            .em
            .cavities
            .iter()
            .map(|cs| cs.iter().map(|c| (c.upper, c.lower)).collect())
            .collect(),
        chain: x
            .em
            .chain
            .iter()
            .map(|ch| ch.iter().map(|&c| n + c).collect())
            .collect(),
        arms,
        joins,
        adapters,
    };
    Ok(Built {
        net,
        shunts,
        node,
        nodes,
    })
}

/// A winding's centre nodes for the step across `pair` at leaf `leaf`:
/// the pair's emitter over the leaf.
#[must_use]
pub fn step(net: &SectionNet, leaf: usize, pair: Pair) -> Option<[u32; 2]> {
    let e = std::iter::once(leaf)
        .chain(net.chain.get(leaf)?.iter().rev().copied())
        .find(|&e| net.emitted.get(e).is_some_and(|p| p.contains(&pair)))?;
    Some([*net.node4.get(&(e, pair.0))?, *net.node4.get(&(e, pair.1))?])
}

/// A post's steps at `leaf` from layer `from` to `to`: each section it
/// crosses between them there as `[upper centre, lower centre]` (fewest
/// steps, downward pairs only), top down, with the post's direction
/// (`+1` downward); `None` where no chain of sections joins them.
#[must_use]
pub fn steps(
    net: &SectionNet,
    leaf: usize,
    [from, to]: [usize; 2],
) -> Option<(Vec<[u32; 2]>, f64)> {
    let (lo, hi) = (from.min(to), from.max(to));
    let sign = if from <= to { 1.0 } else { -1.0 };
    let pairs: Vec<Pair> = std::iter::once(leaf)
        .chain(net.chain.get(leaf)?.iter().copied())
        .flat_map(|e| net.emitted.get(e).into_iter().flatten().copied())
        .filter(|&(a, b)| a >= lo && b <= hi)
        .collect();
    let mut prev: HashMap<usize, Pair> = HashMap::new();
    let mut queue = VecDeque::from([lo]);
    while let Some(v) = queue.pop_front() {
        if v == hi {
            break;
        }
        for &(a, b) in pairs.iter().filter(|p| p.0 == v) {
            if b != lo && !prev.contains_key(&b) {
                prev.insert(b, (a, b));
                queue.push_back(b);
            }
        }
    }
    let mut out = Vec::new();
    let mut v = hi;
    while v != lo {
        let p = *prev.get(&v)?;
        out.push(step(net, leaf, p)?);
        v = p.0;
    }
    out.reverse();
    (!out.is_empty()).then_some((out, sign))
}

/// A winding from steps: `+sign` on each step's upper centre and `−sign`
/// on its lower, summed per node (`None`: nothing left).
#[must_use]
pub fn winding(steps: &[[u32; 2]], sign: f64) -> Option<Winding> {
    let mut acc: HashMap<u32, f64> = HashMap::new();
    for &[u, d] in steps {
        *acc.entry(u).or_default() += sign;
        *acc.entry(d).or_default() -= sign;
    }
    let mut out: Vec<(u32, f64)> = acc.into_iter().filter(|x| x.1 != 0.0).collect();
    out.sort_unstable_by_key(|x| x.0);
    (!out.is_empty()).then_some(out)
}

/// A winding chain: signed centre nodes.
pub type Winding = Vec<(u32, f64)>;
