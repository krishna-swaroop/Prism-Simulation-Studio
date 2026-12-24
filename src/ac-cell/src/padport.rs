//! Ports at the pads. A port's contacts are the leaf cells its pads reach,
//! on the pads' layers; a pin group's contacts are tied together (group
//! connections), and the shortest path from the rail contacts to the
//! reference contacts runs vertically through cavities (weighted by their
//! height and how little of the cell they cover) and laterally along
//! copper (weighted by distance). Each vertical step is a port post
//! oriented along the path, so the port voltage is `Σ (V_from − V_to)`;
//! lateral steps add nothing.

use crate::board::padports::PadPort;
use crate::cells::Cells;
use crate::solve::Post;
use crate::structure::Structure;
use board_model::poly::{self, Region};
use std::collections::{BinaryHeap, HashMap};

/// The weight of a vertical edge on a via's own path: a port's path
/// prefers the via barrels to the cavities beside them.
const VIA_SCALE: f64 = 0.9;

/// The ports and their posts; ports without a
/// path are left out and named in `missing`.
#[derive(Default)]
pub struct Built {
    pub posts: Vec<Post>,
    /// Per port, its posts in series and their weight.
    pub chains: Vec<(Vec<usize>, f64)>,
    /// Per port, its name.
    pub names: Vec<String>,
    /// The pin-group ports' group connections: node combinations and
    /// their conductance (S).
    pub groups: Vec<(Vec<(u32, f64)>, f64)>,
    /// The same as step chains ([`crate::structure::TieSteps`]).
    pub tie_steps: Vec<crate::structure::TieSteps>,
    pub missing: Vec<String>,
    /// Ports with a path that crosses no cavity (both sides joined on one
    /// net): no port can stand between shorted contacts.
    pub shorted: Vec<String>,
}

use crate::pathgraph::{Edge, Step};

/// A (leaf, layer)'s path-graph node.
type Lookup<'a> = dyn Fn(usize, usize) -> Option<u32> + 'a;

/// The search structures of the contact flood
/// ([`crate::contact::flood`]).
type Flood<'a> = Option<(&'a crate::contact::Finder, &'a crate::contact::Sides)>;

/// A pad's contact cells (and their nodes) on `layer`: a flood from the
/// leaf nearest its centroid, through touching sides to leaves whose
/// centres lie in the pad.
fn contacts(
    (cells, fl): (&Cells, Flood),
    node: &Lookup,
    layer: usize,
    region: &Region,
) -> Vec<(usize, u32)> {
    let Some(b) = poly::region_bounds(region) else {
        return Vec::new();
    };
    if let Some((finder, sides)) = fl {
        let c = region_centroid(region)
            .unwrap_or([(b.min_x + b.max_x) * 0.5, (b.min_y + b.max_y) * 0.5]);
        let inside = |p: [f64; 2]| {
            p[0] >= b.min_x
                && p[0] <= b.max_x
                && p[1] >= b.min_y
                && p[1] <= b.max_y
                && region.iter().any(|poly| poly::contains(poly, p))
        };
        let has = |k: usize| node(k, layer).is_some();
        return crate::contact::flood((cells, finder, sides), layer, c, &inside, &has)
            .into_iter()
            .filter_map(|k| node(k, layer).map(|n| (k, n)))
            .collect();
    }
    Vec::new()
}

/// The area centroid of `region` (nm), its outer rings less its holes.
fn region_centroid(region: &Region) -> Option<[f64; 2]> {
    let (mut a, mut cx, mut cy) = (0.0, 0.0, 0.0);
    for ring in region.iter().flatten() {
        for k in 0..ring.len() {
            let (p, q) = (ring[k], ring[(k + 1) % ring.len()]);
            let w = p[0] * q[1] - q[0] * p[1];
            a += w;
            cx += (p[0] + q[0]) * w;
            cy += (p[1] + q[1]) * w;
        }
    }
    (a.abs() > 0.0).then(|| [cx / (3.0 * a), cy / (3.0 * a)])
}

/// A heap entry: distance, push order, node; popped nearest first, equal
/// distances in push order.
#[derive(PartialEq)]
struct Item(f64, u64, u32);

impl Eq for Item {}

impl Ord for Item {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

/// The shortest path from any of `from` to any of `to`: exact distances, every source at zero in ascending node
/// order, a strictly shorter distance only replacing one, done when the
/// first target is finished. Its edges in path order: `(from node, to
/// node, step)`.
pub(crate) fn route(
    g: &[Vec<Edge>],
    ok: &[bool],
    from: &[u32],
    to: &[u32],
) -> Option<Vec<(u32, u32, Option<Step>)>> {
    let goal: std::collections::HashSet<u32> = to.iter().copied().collect();
    SEARCH.with(|b| {
        let mut b = b.borrow_mut();
        let end = b.run(g, ok, from, &mut |n| goal.contains(&n))?;
        Some(b.trace(end))
    })
}

/// [`route`]'s search from `from`, each node passed to `stop` as it is
/// finished; done when `stop` says so. The node it stopped at, `None` if
/// the search ran out first.
pub(crate) fn search(
    g: &[Vec<Edge>],
    ok: &[bool],
    from: &[u32],
    stop: &mut dyn FnMut(u32) -> bool,
) -> Option<u32> {
    SEARCH.with(|b| b.borrow_mut().run(g, ok, from, stop))
}

/// One search from `from` until every node of `to` is finished: each
/// one's path's vertical steps, in path order; `None` if one is not
/// reached.
pub(crate) fn routes(
    g: &[Vec<Edge>],
    ok: &[bool],
    from: &[u32],
    to: &[u32],
) -> Option<HashMap<u32, Vec<Step>>> {
    let mut left: std::collections::HashSet<u32> = to.iter().copied().collect();
    if left.is_empty() {
        return Some(HashMap::new());
    }
    SEARCH.with(|b| {
        let mut b = b.borrow_mut();
        b.run(g, ok, from, &mut |n| {
            left.remove(&n);
            left.is_empty()
        })?;
        Some(
            to.iter()
                .map(|&n| (n, b.trace(n).into_iter().filter_map(|e| e.2).collect()))
                .collect(),
        )
    })
}

/// A search's per-node state, kept between searches; only the nodes the
/// last search touched are reset.
#[derive(Default)]
struct Search {
    dist: Vec<f64>,
    done: Vec<bool>,
    prev: Vec<Option<(u32, Option<Step>)>>,
    touched: Vec<u32>,
}

thread_local! {
    static SEARCH: std::cell::RefCell<Search> = std::cell::RefCell::new(Search::default());
}

impl Search {
    fn reset(&mut self, n: usize) {
        if self.dist.len() != n {
            *self = Self {
                dist: vec![f64::INFINITY; n],
                done: vec![false; n],
                prev: vec![None; n],
                touched: Vec::new(),
            };
            return;
        }
        for &t in &self.touched {
            let t = t as usize;
            self.dist[t] = f64::INFINITY;
            self.done[t] = false;
            self.prev[t] = None;
        }
        self.touched.clear();
    }

    fn set(&mut self, n: u32, d: f64, prev: Option<(u32, Option<Step>)>) {
        if self.dist[n as usize].is_infinite() {
            self.touched.push(n);
        }
        self.dist[n as usize] = d;
        self.prev[n as usize] = prev;
    }

    /// The search from `from` ([`route`]'s rules), calling `stop` on each
    /// node as it is finished.
    fn run(
        &mut self,
        g: &[Vec<Edge>],
        ok: &[bool],
        from: &[u32],
        stop: &mut dyn FnMut(u32) -> bool,
    ) -> Option<u32> {
        self.reset(g.len());
        let mut heap = BinaryHeap::new();
        let mut seq = 0u64;
        let mut seeds: Vec<u32> = from.to_vec();
        seeds.sort_unstable();
        seeds.dedup();
        for n in seeds {
            self.set(n, 0.0, None);
            heap.push(Item(0.0, seq, n));
            seq += 1;
        }
        while let Some(Item(d, _, n)) = heap.pop() {
            if self.done[n as usize] || d > self.dist[n as usize] {
                continue;
            }
            self.done[n as usize] = true;
            if stop(n) {
                return Some(n);
            }
            for &(m, w, step) in &g[n as usize] {
                let nd = d + w;
                if ok[m as usize] && nd < self.dist[m as usize] {
                    self.set(m, nd, Some((n, step)));
                    heap.push(Item(nd, seq, m));
                    seq += 1;
                }
            }
        }
        None
    }

    /// The last search's path to `n`, its edges in path order.
    fn trace(&self, mut n: u32) -> Vec<(u32, u32, Option<Step>)> {
        let mut edges = Vec::new();
        while let Some((p, step)) = self.prev[n as usize] {
            edges.push((p, n, step));
            n = p;
        }
        edges.reverse();
        edges
    }
}

/// The vertical steps of [`route`]'s path, in path order: `(leaf, [from
/// layer, to layer])`.
fn path(g: &[Vec<Edge>], ok: &[bool], from: &[u32], to: &[u32]) -> Option<Vec<Step>> {
    Some(
        route(g, ok, from, to)?
            .into_iter()
            .filter_map(|e| e.2)
            .collect(),
    )
}

/// Via scaling: for each via section, the shortest path between its two
/// contacts on the unscaled graph; every vertical edge on those paths,
/// once, weighs [`VIA_SCALE`] of itself after.
fn scale_vias((cells, node): (&Cells, &Lookup), g: &mut [Vec<Edge>], vias: &[Post], nodes: usize) {
    let mut pairs: std::collections::BTreeSet<[u32; 2]> = std::collections::BTreeSet::new();
    let all = vec![true; nodes];
    for v in vias {
        let Some(leaf) = crate::solve::locate(cells, v.centre) else {
            continue;
        };
        let (Some(a), Some(b)) = (node(leaf, v.layers[0]), node(leaf, v.layers[1])) else {
            continue;
        };
        // no net filter: a path may cross any layer
        for (p, q, step) in route(g, &all, &[a], &[b]).into_iter().flatten() {
            if step.is_some() {
                pairs.insert([p.min(q), p.max(q)]);
            }
        }
    }
    for [p, q] in pairs {
        for (x, y) in [(p, q), (q, p)] {
            for e in g[x as usize]
                .iter_mut()
                .filter(|e| e.0 == y && e.2.is_some())
            {
                e.1 *= VIA_SCALE;
            }
        }
    }
}

/// The port's distinct paths: from the rail contacts to each reference
/// contact, and from the reference contacts to each rail contact (turned
/// to run rail to reference); each path's vertical steps, the same step
/// for every contact a coarse cell joins, so paths through one coarse
/// cell collapse. A pin group takes the single shortest path.
fn paths(
    g: &[Vec<Edge>],
    ok: &[bool],
    (plus, minus): (&[u32], &[u32]),
    grouped: bool,
) -> Vec<Vec<Step>> {
    if plus.is_empty() || minus.is_empty() {
        return Vec::new();
    }
    if grouped {
        return path(g, ok, plus, minus).into_iter().collect();
    }
    let mut out: Vec<Vec<Step>> = Vec::new();
    let mut keep = |p: Vec<Step>| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    for &m in minus {
        if let Some(p) = path(g, ok, plus, &[m]) {
            keep(p);
        }
    }
    for &q in plus {
        if let Some(mut p) = path(g, ok, minus, &[q]) {
            p.reverse();
            for st in &mut p {
                st.1.reverse();
            }
            keep(p);
        }
    }
    out
}

/// The pins among a side's pads: their distinct centres (to the
/// micrometre), a pin's pads on several layers being one.
fn pins(list: &[(usize, Region)]) -> usize {
    let mut at: Vec<[i64; 2]> = list
        .iter()
        .filter_map(|(_, r)| poly::region_bounds(r))
        .map(|b| {
            [
                ((b.min_x + b.max_x) * 0.5e-3).round() as i64,
                ((b.min_y + b.max_y) * 0.5e-3).round() as i64,
            ]
        })
        .collect();
    at.sort_unstable();
    at.dedup();
    at.len()
}

/// `chains` less repeats: paths through different leaves of one coarse
/// cell step between the same nodes, and are one chain.
fn distinct(s: &Structure, mut chains: Vec<Vec<Step>>) -> Vec<Vec<Step>> {
    let mut seen: Vec<Vec<Option<(u32, u32)>>> = Vec::new();
    chains.retain(|steps| {
        let key: Vec<_> = steps
            .iter()
            .map(|&(leaf, [a, b])| s.step(leaf, [a, b]).map(|[u, d]| (u, d)))
            .collect();
        let new = !seen.contains(&key);
        if new {
            seen.push(key);
        }
        new
    });
    chains
}

/// A pad's equivalent radius (m): the disk of its area.
fn radius(region: &Region) -> f64 {
    let a: f64 = region.iter().map(poly::polygon_area).sum();
    (a.abs() / std::f64::consts::PI).sqrt() * 1e-9
}

/// The ports of `pads` (layer indices already those of `cells`' layers,
/// each layer's net and slice in `nets` and `slices`).
#[must_use]
pub fn build(
    (cells, s): (&Cells, &Structure),
    pads: &[PadPort],
    (nets, slices): (&[&str], &[&str]),
    stack: &crate::solve::StackFn<'_>,
    vias: &[Post],
) -> Built {
    // the leaves' own path graph: coarsening plays no part in the search
    let pg = crate::pathgraph::PathGraph::new(cells, s, nets, stack);
    let (centres, mut g) = (pg.centre, pg.g);
    let node = |k: usize, l: usize| centres.get(&(k, l)).copied();
    scale_vias((cells, &node), &mut g, vias, pg.layer.len());
    let g = g;
    let ok = vec![true; pg.layer.len()];
    let rank = crate::grouptie::ranks((cells, s), (nets, slices), &centres, pg.layer.len());
    let search = crate::contact::Finder::new(cells).map(|f| (f, crate::contact::Sides::new(cells)));
    let fl: Flood = search.as_ref().map(|(f, sd)| (f, sd));
    let mut out = Built::default();
    let centre = |k: usize| {
        let r = &cells.leaves[k].rect;
        [(r.min_x + r.max_x) * 0.5e-9, (r.min_y + r.max_y) * 0.5e-9]
    };
    for port in pads {
        let side = |list: &[(usize, Region)]| -> (Vec<u32>, f64) {
            let mut nodes: Vec<u32> = Vec::new();
            let mut r: f64 = 0.0;
            for (layer, region) in list {
                r = r.max(radius(region));
                let found = contacts((cells, fl), &node, *layer, region);
                nodes.extend(found.into_iter().map(|(_, n)| n));
            }
            nodes.sort_unstable();
            nodes.dedup();
            (nodes, r)
        };
        let (plus, r_plus) = side(&port.plus);
        let (minus, r_minus) = side(&port.minus);
        // a pin group on either side (a part's several pins on a net) takes
        // the one shortest path, its contacts tied; a single pin, every
        // distinct path
        let grouped = pins(&port.plus) > 1 || pins(&port.minus) > 1;
        let found = paths(&g, &ok, (&plus, &minus), grouped);
        if found.iter().any(Vec::is_empty) {
            out.shorted.push(port.name.clone());
            continue;
        }
        let chains = distinct(s, found);
        if chains.is_empty() {
            out.missing.push(port.name.clone());
            continue;
        }
        // a pin group's contacts are tied on their chains' voltages
        if grouped {
            let net = (&g[..], &ok[..], s, stack);
            for (g, t) in crate::grouptie::ties(net, &plus, &minus, &rank)
                .into_iter()
                .chain(crate::grouptie::ties(net, &minus, &plus, &rank))
            {
                out.groups.push(g);
                out.tie_steps.push(t);
            }
        }
        let r = r_plus.max(r_minus).max(1e-6);
        // a port's N distinct chains in series, each through ratio N: the
        // port sees their mean, one chain of all their steps weighted 1/N
        // (in parallel they are dependent)
        let weight = 1.0 / chains.len() as f64;
        let first = out.posts.len();
        out.posts
            .extend(chains.iter().flatten().map(|&(leaf, layers)| Post {
                centre: centre(leaf),
                r,
                layers,
                wall: None,
                span: [0.0, 0.0],
                planes: None,
            }));
        out.chains
            .push(((first..out.posts.len()).collect(), weight));
        out.names.push(port.name.clone());
    }
    out
}

/// `pads` with their layers moved by `shift` (the distant reference plane
/// inserted above).
#[must_use]
pub fn shifted(pads: &[PadPort], shift: usize) -> Vec<PadPort> {
    let mv = |v: &[(usize, Region)]| v.iter().map(|(l, r)| (l + shift, r.clone())).collect();
    pads.iter()
        .map(|p| PadPort {
            name: p.name.clone(),
            plus: mv(&p.plus),
            minus: mv(&p.minus),
        })
        .collect()
}
