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
use crate::pathgraph::{CsrGraph, NO_STEP, Step};
use crate::solve::Post;
use crate::structure::Structure;
use board_model::poly::{self, Region};
use std::collections::{BinaryHeap, HashMap, HashSet};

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

/// A (leaf, layer)'s path-graph node.
type Lookup<'a> = dyn Fn(usize, usize) -> Option<u32> + Sync + 'a;

/// The search structures of the contact flood ([`crate::contact::flood`]).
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

/// Scoped Dijkstra workspace (~17 bytes/node, dropped when port building ends).
#[derive(Default)]
pub(crate) struct Search {
    dist: Vec<f64>,
    done: Vec<bool>,
    prev_node: Vec<u32>,
    prev_step: Vec<u32>,
    touched: Vec<u32>,
    heap: BinaryHeap<Item>,
}

impl Search {
    fn reset(&mut self, n: usize) {
        if self.dist.len() != n {
            self.dist = vec![f64::INFINITY; n];
            self.done = vec![false; n];
            self.prev_node = vec![u32::MAX; n];
            self.prev_step = vec![NO_STEP; n];
            self.touched.clear();
            return;
        }
        for &t in &self.touched {
            let t = t as usize;
            self.dist[t] = f64::INFINITY;
            self.done[t] = false;
            self.prev_node[t] = u32::MAX;
            self.prev_step[t] = NO_STEP;
        }
        self.touched.clear();
    }

    #[inline]
    fn set(&mut self, n: u32, d: f64, prev: u32, step: u32) {
        let idx = n as usize;
        if self.dist[idx].is_infinite() {
            self.touched.push(n);
        }
        self.dist[idx] = d;
        self.prev_node[idx] = prev;
        self.prev_step[idx] = step;
    }

    /// Runs Dijkstra from `from`, calling `stop` on each node as it finishes.
    pub(crate) fn run(
        &mut self,
        g: &CsrGraph,
        ok: &[bool],
        from: &[u32],
        stop: &mut dyn FnMut(u32) -> bool,
    ) -> Option<u32> {
        self.reset(g.len());
        self.heap.clear();
        let mut seq = 0u64;
        let mut seeds: Vec<u32> = from.to_vec();
        seeds.sort_unstable();
        seeds.dedup();
        for n in seeds {
            self.set(n, 0.0, u32::MAX, NO_STEP);
            self.heap.push(Item(0.0, seq, n));
            seq += 1;
        }
        while let Some(Item(d, _, n)) = self.heap.pop() {
            let ni = n as usize;
            if self.done[ni] || d > self.dist[ni] {
                continue;
            }
            self.done[ni] = true;
            if stop(n) {
                return Some(n);
            }
            for e in g.neighbors(n) {
                let mi = e.to as usize;
                let nd = d + e.w;
                if ok[mi] && nd < self.dist[mi] {
                    self.set(e.to, nd, n, e.step);
                    self.heap.push(Item(nd, seq, e.to));
                    seq += 1;
                }
            }
        }
        None
    }

    /// The last search's edges to `n` in path order: `(from, to, step)`.
    fn trace(&self, g: &CsrGraph, mut n: u32) -> Vec<(u32, u32, Option<Step>)> {
        let mut edges = Vec::new();
        while self.prev_node[n as usize] != u32::MAX {
            let p = self.prev_node[n as usize];
            edges.push((p, n, g.step(self.prev_step[n as usize])));
            n = p;
        }
        edges.reverse();
        edges
    }

    /// The last search's vertical steps to `n` in path order.
    fn trace_steps(&self, g: &CsrGraph, mut n: u32) -> Vec<Step> {
        let mut steps = Vec::new();
        while self.prev_node[n as usize] != u32::MAX {
            if let Some(st) = g.step(self.prev_step[n as usize]) {
                steps.push(st);
            }
            n = self.prev_node[n as usize];
        }
        steps.reverse();
        steps
    }
}

/// Shortest path from any of `from` to any of `to`.
pub(crate) fn route(
    ws: &mut Search,
    g: &CsrGraph,
    ok: &[bool],
    from: &[u32],
    to: &[u32],
) -> Option<Vec<(u32, u32, Option<Step>)>> {
    let goal: HashSet<u32> = to.iter().copied().collect();
    let end = ws.run(g, ok, from, &mut |n| goal.contains(&n))?;
    Some(ws.trace(g, end))
}

/// One search from `from` until every node of `to` is finished; `None` if
/// any target is unreached.
pub(crate) fn routes(
    ws: &mut Search,
    g: &CsrGraph,
    ok: &[bool],
    from: &[u32],
    to: &[u32],
) -> Option<HashMap<u32, Vec<Step>>> {
    let mut left: HashSet<u32> = to.iter().copied().collect();
    if left.is_empty() {
        return Some(HashMap::new());
    }
    ws.run(g, ok, from, &mut |n| {
        left.remove(&n);
        left.is_empty()
    })?;
    Some(to.iter().map(|&n| (n, ws.trace_steps(g, n))).collect())
}

/// Via scaling: for each distinct via `(a, b)` node pair, finds the shortest
/// path on the unscaled graph and scales every vertical edge on those paths
/// once by [`VIA_SCALE`].
fn scale_vias(
    (cells, finder, node): (&Cells, Option<&crate::contact::Finder>, &Lookup),
    g: &mut CsrGraph,
    vias: &[Post],
    threads: usize,
) {
    let mut queries: Vec<(u32, u32)> = vias
        .iter()
        .filter_map(|v| {
            let leaf = finder.map_or_else(
                || crate::solve::locate(cells, v.centre),
                |f| f.locate(cells, v.centre),
            )?;
            Some((node(leaf, v.layers[0])?, node(leaf, v.layers[1])?))
        })
        .collect();
    queries.sort_unstable();
    queries.dedup();
    if queries.is_empty() {
        return;
    }
    let all = vec![true; g.len()];
    let workers = threads.clamp(1, 8).min(queries.len());
    let pairs: std::collections::BTreeSet<[u32; 2]> = if workers <= 1 {
        let mut ws = Search::default();
        collect_via_pairs(&mut ws, g, &all, &queries)
    } else {
        let g_ref: &CsrGraph = g;
        let all_ref: &[bool] = &all;
        let chunk = queries.len().div_ceil(workers);
        let chunks: Vec<&[(u32, u32)]> = queries.chunks(chunk).collect();
        std::thread::scope(|sc| {
            let handles: Vec<_> = chunks
                .into_iter()
                .map(|part| {
                    sc.spawn(move || {
                        let mut ws = Search::default();
                        collect_via_pairs(&mut ws, g_ref, all_ref, part)
                    })
                })
                .collect();
            let mut merged = std::collections::BTreeSet::new();
            for h in handles {
                merged.extend(h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)));
            }
            merged
        })
    };
    for [p, q] in pairs {
        for (x, y) in [(p, q), (q, p)] {
            for e in g
                .neighbors_mut(x)
                .iter_mut()
                .filter(|e| e.to == y && e.step != NO_STEP)
            {
                e.w *= VIA_SCALE;
            }
        }
    }
}

fn collect_via_pairs(
    ws: &mut Search,
    g: &CsrGraph,
    all: &[bool],
    queries: &[(u32, u32)],
) -> std::collections::BTreeSet<[u32; 2]> {
    let mut pairs = std::collections::BTreeSet::new();
    for &(a, b) in queries {
        if let Some(edges) = route(ws, g, all, &[a], &[b]) {
            for (p, q, step) in edges {
                if step.is_some() {
                    pairs.insert([p.min(q), p.max(q)]);
                }
            }
        }
    }
    pairs
}

/// The port's distinct paths using at most two multi-target Dijkstra searches.
fn paths(
    ws: &mut Search,
    g: &CsrGraph,
    ok: &[bool],
    (plus, minus): (&[u32], &[u32]),
    grouped: bool,
) -> Vec<Vec<Step>> {
    if plus.is_empty() || minus.is_empty() {
        return Vec::new();
    }
    if grouped {
        return route(ws, g, ok, plus, minus)
            .map(|e| e.into_iter().filter_map(|x| x.2).collect())
            .into_iter()
            .collect();
    }
    let mut out: Vec<Vec<Step>> = Vec::new();
    let mut keep = |p: Vec<Step>| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    let mut left_m: HashSet<u32> = minus.iter().copied().collect();
    let _ = ws.run(g, ok, plus, &mut |n| {
        left_m.remove(&n);
        left_m.is_empty()
    });
    for &m in minus {
        if ws.done[m as usize] {
            keep(ws.trace_steps(g, m));
        }
    }
    let mut left_p: HashSet<u32> = plus.iter().copied().collect();
    let _ = ws.run(g, ok, minus, &mut |n| {
        left_p.remove(&n);
        left_p.is_empty()
    });
    for &q in plus {
        if ws.done[q as usize] {
            let mut p = ws.trace_steps(g, q);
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

enum PortResult {
    Shorted(String),
    Missing(String),
    Ok {
        name: String,
        r: f64,
        chains: Vec<Vec<Step>>,
        groups: Vec<(Vec<(u32, f64)>, f64)>,
        tie_steps: Vec<crate::structure::TieSteps>,
    },
}

struct BuildCtx<'a> {
    cells: &'a Cells,
    s: &'a Structure,
    g: &'a CsrGraph,
    ok: &'a [bool],
    rank: &'a [u64],
    node: &'a Lookup<'a>,
    fl: Flood<'a>,
    stack: &'a crate::solve::StackFn<'a>,
}

fn solve_one_port(ctx: &BuildCtx<'_>, port: &PadPort, ws: &mut Search) -> PortResult {
    let side = |list: &[(usize, Region)]| -> (Vec<u32>, f64) {
        let mut nodes: Vec<u32> = Vec::new();
        let mut r: f64 = 0.0;
        for (layer, region) in list {
            r = r.max(radius(region));
            let found = contacts((ctx.cells, ctx.fl), ctx.node, *layer, region);
            nodes.extend(found.into_iter().map(|(_, n)| n));
        }
        nodes.sort_unstable();
        nodes.dedup();
        (nodes, r)
    };
    let (plus, r_plus) = side(&port.plus);
    let (minus, r_minus) = side(&port.minus);
    let grouped = pins(&port.plus) > 1 || pins(&port.minus) > 1;
    let found = paths(ws, ctx.g, ctx.ok, (&plus, &minus), grouped);
    if found.iter().any(Vec::is_empty) {
        return PortResult::Shorted(port.name.clone());
    }
    let chains = distinct(ctx.s, found);
    if chains.is_empty() {
        return PortResult::Missing(port.name.clone());
    }
    let (mut groups, mut tie_steps) = (Vec::new(), Vec::new());
    if grouped {
        let net = (ctx.g, ctx.ok, ctx.s, ctx.stack);
        for (g, t) in crate::grouptie::ties(ws, net, &plus, &minus, ctx.rank)
            .into_iter()
            .chain(crate::grouptie::ties(ws, net, &minus, &plus, ctx.rank))
        {
            groups.push(g);
            tie_steps.push(t);
        }
    }
    PortResult::Ok {
        name: port.name.clone(),
        r: r_plus.max(r_minus).max(1e-6),
        chains,
        groups,
        tie_steps,
    }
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
    threads: usize,
) -> Built {
    let nbs = crate::structure::neighbours(cells);
    let mut pg = crate::pathgraph::PathGraph::new(cells, s, nets, stack, &nbs);
    let search = crate::contact::Finder::new(cells).map(|f| {
        (
            f,
            crate::contact::Sides::from_neighbours(cells.leaves.len(), &nbs),
        )
    });
    let node = |k: usize, l: usize| pg.centre.get(&(k, l)).copied();
    scale_vias(
        (cells, search.as_ref().map(|(f, _)| f), &node),
        &mut pg.g,
        vias,
        threads,
    );
    let ok = vec![true; pg.g.len()];
    let rank = crate::grouptie::ranks((cells, s), (nets, slices), &pg.centre, pg.g.len(), &nbs);
    let ctx = BuildCtx {
        cells,
        s,
        g: &pg.g,
        ok: &ok,
        rank: &rank,
        node: &node,
        fl: search.as_ref().map(|(f, sd)| (f, sd)),
        stack,
    };
    let workers = threads.clamp(1, 8).min(pads.len().max(1));
    let results: Vec<PortResult> = if workers <= 1 {
        let mut ws = Search::default();
        pads.iter()
            .map(|p| solve_one_port(&ctx, p, &mut ws))
            .collect()
    } else {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut indexed: Vec<(usize, PortResult)> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    sc.spawn(|| {
                        let mut ws = Search::default();
                        let mut mine = Vec::new();
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(port) = pads.get(i) else {
                                break;
                            };
                            mine.push((i, solve_one_port(&ctx, port, &mut ws)));
                        }
                        mine
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
                .collect()
        });
        indexed.sort_unstable_by_key(|(i, _)| *i);
        indexed.into_iter().map(|(_, r)| r).collect()
    };
    assemble_built(cells, results)
}

fn assemble_built(cells: &Cells, results: Vec<PortResult>) -> Built {
    let mut out = Built::default();
    let centre = |k: usize| {
        let r = &cells.leaves[k].rect;
        [(r.min_x + r.max_x) * 0.5e-9, (r.min_y + r.max_y) * 0.5e-9]
    };
    for res in results {
        match res {
            PortResult::Shorted(n) => out.shorted.push(n),
            PortResult::Missing(n) => out.missing.push(n),
            PortResult::Ok {
                name,
                r,
                chains,
                groups,
                tie_steps,
            } => {
                out.groups.extend(groups);
                out.tie_steps.extend(tie_steps);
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
                out.names.push(name);
            }
        }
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
