//! The port path graph, on the fine leaves alone:
//! per leaf and layer with copper a centre node and four side nodes; a
//! vertical edge per cavity of the leaf's own overlap between its centre
//! nodes, weighted by the cavity's height and how little of the leaf it
//! covers; per side, centre to side by the half-cell's length; and side
//! to the neighbour's facing side by the offset of their centres along the
//! side. Coarsening plays no part here: a path's vertical steps are mapped
//! to the circuit's (coarse) sections only when the chains are built.

use crate::cells::Cells;
use crate::material::Stack;
use crate::structure::Structure;
use std::collections::HashMap;

/// A vertical step: the leaf and its layers `(from, to)`.
pub(crate) type Step = (usize, [usize; 2]);

/// Sentinel `CompactEdge::step` value for lateral (non-vertical) edges.
pub(crate) const NO_STEP: u32 = u32::MAX;

/// A compact directed edge (16 bytes).
#[derive(Clone, Copy)]
pub(crate) struct CompactEdge {
    pub to: u32,
    pub step: u32,
    pub w: f64,
}

/// Flat CSR adjacency representation of the path graph.
pub(crate) struct CsrGraph {
    offsets: Vec<u32>,
    edges: Vec<CompactEdge>,
    steps: Vec<Step>,
}

impl CsrGraph {
    /// Builds a CSR graph from directed edges `(from, to, w, step)` over `nodes`.
    pub(crate) fn from_directed(
        nodes: usize,
        raw: &[(u32, u32, f64, u32)],
        steps: Vec<Step>,
    ) -> Self {
        let mut counts = vec![0u32; nodes + 1];
        for &(from, ..) in raw {
            counts[from as usize + 1] += 1;
        }
        for i in 1..=nodes {
            counts[i] += counts[i - 1];
        }
        let mut cur = counts[..nodes].to_vec();
        let mut edges = vec![
            CompactEdge {
                to: 0,
                step: NO_STEP,
                w: 0.0,
            };
            raw.len()
        ];
        for &(from, to, w, step) in raw {
            let slot = cur[from as usize] as usize;
            cur[from as usize] += 1;
            edges[slot] = CompactEdge { to, step, w };
        }
        Self {
            offsets: counts,
            edges,
            steps,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub(crate) fn neighbors(&self, node: u32) -> &[CompactEdge] {
        let i = node as usize;
        &self.edges[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    #[inline]
    pub(crate) fn neighbors_mut(&mut self, node: u32) -> &mut [CompactEdge] {
        let i = node as usize;
        let (a, b) = (self.offsets[i] as usize, self.offsets[i + 1] as usize);
        &mut self.edges[a..b]
    }

    #[inline]
    pub(crate) fn step(&self, idx: u32) -> Option<Step> {
        (idx != NO_STEP).then(|| self.steps[idx as usize])
    }
}

/// The vertical weight's penalty for a cavity covering little of its cell.
const COVER_PENALTY: f64 = 0.1;

/// A cavity's height for the vertical weight: its dielectric sheets only,
/// copper slots left out (the layer-to-layer dielectric thickness).
fn dielectric_h(st: &Stack) -> f64 {
    if st.layers.is_empty() {
        return st.h;
    }
    st.layers.iter().filter(|l| !l.copper).map(|l| l.h).sum()
}

/// The graph: CSR adjacency and each (leaf, layer)'s centre node
/// (its four side nodes are always `centre + 1 + sd` for `sd in 0..4`).
pub(crate) struct PathGraph {
    pub g: CsrGraph,
    pub centre: HashMap<(usize, usize), u32>,
}

/// Per layer, its net's order (the distant planes 1 and 2, then the nets
/// by their names' bytes from 3).
fn order(nets: &[&str]) -> Vec<f64> {
    let mut names: Vec<&str> = nets
        .iter()
        .copied()
        .filter(|n| *n != crate::distant::ABOVE && *n != crate::distant::BELOW)
        .collect();
    names.sort_unstable();
    names.dedup();
    nets.iter()
        .map(|&n| match n {
            crate::distant::ABOVE => 1.0,
            crate::distant::BELOW => 2.0,
            n => names
                .iter()
                .position(|x| *x == n)
                .map_or(0.0, |i| i as f64 + 3.0),
        })
        .collect()
}

impl PathGraph {
    /// The graph over `cells`' leaves and `s`'s cavities, layers named by
    /// `nets`, reusing precomputed `nbs = structure::neighbours(cells)`.
    pub(crate) fn new(
        cells: &Cells,
        s: &Structure,
        nets: &[&str],
        stack: &crate::solve::StackFn<'_>,
        nbs: &[(usize, usize, usize, f64)],
    ) -> Self {
        let ord = order(nets);
        let mut nodes = 0u32;
        let mut centre: HashMap<(usize, usize), u32> = HashMap::new();
        let mut raw: Vec<(u32, u32, f64, u32)> = Vec::new();
        let mut steps: Vec<Step> = Vec::new();
        let mut h_cache: HashMap<(usize, usize), Option<f64>> = HashMap::new();
        for (k, c) in cells.leaves.iter().enumerate() {
            for l in (0..c.copper.len()).filter(|&l| !c.copper[l].is_empty()) {
                let n = nodes;
                nodes += 5;
                centre.insert((k, l), n);
                for sd in 0..4 {
                    let m = n + 1 + sd as u32;
                    let w = crate::paths::half(c, sd, (l, &ord));
                    raw.push((n, m, w, NO_STEP));
                    raw.push((m, n, w, NO_STEP));
                }
            }
            push_verticals(
                (cells, s, k),
                &centre,
                stack,
                &mut h_cache,
                (&mut raw, &mut steps),
            );
        }
        push_laterals(cells, nbs, &centre, &mut raw);
        let g = CsrGraph::from_directed(nodes as usize, &raw, steps);
        Self { g, centre }
    }
}

/// Raw directed edge `(from, to, weight, step_idx)` before CSR packing.
type RawEdge = (u32, u32, f64, u32);

/// Appends leaf `k`'s vertical edges, caching dielectric thickness per layer pair.
fn push_verticals(
    (cells, s, k): (&Cells, &Structure, usize),
    centre: &HashMap<(usize, usize), u32>,
    stack: &crate::solve::StackFn<'_>,
    h_cache: &mut HashMap<(usize, usize), Option<f64>>,
    (raw, steps): (&mut Vec<RawEdge>, &mut Vec<Step>),
) {
    let r = cells.leaves[k].rect;
    let cell_area = (r.max_x - r.min_x) * (r.max_y - r.min_y) * 1e-18;
    for cav in s.own.get(k).into_iter().flatten() {
        let (Some(&a), Some(&b)) = (centre.get(&(k, cav.upper)), centre.get(&(k, cav.lower)))
        else {
            continue;
        };
        let dh = *h_cache
            .entry((cav.upper, cav.lower))
            .or_insert_with(|| stack(cav.upper, cav.lower).map(|st| dielectric_h(&st)));
        let Some(dh) = dh else {
            continue;
        };
        let cover = (cav.area / cell_area).clamp(0.0, 1.0);
        let w = dh * (1.0 + COVER_PENALTY * (1.0 - cover));
        let fwd = steps.len() as u32;
        steps.push((k, [cav.upper, cav.lower]));
        let rev = steps.len() as u32;
        steps.push((k, [cav.lower, cav.upper]));
        raw.push((a, b, w, fwd));
        raw.push((b, a, w, rev));
    }
}

/// Appends side-to-side lateral edges using `side(k, l, sd) == centre(k, l) + 1 + sd`.
fn push_laterals(
    cells: &Cells,
    nbs: &[(usize, usize, usize, f64)],
    centre: &HashMap<(usize, usize), u32>,
    raw: &mut Vec<(u32, u32, f64, u32)>,
) {
    for &(a, sd, b, _) in nbs {
        let (ca, cb) = (&cells.leaves[a], &cells.leaves[b]);
        let mid = |c: &crate::cells::Cell| {
            if sd == 0 {
                (c.rect.min_y + c.rect.max_y) * 0.5e-9
            } else {
                (c.rect.min_x + c.rect.max_x) * 0.5e-9
            }
        };
        let w = (mid(ca) - mid(cb)).abs();
        for l in 0..ca.copper.len().min(cb.copper.len()) {
            let touch =
                crate::network::reaches(ca, l, sd) && crate::network::reaches(cb, l, sd + 2);
            if !touch {
                continue;
            }
            if let (Some(&pa), Some(&pb)) = (centre.get(&(a, l)), centre.get(&(b, l))) {
                let p = pa + 1 + sd as u32;
                let q = pb + 1 + (sd + 2) as u32;
                raw.push((p, q, w, NO_STEP));
                raw.push((q, p, w, NO_STEP));
            }
        }
    }
}
