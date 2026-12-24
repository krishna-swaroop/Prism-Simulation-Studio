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

/// An edge: target node, weight (m), and for a vertical edge its step.
pub(crate) type Edge = (u32, f64, Option<Step>);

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

/// The graph: per node its edges, each node's layer, and each (leaf,
/// layer)'s centre node.
pub(crate) struct PathGraph {
    pub g: Vec<Vec<Edge>>,
    pub layer: Vec<usize>,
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
    fn node(&mut self, layer: usize) -> u32 {
        self.g.push(Vec::new());
        self.layer.push(layer);
        self.g.len() as u32 - 1
    }

    fn edge(&mut self, a: u32, b: u32, w: f64, step: Option<Step>) {
        self.g[a as usize].push((b, w, step));
        let back = step.map(|(k, [p, q])| (k, [q, p]));
        self.g[b as usize].push((a, w, back));
    }

    /// The graph over `cells`' leaves and `s`'s cavities, layers named by
    /// `nets`.
    pub(crate) fn new(
        cells: &Cells,
        s: &Structure,
        nets: &[&str],
        stack: &crate::solve::StackFn<'_>,
    ) -> Self {
        let mut pg = Self {
            g: Vec::new(),
            layer: Vec::new(),
            centre: HashMap::new(),
        };
        let ord = order(nets);
        let mut side: HashMap<(usize, usize, usize), u32> = HashMap::new();
        for (k, c) in cells.leaves.iter().enumerate() {
            for l in (0..c.copper.len()).filter(|&l| !c.copper[l].is_empty()) {
                let n = pg.node(l);
                pg.centre.insert((k, l), n);
                for sd in 0..4 {
                    let m = pg.node(l);
                    side.insert((k, l, sd), m);
                    let w = crate::paths::half(c, sd, (l, &ord));
                    pg.edge(n, m, w, None);
                }
            }
            pg.verticals(cells, s, k, stack);
        }
        pg.laterals(cells, &side);
        pg
    }

    /// Leaf `k`'s vertical edges, one per cavity of its own overlap.
    fn verticals(
        &mut self,
        cells: &Cells,
        s: &Structure,
        k: usize,
        stack: &crate::solve::StackFn<'_>,
    ) {
        let r = cells.leaves[k].rect;
        let cell_area = (r.max_x - r.min_x) * (r.max_y - r.min_y) * 1e-18;
        for cav in s.own.get(k).into_iter().flatten() {
            let (Some(&a), Some(&b)) = (
                self.centre.get(&(k, cav.upper)),
                self.centre.get(&(k, cav.lower)),
            ) else {
                continue;
            };
            let Some(st) = stack(cav.upper, cav.lower) else {
                continue;
            };
            let cover = (cav.area / cell_area).clamp(0.0, 1.0);
            let w = dielectric_h(&st) * (1.0 + COVER_PENALTY * (1.0 - cover));
            self.edge(a, b, w, Some((k, [cav.upper, cav.lower])));
        }
    }

    /// Side to the neighbour's facing side, per layer both leaves hold
    /// copper on: the offset of their centres along the side.
    fn laterals(&mut self, cells: &Cells, side: &HashMap<(usize, usize, usize), u32>) {
        for (a, sd, b, _) in crate::structure::neighbours(cells) {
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
                // only where the metal reaches the shared side in both (the
                // touch flags)
                let touch =
                    crate::network::reaches(ca, l, sd) && crate::network::reaches(cb, l, sd + 2);
                if !touch {
                    continue;
                }
                if let (Some(&p), Some(&q)) = (side.get(&(a, l, sd)), side.get(&(b, l, sd + 2))) {
                    self.edge(p, q, w, None);
                }
            }
        }
    }
}
