//! The contact search: the leaf whose centre is nearest a point among those
//! holding a net on a layer, searched in a fixed order so that ties (a point
//! on a cell line, equally far from two centres) always go the same way. In
//! a frame with `y` up (ours negated): roots in rings around the root holding the point, each
//! ring by columns from its low-x one and low `y` first; within a root its
//! quadrants, the one holding the point first, then the other `y` half,
//! the other `x` half and the diagonal; a node skipped when the point is
//! further than the best distance outside it; a leaf taken only when
//! strictly nearer.

use crate::cells::Cells;
use crate::solve::{Post, locate};
use crate::structure::Structure;
use sim_numerics::sparse::SparseError;
use std::collections::{HashMap, HashSet};

/// A node of the cell tree: its depth below the roots and its indices
/// along x and y (`y` up) at that depth.
type Key = (u32, i64, i64);

/// The root cells `r` cells away from the one at `i0, j0` (the larger of
/// the two axes' distances): by columns from the low-x one, low `y` first.
fn ring_cells([i0, j0]: [i64; 2], r: i64) -> impl Iterator<Item = [i64; 2]> {
    (i0 - r..=i0 + r).flat_map(move |i| {
        let end_column = (i - i0).abs() == r;
        // a column between the end ones meets the ring at its two ends
        let step = if end_column { 1 } else { 2 * r };
        (j0 - r..=j0 + r)
            .step_by(step as usize)
            .map(move |j| [i, j])
    })
}

/// Whether `q` lies further than `d` outside the box on either axis.
fn beyond([x0, y0, x1, y1]: [f64; 4], q: [f64; 2], d: f64) -> bool {
    q[0] < x0 - d || q[0] > x1 + d || q[1] < y0 - d || q[1] > y1 + d
}

/// The cell tree of a grid, `y` up.
pub struct Finder {
    origin: [f64; 2],
    root: [f64; 2],
    n: [i64; 2],
    max_depth: u32,
    leaf: HashMap<Key, usize>,
    inner: HashSet<Key>,
}

impl Finder {
    /// The tree of `cells`' leaves; `None` without leaves.
    #[must_use]
    pub fn new(cells: &Cells) -> Option<Self> {
        let ref_rect = |k: usize| {
            let r = cells.leaves[k].rect;
            [r.min_x, -r.max_y, r.max_x, -r.min_y]
        };
        let all: Vec<[f64; 4]> = (0..cells.leaves.len()).map(ref_rect).collect();
        let lo = all.iter().copied().reduce(|a, b| {
            [
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[2].max(b[2]),
                a[3].max(b[3]),
            ]
        })?;
        // a root's side from any leaf's (a level halves it); rows of roots
        // without copper hold no leaves, so the leaves' extent is not the
        // grid's
        let first = cells.leaves.first()?;
        let up = f64::from(1u32 << first.level.saturating_sub(1));
        let r0 = first.rect;
        let root = [(r0.max_x - r0.min_x) * up, (r0.max_y - r0.min_y) * up];
        let n = [
            ((lo[2] - lo[0]) / root[0]).round().max(1.0) as i64,
            ((lo[3] - lo[1]) / root[1]).round().max(1.0) as i64,
        ];
        let mut leaf = HashMap::with_capacity(all.len());
        let mut inner = HashSet::with_capacity(all.len() / 2);
        let mut max_depth = 0u32;
        for (k, b) in all.iter().enumerate() {
            let depth = u32::from(cells.leaves[k].level.saturating_sub(1));
            max_depth = max_depth.max(depth);
            let w = [
                root[0] / f64::from(1u32 << depth),
                root[1] / f64::from(1u32 << depth),
            ];
            let key = (
                depth,
                ((b[0] - lo[0]) / w[0]).round() as i64,
                ((b[1] - lo[1]) / w[1]).round() as i64,
            );
            leaf.insert(key, k);
            let mut up = key;
            while up.0 > 0 {
                up = (up.0 - 1, up.1.div_euclid(2), up.2.div_euclid(2));
                inner.insert(up);
            }
        }
        Some(Self {
            origin: [lo[0], lo[1]],
            root,
            n,
            max_depth,
            leaf,
            inner,
        })
    }

    /// `O(depth)` lookup of the leaf owning `p` (m, our frame), verified by
    /// `Cell::owns` with exact fallback to linear scan on boundary ties.
    #[must_use]
    pub fn locate(&self, cells: &Cells, p: [f64; 2]) -> Option<usize> {
        let q = [(p[0] * 1e9).round(), -(p[1] * 1e9).round()];
        let i0 = ((q[0] - self.origin[0]) / self.root[0]).floor() as i64;
        let j0 = ((q[1] - self.origin[1]) / self.root[1]).floor() as i64;
        if (0..self.n[0]).contains(&i0) && (0..self.n[1]).contains(&j0) {
            let mut key = (0u32, i0, j0);
            for _ in 0..=self.max_depth {
                if let Some(&k) = self.leaf.get(&key) {
                    if cells.leaves[k].owns(p) {
                        return Some(k);
                    }
                    break;
                }
                if !self.inner.contains(&key) {
                    break;
                }
                let [x0, y0, x1, y1] = self.bounds(key);
                let cx = i64::from(q[0] >= 0.5 * (x0 + x1));
                let cy = i64::from(q[1] >= 0.5 * (y0 + y1));
                key = (key.0 + 1, 2 * key.1 + cx, 2 * key.2 + cy);
            }
        }
        locate(cells, p)
    }

    /// The leaf nearest `p` (nm, our frame) by centre among those `ok`
    /// accepts.
    #[must_use]
    pub fn nearest(&self, p: [f64; 2], ok: &dyn Fn(usize) -> bool) -> Option<usize> {
        let q = [p[0], -p[1]];
        let ext = (self.root[0] * self.n[0] as f64) + (self.root[1] * self.n[1] as f64);
        let mut best = (ext * 1000.0, None);
        let at = |v: f64, o: f64, d: f64, n: i64| (((v - o) / d).floor() as i64).clamp(0, n - 1);
        let i0 = at(q[0], self.origin[0], self.root[0], self.n[0]);
        let j0 = at(q[1], self.origin[1], self.root[1], self.n[1]);
        let step = self.root[0].min(self.root[1]);
        let mut r = 0i64;
        loop {
            for [i, j] in ring_cells([i0, j0], r) {
                if (0..self.n[0]).contains(&i) && (0..self.n[1]).contains(&j) {
                    self.visit((0, i, j), q, ok, &mut best);
                }
            }
            if best.0 < r as f64 * step || r + 1 > self.n[0].max(self.n[1]) {
                break;
            }
            r += 1;
        }
        best.1
    }

    /// The box of node `k`, `y` up.
    fn bounds(&self, k: Key) -> [f64; 4] {
        let s = f64::from(1u32 << k.0);
        let w = [self.root[0] / s, self.root[1] / s];
        let x0 = self.origin[0] + k.1 as f64 * w[0];
        let y0 = self.origin[1] + k.2 as f64 * w[1];
        [x0, y0, x0 + w[0], y0 + w[1]]
    }

    /// Searches node `k` for the leaf nearest `q` that `ok` accepts and is
    /// strictly nearer than `best` (its distance and leaf).
    fn visit(
        &self,
        k: Key,
        q: [f64; 2],
        ok: &dyn Fn(usize) -> bool,
        best: &mut (f64, Option<usize>),
    ) {
        let bounds = self.bounds(k);
        if beyond(bounds, q, best.0) {
            return;
        }
        let [x0, y0, x1, y1] = bounds;
        let (xm, ym) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
        if let Some(&leaf) = self.leaf.get(&k) {
            let dist = (q[0] - xm).hypot(q[1] - ym);
            if ok(leaf) && dist < best.0 {
                *best = (dist, Some(leaf));
            }
            return;
        }
        if !self.inner.contains(&k) {
            return;
        }
        let qx = i64::from(q[0] > xm);
        let qy = if q[1] > ym { 2 } else { 0 };
        for c in [qx + qy, 2 + qx - qy, 1 + qy - qx, 3 - qx - qy] {
            let child = (k.0 + 1, 2 * k.1 + c % 2, 2 * k.2 + c / 2);
            self.visit(child, q, ok, best);
        }
    }
}

/// Filters `barrels` to those whose centre falls inside `cells`, returning how
/// many off-outline barrels were dropped.
pub(crate) fn retain_in_cells(cells: &Cells, barrels: &mut Vec<Post>) -> usize {
    let before = barrels.len();
    if let Some(finder) = Finder::new(cells) {
        barrels.retain(|b| finder.locate(cells, b.centre).is_some());
    }
    before - barrels.len()
}

/// Each post's two nodes.
pub(crate) fn place(
    cells: &Cells,
    s: &Structure,
    posts: &[Post],
    ports: usize,
) -> Result<Vec<[u32; 2]>, SparseError> {
    let mut at = Vec::with_capacity(posts.len());
    let finder = crate::contact::Finder::new(cells);
    for (k, p) in posts.iter().enumerate() {
        let leaf = finder
            .as_ref()
            .map_or_else(|| locate(cells, p.centre), |f| f.locate(cells, p.centre))
            .ok_or_else(|| {
                let kind = if k < ports { "port" } else { "barrel" };
                SparseError::Backend(format!(
                    "{kind} post at ({:.3}, {:.3}) mm outside the cells",
                    p.centre[0] * 1e3,
                    p.centre[1] * 1e3
                ))
            })?;
        let n = |l: usize| s.node.get(&(leaf, l)).copied();
        // a barrel's ends: each the nearest-centred leaf holding its layer;
        // a winding's: its leaf's nodes, or the step's own centre nodes
        let near_of = |l: usize| {
            let f = finder.as_ref().filter(|_| k >= ports)?;
            f.nearest([p.centre[0] * 1e9, p.centre[1] * 1e9], &|c| {
                s.node.contains_key(&(c, l))
            })
        };
        let contact = |l: usize| near_of(l).and_then(|near| s.node.get(&(near, l)).copied());
        let ends = contact(p.layers[0])
            .zip(contact(p.layers[1]))
            .or_else(|| n(p.layers[0]).zip(n(p.layers[1])))
            .or_else(|| s.step(leaf, p.layers).map(|[u, d]| (u, d)));
        let Some((u, l)) = ends else {
            return Err(SparseError::Backend(format!(
                "post at {:?} off its layers' copper",
                p.centre
            )));
        };
        at.push([u, l]);
    }
    Ok(at)
}

/// Each leaf's neighbours by side (`+x, +y, −x, −y`).
pub(crate) struct Sides(Vec<[Vec<usize>; 4]>);

impl Sides {
    pub(crate) fn from_neighbours(n_leaves: usize, nbs: &[(usize, usize, usize, f64)]) -> Self {
        let mut by = vec![<[Vec<usize>; 4]>::default(); n_leaves];
        for &(a, sd, b, _) in nbs {
            by[a][sd].push(b);
            by[b][sd + 2].push(a);
        }
        Self(by)
    }
}

/// A pad's contacts: the
/// leaf nearest the pad's centroid by centre among those `has` accepts
/// (the seed), then a flood through neighbours: across a side where this
/// leaf's metal on `layer` reaches the side, to a neighbour `has` accepts
/// whose metal reaches the facing side and whose centre lies in the pad.
pub(crate) fn flood(
    (cells, finder, sides): (&Cells, &Finder, &Sides),
    layer: usize,
    centroid: [f64; 2],
    inside: &dyn Fn([f64; 2]) -> bool,
    has: &dyn Fn(usize) -> bool,
) -> Vec<usize> {
    let Some(seed) = finder.nearest(centroid, has) else {
        return Vec::new();
    };
    let centre = |k: usize| {
        let r = cells.leaves[k].rect;
        [(r.min_x + r.max_x) * 0.5, (r.min_y + r.max_y) * 0.5]
    };
    let mut out = vec![seed];
    let mut seen = std::collections::HashSet::from([seed]);
    let mut at = 0;
    while let Some(&k) = out.get(at) {
        at += 1;
        for sd in 0..4 {
            if !crate::network::reaches(&cells.leaves[k], layer, sd) {
                continue;
            }
            for &n in &sides.0[k][sd] {
                if !seen.contains(&n)
                    && has(n)
                    && crate::network::reaches(&cells.leaves[n], layer, (sd + 2) % 4)
                    && inside(centre(n))
                {
                    seen.insert(n);
                    out.push(n);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cells::Cell;
    use board_model::poly::Rect;

    fn one_cell() -> Cells {
        let rect = Rect {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 10e6,
            max_y: 10e6,
        };
        let leaf = Cell {
            rect,
            m: [0.0, -0.01, 0.01, 0.0],
            level: 1,
            copper: Vec::new(),
            g: Vec::new(),
            len: Vec::new(),
            area: Vec::new(),
            forms: Vec::new(),
            parent_keys: None,
        };
        Cells {
            leaves: vec![leaf],
            coarse: Vec::new(),
            nodes: Vec::new(),
            min_area: 0.0,
            rank: Vec::new(),
        }
    }

    fn post_at(x_m: f64, y_m: f64) -> Post {
        Post {
            centre: [x_m, y_m],
            r: 0.1e-3,
            layers: [0, 1],
            wall: Some((1e-3, 5.8e7)),
            span: [0.0, 1e-3],
            planes: None,
        }
    }

    #[test]
    fn off_outline_barrels_are_filtered_and_outside_ports_name_position() {
        let cells = one_cell();
        let mut barrels = vec![post_at(0.005, 0.005), post_at(0.005, 0.015)];
        let dropped = retain_in_cells(&cells, &mut barrels);
        assert_eq!((dropped, barrels.len()), (1, 1));

        let s = Structure {
            node: HashMap::new(),
            nodes: 0,
            own: Vec::new(),
            shunts: Vec::new(),
            fixed: Vec::new(),
            tie_steps: Vec::new(),
            sn: crate::network::SectionNet {
                node4: HashMap::new(),
                emitted: Vec::new(),
                chain: Vec::new(),
                arms: Vec::new(),
                joins: Vec::new(),
                adapters: Vec::new(),
            },
        };
        let err = place(&cells, &s, &[post_at(0.025, 0.015)], 1)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("25.000") && err.contains("15.000"),
            "expected coordinates in error, got: {err}"
        );
    }
}
