//! One triangulation that follows every copper edge of every layer.

use crate::kernel::curve::{Curve, Pt, cross, dist, dot, sub};
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};
use std::collections::{HashMap, HashSet};

pub const NONE: u32 = u32::MAX;

/// Points closer than this are one (m).
const SAME: f64 = 1.5e-6;
/// The shortest edge asked for (m).
const SHORTEST: f64 = 10e-6;
/// Steps along a circle at least.
const ROUND: f64 = 8.0;
/// Points on a barrel's circle.
pub const RING: usize = 8;

/// How fine the mesh is, m.
#[derive(Clone, Debug)]
pub struct Sizes {
    /// Where the current enters and leaves: full detail there, and less with
    /// the distance. Beside each, how far (m) from it detail begins: of many
    /// places each has little of the current.
    pub focus: Vec<(Pt, f64)>,
    pub largest: f64,
    /// Along a copper edge.
    pub edge: f64,
    /// Everywhere at least this share of the way to the nearest `focus`.
    pub away: f64,
    /// Steps across a strip of copper or a gap.
    pub across: f64,
    /// How far the mesh goes past the copper.
    pub margin: f64,
    /// Cells of one size next to a finer one before they may double.
    pub steps: i64,
}

impl Default for Sizes {
    fn default() -> Self {
        Self {
            focus: Vec::new(),
            largest: 1.5e-3,
            edge: 0.15e-3,
            away: 0.3,
            across: 3.0,
            margin: 3e-3,
            steps: 1,
        }
    }
}

/// A triangulation with its edges; an edge runs from its lower vertex to its
/// higher one.
#[derive(Default)]
pub struct Plan {
    pub p: Vec<Pt>,
    pub t: Vec<[u32; 3]>,
    pub edges: Vec<[u32; 2]>,
    /// Edge `k` of a triangle joins its vertices `k` and `k + 1`.
    pub t2e: Vec<[u32; 3]>,
    pub e2t: Vec<[u32; 2]>,
    /// Edges on a copper edge of any layer.
    pub rim: Vec<bool>,
    pub area: Vec<f64>,
    /// The vertices on each barrel's circle.
    pub rings: Vec<Vec<u32>>,
}

/// Points by place, near ones joined.
#[derive(Default)]
struct Points {
    p: Vec<Pt>,
    bins: HashMap<(i64, i64), Vec<u32>>,
}

impl Points {
    fn bin(p: Pt) -> (i64, i64) {
        ((p[0] / SAME).floor() as i64, (p[1] / SAME).floor() as i64)
    }

    fn find(&self, p: Pt) -> Option<u32> {
        let (i, j) = Self::bin(p);
        let near = (-1..=1).flat_map(|a| (-1..=1).map(move |b| (i + a, j + b)));
        near.filter_map(|k| self.bins.get(&k))
            .flatten()
            .copied()
            .find(|&k| dist(self.p[k as usize], p) < SAME)
    }

    fn at(&mut self, p: Pt) -> u32 {
        self.find(p).unwrap_or_else(|| {
            let k = self.p.len() as u32;
            self.p.push(p);
            self.bins.entry(Self::bin(p)).or_default().push(k);
            k
        })
    }
}

/// Boxes by place.
pub(super) struct Grid {
    cell: f64,
    bins: HashMap<(i64, i64), Vec<u32>>,
}

impl Grid {
    pub(super) fn new(cell: f64) -> Self {
        Self {
            cell,
            bins: HashMap::new(),
        }
    }

    fn cells(&self, lo: Pt, hi: Pt) -> impl Iterator<Item = (i64, i64)> + use<> {
        let f = |x: f64| (x / self.cell).floor() as i64;
        let (a, b, c, d) = (f(lo[0]), f(hi[0]), f(lo[1]), f(hi[1]));
        (a..=b).flat_map(move |i| (c..=d).map(move |j| (i, j)))
    }

    pub(super) fn put(&mut self, lo: Pt, hi: Pt, k: u32) {
        for c in self.cells(lo, hi) {
            self.bins.entry(c).or_default().push(k);
        }
    }

    pub(super) fn near(&self, lo: Pt, hi: Pt) -> Vec<u32> {
        let mut v: Vec<u32> = self
            .cells(lo, hi)
            .filter_map(|c| self.bins.get(&c))
            .flatten()
            .copied()
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}

pub(super) fn span(a: Pt, b: Pt, by: f64) -> (Pt, Pt) {
    let f = |k: usize| (a[k].min(b[k]) - by, a[k].max(b[k]) + by);
    let ((x0, x1), (y0, y1)) = (f(0), f(1));
    ([x0, y0], [x1, y1])
}

pub(super) fn to_segment(p: Pt, a: Pt, b: Pt) -> (f64, f64) {
    let d = sub(b, a);
    let l = dot(d, d);
    let s = if l > 0.0 {
        (dot(sub(p, a), d) / l).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (s, dist(p, [a[0] + s * d[0], a[1] + s * d[1]]))
}

/// Where the ray from `p` along `d` meets the segment.
fn meets(p: Pt, d: Pt, a: Pt, b: Pt) -> Option<f64> {
    let e = sub(b, a);
    let det = cross(d, e);
    if det.abs() < 1e-30 {
        return None;
    }
    let r = sub(a, p);
    let (t, s) = (cross(r, e) / det, cross(r, d) / det);
    (t > SAME && (-1e-9..=1.0 + 1e-9).contains(&s)).then_some(t)
}

/// The size each place asks for.
pub struct Local<'a> {
    sizes: &'a Sizes,
    grid: Grid,
}

impl<'a> Local<'a> {
    #[must_use]
    pub fn new(sizes: &'a Sizes) -> Self {
        let mut grid = Grid::new(2e-3);
        for (k, (p, _)) in sizes.focus.iter().enumerate() {
            grid.put(*p, *p, k as u32);
        }
        Self { sizes, grid }
    }

    /// Distance to the nearest focus, up to where it no longer matters.
    #[must_use]
    pub fn distance(&self, p: Pt) -> f64 {
        let far = self.sizes.largest / self.sizes.away.max(1e-3);
        let mut r = 2e-3f64.min(far);
        loop {
            let (lo, hi) = span(p, p, r);
            let near = self.grid.near(lo, hi).into_iter();
            let d = near
                .map(|k| {
                    let (at, from) = self.sizes.focus[k as usize];
                    dist(at, p).max(from)
                })
                .fold(f64::INFINITY, f64::min);
            if d <= r || r >= far {
                break d.min(far);
            }
            r = (2.0 * r).min(far);
        }
    }

    /// The size at `p` where nothing asks for less.
    #[must_use]
    pub fn at(&self, p: Pt) -> f64 {
        self.least(p).clamp(self.sizes.edge, self.sizes.largest)
    }

    /// No outline makes the mesh finer than this at `p`.
    #[must_use]
    pub fn least(&self, p: Pt) -> f64 {
        self.sizes.away * self.distance(p)
    }

    /// Whether a barrel at `p` is one point.
    #[must_use]
    pub fn is_far(&self, p: Pt, r: f64) -> bool {
        self.least(p) > 4.0 * r
    }
}

/// A copper edge, the same on several layers or not.
struct Rim {
    curve: Curve,
    size: f64,
}

fn chords(c: &Curve) -> Vec<(Pt, Pt)> {
    let n = match c {
        Curve::Line { .. } => 1,
        Curve::Arc { sweep, .. } => (sweep.abs() / 0.6).ceil().max(1.0) as usize,
    };
    let at = |k: usize| c.at(k as f64 / n as f64);
    (0..n).map(|k| (at(k), at(k + 1))).collect()
}

/// The copper edges of all layers, each once, with the size its layer wants:
/// no more than a share of the distance to the next edge across it.
fn rims(layers: &[Vec<Curve>], local: &Local, sizes: &Sizes) -> Vec<(Rim, Vec<f64>)> {
    let mut known: HashMap<[i64; 6], usize> = HashMap::new();
    let mut out: Vec<Rim> = Vec::new();
    let reach = sizes.across * sizes.edge;
    for curves in layers {
        let mut grid = Grid::new(reach.max(0.2e-3));
        let mut segments = Vec::new();
        for c in curves {
            for (a, b) in chords(c) {
                let (lo, hi) = span(a, b, 0.0);
                grid.put(lo, hi, segments.len() as u32);
                segments.push((a, b));
            }
        }
        for c in curves.iter().filter(|c| c.length() > 0.0) {
            let mut size = f64::INFINITY;
            if let Curve::Arc { r, .. } = c {
                size = size.min(std::f64::consts::TAU * r / ROUND * 3.0 / sizes.across.max(3.0));
            }
            for (a, b) in chords(c) {
                let d = sub(b, a);
                let l = d[0].hypot(d[1]).max(1e-12);
                let pieces = (l / reach).ceil().clamp(1.0, 200.0) as usize;
                for k in 0..pieces {
                    let s = (k as f64 + 0.5) / pieces as f64;
                    let p = [a[0] + s * d[0], a[1] + s * d[1]];
                    for sign in [1.0, -1.0] {
                        let n = [-sign * d[1] / l, sign * d[0] / l];
                        let q = [p[0] + reach * n[0], p[1] + reach * n[1]];
                        let (lo, hi) = span(p, q, 0.0);
                        for i in grid.near(lo, hi) {
                            let (a, b) = segments[i as usize];
                            // the curve's own next chord is not across
                            if let Some(t) = meets(p, n, a, b).filter(|t| *t > 5e-6) {
                                size = size.min(t / sizes.across);
                            }
                        }
                    }
                }
            }
            let size = size.max(SHORTEST);
            let q = |x: f64| (x / SAME).round() as i64;
            let (a, b, m) = (c.start(), c.end(), c.at(0.5));
            let (a, b) = if (a[0], a[1]) <= (b[0], b[1]) {
                (a, b)
            } else {
                (b, a)
            };
            let key = [a[0], a[1], b[0], b[1], m[0], m[1]].map(q);
            match known.get(&key) {
                Some(&k) => out[k].size = out[k].size.min(size),
                None => {
                    known.insert(key, out.len());
                    out.push(Rim { curve: *c, size });
                }
            }
        }
    }
    // cut where the size changes
    let mut cut = Vec::new();
    for r in out {
        let l = r.curve.length();
        let mut at = vec![0.0];
        let mut stack = vec![(0.0, 1.0)];
        while let Some((a, b)) = stack.pop() {
            // no finer than its place needs, whatever the outline asks
            let places = [a, 0.5 * (a + b), b].map(|x| local.at(r.curve.at(x)));
            let place = places.into_iter().fold(f64::INFINITY, f64::min);
            let want = place.min(r.size.max(local.least(r.curve.at(0.5 * (a + b)))));
            if l * (b - a) > 1.0001 * want {
                let m = 0.5 * (a + b);
                stack.extend([(m, b), (a, m)]);
            } else {
                at.push(b);
            }
        }
        cut.push((r, at));
    }
    cut
}

/// Splits segments where they cross or pass a point, both ends by index.
fn node(points: &mut Points, segments: &[(u32, u32)]) -> Vec<[u32; 2]> {
    let at = |p: &Points, k: u32| p.p[k as usize];
    let longest = segments
        .iter()
        .map(|&(a, b)| dist(at(points, a), at(points, b)))
        .fold(1e-5, f64::max);
    let mut grid = Grid::new((0.5 * longest).max(50e-6));
    for (k, &(a, b)) in segments.iter().enumerate() {
        let (lo, hi) = span(at(points, a), at(points, b), SAME);
        grid.put(lo, hi, k as u32);
    }
    for (i, &(a, b)) in segments.iter().enumerate() {
        let (pa, pb) = (at(points, a), at(points, b));
        let (lo, hi) = span(pa, pb, SAME);
        for j in grid.near(lo, hi).into_iter().filter(|&j| j as usize > i) {
            let (c, d) = segments[j as usize];
            if a == c || a == d || b == c || b == d {
                continue;
            }
            let (pc, pd) = (at(points, c), at(points, d));
            let (e, f, r) = (sub(pb, pa), sub(pd, pc), sub(pc, pa));
            let det = cross(e, f);
            if det.abs() < 1e-9 * dot(e, e).sqrt() * dot(f, f).sqrt() {
                continue;
            }
            let (s, t) = (cross(r, f) / det, cross(r, e) / det);
            if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
                points.at([pa[0] + s * e[0], pa[1] + s * e[1]]);
            }
        }
    }
    let mut on: Vec<Vec<(f64, u32)>> = vec![Vec::new(); segments.len()];
    for k in 0..points.p.len() as u32 {
        let p = at(points, k);
        let (lo, hi) = span(p, p, SAME);
        for i in grid.near(lo, hi) {
            let (a, b) = segments[i as usize];
            let (s, d) = to_segment(p, at(points, a), at(points, b));
            if k != a && k != b && d < SAME {
                on[i as usize].push((s, k));
            }
        }
    }
    let mut out = HashSet::new();
    for (&(a, b), mut mid) in segments.iter().zip(on) {
        mid.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut last = a;
        for k in mid.into_iter().map(|m| m.1).chain([b]) {
            if k != last {
                out.insert([last.min(k), last.max(k)]);
            }
            last = k;
        }
    }
    let mut out: Vec<_> = out.into_iter().collect();
    out.sort_unstable();
    out
}

/// Centres and sides of a quadtree's leaves over a box: none larger than a
/// size asked for in it, and cells of one size a few wide round finer ones.
fn quadtree((lo, hi): (Pt, Pt), sources: &[(Pt, f64)], sizes: &Sizes) -> Vec<(Pt, f64)> {
    let top = sizes.largest;
    let n = [0, 1].map(|k| ((hi[k] - lo[k]) / top).ceil().max(1.0) as i64);
    let level = |s: f64| (top / s).log2().ceil().max(0.0) as usize;
    let deepest = sources.iter().map(|s| level(s.1)).max().unwrap_or(0);
    let side = |l: usize| top / f64::from(1u32 << l);
    // cells that are split, per level
    let mut split: Vec<HashSet<(i64, i64)>> = vec![HashSet::new(); deepest + 1];
    for &(p, s) in sources {
        if let Some(l) = level(s).checked_sub(1) {
            let f = |k: usize| ((p[k] - lo[k]) / side(l)).floor() as i64;
            split[l].insert((f(0), f(1)));
        }
    }
    for l in (1..deepest).rev() {
        let m = sizes.steps;
        let up: Vec<(i64, i64)> = split[l]
            .iter()
            .flat_map(|&(i, j)| {
                let parents = |k: i64| (k - m).div_euclid(2)..=(k + m).div_euclid(2);
                parents(i).flat_map(move |a| parents(j).map(move |b| (a, b)))
            })
            .collect();
        split[l - 1].extend(up);
    }
    let mut out = Vec::new();
    let mut stack: Vec<(usize, i64, i64)> = (0..n[0])
        .flat_map(|i| (0..n[1]).map(move |j| (0, i, j)))
        .collect();
    while let Some((l, i, j)) = stack.pop() {
        if split[l].contains(&(i, j)) {
            stack.extend(
                [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(a, b)| (l + 1, 2 * i + a, 2 * j + b)),
            );
        } else {
            let a = side(l);
            let c = [lo[0] + (i as f64 + 0.5) * a, lo[1] + (j as f64 + 0.5) * a];
            if c[0] < hi[0] && c[1] < hi[1] {
                out.push((c, a));
            }
        }
    }
    out
}

impl Plan {
    /// The mesh of some layers' copper edges and of barrels `(centre,
    /// radius)`, with `more` places `(point, size)` to be finer at.
    ///
    /// # Errors
    /// A point the triangulation cannot take.
    pub fn new(
        layers: &[Vec<Curve>],
        barrels: &[(Pt, f64)],
        more: &[(Pt, f64)],
        sizes: &Sizes,
    ) -> Result<Self, String> {
        let local = Local::new(sizes);
        let rims = rims(layers, &local, sizes);
        let mut points = Points::default();
        let rings: Vec<Vec<u32>> = barrels
            .iter()
            .map(|&(c, r)| {
                if local.is_far(c, r) {
                    return vec![points.at(c)];
                }
                let on = |k: usize| {
                    let t = std::f64::consts::TAU * (k as f64 + 0.5) / RING as f64;
                    points.at([c[0] + r * t.cos(), c[1] + r * t.sin()])
                };
                (0..RING).map(on).collect()
            })
            .collect();
        let mut sources: Vec<(Pt, f64)> = more.to_vec();
        let mut segments = Vec::new();
        for (r, at) in &rims {
            let ids: Vec<u32> = at.iter().map(|&s| points.at(r.curve.at(s))).collect();
            for w in ids.windows(2).filter(|w| w[0] != w[1]) {
                let (a, b) = (points.p[w[0] as usize], points.p[w[1] as usize]);
                sources.push(([0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])], dist(a, b)));
                segments.push((w[0], w[1]));
            }
        }
        let chord = std::f64::consts::TAU / RING as f64;
        for (ring, &(_, r)) in rings.iter().zip(barrels).filter(|x| x.0.len() > 1) {
            sources.extend(ring.iter().map(|&k| (points.p[k as usize], r * chord)));
        }
        let segments = node(&mut points, &segments);
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for p in &points.p {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k] - sizes.margin);
                hi[k] = hi[k].max(p[k] + sizes.margin);
            }
        }
        // the quadtree's points, clear of every edge and circle
        let mut grid = Grid::new(0.2e-3);
        for (k, s) in segments.iter().enumerate() {
            let (a, b) = (points.p[s[0] as usize], points.p[s[1] as usize]);
            let (l, h) = span(a, b, 0.0);
            grid.put(l, h, k as u32);
        }
        let ringed: HashSet<u32> = rings.iter().flatten().copied().collect();
        let mut dots = Grid::new(0.2e-3);
        for &k in &ringed {
            let p = points.p[k as usize];
            dots.put(p, p, k);
        }
        let mut all = points.p.clone();
        for (c, a) in quadtree((lo, hi), &sources, sizes) {
            let clear = 0.45 * a;
            let (l, h) = span(c, c, clear);
            let on_edge = grid.near(l, h).into_iter().any(|k| {
                let s = segments[k as usize];
                to_segment(c, points.p[s[0] as usize], points.p[s[1] as usize]).1 < clear
            });
            let on_ring = || {
                let mut near = dots.near(l, h).into_iter();
                near.any(|k| dist(points.p[k as usize], c) < clear)
            };
            if !on_edge && !on_ring() {
                all.push(c);
            }
        }
        // the box's own corners and sides
        let n = [0, 1].map(|k| ((hi[k] - lo[k]) / sizes.largest).ceil().max(1.0) as usize);
        for i in 0..=n[0] {
            let x = lo[0] + (hi[0] - lo[0]) * i as f64 / n[0] as f64;
            all.extend([[x, lo[1]], [x, hi[1]]]);
        }
        for j in 1..n[1] {
            let y = lo[1] + (hi[1] - lo[1]) * j as f64 / n[1] as f64;
            all.extend([[lo[0], y], [hi[0], y]]);
        }
        Self::triangulate(&all, &segments, rings)
    }

    fn triangulate(all: &[Pt], rims: &[[u32; 2]], rings: Vec<Vec<u32>>) -> Result<Self, String> {
        let input = all.iter().map(|p| Point2::new(p[0], p[1])).collect();
        let wanted = rims.iter().map(|r| r.map(|k| k as usize)).collect();
        let cdt = ConstrainedDelaunayTriangulation::<Point2<f64>>::try_bulk_load_cdt(
            input,
            wanted,
            |_| {},
        )
        .map_err(|e| e.to_string())?;
        let mut out = Self {
            p: cdt
                .vertices()
                .map(|v| [v.position().x, v.position().y])
                .collect(),
            rings,
            ..Self::default()
        };
        let mut ids: HashMap<[u32; 2], u32> = HashMap::new();
        for f in cdt.inner_faces() {
            let v = f.vertices().map(|v| v.index() as u32);
            let k = out.t.len() as u32;
            let p = v.map(|i| out.p[i as usize]);
            let area = 0.5 * cross(sub(p[1], p[0]), sub(p[2], p[0]));
            if area <= 0.0 {
                continue;
            }
            let mut mine = [0; 3];
            for i in 0..3 {
                let (a, b) = (v[i], v[(i + 1) % 3]);
                let e = *ids.entry([a.min(b), a.max(b)]).or_insert_with(|| {
                    out.edges.push([a.min(b), a.max(b)]);
                    out.e2t.push([NONE; 2]);
                    out.edges.len() as u32 - 1
                });
                let sides = &mut out.e2t[e as usize];
                sides[usize::from(sides[0] != NONE)] = k;
                mine[i] = e;
            }
            out.t.push(v);
            out.t2e.push(mine);
            out.area.push(area);
        }
        out.rim = vec![false; out.edges.len()];
        for e in cdt.undirected_edges().filter(|e| e.is_constraint_edge()) {
            let v = e.vertices().map(|v| v.index() as u32);
            if let Some(&k) = ids.get(&[v[0].min(v[1]), v[0].max(v[1])]) {
                out.rim[k as usize] = true;
            }
        }
        Ok(out)
    }

    #[must_use]
    pub fn corners(&self, t: usize) -> [Pt; 3] {
        self.t[t].map(|v| self.p[v as usize])
    }

    #[must_use]
    pub fn centre(&self, t: usize) -> Pt {
        let p = self.corners(t);
        [0, 1].map(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0)
    }

    /// Per vertex, the radius of a barrel that, in the field of `ln r`, has
    /// the vertex's voltage when its current enters there alone: from the current's
    /// balance at the vertex with the neighbours on that field (as Peaceman's
    /// well in a reservoir grid).
    #[must_use]
    pub fn radii(&self) -> Vec<f64> {
        let mut sum = vec![(0.0, 0.0); self.p.len()];
        for t in 0..self.t.len() {
            let p = self.corners(t);
            for k in 0..3 {
                // the edge across from corner `c` joins the two others
                let (a, b, c) = (k, (k + 1) % 3, (k + 2) % 3);
                let w = 0.5 * dot(sub(p[a], p[c]), sub(p[b], p[c])) / (2.0 * self.area[t]);
                let log = w * dist(p[a], p[b]).ln();
                for v in [a, b] {
                    let s = &mut sum[self.t[t][v] as usize];
                    *s = (s.0 + w, s.1 + log);
                }
            }
        }
        let one = |(w, log): (f64, f64)| ((log - std::f64::consts::TAU) / w).exp();
        sum.into_iter().map(one).collect()
    }

    /// `1` where edge `k` of triangle `t` runs from its lower vertex up.
    #[must_use]
    pub fn sign(&self, t: usize, k: usize) -> f64 {
        if self.t[t][k] < self.t[t][(k + 1) % 3] {
            1.0
        } else {
            -1.0
        }
    }
}
