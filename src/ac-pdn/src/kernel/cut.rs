//! The cut kernel: each background triangle clipped
//! against the exact region, its boundary chained into loops, loops grouped
//! into connected pieces with exact monomial moments, and the unknowns of
//! the pieces numbered by connectivity inside node patches.

use crate::kernel::curve::{Curve, Pt, bbox_grow, dist, intersect, sub};
use crate::kernel::mesh::{Affine, BgMesh, NONE};
use crate::kernel::poly::{Poly, add_green, full_moments, gauss3, gauss12};
use crate::kernel::region::Region;
use crate::kernel::shape::Shape;
use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_4;

/// Pieces below this fraction of their element are numerically empty.
pub const EMPTY_PIECE: f64 = 1e-15;
/// Loop end points further apart than this (times the element diameter),
/// and further than four coincidence tolerances (corner caps of a few
/// tolerances are cut by the edge intervals but may be too thin for the
/// clipped curve), count as a chaining failure.
const CHAIN_GAP: f64 = 1e-9;

/// A curve's exit point and the edge-interval end point of the same
/// crossing are computed separately (barycentric clip, line intersection);
/// for a curve meeting an edge at a tiny angle they differ along the edge
/// (0.1 nm seen at 1e-7 rad). Exit points within this fraction of the
/// element diameter of an interval end point take that point, so loops
/// close exactly.
const CLIP_SNAP: f64 = 1e-6;

/// Moves clipped curve end points onto the nearest edge-interval end point
/// within `reach`.
fn snap_clip_points(items: &mut [Bnd], edges: &[Bnd], reach: f64) {
    let ends: Vec<Pt> = edges
        .iter()
        .flat_map(|b| [b.c.start(), b.c.end()])
        .collect();
    let nearest = |p: Pt| {
        ends.iter()
            .copied()
            .min_by(|a, b| dist(*a, p).total_cmp(&dist(*b, p)))
            .filter(|q| dist(*q, p) <= reach)
    };
    for item in items.iter_mut() {
        let (mut a, mut b) = (item.c.start(), item.c.end());
        if item.clipped[0] {
            a = nearest(a).unwrap_or(a);
        }
        if item.clipped[1] {
            b = nearest(b).unwrap_or(b);
        }
        item.c = match item.c {
            Curve::Line { .. } => Curve::Line { a, b },
            Curve::Arc {
                c, r, t0, sweep, ..
            } => Curve::Arc {
                c,
                r,
                t0,
                sweep,
                a,
                b,
            },
        };
    }
}

/// One stretch of a mesh edge, in the edge's parameter from its lower to
/// its higher vertex, with the domain's presence on each side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub t0: f64,
    pub t1: f64,
    pub left: bool,
    pub right: bool,
}

/// The parameter span on `a → b` of a straight boundary curve lying along
/// it (both ends within `tol` of its line), if any.
fn coincident_span(a: Pt, b: Pt, c: &Curve, tol: f64) -> Option<(f64, f64)> {
    let Curve::Line { a: p, b: q } = *c else {
        return None;
    };
    let d = sub(b, a);
    let l2 = d[0] * d[0] + d[1] * d[1];
    let off = |x: Pt| ((x[0] - a[0]) * d[1] - (x[1] - a[1]) * d[0]).abs() / l2.sqrt();
    if off(p) > tol || off(q) > tol {
        return None;
    }
    let s = |x: Pt| ((x[0] - a[0]) * d[0] + (x[1] - a[1]) * d[1]) / l2;
    let (s0, s1) = (s(p).min(s(q)), s(p).max(s(q)));
    let (s0, s1) = (s0.max(0.0), s1.min(1.0));
    (s1 > s0).then_some((s0, s1))
}

/// Splits the segment `a → b` where boundary curves cross it. An interval
/// takes the domain's presence at its middle on both sides, except where a
/// boundary curve runs along it (within the coincidence tolerance): there
/// each side is tested at `±δ` along the normal.
#[must_use]
pub fn edge_intervals(a: Pt, b: Pt, region: &Region) -> Vec<Interval> {
    let line = Curve::Line { a, b };
    let tol = region.tol();
    let mut ts = vec![0.0, 1.0];
    let mut spans = Vec::new();
    for k in region.candidates(&bbox_grow(line.bbox(), tol)) {
        let c = &region.curves[k];
        if let Some((s0, s1)) = coincident_span(a, b, c, tol) {
            ts.extend([s0, s1]);
            spans.push((s0, s1));
            continue;
        }
        for x in intersect(&line, c, tol) {
            ts.push(x.s);
        }
    }
    ts.sort_by(f64::total_cmp);
    let mut cuts: Vec<f64> = Vec::with_capacity(ts.len());
    for t in ts {
        if cuts.last().is_none_or(|&l| t - l > 1e-15) {
            cuts.push(t);
        } else if t == 1.0
            && let Some(l) = cuts.last_mut()
        {
            *l = 1.0;
        }
    }
    let d = sub(b, a);
    let len = d[0].hypot(d[1]);
    let delta = region.delta_along();
    let n = [-d[1] / len * delta, d[0] / len * delta];
    cuts.windows(2)
        .map(|w| {
            let t = 0.5 * (w[0] + w[1]);
            let m = [a[0] + t * d[0], a[1] + t * d[1]];
            let (left, right) = if spans.iter().any(|&(s0, s1)| s0 <= t && t <= s1) {
                (
                    region.contains([m[0] + n[0], m[1] + n[1]]),
                    region.contains([m[0] - n[0], m[1] - n[1]]),
                )
            } else {
                let v = region.contains(m);
                (v, v)
            };
            Interval {
                t0: w[0],
                t1: w[1],
                left,
                right,
            }
        })
        .collect()
}

/// A connected part of the region inside one element.
#[derive(Clone, Debug)]
pub struct Piece {
    pub elem: u32,
    /// Moments about `centre` (reference coordinates).
    pub centre: [f64; 2],
    pub mom: Poly,
    /// Area over the element's area.
    pub frac: f64,
    /// Edge intervals `(local edge, interval)` on its boundary.
    pub ivs: Vec<(u8, u32)>,
    /// Arc parts of its boundary (for barrel-port vectors).
    pub arcs: Vec<Curve>,
    /// Its loops, kept only when the element holds several pieces.
    pub loops: Vec<Vec<Curve>>,
    /// Every region-boundary part of its boundary (lines and arcs), with the
    /// region on the left.
    pub bnd: Vec<Curve>,
    /// Runs of consecutive region-boundary parts in its loops: 0 for a full
    /// element, 1 for an element crossed by one boundary, more when it holds
    /// holes or notches.
    pub runs: u32,
}

#[derive(Clone, Copy, Debug)]
struct Bnd {
    c: Curve,
    edge: Option<(u8, u32)>,
    /// The start / end is where the curve leaves the element (λ = 0).
    clipped: [bool; 2],
}

/// Barycentric coordinates of `x` (relative arithmetic about `p0`).
fn bary(aff: &Affine, x: Pt) -> [f64; 3] {
    let r = aff.to_ref(x);
    [1.0 - r[0] - r[1], r[0], r[1]]
}

/// Altitudes over the edges opposite each vertex (barycentric to distance).
fn altitudes(aff: &Affine) -> [f64; 3] {
    let (c0, c1) = ([aff.j[0][0], aff.j[1][0]], [aff.j[0][1], aff.j[1][1]]);
    let e01 = c0[0].hypot(c0[1]);
    let e02 = c1[0].hypot(c1[1]);
    let e12 = (c1[0] - c0[0]).hypot(c1[1] - c0[1]);
    let a = aff.det.abs();
    [a / e12, a / e02, a / e01]
}

/// A clipped part is kept when its middle is strictly inside the element
/// and it does not run along one edge line (start, middle and end all
/// within `tol` of it): such a part is carried by that edge's intervals,
/// whose coincident spans use the same tolerance.
fn keep_part(aff: &Affine, alt: [f64; 3], tol: f64, ends: [Pt; 3]) -> bool {
    let l = ends.map(|p| bary(aff, p));
    if !l[1].iter().all(|&v| v > 0.0) {
        return false;
    }
    !(0..3).any(|k| l.iter().all(|lk| lk[k] * alt[k] <= tol))
}

fn clip_line(c: &Curve, aff: &Affine, tol: f64, out: &mut Vec<Bnd>) {
    let alt = altitudes(aff);
    let (la, lb) = (bary(aff, c.start()), bary(aff, c.end()));
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for k in 0..3 {
        let dl = lb[k] - la[k];
        if dl == 0.0 {
            if la[k] * alt[k] <= tol {
                return;
            }
            continue;
        }
        // End points on the element boundary (λ = 0) exactly; the margin
        // only decides whether the part is inside.
        let t = -la[k] / dl;
        if dl > 0.0 {
            lo = lo.max(t);
        } else {
            hi = hi.min(t);
        }
    }
    if hi - lo <= 1e-15 {
        return;
    }
    let pa = if lo <= 0.0 { c.start() } else { c.at(lo) };
    let pb = if hi >= 1.0 { c.end() } else { c.at(hi) };
    if !keep_part(aff, alt, tol, [pa, c.at(0.5 * (lo + hi)), pb]) {
        return;
    }
    out.push(Bnd {
        c: c.part(lo.max(0.0), hi.min(1.0), pa, pb),
        edge: None,
        clipped: [lo > 0.0, hi < 1.0],
    });
}

fn clip_arc(c: &Curve, aff: &Affine, tol: f64, out: &mut Vec<Bnd>) {
    let alt = altitudes(aff);
    let Curve::Arc { c: centre, r, .. } = *c else {
        return;
    };
    let lc = bary(aff, centre);
    // Gradients of the barycentric coordinates.
    let g1 = aff.jinv[0];
    let g2 = aff.jinv[1];
    let g = [[-g1[0] - g2[0], -g1[1] - g2[1]], g1, g2];
    let mut cuts = vec![0.0, 1.0];
    for k in 0..3 {
        let (al, be, ga) = (lc[k], r * g[k][0], r * g[k][1]);
        let rr = be.hypot(ga);
        if rr == 0.0 || al.abs() >= rr {
            continue;
        }
        let phi = ga.atan2(be);
        let dd = (-al / rr).acos();
        for th in [phi + dd, phi - dd] {
            if let Some(s) = c.param_of_angle(th) {
                cuts.push(s);
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    for w in cuts.windows(2) {
        if w[1] - w[0] < 1e-15 {
            continue;
        }
        let pa = if w[0] == 0.0 { c.start() } else { c.at(w[0]) };
        let pb = if w[1] == 1.0 { c.end() } else { c.at(w[1]) };
        if !keep_part(aff, alt, tol, [pa, c.at(0.5 * (w[0] + w[1])), pb]) {
            continue;
        }
        out.push(Bnd {
            c: c.part(w[0], w[1], pa, pb),
            edge: None,
            clipped: [w[0] > 0.0, w[1] < 1.0],
        });
    }
}

/// Green quadrature of one closed set of curves: adds to moments about
/// `centre` (reference coordinates).
pub fn green(curves: &[Curve], aff: &Affine, centre: [f64; 2], m: &mut Poly) {
    let (t3, w3) = gauss3();
    let (t12, w12) = gauss12();
    for c in curves {
        match *c {
            Curve::Line { a, b } => {
                let (ra, rb) = (aff.to_ref(a), aff.to_ref(b));
                let deta = rb[1] - ra[1];
                for (t, w) in t3.iter().zip(w3) {
                    let x = ra[0] + (rb[0] - ra[0]) * t;
                    let y = ra[1] + (rb[1] - ra[1]) * t;
                    add_green(m, centre, x, y, w * deta);
                }
            }
            Curve::Arc {
                c: o, r, t0, sweep, ..
            } => {
                let nsub = (sweep.abs() / FRAC_PI_4).ceil().max(1.0) as usize;
                let rel = sub(o, aff.p0);
                let h = sweep / nsub as f64;
                for k in 0..nsub {
                    for (t, w) in t12.iter().zip(w12) {
                        let th = t0 + h * (k as f64 + t);
                        let (s, co) = th.sin_cos();
                        let d = [rel[0] + r * co, rel[1] + r * s];
                        let x = aff.jinv[0][0] * d[0] + aff.jinv[0][1] * d[1];
                        let y = aff.jinv[1][0] * d[0] + aff.jinv[1][1] * d[1];
                        let dy = aff.jinv[1][0] * (-r * s) + aff.jinv[1][1] * (r * co);
                        add_green(m, centre, x, y, w * h * dy);
                    }
                }
            }
        }
    }
}

/// What cutting one element produced.
#[derive(Clone, Debug, Default)]
pub struct ElemCut {
    pub pieces: Vec<Piece>,
    pub chain_failed: bool,
    pub max_gap_rel: f64,
}

fn key(p: Pt) -> [u64; 2] {
    [p[0].to_bits(), p[1].to_bits()]
}

/// Successor of every boundary part: exact end-to-start matches first,
/// then nearest remaining starts.
fn chain(items: &[Bnd], diam: f64, tol: f64, out: &mut ElemCut) -> Vec<usize> {
    let n = items.len();
    let mut starts: BTreeMap<[u64; 2], Vec<usize>> = BTreeMap::new();
    for (i, b) in items.iter().enumerate() {
        starts.entry(key(b.c.start())).or_default().push(i);
    }
    let mut next = vec![usize::MAX; n];
    let mut taken = vec![false; n];
    for i in 0..n {
        if let Some(list) = starts.get(&key(items[i].c.end()))
            && let Some(&j) = list.iter().find(|&&j| !taken[j])
        {
            next[i] = j;
            taken[j] = true;
        }
    }
    for i in 0..n {
        if next[i] != usize::MAX {
            continue;
        }
        let e = items[i].c.end();
        let best = (0..n)
            .filter(|&j| !taken[j])
            .min_by(|&a, &b| dist(items[a].c.start(), e).total_cmp(&dist(items[b].c.start(), e)));
        if let Some(j) = best {
            let gap = dist(items[j].c.start(), e);
            out.max_gap_rel = out.max_gap_rel.max(gap / diam);
            if gap > (CHAIN_GAP * diam).max(4.0 * tol) {
                out.chain_failed = true;
            }
            next[i] = j;
            taken[j] = true;
        } else {
            out.chain_failed = true;
        }
    }
    next
}

fn loops_of(next: &[usize], out: &mut ElemCut) -> Vec<Vec<usize>> {
    let mut seen = vec![false; next.len()];
    let mut loops = Vec::new();
    for s in 0..next.len() {
        if seen[s] {
            continue;
        }
        let mut lp = Vec::new();
        let mut k = s;
        while k != usize::MAX && !seen[k] {
            seen[k] = true;
            lp.push(k);
            k = next[k];
        }
        if k == s {
            loops.push(lp);
        } else {
            out.chain_failed = true;
        }
    }
    loops
}

/// Cuts element `e`. `ivs(k)` gives the intervals of local edge `k` (in
/// the global edge's direction) and whether the element walks it forward.
pub fn cut_element(
    mesh: &BgMesh,
    e: usize,
    region: &Region,
    ivs: &dyn Fn(usize) -> (Vec<Interval>, bool),
) -> ElemCut {
    cut_element_with(mesh, e, region, ivs, false)
}

/// [`cut_element`]; with `keep_loops` every piece keeps its loops (the mesh
/// viewer draws them), not only the pieces of multi-piece elements.
pub fn cut_element_with(
    mesh: &BgMesh,
    e: usize,
    region: &Region,
    ivs: &dyn Fn(usize) -> (Vec<Interval>, bool),
    keep_loops: bool,
) -> ElemCut {
    let aff = &mesh.affine[e];
    let mut items: Vec<Bnd> = Vec::new();
    let tol = region.tol();
    for k in region.candidates(&bbox_grow(mesh.tri_bbox(e), tol)) {
        let c = &region.curves[k];
        match c {
            Curve::Line { .. } => clip_line(c, aff, tol, &mut items),
            Curve::Arc { .. } => clip_arc(c, aff, tol, &mut items),
        }
    }
    let curve_parts = items.len();
    let corners = mesh.corners(e);
    let mut edge_parts = Vec::new();
    for k in 0..3 {
        let (list, forward) = ivs(k);
        let (lo, hi) = if forward {
            (corners[k], corners[(k + 1) % 3])
        } else {
            (corners[(k + 1) % 3], corners[k])
        };
        let at = |t: f64| {
            if t == 0.0 {
                lo
            } else if t == 1.0 {
                hi
            } else {
                [lo[0] + t * (hi[0] - lo[0]), lo[1] + t * (hi[1] - lo[1])]
            }
        };
        for (j, iv) in list.iter().enumerate() {
            let present = if forward { iv.left } else { iv.right };
            if !present {
                continue;
            }
            let (pa, pb) = if forward {
                (at(iv.t0), at(iv.t1))
            } else {
                (at(iv.t1), at(iv.t0))
            };
            edge_parts.push(Bnd {
                c: Curve::Line { a: pa, b: pb },
                edge: Some((k as u8, j as u32)),
                clipped: [false; 2],
            });
        }
    }
    let mut out = ElemCut::default();
    if curve_parts == 0
        && edge_parts.len() == 3
        && edge_parts
            .iter()
            .all(|b| b.edge.is_some_and(|(_, j)| j == 0))
    {
        let single = (0..3).all(|k| ivs(k).0.len() == 1);
        if single {
            out.pieces.push(Piece {
                elem: e as u32,
                centre: [0.0, 0.0],
                mom: full_moments(),
                frac: 1.0,
                ivs: vec![(0, 0), (1, 0), (2, 0)],
                arcs: Vec::new(),
                loops: Vec::new(),
                bnd: Vec::new(),
                runs: 0,
            });
            return out;
        }
    }
    snap_clip_points(&mut items, &edge_parts, CLIP_SNAP * aff.diam);
    items.extend(edge_parts);
    if items.is_empty() {
        return out;
    }
    let next = chain(&items, aff.diam, tol, &mut out);
    let loops = loops_of(&next, &mut out);
    build_pieces(e, aff, &items, &loops, keep_loops, &mut out);
    out
}

fn loop_curves(items: &[Bnd], lp: &[usize]) -> Vec<Curve> {
    lp.iter().map(|&i| items[i].c).collect()
}

fn build_pieces(
    e: usize,
    aff: &Affine,
    items: &[Bnd],
    loops: &[Vec<usize>],
    keep_loops: bool,
    out: &mut ElemCut,
) {
    // Area of each loop about its own first point.
    let areas: Vec<f64> = loops
        .iter()
        .map(|lp| {
            let curves = loop_curves(items, lp);
            let c = aff.to_ref(curves[0].start());
            let mut m = [[0.0; 5]; 5];
            green(&curves, aff, c, &mut m);
            m[0][0]
        })
        .collect();
    let outer: Vec<usize> = (0..loops.len()).filter(|&i| areas[i] > 0.0).collect();
    let holes: Vec<usize> = (0..loops.len()).filter(|&i| areas[i] <= 0.0).collect();
    let groups: Vec<Vec<usize>> = if outer.len() <= 1 {
        vec![(0..loops.len()).collect()]
    } else {
        let shapes: Vec<Shape> = outer
            .iter()
            .map(|&i| Shape::new(vec![loop_curves(items, &loops[i])]))
            .collect();
        let mut g: Vec<Vec<usize>> = outer.iter().map(|&i| vec![i]).collect();
        for &h in &holes {
            let p = items[loops[h][0]].c.at(0.5);
            let best = (0..outer.len())
                .filter(|&k| shapes[k].contains(p))
                .min_by(|&a, &b| areas[outer[a]].total_cmp(&areas[outer[b]]))
                .unwrap_or(0);
            g[best].push(h);
        }
        g
    };
    let multi = groups.len() > 1 || keep_loops;
    for grp in groups {
        let Some(&first) = grp.iter().find(|&&i| areas[i] > 0.0).or(grp.first()) else {
            continue;
        };
        let centre = aff.to_ref(items[loops[first][0]].c.start());
        let mut mom = [[0.0; 5]; 5];
        let mut piece = Piece {
            elem: e as u32,
            centre,
            mom,
            frac: 0.0,
            ivs: Vec::new(),
            arcs: Vec::new(),
            loops: Vec::new(),
            bnd: Vec::new(),
            runs: 0,
        };
        for &l in &grp {
            let curves = loop_curves(items, &loops[l]);
            green(&curves, aff, centre, &mut mom);
            let lp = &loops[l];
            let is_curve = |k: usize| items[lp[k % lp.len()]].edge.is_none();
            let starts = (0..lp.len())
                .filter(|&k| is_curve(k) && !is_curve(k + lp.len() - 1))
                .count();
            piece.runs += if starts == 0 && is_curve(0) {
                1
            } else {
                starts as u32
            };
            for &i in lp {
                if let Some(ej) = items[i].edge {
                    piece.ivs.push(ej);
                } else {
                    piece.bnd.push(items[i].c);
                    if matches!(items[i].c, Curve::Arc { .. }) {
                        piece.arcs.push(items[i].c);
                    }
                }
            }
            if multi {
                piece.loops.push(curves);
            }
        }
        piece.mom = mom;
        piece.frac = 2.0 * mom[0][0];
        if piece.frac >= EMPTY_PIECE {
            out.pieces.push(piece);
        }
    }
}

/// Edge intervals for every edge of `mesh`, computed only where a boundary
/// curve may cross; elsewhere one interval with the domain's presence.
#[derive(Clone, Debug)]
pub struct EdgeTable {
    pub ivs: Vec<Vec<Interval>>,
}

/// Runs `f(i)` for `i in 0..n` on `threads` scoped threads, in order.
pub fn par_map<T: Send>(n: usize, threads: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    let threads = threads.clamp(1, 64);
    if threads == 1 || n < 256 {
        return (0..n).map(f).collect();
    }
    let chunk = n.div_ceil(threads);
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|k| {
                s.spawn(move || {
                    let lo = (k * chunk).min(n);
                    let hi = ((k + 1) * chunk).min(n);
                    (lo..hi).map(f).collect::<Vec<T>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    })
}

/// `items.iter().map(f).collect()` on the machine's threads, for a few
/// items of very different cost: each thread takes the next item from a
/// shared counter. Results come back in item order, each computed by the
/// same code as a serial loop, so the output does not depend on the thread
/// count.
pub fn par_map_items<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: &(dyn Fn(&T) -> R + Sync),
) -> Vec<R> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let threads = threads.min(items.len());
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(i) else { break };
                        mine.push((i, f(item)));
                    }
                    mine
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    });
    let mut all: Vec<(usize, R)> = parts.into_iter().flatten().collect();
    all.sort_unstable_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, r)| r).collect()
}

/// The cut mesh: pieces, their unknowns and the links between them.
#[derive(Debug)]
pub struct CutMesh<'a> {
    pub mesh: &'a BgMesh,
    pub region: &'a Region,
    pub pieces: Vec<Piece>,
    /// Pieces of each element.
    pub elem_pieces: Vec<Vec<u32>>,
    pub edges: EdgeTable,
    /// Pieces linked through a shared edge stretch: (left, right, edge).
    pub links: Vec<[u32; 3]>,
    pub dofmap: Vec<[u32; 6]>,
    pub dof_node: Vec<u32>,
    pub ndof: usize,
    /// Per element: loop chaining needed a nearest-start match beyond the
    /// gap tolerance, or left a part outside every loop.
    pub chain_failed: Vec<bool>,
    pub stats: CutStats,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct CutStats {
    pub elements: usize,
    pub cut_elements: usize,
    pub pieces: usize,
    pub multi_piece_elements: usize,
    pub min_frac: f64,
    pub chain_failures: usize,
    pub max_chain_gap_rel: f64,
    pub unknowns_before_aggregation: usize,
    pub seconds: f64,
}

impl<'a> CutMesh<'a> {
    #[must_use]
    pub fn new(mesh: &'a BgMesh, region: &'a Region, threads: usize) -> Self {
        Self::new_with(mesh, region, threads, false)
    }

    /// [`CutMesh::new`]; with `keep_loops` every piece keeps its loops.
    #[must_use]
    pub fn new_with(
        mesh: &'a BgMesh,
        region: &'a Region,
        threads: usize,
        keep_loops: bool,
    ) -> Self {
        let start = std::time::Instant::now();
        let ne = mesh.t.len();
        let tol = region.tol();
        let cand: Vec<bool> = par_map(ne, threads, &|e| {
            !region
                .candidates(&bbox_grow(mesh.tri_bbox(e), tol))
                .is_empty()
        });
        let cent_in: Vec<bool> = par_map(ne, threads, &|e| {
            if cand[e] {
                return false;
            }
            let c = mesh.corners(e);
            region.contains([
                (c[0][0] + c[1][0] + c[2][0]) / 3.0,
                (c[0][1] + c[1][1] + c[2][1]) / 3.0,
            ])
        });
        let edges = EdgeTable {
            ivs: par_map(mesh.edges.len(), threads, &|ge| {
                let [a, b] = mesh.edges[ge];
                let touches = mesh.e2t[ge].iter().any(|&t| t != NONE && cand[t as usize]);
                if touches {
                    return edge_intervals(mesh.p[a as usize], mesh.p[b as usize], region);
                }
                let t = mesh.e2t[ge]
                    .iter()
                    .copied()
                    .find(|&t| t != NONE)
                    .unwrap_or(0);
                let v = cent_in[t as usize];
                vec![Interval {
                    t0: 0.0,
                    t1: 1.0,
                    left: v,
                    right: v,
                }]
            }),
        };
        let cuts: Vec<ElemCut> = par_map(ne, threads, &|e| {
            if !cand[e] {
                let mut out = ElemCut::default();
                if cent_in[e] {
                    out.pieces.push(Piece {
                        elem: e as u32,
                        centre: [0.0, 0.0],
                        mom: full_moments(),
                        frac: 1.0,
                        ivs: vec![(0, 0), (1, 0), (2, 0)],
                        arcs: Vec::new(),
                        loops: Vec::new(),
                        bnd: Vec::new(),
                        runs: 0,
                    });
                }
                return out;
            }
            let ivs = |k: usize| {
                let tri = mesh.t[e];
                let forward = tri[k] < tri[(k + 1) % 3];
                (edges.ivs[mesh.t2e[e][k] as usize].clone(), forward)
            };
            cut_element_with(mesh, e, region, &ivs, keep_loops)
        });
        let mut cm = Self {
            mesh,
            region,
            pieces: Vec::new(),
            elem_pieces: vec![Vec::new(); ne],
            edges,
            links: Vec::new(),
            dofmap: Vec::new(),
            dof_node: Vec::new(),
            ndof: 0,
            chain_failed: vec![false; ne],
            stats: CutStats {
                elements: ne,
                cut_elements: cand.iter().filter(|&&c| c).count(),
                min_frac: 1.0,
                ..CutStats::default()
            },
        };
        for (e, c) in cuts.into_iter().enumerate() {
            cm.stats.chain_failures += usize::from(c.chain_failed);
            cm.chain_failed[e] = c.chain_failed;
            cm.stats.max_chain_gap_rel = cm.stats.max_chain_gap_rel.max(c.max_gap_rel);
            cm.stats.multi_piece_elements += usize::from(c.pieces.len() > 1);
            for p in c.pieces {
                cm.stats.min_frac = cm.stats.min_frac.min(p.frac);
                cm.elem_pieces[e].push(cm.pieces.len() as u32);
                cm.pieces.push(p);
            }
        }
        cm.stats.pieces = cm.pieces.len();
        cm.link();
        cm.number();
        cm.stats.unknowns_before_aggregation = cm.ndof;
        cm.stats.seconds = start.elapsed().as_secs_f64();
        cm
    }

    /// The piece of element `e` that owns interval `j` of its local edge `k`.
    #[must_use]
    pub fn piece_on(&self, e: usize, k: u8, j: u32) -> Option<u32> {
        self.elem_pieces[e]
            .iter()
            .copied()
            .find(|&p| self.pieces[p as usize].ivs.contains(&(k, j)))
    }

    /// The local index of global edge `ge` in element `e`.
    #[must_use]
    pub fn local_edge(&self, e: usize, ge: u32) -> u8 {
        (0..3).find(|&k| self.mesh.t2e[e][k] == ge).unwrap_or(0) as u8
    }

    fn link(&mut self) {
        let mut links = Vec::new();
        for (ge, sides) in self.mesh.e2t.iter().enumerate() {
            let [l, r] = *sides;
            if l == NONE || r == NONE {
                continue;
            }
            let (l, r) = (l as usize, r as usize);
            if self.elem_pieces[l].is_empty() || self.elem_pieces[r].is_empty() {
                continue;
            }
            let (kl, kr) = (self.local_edge(l, ge as u32), self.local_edge(r, ge as u32));
            for (j, iv) in self.edges.ivs[ge].iter().enumerate() {
                if !(iv.left && iv.right) {
                    continue;
                }
                if let (Some(pl), Some(pr)) = (
                    self.piece_on(l, kl, j as u32),
                    self.piece_on(r, kr, j as u32),
                ) {
                    links.push([pl, pr, ge as u32]);
                }
            }
        }
        links.sort_unstable();
        links.dedup();
        self.links = links;
    }

    fn number(&mut self) {
        let npc = self.pieces.len();
        let mut uf: Vec<u32> = (0..(npc * 6) as u32).collect();
        fn find(uf: &mut [u32], mut x: u32) -> u32 {
            while uf[x as usize] != x {
                uf[x as usize] = uf[uf[x as usize] as usize];
                x = uf[x as usize];
            }
            x
        }
        let nodes: Vec<[u32; 6]> = self
            .pieces
            .iter()
            .map(|p| self.mesh.nodes6(p.elem as usize))
            .collect();
        for &[pl, pr, _] in &self.links {
            let (gl, gr) = (nodes[pl as usize], nodes[pr as usize]);
            for (i, g) in gl.iter().enumerate() {
                if let Some(j) = gr.iter().position(|x| x == g) {
                    let a = find(&mut uf, pl * 6 + i as u32);
                    let b = find(&mut uf, pr * 6 + j as u32);
                    if a != b {
                        uf[a.max(b) as usize] = a.min(b);
                    }
                }
            }
        }
        let mut id = vec![u32::MAX; npc * 6];
        let mut dofmap = vec![[0u32; 6]; npc];
        let mut dof_node = Vec::new();
        for p in 0..npc {
            for i in 0..6 {
                let root = find(&mut uf, (p * 6 + i) as u32) as usize;
                if id[root] == u32::MAX {
                    id[root] = dof_node.len() as u32;
                    dof_node.push(nodes[p][i]);
                }
                dofmap[p][i] = id[root];
            }
        }
        self.ndof = dof_node.len();
        self.dofmap = dofmap;
        self.dof_node = dof_node;
    }

    /// Area of the region covered by the pieces.
    #[must_use]
    pub fn area(&self) -> f64 {
        self.pieces
            .iter()
            .map(|p| self.mesh.affine[p.elem as usize].det.abs() * p.mom[0][0])
            .sum()
    }
}
