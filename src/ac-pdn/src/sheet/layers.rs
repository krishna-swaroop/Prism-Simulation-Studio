//! Which triangles of the mesh each layer has copper on.

use super::plan::{Grid, Local, NONE, Plan, span, to_segment};
use crate::assembly::Gap;
use crate::kernel::curve::{Curve, Pt, cross, dist, sub};
use crate::kernel::region::{Clause, Region, scale_of};
use crate::kernel::shape::Conductor;
use crate::material::Series;
use crate::policy::{COPPER_THICKNESS, MU0};
use pi_board::material::Stack;
use sim_numerics::Complex64;
use std::collections::BTreeMap;

/// How far a simpler outline may leave the drawn one: the least (m), and as a
/// share of the size its place asks for and of its own size.
const OFF: f64 = 5e-6;
const OFF_PLACE: f64 = 0.1;
const OFF_OWN: f64 = 0.075;

/// Share of the way to the next outline that one may leave its drawn place.
const OFF_NEXT: f64 = 0.2;

/// Closed runs of points along curves, arcs in steps; the first point is the
/// lowest and comes again at the end.
fn outlines(curves: &[Curve]) -> Vec<Vec<Pt>> {
    let key = |p: Pt| p.map(|x| (x * 1e8).round() as i64);
    let mut from: BTreeMap<[i64; 2], Vec<usize>> = BTreeMap::new();
    for (i, c) in curves.iter().enumerate() {
        from.entry(key(c.start())).or_default().push(i);
    }
    let mut used = vec![false; curves.len()];
    let mut out = Vec::new();
    for first in 0..curves.len() {
        let mut points: Vec<Pt> = Vec::new();
        let mut next = Some(first).filter(|&i| !used[i]);
        while let Some(i) = next {
            used[i] = true;
            let c = &curves[i];
            let n = match c {
                Curve::Line { .. } => 1,
                Curve::Arc { r, sweep, .. } => {
                    let step = 2.0 * (1.0 - (0.2 * OFF / r).min(0.5)).acos();
                    (sweep.abs() / step).ceil().max(1.0) as usize
                }
            };
            points.extend((0..n).map(|k| c.at(k as f64 / n as f64)));
            let near = from.get(&key(c.end()));
            next = near.and_then(|v| v.iter().copied().find(|&j| !used[j]));
        }
        if points.len() < 3 {
            continue;
        }
        let low = |a: &usize, b: &usize| {
            points[*a]
                .partial_cmp(&points[*b])
                .unwrap_or(std::cmp::Ordering::Equal)
        };
        let start = (0..points.len()).min_by(low).unwrap_or(0);
        points.rotate_left(start);
        points.push(points[0]);
        out.push(points);
    }
    out
}

/// Share of a piece of the mesh that may differ from the rest and go with it.
const ALIKE: f64 = 0.1;

/// An outline no longer than this many times its size is about as wide as
/// long: a circle's has 3.5, a square's 4.
const COMPACT: f64 = 6.0;

/// Two places of an outline are across from each other where the way along it
/// is this many times the way between them.
const ACROSS: f64 = 3.0;

/// A layer's outlines as few straight lines, each close to the drawn one:
/// fills are drawn with thousands of short steps. The same outline comes out
/// the same wherever its curves start; one that is small where little detail
/// is asked for keeps its area.
fn simpler(outlines: &[Vec<Pt>], local: &Local) -> Vec<Curve> {
    // the way from each point to the next outline
    let mut grid = Grid::new(0.3e-3);
    let mut all = Vec::new();
    for (n, p) in outlines.iter().enumerate() {
        let mut along = 0.0;
        for w in p.windows(2) {
            let (lo, hi) = span(w[0], w[1], 0.0);
            grid.put(lo, hi, all.len() as u32);
            all.push((n, w[0], w[1], along));
            along += dist(w[0], w[1]);
        }
    }
    // or to its own other side, where the way along it is far longer: across
    // a track or a neck
    let next = |n: usize, (p, along): (Pt, f64), whole: f64, most: f64| {
        let (lo, hi) = span(p, p, most);
        let others = grid.near(lo, hi).into_iter().map(|k| all[k as usize]);
        others
            .filter_map(|(m, a, b, from)| {
                let away = to_segment(p, a, b).1;
                let way = (from - along).abs().min((from + dist(a, b) - along).abs());
                let way = way.min(whole - way.min(whole));
                (m != n || way > ACROSS * away).then_some(away)
            })
            .fold(most, f64::min)
    };
    let mut out = Vec::new();
    for (n, loops) in outlines.iter().enumerate() {
        // the two ends of the outline stay
        let far = (0..loops.len())
            .max_by(|&a, &b| dist(loops[a], loops[0]).total_cmp(&dist(loops[b], loops[0])))
            .unwrap_or(0);
        let (area, middle) = area_of(loops);
        let own = area.abs().sqrt();
        let mut long = vec![0.0];
        long.extend(loops.windows(2).scan(0.0, |sum, w| {
            *sum += dist(w[0], w[1]);
            Some(*sum)
        }));
        let whole = long.last().copied().unwrap_or(0.0);
        let off: Vec<f64> = loops
            .iter()
            .zip(&long)
            .map(|(&p, &along)| {
                let free = (OFF_PLACE * local.least(p)).min(OFF_OWN * own);
                if free <= OFF {
                    return OFF;
                }
                (OFF_NEXT * next(n, (p, along), whole, free / OFF_NEXT)).max(OFF)
            })
            .collect();
        let mut kept = vec![0];
        fewer(loops, (0, far), &off, &mut kept);
        fewer(loops, (far, loops.len() - 1), &off, &mut kept);
        let mut few: Vec<Pt> = kept.iter().map(|&k| loops[k]).collect();
        let (left, _) = area_of(&few);
        // a track's far ends would leave their place
        let compact = whole < COMPACT * own;
        if compact && own < 5.0 * local.least(middle) && left.abs() > 0.3 * area.abs() {
            let k = (area / left).abs().sqrt();
            for p in &mut few {
                *p = [0, 1].map(|i| middle[i] + k * (p[i] - middle[i]));
            }
        }
        out.extend(few.windows(2).map(|w| Curve::Line { a: w[0], b: w[1] }));
    }
    out
}

/// How wide (m) a straight current between `ends` can be for both its ends to
/// stand on copper as the mesh has it, which `missing` lacks. What stands
/// beside it would miss some of the voltage between the two, and lanes that
/// tell one voltage differently, tied to each other, join the nets.
#[must_use]
pub fn free_width(plan: &Plan, missing: &[bool], (a, b): (Pt, Pt)) -> f64 {
    let d = sub(b, a);
    let long = d[0].hypot(d[1]);
    let across = [-d[1] / long, d[0] / long];
    let lacks = |t: u32| t == NONE || missing[t as usize];
    let mut free = f64::INFINITY;
    for (e, [s, t]) in plan.e2t.iter().enumerate() {
        if lacks(*s) == lacks(*t) {
            continue;
        }
        let [p, q] = plan.edges[e].map(|v| plan.p[v as usize]);
        for end in [a, b] {
            // the copper's edge where the line across the end meets it
            let along = |x: Pt| (x[0] - end[0]) * d[0] / long + (x[1] - end[1]) * d[1] / long;
            let (u, v) = (along(p), along(q));
            if (u > 0.0) == (v > 0.0) {
                continue;
            }
            let k = u / (u - v);
            let x = sub([0, 1].map(|i| p[i] + k * (q[i] - p[i])), end);
            free = free.min((x[0] * across[0] + x[1] * across[1]).abs());
        }
    }
    2.0 * free
}

/// Area and middle of a closed run of points.
fn area_of(p: &[Pt]) -> (f64, Pt) {
    let (mut a, mut m) = (0.0, [0.0; 2]);
    for w in p.windows(2) {
        let (u, v) = (sub(w[0], p[0]), sub(w[1], p[0]));
        let x = 0.5 * cross(u, v);
        a += x;
        for i in 0..2 {
            m[i] += x * (u[i] + v[i]) / 3.0;
        }
    }
    if a == 0.0 {
        return (0.0, p[0]);
    }
    (a, [0, 1].map(|i| p[0][i] + m[i] / a))
}

/// The points between two that a line does not come close to.
fn fewer(p: &[Pt], (a, b): (usize, usize), near: &[f64], kept: &mut Vec<usize>) {
    let mut stack = vec![(a, b)];
    while let Some((a, b)) = stack.pop() {
        let d = sub(p[b], p[a]);
        let l = d[0].hypot(d[1]).max(1e-12);
        let off = |i: usize| (cross(sub(p[i], p[a]), d) / l).abs();
        let over = |i: usize| off(i) / near[i];
        match (a + 1..b).max_by(|&i, &j| over(i).total_cmp(&over(j))) {
            Some(i) if over(i) > 1.0 => stack.extend([(i, b), (a, i)]),
            _ => kept.push(b),
        }
    }
}

/// The copper layers from the top and the cavities between them.
pub struct Layers {
    pub slices: Vec<String>,
    /// The layer of each conductor.
    pub of: Vec<usize>,
    /// Between layer `c` and the next.
    pub cavities: Vec<Stack>,
    pub thickness: Vec<f64>,
}

/// How far an opening's field spreads from its copper between two others, over
/// the way to the nearer: it dies out as `exp(−πd/2h)` at least.
pub const WIDE: f64 = 2.5;
/// The same where one side is open, and the field falls as a power of the
/// distance: a track's inductance is 0.3 % low at most.
pub const OPEN: f64 = 8.0;

impl Layers {
    /// # Errors
    /// Neighbouring layers without a known gap.
    pub fn new(planes: &[(String, String)], gaps: &[Gap]) -> Result<Self, String> {
        let mut slices: Vec<String> = Vec::new();
        let mut of = Vec::new();
        for (slice, _) in planes {
            if slices.last() != Some(slice) {
                slices.push(slice.clone());
            }
            of.push(slices.len() - 1);
        }
        let between = |c: usize| {
            let found = gaps
                .iter()
                .find(|g| (of[g.upper], of[g.lower]) == (c, c + 1));
            found.map(|g| g.stack.clone()).ok_or(format!(
                "no gap between {} and {}",
                slices[c],
                slices[c + 1]
            ))
        };
        let cavities: Vec<Stack> = (0..slices.len().saturating_sub(1))
            .map(between)
            .collect::<Result<_, _>>()?;
        let thickness = (0..slices.len())
            .map(|l| {
                let above = l.checked_sub(1).and_then(|c| cavities[c].thickness[1]);
                let below = cavities.get(l).and_then(|c| c.thickness[0]);
                above.or(below).unwrap_or(COPPER_THICKNESS)
            })
            .collect();
        Ok(Self {
            slices,
            of,
            cavities,
            thickness,
        })
    }

    /// From the lower face of layer `upper` to the upper face of `lower`, the
    /// layers between without copper (m).
    #[must_use]
    pub fn height(&self, upper: usize, lower: usize) -> f64 {
        let gaps: f64 = self.cavities[upper..lower].iter().map(|c| c.h).sum();
        gaps + self.thickness[upper + 1..lower].iter().sum::<f64>()
    }

    /// Series impedance per square of that gap at `w` (rad/s): only the two
    /// layers that bound it carry its current.
    #[must_use]
    pub fn series(&self, upper: usize, lower: usize, w: f64) -> Complex64 {
        let across = Complex64::new(0.0, w * MU0 * self.height(upper, lower));
        across + self.cavities[upper].plate(0, w) + self.cavities[lower - 1].plate(1, w)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.slices.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slices.is_empty()
    }

    /// The widest triangle without copper on layer `l` that tells the field
    /// between two planes.
    #[must_use]
    pub fn widest(&self, l: usize) -> f64 {
        let beside = [l.checked_sub(1), Some(l)].into_iter().flatten();
        let heights = beside.filter_map(|c| self.cavities.get(c).map(|s| s.h));
        WIDE * heights.fold(f64::INFINITY, f64::min)
    }

    /// Points where copper of two nets meets on one layer, which would join
    /// them: `(layer, point)`.
    #[must_use]
    pub fn touching(
        &self,
        (plan, missing): (&Plan, &[Vec<bool>]),
        (conductors, planes): (&[Conductor], &[(String, String)]),
    ) -> Vec<(usize, Pt)> {
        let mut out = Vec::new();
        for (l, missing) in missing.iter().enumerate() {
            // per vertex on a copper edge, the net of its copper
            let mut net: BTreeMap<u32, usize> = BTreeMap::new();
            for e in (0..plan.edges.len()).filter(|&e| plan.rim[e]) {
                for t in plan.e2t[e] {
                    if t == NONE || missing[t as usize] {
                        continue;
                    }
                    let p = plan.centre(t as usize);
                    let mine = (0..conductors.len())
                        .find(|&k| self.of[k] == l && conductors[k].contains(p));
                    let Some(k) = mine else { continue };
                    for v in plan.edges[e] {
                        let first = *net.entry(v).or_insert(k);
                        if planes[first].1 != planes[k].1 {
                            out.push((l, plan.p[v as usize]));
                        }
                    }
                }
            }
        }
        out
    }

    /// Opens the triangles of one net round each point where two meet, those
    /// of the net with less copper there.
    pub fn part(
        &self,
        (plan, missing): (&Plan, &mut [Vec<bool>]),
        (conductors, planes): (&[Conductor], &[(String, String)]),
        touching: &[(usize, Pt)],
    ) {
        for &(l, at) in touching {
            let round: Vec<usize> = (0..plan.t.len())
                .filter(|&t| !missing[l][t] && plan.corners(t).contains(&at))
                .collect();
            let mut nets: BTreeMap<Option<&str>, (f64, Vec<usize>)> = BTreeMap::new();
            for t in round {
                let on = (0..conductors.len())
                    .find(|&k| self.of[k] == l && conductors[k].contains(plan.centre(t)));
                let net = nets.entry(on.map(|k| planes[k].1.as_str())).or_default();
                net.0 += plan.area[t];
                net.1.push(t);
            }
            let less = nets.into_values().min_by(|a, b| a.0.total_cmp(&b.0));
            for t in less.into_iter().flat_map(|n| n.1) {
                missing[l][t] = true;
            }
        }
    }

    /// Takes copper out of `missing`'s layers that nothing joins to the rest:
    /// `held` are the vertices and points per layer where a barrel lands or a
    /// part stands.
    pub fn drop_loose(plan: &Plan, missing: &mut [Vec<bool>], held: &[(Vec<u32>, Vec<Pt>)]) {
        for (missing, (vertices, points)) in missing.iter_mut().zip(held) {
            let mut on = vec![false; plan.p.len()];
            vertices.iter().for_each(|&v| on[v as usize] = true);
            let inside = |t: usize| {
                let p = plan.corners(t);
                points.iter().any(|&x| {
                    (0..3).all(|k| cross(sub(p[(k + 1) % 3], p[k]), sub(x, p[k])) >= -1e-15)
                })
            };
            let mut seen = missing.clone();
            for first in 0..plan.t.len() {
                if seen[first] {
                    continue;
                }
                seen[first] = true;
                let (mut piece, mut k, mut kept) = (vec![first], 0, false);
                while k < piece.len() {
                    let t = piece[k];
                    k += 1;
                    kept |= plan.t[t].iter().any(|&v| on[v as usize]) || inside(t);
                    for e in plan.t2e[t] {
                        for o in plan.e2t[e as usize] {
                            if o != NONE && !seen[o as usize] {
                                seen[o as usize] = true;
                                piece.push(o as usize);
                            }
                        }
                    }
                }
                if !kept {
                    piece.into_iter().for_each(|t| missing[t] = true);
                }
            }
        }
    }

    /// The size a triangle must have at an edge between copper and none, if
    /// it is wider and its place asks for the detail.
    #[must_use]
    pub fn too_wide(
        &self,
        (plan, missing): (&Plan, &[Vec<bool>]),
        local: &Local,
        t: usize,
    ) -> Option<f64> {
        let least = (0..self.len())
            .filter(|&l| {
                missing[l][t]
                    && plan.t2e[t].iter().any(|&e| {
                        let o = plan.e2t[e as usize];
                        o.iter().any(|&o| o != NONE && !missing[l][o as usize])
                    })
            })
            .map(|l| self.widest(l))
            .fold(f64::INFINITY, f64::min);
        let least = least.max(local.least(plan.centre(t)));
        (plan.area[t] > 0.75 * least * least).then_some(least)
    }

    /// The copper edges of each layer.
    #[must_use]
    pub fn edges(
        &self,
        conductors: &[Conductor],
        local: &Local,
        threads: usize,
    ) -> Vec<Vec<Curve>> {
        let scale = scale_of(conductors);
        let all: Vec<usize> = (0..conductors.len()).collect();
        let one = |&k: &usize| {
            let clause = Clause {
                all: vec![k],
                ..Clause::default()
            };
            Region::union_of(conductors, &[clause], scale).curves
        };
        let found = crate::kernel::cut::par_map_items(&all, threads, &one);
        let mut by_layer = vec![Vec::new(); self.len()];
        for (k, c) in found.into_iter().enumerate() {
            by_layer[self.of[k]].extend(outlines(&c));
        }
        crate::kernel::cut::par_map_items(&by_layer, threads, &|x| simpler(x, local))
    }

    /// Per layer, whether each triangle lacks copper there. Triangles that no
    /// copper edge parts are alike and go by most of them; where an outline
    /// too fine for the mesh has a gap they are not, and each goes by itself.
    /// Where a gap between two nets is too narrow for the mesh to follow both
    /// its edges they would be one piece: there each is asked too.
    #[must_use]
    pub fn missing(
        &self,
        plan: &Plan,
        (conductors, planes): (&[Conductor], &[(String, String)]),
        threads: usize,
    ) -> Vec<Vec<bool>> {
        let mut part = vec![NONE; plan.t.len()];
        let mut pieces = 0;
        for first in 0..plan.t.len() {
            if part[first] != NONE {
                continue;
            }
            let n = pieces as u32;
            part[first] = n;
            let mut queue = vec![first];
            while let Some(t) = queue.pop() {
                for e in plan.t2e[t].map(|e| e as usize) {
                    if plan.rim[e] {
                        continue;
                    }
                    for o in plan.e2t[e] {
                        if o != NONE && part[o as usize] == NONE {
                            part[o as usize] = n;
                            queue.push(o as usize);
                        }
                    }
                }
            }
            pieces += 1;
        }
        let every: Vec<usize> = (0..self.len()).collect();
        crate::kernel::cut::par_map_items(&every, threads, &|&l| {
            let mine: Vec<usize> = (0..conductors.len()).filter(|&k| self.of[k] == l).collect();
            let net = |t: usize| {
                let on = mine
                    .iter()
                    .find(|&&k| conductors[k].contains(plan.centre(t)));
                on.map(|&k| planes[k].1.as_str())
            };
            let own: Vec<Option<&str>> = (0..part.len()).map(net).collect();
            // per piece its area, and that with copper
            let mut area = vec![[0.0; 2]; pieces];
            for (t, net) in own.iter().enumerate() {
                let of = &mut area[part[t] as usize];
                of[0] += plan.area[t];
                of[1] += if net.is_some() { plan.area[t] } else { 0.0 };
            }
            let lacks = |(t, &n): (usize, &u32)| {
                let [all, copper] = area[n as usize];
                if copper < ALIKE * all {
                    true
                } else if copper > (1.0 - ALIKE) * all {
                    false
                } else {
                    own[t].is_none()
                }
            };
            let mut out: Vec<bool> = part.iter().enumerate().map(lacks).collect();
            // one net on the layer cannot meet another
            if mine.iter().all(|&k| planes[k].1 == planes[mine[0]].1) {
                return out;
            }
            let each: Vec<Option<&str>> = (0..out.len())
                .map(|t| if out[t] { None } else { own[t] })
                .collect();
            // the nets that meet at each corner
            let mut at: BTreeMap<u32, Vec<&str>> = BTreeMap::new();
            for (t, net) in each.iter().enumerate() {
                for v in plan.t[t] {
                    let nets = at.entry(v).or_default();
                    nets.extend(net.filter(|n| !nets.contains(n)));
                }
            }
            let strip = |t: usize| !out[t] && each[t].is_none();
            let mut seen = vec![false; out.len()];
            let mut open = Vec::new();
            for first in (0..out.len()).filter(|&t| strip(t)) {
                if std::mem::replace(&mut seen[first], true) {
                    continue;
                }
                let (mut some, mut k) = (vec![first], 0);
                let mut nets: Vec<&str> = Vec::new();
                while let Some(&t) = some.get(k) {
                    k += 1;
                    for v in plan.t[t] {
                        for n in &at[&v] {
                            if !nets.contains(n) {
                                nets.push(n);
                            }
                        }
                    }
                    for o in plan.t2e[t].into_iter().flat_map(|e| plan.e2t[e as usize]) {
                        if o != NONE && strip(o as usize) && !seen[o as usize] {
                            seen[o as usize] = true;
                            some.push(o as usize);
                        }
                    }
                }
                if nets.len() > 1 {
                    open.extend(some);
                }
            }
            open.into_iter().for_each(|t| out[t] = true);
            out
        })
    }
}
