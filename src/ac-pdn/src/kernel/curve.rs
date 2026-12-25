//! Straight segments and true circular arcs (metres), their intersections,
//! and the uniform box grid used to find candidates.

use std::f64::consts::{PI, TAU};

pub type Pt = [f64; 2];

#[must_use]
pub fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}

#[must_use]
pub fn add(a: Pt, b: Pt) -> Pt {
    [a[0] + b[0], a[1] + b[1]]
}

#[must_use]
pub fn scale(a: Pt, s: f64) -> Pt {
    [a[0] * s, a[1] * s]
}

#[must_use]
pub fn cross(a: Pt, b: Pt) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[must_use]
pub fn dot(a: Pt, b: Pt) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

#[must_use]
pub fn dist(a: Pt, b: Pt) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[must_use]
pub fn angle_of(c: Pt, p: Pt) -> f64 {
    (p[1] - c[1]).atan2(p[0] - c[0])
}

/// An axis-aligned box `[lo, hi]`.
pub type Bbox = [Pt; 2];

#[must_use]
pub fn bbox_union(a: Bbox, b: Bbox) -> Bbox {
    [
        [a[0][0].min(b[0][0]), a[0][1].min(b[0][1])],
        [a[1][0].max(b[1][0]), a[1][1].max(b[1][1])],
    ]
}

#[must_use]
pub fn bbox_overlap(a: &Bbox, b: &Bbox) -> bool {
    a[0][0] <= b[1][0] && b[0][0] <= a[1][0] && a[0][1] <= b[1][1] && b[0][1] <= a[1][1]
}

#[must_use]
pub fn bbox_grow(a: Bbox, d: f64) -> Bbox {
    [[a[0][0] - d, a[0][1] - d], [a[1][0] + d, a[1][1] + d]]
}

#[must_use]
pub fn bbox_contains(a: &Bbox, p: Pt) -> bool {
    a[0][0] <= p[0] && p[0] <= a[1][0] && a[0][1] <= p[1] && p[1] <= a[1][1]
}

/// One boundary curve. An arc runs from angle `t0` through `sweep`
/// (positive: counter-clockwise in the `x`–`y` plane); `a` and `b` are its
/// stored end points, which other curves share exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Curve {
    Line {
        a: Pt,
        b: Pt,
    },
    Arc {
        c: Pt,
        r: f64,
        t0: f64,
        sweep: f64,
        a: Pt,
        b: Pt,
    },
}

/// Angle tolerance for "on the arc", radians.
const ANGLE_TOL: f64 = 1e-12;

impl Curve {
    #[must_use]
    pub fn arc(c: Pt, r: f64, t0: f64, sweep: f64) -> Self {
        let at = |t: f64| [c[0] + r * t.cos(), c[1] + r * t.sin()];
        Self::Arc {
            c,
            r,
            t0,
            sweep,
            a: at(t0),
            b: at(t0 + sweep),
        }
    }

    #[must_use]
    pub fn start(&self) -> Pt {
        match *self {
            Self::Line { a, .. } | Self::Arc { a, .. } => a,
        }
    }

    #[must_use]
    pub fn end(&self) -> Pt {
        match *self {
            Self::Line { b, .. } | Self::Arc { b, .. } => b,
        }
    }

    /// The point at parameter `s ∈ [0, 1]` (on the true arc).
    #[must_use]
    pub fn at(&self, s: f64) -> Pt {
        match *self {
            Self::Line { a, b } => add(a, scale(sub(b, a), s)),
            Self::Arc {
                c, r, t0, sweep, ..
            } => {
                let t = t0 + s * sweep;
                [c[0] + r * t.cos(), c[1] + r * t.sin()]
            }
        }
    }

    /// The direction of travel at `s` (not normalised).
    #[must_use]
    pub fn tangent(&self, s: f64) -> Pt {
        match *self {
            Self::Line { a, b } => sub(b, a),
            Self::Arc { r, t0, sweep, .. } => {
                let t = t0 + s * sweep;
                [-r * sweep * t.sin(), r * sweep * t.cos()]
            }
        }
    }

    #[must_use]
    pub fn length(&self) -> f64 {
        match *self {
            Self::Line { a, b } => dist(a, b),
            Self::Arc { r, sweep, .. } => r * sweep.abs(),
        }
    }

    #[must_use]
    pub fn reversed(&self) -> Self {
        match *self {
            Self::Line { a, b } => Self::Line { a: b, b: a },
            Self::Arc {
                c,
                r,
                t0,
                sweep,
                a,
                b,
            } => Self::Arc {
                c,
                r,
                t0: t0 + sweep,
                sweep: -sweep,
                a: b,
                b: a,
            },
        }
    }

    /// The part between parameters `s0 < s1`, with the given end points.
    #[must_use]
    pub fn part(&self, s0: f64, s1: f64, pa: Pt, pb: Pt) -> Self {
        match *self {
            Self::Line { .. } => Self::Line { a: pa, b: pb },
            Self::Arc {
                c, r, t0, sweep, ..
            } => Self::Arc {
                c,
                r,
                t0: t0 + s0 * sweep,
                sweep: (s1 - s0) * sweep,
                a: pa,
                b: pb,
            },
        }
    }

    /// The arc's sweep split at the extreme angles `k π/2` it passes, as
    /// parameter break points in `(0, 1)` (for monotone pieces).
    #[must_use]
    pub fn quadrant_breaks(&self) -> Vec<f64> {
        let Self::Arc { t0, sweep, .. } = *self else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let (lo, hi) = if sweep > 0.0 {
            (t0, t0 + sweep)
        } else {
            (t0 + sweep, t0)
        };
        let mut k = (lo / (PI / 2.0)).floor() + 1.0;
        while k * PI / 2.0 < hi {
            let s = (k * PI / 2.0 - t0) / sweep;
            if s > 1e-15 && s < 1.0 - 1e-15 {
                out.push(s);
            }
            k += 1.0;
        }
        out.sort_by(f64::total_cmp);
        out
    }

    #[must_use]
    pub fn bbox(&self) -> Bbox {
        let (a, b) = (self.start(), self.end());
        let mut bb = [
            [a[0].min(b[0]), a[1].min(b[1])],
            [a[0].max(b[0]), a[1].max(b[1])],
        ];
        for s in self.quadrant_breaks() {
            let p = self.at(s);
            bb = bbox_union(bb, [p, p]);
        }
        bb
    }

    /// Parameter of angle `theta` on the arc, if it lies on the span
    /// (within `ANGLE_TOL`); clamped to `[0, 1]`.
    #[must_use]
    pub fn param_of_angle(&self, theta: f64) -> Option<f64> {
        let Self::Arc { t0, sweep, .. } = *self else {
            return None;
        };
        let span = sweep.abs();
        let mut ph = if sweep > 0.0 {
            (theta - t0).rem_euclid(TAU)
        } else {
            (t0 - theta).rem_euclid(TAU)
        };
        if ph > span + ANGLE_TOL {
            if ph >= TAU - ANGLE_TOL {
                ph -= TAU;
            } else {
                return None;
            }
        }
        Some((ph / span).clamp(0.0, 1.0))
    }

    /// `∮ x dy` along the curve (Green's theorem for area).
    #[must_use]
    pub fn x_dy(&self) -> f64 {
        match *self {
            Self::Line { a, b } => 0.5 * (a[0] + b[0]) * (b[1] - a[1]),
            Self::Arc {
                c, r, t0, sweep, ..
            } => {
                let t1 = t0 + sweep;
                c[0] * r * (t1.sin() - t0.sin())
                    + 0.5 * r * r * (sweep + 0.5 * ((2.0 * t1).sin() - (2.0 * t0).sin()))
            }
        }
    }
}

/// One crossing of two curves: parameters on each and the point.
#[derive(Clone, Copy, Debug)]
pub struct Crossing {
    pub s: f64,
    pub u: f64,
    pub p: Pt,
    /// From curves lying along each other (within the tolerance).
    pub along: bool,
}

fn snap_end(c: &Curve, s: f64, p: Pt, tol: f64) -> (f64, Pt) {
    if dist(p, c.start()) <= tol {
        (0.0, c.start())
    } else if dist(p, c.end()) <= tol {
        (1.0, c.end())
    } else {
        (s, p)
    }
}

/// Line–line: crossings, and for lines lying along each other (the end
/// points of one within `tol` of the other's line, whatever the angle) the
/// end points of each that fall inside the other.
fn line_line(a1: Pt, b1: Pt, a2: Pt, b2: Pt, tol: f64, out: &mut Vec<Crossing>) {
    let (d1, d2) = (sub(b1, a1), sub(b2, a2));
    let (l1, l2) = (dot(d1, d1).sqrt(), dot(d2, d2).sqrt());
    let off1 = |p: Pt| (cross(d1, sub(p, a1)) / l1).abs();
    let off2 = |p: Pt| (cross(d2, sub(p, a2)) / l2).abs();
    if (off1(a2) <= tol && off1(b2) <= tol) || (off2(a1) <= tol && off2(b1) <= tol) {
        for p in [a2, b2] {
            let s = dot(sub(p, a1), d1) / (l1 * l1);
            if s > -tol / l1 && s < 1.0 + tol / l1 && off1(p) <= tol {
                let u = dot(sub(p, a2), d2) / (l2 * l2);
                out.push(Crossing {
                    s,
                    u,
                    p,
                    along: true,
                });
            }
        }
        for p in [a1, b1] {
            let u = dot(sub(p, a2), d2) / (l2 * l2);
            if u > -tol / l2 && u < 1.0 + tol / l2 && off2(p) <= tol {
                let s = dot(sub(p, a1), d1) / (l1 * l1);
                out.push(Crossing {
                    s,
                    u,
                    p,
                    along: true,
                });
            }
        }
        return;
    }
    let den = cross(d1, d2);
    if den == 0.0 {
        return;
    }
    let w = sub(a2, a1);
    let s = cross(w, d2) / den;
    let u = cross(w, d1) / den;
    if s < -tol / l1 || s > 1.0 + tol / l1 || u < -tol / l2 || u > 1.0 + tol / l2 {
        return;
    }
    out.push(Crossing {
        s,
        u,
        p: add(a1, scale(d1, s)),
        along: false,
    });
}

/// Parameters `t` where the line `a + t d` meets the circle.
fn line_circle(a: Pt, d: Pt, c: Pt, r: f64) -> Vec<f64> {
    let f = sub(a, c);
    let (qa, qb, qc) = (dot(d, d), 2.0 * dot(f, d), dot(f, f) - r * r);
    let disc = qb * qb - 4.0 * qa * qc;
    if disc < 0.0 || qa == 0.0 {
        return Vec::new();
    }
    let sq = disc.sqrt();
    let q = -0.5 * (qb + sq.copysign(qb));
    if q == 0.0 {
        return vec![-qb / (2.0 * qa)];
    }
    vec![q / qa, qc / q]
}

fn line_arc(line: (Pt, Pt), arc: &Curve, tol: f64, out: &mut Vec<Crossing>) {
    let Curve::Arc { c, r, .. } = *arc else {
        return;
    };
    let (a, b) = line;
    let d = sub(b, a);
    let l = dot(d, d).sqrt();
    for t in line_circle(a, d, c, r) {
        if t < -tol / l || t > 1.0 + tol / l {
            continue;
        }
        let p = add(a, scale(d, t));
        if let Some(u) = arc.param_of_angle(angle_of(c, p)) {
            out.push(Crossing {
                s: t,
                u,
                p,
                along: false,
            });
        }
    }
    // End points of either lying on the other (tangent touches, joints).
    for p in [a, b, arc.start(), arc.end()] {
        if (dist(p, c) - r).abs() > tol {
            continue;
        }
        let s = dot(sub(p, a), d) / (l * l);
        if s < -tol / l || s > 1.0 + tol / l || dist(p, add(a, scale(d, s))) > tol {
            continue;
        }
        if let Some(u) = arc.param_of_angle(angle_of(c, p)) {
            out.push(Crossing {
                s,
                u,
                p,
                along: false,
            });
        }
    }
}

fn arc_arc(x: &Curve, y: &Curve, tol: f64, out: &mut Vec<Crossing>) {
    let (Curve::Arc { c: c1, r: r1, .. }, Curve::Arc { c: c2, r: r2, .. }) = (*x, *y) else {
        return;
    };
    let d = dist(c1, c2);
    if d <= tol && (r1 - r2).abs() <= tol {
        // The same circle: end points of each inside the other.
        for p in [y.start(), y.end()] {
            if let (Some(s), Some(u)) = (
                x.param_of_angle(angle_of(c1, p)),
                y.param_of_angle(angle_of(c2, p)),
            ) {
                out.push(Crossing {
                    s,
                    u,
                    p,
                    along: true,
                });
            }
        }
        for p in [x.start(), x.end()] {
            if let (Some(s), Some(u)) = (
                x.param_of_angle(angle_of(c1, p)),
                y.param_of_angle(angle_of(c2, p)),
            ) {
                out.push(Crossing {
                    s,
                    u,
                    p,
                    along: true,
                });
            }
        }
        return;
    }
    if d == 0.0 || d > r1 + r2 + tol || d < (r1 - r2).abs() - tol {
        return;
    }
    let along = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
    let h = (r1 * r1 - along * along).max(0.0).sqrt();
    let e = scale(sub(c2, c1), 1.0 / d);
    let base = add(c1, scale(e, along));
    let n = [-e[1], e[0]];
    let pts = if h <= tol {
        vec![base]
    } else {
        vec![add(base, scale(n, h)), sub(base, scale(n, h))]
    };
    for p in pts {
        if let (Some(s), Some(u)) = (
            x.param_of_angle(angle_of(c1, p)),
            y.param_of_angle(angle_of(c2, p)),
        ) {
            out.push(Crossing {
                s,
                u,
                p,
                along: false,
            });
        }
    }
}

/// Every crossing of `x` and `y`, with points snapped to shared end points
/// within `tol`.
#[must_use]
pub fn intersect(x: &Curve, y: &Curve, tol: f64) -> Vec<Crossing> {
    let mut out = Vec::new();
    match (*x, *y) {
        (Curve::Line { a: a1, b: b1 }, Curve::Line { a: a2, b: b2 }) => {
            line_line(a1, b1, a2, b2, tol, &mut out);
        }
        (Curve::Line { a, b }, Curve::Arc { .. }) => line_arc((a, b), y, tol, &mut out),
        (Curve::Arc { .. }, Curve::Line { a, b }) => {
            line_arc((a, b), x, tol, &mut out);
            for c in &mut out {
                std::mem::swap(&mut c.s, &mut c.u);
            }
        }
        (Curve::Arc { .. }, Curve::Arc { .. }) => arc_arc(x, y, tol, &mut out),
    }
    for c in &mut out {
        let (s, p) = snap_end(x, c.s, c.p, tol);
        let (u, p) = snap_end(y, c.u, p, tol);
        // A point snapped on one curve keeps that curve's parameter on the
        // other only if it is an end there too.
        let (s, _) = snap_end(x, s, p, tol);
        *c = Crossing {
            s: s.clamp(0.0, 1.0),
            u: u.clamp(0.0, 1.0),
            p,
            along: c.along,
        };
    }
    out
}

/// Uniform grid over boxes, for candidate queries. Boxes spanning many
/// cells are kept in a list checked on every query.
#[derive(Clone, Debug, Default)]
pub struct BoxGrid {
    lo: Pt,
    cell: f64,
    nx: usize,
    ny: usize,
    cells: Vec<Vec<u32>>,
    big: Vec<u32>,
    boxes: Vec<Bbox>,
}

impl BoxGrid {
    #[must_use]
    pub fn new(boxes: Vec<Bbox>) -> Self {
        if boxes.is_empty() {
            return Self::default();
        }
        let all = boxes.iter().copied().fold(boxes[0], bbox_union);
        let (w, h) = (
            (all[1][0] - all[0][0]).max(1e-300),
            (all[1][1] - all[0][1]).max(1e-300),
        );
        let target = (boxes.len() as f64).max(1.0);
        let cell = ((w * h) / target).sqrt().max(w.max(h) / 4096.0);
        let nx = ((w / cell).ceil() as usize).max(1);
        let ny = ((h / cell).ceil() as usize).max(1);
        let mut grid = Self {
            lo: all[0],
            cell,
            nx,
            ny,
            cells: vec![Vec::new(); nx * ny],
            big: Vec::new(),
            boxes,
        };
        for k in 0..grid.boxes.len() {
            let (i0, j0, i1, j1) = grid.range(&grid.boxes[k]);
            if (i1 - i0 + 1) * (j1 - j0 + 1) > 256 {
                grid.big.push(k as u32);
                continue;
            }
            for i in i0..=i1 {
                for j in j0..=j1 {
                    grid.cells[j * nx + i].push(k as u32);
                }
            }
        }
        grid
    }

    fn index(&self, v: f64, lo: f64, n: usize) -> usize {
        (((v - lo) / self.cell).floor().max(0.0) as usize).min(n - 1)
    }

    fn range(&self, b: &Bbox) -> (usize, usize, usize, usize) {
        (
            self.index(b[0][0], self.lo[0], self.nx),
            self.index(b[0][1], self.lo[1], self.ny),
            self.index(b[1][0], self.lo[0], self.nx),
            self.index(b[1][1], self.lo[1], self.ny),
        )
    }

    #[must_use]
    pub fn bbox(&self, k: usize) -> &Bbox {
        &self.boxes[k]
    }

    /// Items whose box contains `p`, in index order.
    #[must_use]
    pub fn at_point(&self, p: Pt) -> Vec<usize> {
        if self.cells.is_empty() {
            return Vec::new();
        }
        let i = self.index(p[0], self.lo[0], self.nx);
        let j = self.index(p[1], self.lo[1], self.ny);
        let mut out: Vec<usize> = self.cells[j * self.nx + i]
            .iter()
            .chain(&self.big)
            .map(|&k| k as usize)
            .filter(|&k| bbox_contains(&self.boxes[k], p))
            .collect();
        out.sort_unstable();
        out
    }

    /// Items whose box overlaps `b`, sorted and unique.
    #[must_use]
    pub fn overlapping(&self, b: &Bbox) -> Vec<usize> {
        if self.cells.is_empty() {
            return Vec::new();
        }
        let (i0, j0, i1, j1) = self.range(b);
        // Filter before sorting: most candidates miss `b`, and the big boxes
        // (never in a cell) would otherwise be sorted on every query.
        let hit = |k: &&u32| bbox_overlap(&self.boxes[**k as usize], b);
        let mut out: Vec<u32> = Vec::new();
        for j in j0..=j1 {
            for i in i0..=i1 {
                out.extend(self.cells[j * self.nx + i].iter().filter(hit));
            }
        }
        out.sort_unstable();
        out.dedup();
        let before = out.len();
        out.extend(self.big.iter().filter(hit));
        if out.len() > before {
            out.sort_unstable();
        }
        out.into_iter().map(|k| k as usize).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arc_area_and_breaks() {
        let full = Curve::arc([1.0, 2.0], 0.5, 0.3, TAU);
        assert!((full.x_dy() - PI * 0.25).abs() < 1e-14);
        assert_eq!(full.quadrant_breaks().len(), 4);
        let bb = full.bbox();
        assert!((bb[0][0] - 0.5).abs() < 1e-14 && (bb[1][1] - 2.5).abs() < 1e-14);
    }

    #[test]
    fn crossings_of_lines_and_circles() {
        let l = Curve::Line {
            a: [-2.0, 0.0],
            b: [2.0, 0.0],
        };
        let c = Curve::arc([0.0, 0.0], 1.0, -0.1, TAU);
        let x = intersect(&l, &c, 1e-12);
        assert_eq!(x.len(), 2);
        for k in &x {
            assert!((k.p[0].abs() - 1.0).abs() < 1e-15 && k.p[1].abs() < 1e-15);
        }
        let d = Curve::arc([1.5, 0.0], 1.0, 0.0, TAU);
        assert_eq!(intersect(&c, &d, 1e-12).len(), 2);
    }
}
