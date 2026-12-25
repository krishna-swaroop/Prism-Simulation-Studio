//! Noding at the coincidence tolerance, before the region's boundary is
//! extracted: end points of all curves of all conductors closer than `tol`
//! become one point, a point within `tol` of another curve's interior is
//! inserted into it, and circles within `tol` of each other become one
//! circle. Afterwards curves that lay along each other are made of
//! identical pieces, so membership tests and boundary classification see
//! one geometry. `tol` is `1e-10` of the region's size (20 pm on a 0.2 m
//! board): it merges what floating point made different, not features.

use crate::kernel::curve::{BoxGrid, Curve, Pt, angle_of, bbox_grow, dist, dot, sub};
use crate::kernel::shape::{Conductor, Shape, Solid};
use std::collections::BTreeMap;
use std::f64::consts::TAU;

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct NodeStats {
    pub points: usize,
    pub merged_points: usize,
    pub inserted: usize,
    pub merged_circles: usize,
}

struct Points {
    tol: f64,
    cells: BTreeMap<(i64, i64), Vec<usize>>,
    pts: Vec<Pt>,
    merged: usize,
}

impl Points {
    fn key(&self, p: Pt) -> (i64, i64) {
        let q = 4.0 * self.tol;
        ((p[0] / q).floor() as i64, (p[1] / q).floor() as i64)
    }

    fn rep(&mut self, p: Pt) -> Pt {
        let (kx, ky) = self.key(p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(list) = self.cells.get(&(kx + dx, ky + dy))
                    && let Some(&k) = list.iter().find(|&&k| dist(self.pts[k], p) <= self.tol)
                {
                    if self.pts[k] != p {
                        self.merged += 1;
                    }
                    return self.pts[k];
                }
            }
        }
        self.cells.entry((kx, ky)).or_default().push(self.pts.len());
        self.pts.push(p);
        p
    }
}

fn with_ends(c: &Curve, a: Pt, b: Pt, circle: (Pt, f64)) -> Curve {
    match *c {
        Curve::Line { .. } => Curve::Line { a, b },
        Curve::Arc { sweep, .. } => {
            let (o, r) = circle;
            let t0 = angle_of(o, a);
            let full = a == b && sweep.abs() > std::f64::consts::PI;
            let sw = if full {
                TAU.copysign(sweep)
            } else {
                let d = angle_of(o, b) - t0;
                if sweep > 0.0 {
                    d.rem_euclid(TAU)
                } else {
                    -(-d).rem_euclid(TAU)
                }
            };
            Curve::Arc {
                c: o,
                r,
                t0,
                sweep: sw,
                a,
                b,
            }
        }
    }
}

/// Parameter of `v` on `c` if it lies within `tol` of its interior.
fn on_interior(c: &Curve, v: Pt, tol: f64) -> Option<f64> {
    if dist(v, c.start()) <= tol || dist(v, c.end()) <= tol {
        return None;
    }
    match *c {
        Curve::Line { a, b } => {
            let d = sub(b, a);
            let l2 = dot(d, d);
            let s = dot(sub(v, a), d) / l2;
            let foot = [a[0] + s * d[0], a[1] + s * d[1]];
            (s > 0.0 && s < 1.0 && dist(foot, v) <= tol).then_some(s)
        }
        Curve::Arc { c: o, r, .. } => {
            if (dist(v, o) - r).abs() > tol {
                return None;
            }
            c.param_of_angle(angle_of(o, v))
                .filter(|&s| s > 0.0 && s < 1.0)
        }
    }
}

/// Nodes the conductors' curves (module documentation).
#[must_use]
pub fn node(conductors: Vec<Conductor>, tol: f64) -> (Vec<Conductor>, NodeStats) {
    let mut stats = NodeStats::default();
    let mut points = Points {
        tol,
        cells: BTreeMap::new(),
        pts: Vec::new(),
        merged: 0,
    };
    // Circles: centre and radius within tol are one circle.
    let mut circles: BTreeMap<(i64, i64), Vec<(Pt, f64)>> = BTreeMap::new();
    let q = 4.0 * tol;
    let mut circle_of = |o: Pt, r: f64, merged: &mut usize| -> (Pt, f64) {
        let (kx, ky) = ((o[0] / q).floor() as i64, (o[1] / q).floor() as i64);
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(list) = circles.get(&(kx + dx, ky + dy))
                    && let Some(&(c, s)) = list
                        .iter()
                        .find(|(c, s)| dist(*c, o) <= tol && (s - r).abs() <= tol)
                {
                    if (c, s) != (o, r) {
                        *merged += 1;
                    }
                    return (c, s);
                }
            }
        }
        circles.entry((kx, ky)).or_default().push((o, r));
        (o, r)
    };
    // Pass 1: end points and circles.
    let mut snapped: Vec<Vec<Vec<Vec<(Curve, (Pt, f64))>>>> = Vec::with_capacity(conductors.len());
    for cond in &conductors {
        let mut solids = Vec::with_capacity(cond.solids.len());
        for s in &cond.solids {
            let mut loops = Vec::with_capacity(s.shape.loops.len());
            for lp in &s.shape.loops {
                let mut out = Vec::with_capacity(lp.len());
                for c in lp {
                    let (a, b) = (points.rep(c.start()), points.rep(c.end()));
                    let circle = match *c {
                        Curve::Arc { c: o, r, .. } => circle_of(o, r, &mut stats.merged_circles),
                        Curve::Line { .. } => ([0.0; 2], 0.0),
                    };
                    if a == b && matches!(c, Curve::Line { .. }) {
                        continue;
                    }
                    out.push((with_ends(c, a, b, circle), circle));
                }
                loops.push(out);
            }
            solids.push(loops);
        }
        snapped.push(solids);
    }
    stats.points = points.pts.len();
    stats.merged_points = points.merged;
    // Pass 2: points on the interior of other curves are inserted.
    let flat: Vec<&Curve> = snapped
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .map(|(c, _)| c)
        .collect();
    let grid = BoxGrid::new(flat.iter().map(|c| bbox_grow(c.bbox(), tol)).collect());
    let mut inserts: Vec<Vec<(f64, Pt)>> = vec![Vec::new(); flat.len()];
    for &v in &points.pts {
        for k in grid.at_point(v) {
            if let Some(s) = on_interior(flat[k], v, tol) {
                inserts[k].push((s, v));
            }
        }
    }
    let mut k = 0;
    let mut out = Vec::with_capacity(conductors.len());
    for (cond, solids) in conductors.into_iter().zip(snapped) {
        let mut new_solids = Vec::with_capacity(solids.len());
        for (s, loops) in cond.solids.into_iter().zip(solids) {
            let mut new_loops = Vec::with_capacity(loops.len());
            for lp in loops {
                let mut curves = Vec::with_capacity(lp.len());
                for (c, circle) in lp {
                    let mut ins = std::mem::take(&mut inserts[k]);
                    k += 1;
                    ins.sort_by(|x, y| x.0.total_cmp(&y.0));
                    ins.dedup_by(|x, y| x.1 == y.1);
                    stats.inserted += ins.len();
                    let mut prev = c.start();
                    for (_, v) in ins {
                        curves.push(with_ends(&c, prev, v, circle));
                        prev = v;
                    }
                    curves.push(with_ends(&c, prev, c.end(), circle));
                }
                new_loops.push(curves);
            }
            new_solids.push(Solid {
                shape: Shape::new(new_loops),
                role: s.role,
                group: s.group,
            });
        }
        out.push(Conductor::new(new_solids));
    }
    (out, stats)
}
