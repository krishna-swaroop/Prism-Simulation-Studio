//! Closed boundaries whose edges are tagged straight lines or circular arcs,
//! in board-frame nanometres (X right, Y down).
//!
//! An arc is its centre, radius and signed sweep. The sweep is measured in
//! the board frame from +X towards +Y, the same sense as
//! `atan2(y - cy, x - cx)`, so a positive sweep adds positive area to
//! [`Loop::signed_area`] exactly as a counter-clockwise turn does to
//! [`crate::poly::ring_area`]. Outer loops have positive area and holes
//! negative, as in the polygon output of [`crate::lower`].

use crate::poly::{self, Pt, Ring};
use std::f64::consts::TAU;

/// What one boundary edge is.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum EdgeKind {
    Line,
    Arc { centre: Pt, radius: f64, sweep: f64 },
}

/// One boundary edge from `from` to `to`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Edge {
    pub from: Pt,
    pub to: Pt,
    pub kind: EdgeKind,
}

/// A closed boundary: each edge starts where the previous one ends and the
/// last ends where the first starts.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Loop {
    pub edges: Vec<Edge>,
}

/// An outer loop and its holes.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CurvedPolygon {
    pub outer: Loop,
    pub holes: Vec<Loop>,
}

/// A lowered shape: the union of its pieces. Pieces may overlap (a swept
/// path is one piece per segment and one disk per round join or cap).
/// `exact` is false when some boundary is a polygon standing in for a
/// curve this vocabulary cannot carry (a cubic, an offset of a non-convex
/// shape, a non-similarity placement); those edges are lines within the
/// lowering tolerance.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CurvedShape {
    pub pieces: Vec<CurvedPolygon>,
    pub exact: bool,
}

fn cross(a: Pt, b: Pt) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}

/// The point at `angle` on the circle about `centre`.
#[must_use]
pub fn on_circle(centre: Pt, radius: f64, angle: f64) -> Pt {
    [
        centre[0] + radius * angle.cos(),
        centre[1] + radius * angle.sin(),
    ]
}

fn angle_of(centre: Pt, point: Pt) -> f64 {
    (point[1] - centre[1]).atan2(point[0] - centre[0])
}

/// The arc from `from` through `mid` to `to`: centre, radius and signed
/// sweep. `None` when the three points are collinear.
#[must_use]
pub fn three_point_arc(from: Pt, mid: Pt, to: Pt) -> Option<(Pt, f64, f64)> {
    let (centre, radius) = crate::lower::circumcircle(from, mid, to)?;
    let (a0, am, a1) = (
        angle_of(centre, from),
        angle_of(centre, mid),
        angle_of(centre, to),
    );
    let ccw = |a: f64, b: f64| (b - a).rem_euclid(TAU);
    let sweep = if ccw(a0, am) <= ccw(a0, a1) {
        ccw(a0, a1)
    } else {
        -ccw(a1, a0)
    };
    Some((centre, radius, sweep))
}

impl Edge {
    #[must_use]
    pub fn line(from: Pt, to: Pt) -> Self {
        Self {
            from,
            to,
            kind: EdgeKind::Line,
        }
    }

    /// The arc about `centre` from `from` sweeping `sweep` radians; its end
    /// point is computed.
    #[must_use]
    pub fn arc(centre: Pt, radius: f64, from: Pt, sweep: f64) -> Self {
        let to = on_circle(centre, radius, angle_of(centre, from) + sweep);
        Self {
            from,
            to,
            kind: EdgeKind::Arc {
                centre,
                radius,
                sweep,
            },
        }
    }

    /// The same edge walked the other way.
    #[must_use]
    pub fn reversed(&self) -> Self {
        let kind = match self.kind {
            EdgeKind::Line => EdgeKind::Line,
            EdgeKind::Arc {
                centre,
                radius,
                sweep,
            } => EdgeKind::Arc {
                centre,
                radius,
                sweep: -sweep,
            },
        };
        Self {
            from: self.to,
            to: self.from,
            kind,
        }
    }

    /// Twice the edge's contribution to the enclosed signed area
    /// (Green's theorem, `x dy - y dx`).
    fn double_area(&self) -> f64 {
        match self.kind {
            EdgeKind::Line => cross(self.from, self.to),
            EdgeKind::Arc {
                centre,
                radius,
                sweep,
            } => {
                let a0 = angle_of(centre, self.from);
                let a1 = a0 + sweep;
                radius * radius * sweep
                    + radius
                        * (centre[0] * (a1.sin() - a0.sin()) - centre[1] * (a1.cos() - a0.cos()))
            }
        }
    }

    /// Unit tangent at the start and at the end, in the walking direction.
    fn tangents(&self) -> (Pt, Pt) {
        match self.kind {
            EdgeKind::Line => {
                let d = sub(self.to, self.from);
                let n = d[0].hypot(d[1]).max(f64::MIN_POSITIVE);
                let t = [d[0] / n, d[1] / n];
                (t, t)
            }
            EdgeKind::Arc { centre, sweep, .. } => {
                let s = sweep.signum();
                let at = |p: Pt| {
                    let a = angle_of(centre, p);
                    [-a.sin() * s, a.cos() * s]
                };
                (at(self.from), at(self.to))
            }
        }
    }

    /// Points after `from` up to and including `to`, with chords within
    /// `tolerance` of the arc.
    fn sample(&self, tolerance: f64, out: &mut Ring) {
        match self.kind {
            EdgeKind::Line => out.push(self.to),
            EdgeKind::Arc {
                centre,
                radius,
                sweep,
            } => {
                let count = (sweep.abs() / poly::arc_step(radius, tolerance))
                    .ceil()
                    .max(1.0) as usize;
                let a0 = angle_of(centre, self.from);
                for k in 1..count {
                    out.push(on_circle(
                        centre,
                        radius,
                        a0 + sweep * k as f64 / count as f64,
                    ));
                }
                out.push(self.to);
            }
        }
    }
}

impl Loop {
    /// A loop of straight edges through the ring's points.
    #[must_use]
    pub fn from_ring(ring: &[Pt]) -> Self {
        let edges = (0..ring.len())
            .map(|i| Edge::line(ring[i], ring[(i + 1) % ring.len()]))
            .filter(|e| e.from != e.to)
            .collect();
        Self { edges }
    }

    /// A full circle as four quarter arcs, positive.
    #[must_use]
    pub fn circle(centre: Pt, radius: f64) -> Self {
        let quarter = std::f64::consts::FRAC_PI_2;
        let edges = (0..4)
            .map(|k| {
                Edge::arc(
                    centre,
                    radius,
                    on_circle(centre, radius, quarter * f64::from(k)),
                    quarter,
                )
            })
            .collect();
        Self { edges }
    }

    /// Exact signed area enclosed.
    #[must_use]
    pub fn signed_area(&self) -> f64 {
        self.edges.iter().map(Edge::double_area).sum::<f64>() / 2.0
    }

    /// The loop walked the other way.
    #[must_use]
    pub fn reversed(&self) -> Self {
        Self {
            edges: self.edges.iter().rev().map(Edge::reversed).collect(),
        }
    }

    /// The loop with its area's sign as wanted (`true` for positive).
    #[must_use]
    pub fn oriented(self, positive: bool) -> Self {
        if (self.signed_area() > 0.0) == positive {
            self
        } else {
            self.reversed()
        }
    }

    /// The loop as a polygon ring with chords within `tolerance`.
    #[must_use]
    pub fn sample(&self, tolerance: f64) -> Ring {
        let mut ring = Ring::new();
        for edge in &self.edges {
            edge.sample(tolerance, &mut ring);
        }
        ring
    }

    /// True when every turn, at vertices and along arcs, is to the left
    /// (the loop must be positive).
    fn convex(&self) -> bool {
        let n = self.edges.len();
        self.edges.iter().enumerate().all(|(i, edge)| {
            let straight_or_left = match edge.kind {
                EdgeKind::Line => true,
                EdgeKind::Arc { sweep, .. } => sweep > 0.0,
            };
            let (_, out) = edge.tangents();
            let (next, _) = self.edges[(i + 1) % n].tangents();
            straight_or_left && cross(out, next) >= -1e-12
        })
    }

    /// The exact outward offset by `distance` (the Minkowski sum with a
    /// disk) of a positive convex loop: lines move out along their normal,
    /// arcs grow, and each corner becomes an arc about it. `None` when the
    /// loop is not convex or `distance` is not positive.
    #[must_use]
    pub fn offset_convex(&self, distance: f64) -> Option<Self> {
        if distance <= 0.0 || self.edges.is_empty() || !self.convex() {
            return None;
        }
        let normal = |t: Pt| [t[1], -t[0]];
        let shift = |p: Pt, n: Pt| [p[0] + n[0] * distance, p[1] + n[1] * distance];
        let n = self.edges.len();
        let mut edges = Vec::with_capacity(2 * n);
        for (i, edge) in self.edges.iter().enumerate() {
            let (t0, t1) = edge.tangents();
            let (n0, n1) = (normal(t0), normal(t1));
            let moved = match edge.kind {
                EdgeKind::Line => Edge::line(shift(edge.from, n0), shift(edge.to, n1)),
                EdgeKind::Arc {
                    centre,
                    radius,
                    sweep,
                } => Edge::arc(centre, radius + distance, shift(edge.from, n0), sweep),
            };
            edges.push(moved);
            let (t_next, _) = self.edges[(i + 1) % n].tangents();
            let turn = cross(t1, t_next).atan2(t1[0] * t_next[0] + t1[1] * t_next[1]);
            if turn > 1e-12 {
                edges.push(Edge::arc(edge.to, distance, shift(edge.to, n1), turn));
            }
        }
        Some(Self { edges })
    }
}

impl CurvedPolygon {
    /// Every loop, outer first.
    pub fn loops(&self) -> impl Iterator<Item = &Loop> {
        std::iter::once(&self.outer).chain(&self.holes)
    }
}

impl CurvedShape {
    /// Straight-edged pieces from a polygon region.
    #[must_use]
    pub fn from_region(region: &poly::Region, exact: bool) -> Self {
        let pieces = region
            .iter()
            .filter_map(|polygon| {
                let (outer, holes) = polygon.split_first()?;
                Some(CurvedPolygon {
                    outer: Loop::from_ring(outer).oriented(true),
                    holes: holes
                        .iter()
                        .map(|h| Loop::from_ring(h).oriented(false))
                        .collect(),
                })
            })
            .collect();
        Self { pieces, exact }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn arcs(ring: &Loop) -> usize {
        let is_arc = |e: &&Edge| matches!(e.kind, EdgeKind::Arc { .. });
        ring.edges.iter().filter(is_arc).count()
    }

    #[test]
    fn a_circle_has_the_exact_area_and_four_arcs() {
        let circle = Loop::circle([3.0, -7.0], 10.0);
        assert!((circle.signed_area() - PI * 100.0).abs() < 1e-9);
        assert_eq!(arcs(&circle), 4);
        assert!((circle.reversed().signed_area() + PI * 100.0).abs() < 1e-9);
        let last = circle.edges[3].to;
        assert!((last[0] - circle.edges[0].from[0]).abs() < 1e-9);
    }

    #[test]
    fn three_point_arcs_take_the_side_of_the_mid_point() {
        let (centre, radius, sweep) =
            three_point_arc([1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]).unwrap_or_default();
        assert!(centre[0].abs() < 1e-12 && centre[1].abs() < 1e-12);
        assert!((radius - 1.0).abs() < 1e-12);
        assert!((sweep + PI).abs() < 1e-12, "{sweep}");
        assert!(three_point_arc([0.0, 0.0], [1.0, 1.0], [2.0, 2.0]).is_none());
    }

    #[test]
    fn the_offset_of_a_square_is_the_minkowski_sum() {
        let square = Loop::from_ring(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]);
        let grown = square.offset_convex(2.0).unwrap_or_default();
        let exact = 100.0 + 40.0 * 2.0 + PI * 4.0;
        assert!((grown.signed_area() - exact).abs() < 1e-9);
        assert_eq!(arcs(&grown), 4);
        let circle = Loop::circle([0.0, 0.0], 5.0)
            .offset_convex(1.0)
            .unwrap_or_default();
        assert!((circle.signed_area() - PI * 36.0).abs() < 1e-9);
        assert_eq!(arcs(&circle), 4, "tangent joins add no corner arcs");
    }

    #[test]
    fn a_notched_loop_is_not_offset() {
        let notched = Loop::from_ring(&[
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [5.0, 5.0],
            [0.0, 10.0],
        ]);
        assert!(notched.offset_convex(1.0).is_none());
        assert!(Loop::circle([0.0, 0.0], 1.0).offset_convex(-0.5).is_none());
    }

    #[test]
    fn sampling_stays_within_the_tolerance() {
        let circle = Loop::circle([0.0, 0.0], 1_000.0);
        let ring = circle.sample(1.0);
        let area = poly::ring_area(&ring);
        let exact = PI * 1e6;
        assert!(area < exact && exact - area < TAU * 1_000.0 * 1.0);
    }
}
