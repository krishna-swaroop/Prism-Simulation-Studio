//! Arc-preserving lowering: an analytic materialization shape, placed by
//! its affine, as boundaries of tagged line and arc edges ([`crate::curve`]).
//! It sits beside the polygon output of [`crate::lower`], which `dc-grid`
//! keeps using; nothing here changes that output.
//!
//! Circles, rounded corners, capsule ends, arc tracks and the arc segments
//! of planar regions stay arcs with their exact centre and radius. Cubic
//! segments, offsets of non-convex shapes and placements that are not rigid
//! motions fall back to straight edges within the tolerance, and the result
//! says so (`exact: false`).

use crate::curve::{CurvedPolygon, CurvedShape, Edge, EdgeKind, Loop, three_point_arc};
use crate::lower::{self, LowerError, apply, flatten_cubic, pt};
use crate::poly::{self, Pt};
use prism_geometry::model::{
    Affine2D, ChamferedRect2d, Contour, PathCap, PathJoin, PathSegment, RectCorner, Shape2d,
    SweptPath2d,
};
use std::f64::consts::FRAC_PI_2;

/// Builds a loop edge by edge from a start point.
struct Builder {
    start: Pt,
    at: Pt,
    edges: Vec<Edge>,
}

impl Builder {
    fn new(start: Pt) -> Self {
        Self {
            start,
            at: start,
            edges: Vec::new(),
        }
    }

    fn line_to(&mut self, to: Pt) {
        if to != self.at {
            self.edges.push(Edge::line(self.at, to));
            self.at = to;
        }
    }

    /// An arc from the current point to `to` about `centre`.
    fn arc_to(&mut self, to: Pt, centre: Pt, radius: f64, sweep: f64) {
        self.edges.push(Edge {
            from: self.at,
            to,
            kind: EdgeKind::Arc {
                centre,
                radius,
                sweep,
            },
        });
        self.at = to;
    }

    /// The three-point arc through `mid` to `to`; a line when collinear.
    fn arc_through(&mut self, mid: Pt, to: Pt) {
        match three_point_arc(self.at, mid, to) {
            Some((centre, radius, sweep)) => self.arc_to(to, centre, radius, sweep),
            None => self.line_to(to),
        }
    }

    fn finish(mut self) -> Loop {
        let start = self.start;
        self.line_to(start);
        Loop { edges: self.edges }
    }
}

/// A rigid placement: rotation, optional mirror, translation.
struct Rigid<'a> {
    affine: &'a Affine2D,
    mirrored: bool,
}

impl<'a> Rigid<'a> {
    /// `None` unless the affine's linear part is orthonormal.
    fn of(affine: &'a Affine2D) -> Option<Self> {
        let (a, b, c, d) = (affine.m11, affine.m12, affine.m21, affine.m22);
        let unit = |x: f64, y: f64| ((x * x + y * y) - 1.0).abs() < 1e-9;
        let orthogonal = (a * b + c * d).abs() < 1e-9;
        (unit(a, c) && unit(b, d) && orthogonal).then_some(Self {
            affine,
            mirrored: a * d - b * c < 0.0,
        })
    }

    fn edge(&self, edge: &Edge) -> Edge {
        let kind = match edge.kind {
            EdgeKind::Line => EdgeKind::Line,
            EdgeKind::Arc {
                centre,
                radius,
                sweep,
            } => EdgeKind::Arc {
                centre: apply(self.affine, centre),
                radius,
                sweep: if self.mirrored { -sweep } else { sweep },
            },
        };
        Edge {
            from: apply(self.affine, edge.from),
            to: apply(self.affine, edge.to),
            kind,
        }
    }

    fn polygon(&self, polygon: &CurvedPolygon) -> CurvedPolygon {
        let place = |l: &Loop| Loop {
            edges: l.edges.iter().map(|e| self.edge(e)).collect(),
        };
        CurvedPolygon {
            outer: place(&polygon.outer).oriented(true),
            holes: polygon
                .holes
                .iter()
                .map(|h| place(h).oriented(false))
                .collect(),
        }
    }
}

fn single(outer: Loop) -> CurvedPolygon {
    CurvedPolygon {
        outer: outer.oriented(true),
        holes: Vec::new(),
    }
}

/// Treatment of one corner of a box.
#[derive(Clone, Copy)]
enum Corner {
    Sharp,
    Round(f64),
    Chamfer(f64),
}

fn corner_for(size: f64, chamfered: bool) -> Corner {
    match (size > 0.0, chamfered) {
        (false, _) => Corner::Sharp,
        (true, true) => Corner::Chamfer(size),
        (true, false) => Corner::Round(size),
    }
}

/// A `w` x `h` box about `centre` with corners top-left, top-right,
/// bottom-right, bottom-left (Y down), as [`crate::lower`] draws it.
fn rounded_box(centre: Pt, w: f64, h: f64, corners: [Corner; 4]) -> Loop {
    let (hx, hy) = (w / 2.0, h / 2.0);
    let layout: [(Pt, Pt, Pt); 4] = [
        ([-hx, -hy], [0.0, 1.0], [1.0, 0.0]),
        ([hx, -hy], [-1.0, 0.0], [0.0, 1.0]),
        ([hx, hy], [0.0, -1.0], [-1.0, 0.0]),
        ([-hx, hy], [1.0, 0.0], [0.0, -1.0]),
    ];
    let at = |p: Pt, d: Pt, s: f64| [centre[0] + p[0] + d[0] * s, centre[1] + p[1] + d[1] * s];
    let entry = |(corner, incoming, _): (Pt, Pt, Pt), treatment: Corner| match treatment {
        Corner::Sharp => at(corner, incoming, 0.0),
        Corner::Round(s) | Corner::Chamfer(s) => at(corner, incoming, s),
    };
    let mut builder = Builder::new(entry(layout[0], corners[0]));
    for ((corner, incoming, outgoing), treatment) in layout.into_iter().zip(corners) {
        builder.line_to(entry((corner, incoming, outgoing), treatment));
        match treatment {
            Corner::Sharp => {}
            Corner::Chamfer(s) => builder.line_to(at(corner, outgoing, s)),
            Corner::Round(r) => {
                let centre_of_arc = at(
                    corner,
                    [incoming[0] + outgoing[0], incoming[1] + outgoing[1]],
                    r,
                );
                builder.arc_to(at(corner, outgoing, r), centre_of_arc, r, FRAC_PI_2);
            }
        }
    }
    builder.finish()
}

fn chamfered(rect: &ChamferedRect2d) -> Loop {
    let order = [
        RectCorner::TopLeft,
        RectCorner::TopRight,
        RectCorner::BottomRight,
        RectCorner::BottomLeft,
    ];
    let (radius, chamfer) = (rect.radius_nm.0 as f64, rect.chamfer_nm.0 as f64);
    let corners = order.map(|corner| {
        if rect.chamfered_corners.contains(&corner) {
            corner_for(chamfer, true)
        } else {
            corner_for(radius, false)
        }
    });
    rounded_box(
        pt(&rect.center_nm),
        rect.width_nm.0 as f64,
        rect.height_nm.0 as f64,
        corners,
    )
}

/// The stadium of radius `r` around the segment `a`-`b`; a circle when
/// they coincide.
fn capsule(a: Pt, b: Pt, r: f64) -> Loop {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let length = dx.hypot(dy);
    if length == 0.0 {
        return Loop::circle(a, r);
    }
    let (d, n) = ([dx / length, dy / length], [-dy / length, dx / length]);
    let off = |p: Pt, v: Pt, s: f64| [p[0] + v[0] * s, p[1] + v[1] * s];
    let mut builder = Builder::new(off(a, n, r));
    builder.line_to(off(b, n, r));
    builder.arc_through(off(b, d, r), off(b, n, -r));
    builder.line_to(off(a, n, -r));
    builder.arc_through(off(a, d, -r), off(a, n, r));
    builder.finish()
}

/// A contour as a loop; `exact` is cleared when a cubic is flattened.
fn contour(contour: &Contour, tolerance: f64, exact: &mut bool) -> Loop {
    let mut builder = Builder::new(pt(&contour.start_nm));
    for segment in &contour.segments {
        match segment {
            PathSegment::LineSegment(line) => builder.line_to(pt(&line.end_nm)),
            PathSegment::ArcSegment(arc) => builder.arc_through(pt(&arc.mid_nm), pt(&arc.end_nm)),
            PathSegment::CubicSegment(cubic) => {
                *exact = false;
                for point in flatten_cubic(builder.at, cubic, tolerance) {
                    builder.line_to(point);
                }
            }
        }
    }
    builder.finish()
}

/// The band of half-width `h` along the line `a`-`b`, flat-ended.
fn band(a: Pt, b: Pt, h: f64) -> Option<Loop> {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let length = dx.hypot(dy);
    if length == 0.0 {
        return None;
    }
    let n = [-dy / length * h, dx / length * h];
    let ring = [
        [a[0] + n[0], a[1] + n[1]],
        [b[0] + n[0], b[1] + n[1]],
        [b[0] - n[0], b[1] - n[1]],
        [a[0] - n[0], a[1] - n[1]],
    ];
    Some(Loop::from_ring(&ring))
}

/// The annular sector of half-width `h` along an arc, flat-ended; `None`
/// when the inner radius vanishes.
fn sector(from: Pt, centre: Pt, radius: f64, sweep: f64, h: f64) -> Option<Loop> {
    if radius <= h {
        return None;
    }
    let a0 = (from[1] - centre[1]).atan2(from[0] - centre[0]);
    let at = |r: f64, a: f64| crate::curve::on_circle(centre, r, a);
    let mut builder = Builder::new(at(radius + h, a0));
    builder.arc_to(at(radius + h, a0 + sweep), centre, radius + h, sweep);
    builder.line_to(at(radius - h, a0 + sweep));
    builder.arc_to(at(radius - h, a0), centre, radius - h, -sweep);
    Some(builder.finish())
}

/// The pieces of one swept-path segment starting at `from`, and its end.
/// `None` when the segment has no exact piece.
fn swept_segment(from: Pt, segment: &PathSegment, h: f64) -> Option<(Option<Loop>, Pt)> {
    match segment {
        PathSegment::LineSegment(line) => {
            let to = pt(&line.end_nm);
            Some((band(from, to, h), to))
        }
        PathSegment::ArcSegment(arc) => {
            let (mid, to) = (pt(&arc.mid_nm), pt(&arc.end_nm));
            match three_point_arc(from, mid, to) {
                Some((centre, radius, sweep)) => {
                    Some((Some(sector(from, centre, radius, sweep, h)?), to))
                }
                None => Some((band(from, to, h), to)),
            }
        }
        PathSegment::CubicSegment(_) => None,
    }
}

/// A swept path as one flat piece per segment plus a disk at every round
/// join and round cap: their union is exactly the swept shape. `None`
/// when that cannot be exact (cubics, mitred joins between segments, an
/// arc tighter than the half-width).
fn swept(path: &SweptPath2d) -> Option<Vec<CurvedPolygon>> {
    let h = path.width_nm.0 as f64 / 2.0;
    let start = pt(&path.start_nm);
    let round_cap = path.cap == PathCap::Round;
    if path.segments.len() > 1 && path.join == PathJoin::Miter {
        return None;
    }
    let mut pieces = Vec::new();
    let mut vertices = vec![start];
    let mut at = start;
    for segment in &path.segments {
        let (piece, to) = swept_segment(at, segment, h)?;
        pieces.extend(piece.map(single));
        vertices.push(to);
        at = to;
    }
    let last = vertices.len() - 1;
    for (position, vertex) in vertices.into_iter().enumerate() {
        let end = position == 0 || position == last;
        if (end && round_cap) || (!end && path.join == PathJoin::Round) {
            pieces.push(single(Loop::circle(vertex, h)));
        }
    }
    Some(pieces)
}

/// The shape in its local frame; `None` when it has no exact form here.
fn local(shape: &Shape2d, tolerance: f64, exact: &mut bool) -> Option<Vec<CurvedPolygon>> {
    let one = |outer: Loop| Some(vec![single(outer)]);
    match shape {
        Shape2d::Disk2d(disk) => one(Loop::circle(pt(&disk.center_nm), disk.radius_nm.0 as f64)),
        Shape2d::Annulus2d(annulus) => {
            let centre = pt(&annulus.center_nm);
            Some(vec![CurvedPolygon {
                outer: Loop::circle(centre, annulus.outer_radius_nm.0 as f64),
                holes: vec![Loop::circle(centre, annulus.inner_radius_nm.0 as f64).oriented(false)],
            }])
        }
        Shape2d::Rect2d(rect) => one(rounded_box(
            pt(&rect.center_nm),
            rect.width_nm.0 as f64,
            rect.height_nm.0 as f64,
            [Corner::Sharp; 4],
        )),
        Shape2d::RoundedRect2d(rect) => one(rounded_box(
            pt(&rect.center_nm),
            rect.width_nm.0 as f64,
            rect.height_nm.0 as f64,
            [corner_for(rect.radius_nm.0 as f64, false); 4],
        )),
        Shape2d::ChamferedRect2d(rect) => one(chamfered(rect)),
        Shape2d::Trapezoid2d(shape) => one(Loop::from_ring(&lower::trapezoid(shape))),
        Shape2d::Capsule2d(c) => one(capsule(
            pt(&c.start_nm),
            pt(&c.end_nm),
            c.radius_nm.0 as f64,
        )),
        Shape2d::SweptPath2d(path) => swept(path),
        Shape2d::PlanarRegion2d(region) => Some(vec![CurvedPolygon {
            outer: contour(&region.outer, tolerance, exact).oriented(true),
            holes: region
                .holes
                .iter()
                .map(|h| contour(h, tolerance, exact).oriented(false))
                .collect(),
        }]),
    }
}

/// The polygon lowering, offset, as straight edges.
fn fallback(
    shape: &Shape2d,
    affine: &Affine2D,
    offset_nm: Option<i32>,
    tolerance: f64,
) -> Result<CurvedShape, LowerError> {
    let mut region = lower::lower(shape, affine, tolerance)?;
    if let Some(offset) = offset_nm {
        region = poly::offset(&region, f64::from(offset), tolerance)?;
    }
    Ok(CurvedShape::from_region(&region, false))
}

/// The exact outward offset of a single hole-free convex piece.
fn offset_pieces(pieces: Vec<CurvedPolygon>, offset_nm: Option<i32>) -> Option<Vec<CurvedPolygon>> {
    let Some(offset) = offset_nm else {
        return Some(pieces);
    };
    match pieces.as_slice() {
        [piece] if piece.holes.is_empty() => piece
            .outer
            .offset_convex(f64::from(offset))
            .map(|outer| vec![single(outer)]),
        _ => None,
    }
}

/// `shape` placed by `affine`, grown by `offset_nm` when given (the
/// Minkowski sum with a disk, or the erosion when negative), with arcs
/// kept as arcs. Curves that must be flattened deviate by at most
/// `tolerance` nanometres.
pub fn lower_curved(
    shape: &Shape2d,
    affine: &Affine2D,
    offset_nm: Option<i32>,
    tolerance: f64,
) -> Result<CurvedShape, LowerError> {
    let Some(rigid) = Rigid::of(affine) else {
        return fallback(shape, affine, offset_nm, tolerance);
    };
    let mut exact = true;
    let Some(pieces) =
        local(shape, tolerance, &mut exact).and_then(|pieces| offset_pieces(pieces, offset_nm))
    else {
        return fallback(shape, affine, offset_nm, tolerance);
    };
    Ok(CurvedShape {
        pieces: pieces.iter().map(|p| rigid.polygon(p)).collect(),
        exact,
    })
}
