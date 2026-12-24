//! Lowers analytic materialization shapes to polygons in board-frame
//! nanometres, at a chord tolerance. Curves are sampled with inscribed
//! chords, so the polygon never leaves the true shape by more than the
//! tolerance.

use crate::poly::{self, Cap, Join, Polygon, Pt, Region, Ring};
use prism_geometry::model::{
    Affine2D, ArcSegment, ChamferedRect2d, Contour, CubicSegment, PathCap, PathJoin, PathSegment,
    RectCorner, Shape2d, SweptPath2d, Trapezoid2d,
};
use std::f64::consts::TAU;

/// A shape this engine cannot lower faithfully.
#[derive(Debug, thiserror::Error)]
pub enum LowerError {
    #[error(transparent)]
    Poly(#[from] poly::PolyError),
}

pub(crate) fn pt(point: &prism_geometry::model::NmPoint) -> Pt {
    [f64::from(point.0[0].0), f64::from(point.0[1].0)]
}

pub(crate) fn apply(affine: &Affine2D, point: Pt) -> Pt {
    [
        affine.m11 * point[0] + affine.m12 * point[1] + f64::from(affine.tx_nm.0),
        affine.m21 * point[0] + affine.m22 * point[1] + f64::from(affine.ty_nm.0),
    ]
}

/// Points of a full circle, counter-clockwise in a Y-up sense.
fn circle(centre: Pt, radius: f64, tolerance: f64) -> Ring {
    let count = (TAU / poly::arc_step(radius, tolerance)).ceil().max(8.0) as usize;
    (0..count)
        .map(|k| {
            let angle = TAU * k as f64 / count as f64;
            [
                centre[0] + radius * angle.cos(),
                centre[1] + radius * angle.sin(),
            ]
        })
        .collect()
}

/// Points along an arc from `start` angle sweeping `sweep` radians,
/// excluding the start point and including the end.
fn arc_points(centre: Pt, radius: f64, start: f64, sweep: f64, tolerance: f64) -> Vec<Pt> {
    let count = (sweep.abs() / poly::arc_step(radius, tolerance))
        .ceil()
        .max(1.0) as usize;
    (1..=count)
        .map(|k| {
            let angle = start + sweep * k as f64 / count as f64;
            [
                centre[0] + radius * angle.cos(),
                centre[1] + radius * angle.sin(),
            ]
        })
        .collect()
}

/// A corner for [`rounded_box`]: its rounding or chamfer.
#[derive(Clone, Copy)]
enum Corner {
    Sharp,
    Round(f64),
    Chamfer(f64),
}

/// A centred `w` x `h` box with the four corners treated as given, in the
/// order top-left, top-right, bottom-right, bottom-left (Y down).
fn rounded_box(w: f64, h: f64, corners: [Corner; 4], tolerance: f64) -> Ring {
    let (hx, hy) = (w / 2.0, h / 2.0);
    // Corner point, then unit directions from the corner back along the
    // incoming edge and forward along the outgoing edge.
    let layout: [(Pt, Pt, Pt); 4] = [
        ([-hx, -hy], [0.0, 1.0], [1.0, 0.0]),
        ([hx, -hy], [-1.0, 0.0], [0.0, 1.0]),
        ([hx, hy], [0.0, -1.0], [-1.0, 0.0]),
        ([-hx, hy], [1.0, 0.0], [0.0, -1.0]),
    ];
    let mut ring = Vec::new();
    for ((corner, incoming, outgoing), treatment) in layout.into_iter().zip(corners) {
        match treatment {
            Corner::Sharp => ring.push(corner),
            Corner::Chamfer(size) => {
                ring.push([
                    corner[0] + incoming[0] * size,
                    corner[1] + incoming[1] * size,
                ]);
                ring.push([
                    corner[0] + outgoing[0] * size,
                    corner[1] + outgoing[1] * size,
                ]);
            }
            Corner::Round(radius) => {
                let centre = [
                    corner[0] + (incoming[0] + outgoing[0]) * radius,
                    corner[1] + (incoming[1] + outgoing[1]) * radius,
                ];
                let from = [
                    corner[0] + incoming[0] * radius,
                    corner[1] + incoming[1] * radius,
                ];
                let start = (from[1] - centre[1]).atan2(from[0] - centre[0]);
                ring.push(from);
                ring.extend(arc_points(
                    centre,
                    radius,
                    start,
                    std::f64::consts::FRAC_PI_2,
                    tolerance,
                ));
            }
        }
    }
    ring
}

fn corner_for(treatment: f64, chamfered: bool) -> Corner {
    if treatment <= 0.0 {
        Corner::Sharp
    } else if chamfered {
        Corner::Chamfer(treatment)
    } else {
        Corner::Round(treatment)
    }
}

fn chamfered_rect(rect: &ChamferedRect2d, tolerance: f64) -> Ring {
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
    let mut ring = rounded_box(
        rect.width_nm.0 as f64,
        rect.height_nm.0 as f64,
        corners,
        tolerance,
    );
    let centre = pt(&rect.center_nm);
    shift(&mut ring, centre);
    ring
}

/// KiCad's trapezoid: the half deltas move opposite corners in and out.
pub(crate) fn trapezoid(shape: &Trapezoid2d) -> Ring {
    let (hx, hy) = (
        shape.width_nm.0 as f64 / 2.0,
        shape.height_nm.0 as f64 / 2.0,
    );
    let (ddx, ddy) = (
        f64::from(shape.delta_x_nm.0) / 2.0,
        f64::from(shape.delta_y_nm.0) / 2.0,
    );
    let mut ring = vec![
        [-hx - ddy, hy + ddx],
        [hx + ddy, hy - ddx],
        [hx - ddy, -hy + ddx],
        [-hx + ddy, -hy - ddx],
    ];
    shift(&mut ring, pt(&shape.center_nm));
    ring
}

fn shift(ring: &mut [Pt], by: Pt) {
    for point in ring {
        point[0] += by[0];
        point[1] += by[1];
    }
}

/// Circle through three points; `None` when they are collinear.
pub(crate) fn circumcircle(a: Pt, b: Pt, c: Pt) -> Option<(Pt, f64)> {
    let d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    if d.abs() < 1e-9 {
        return None;
    }
    let (a2, b2, c2) = (
        a[0] * a[0] + a[1] * a[1],
        b[0] * b[0] + b[1] * b[1],
        c[0] * c[0] + c[1] * c[1],
    );
    let ux = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d;
    let uy = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d;
    Some(([ux, uy], (a[0] - ux).hypot(a[1] - uy)))
}

/// Points of a three-point arc after `start`, ending at its end point.
fn flatten_arc(start: Pt, arc: &ArcSegment, tolerance: f64) -> Vec<Pt> {
    let (mid, end) = (pt(&arc.mid_nm), pt(&arc.end_nm));
    let Some((centre, radius)) = circumcircle(start, mid, end) else {
        return vec![end];
    };
    let angle = |p: Pt| (p[1] - centre[1]).atan2(p[0] - centre[0]);
    let (a0, am, a1) = (angle(start), angle(mid), angle(end));
    let ccw = |from: f64, to: f64| (to - from).rem_euclid(TAU);
    // Sweep counter-clockwise if the mid point lies on that way round.
    let sweep = if ccw(a0, am) <= ccw(a0, a1) {
        ccw(a0, a1)
    } else {
        -ccw(a1, a0)
    };
    let mut points = arc_points(centre, radius, a0, sweep, tolerance);
    if let Some(last) = points.last_mut() {
        *last = end;
    }
    points
}

pub(crate) fn flatten_cubic(start: Pt, cubic: &CubicSegment, tolerance: f64) -> Vec<Pt> {
    let (p1, p2, p3) = (
        pt(&cubic.control1_nm),
        pt(&cubic.control2_nm),
        pt(&cubic.end_nm),
    );
    let second = |a: Pt, b: Pt, c: Pt| (a[0] - 2.0 * b[0] + c[0]).hypot(a[1] - 2.0 * b[1] + c[1]);
    let flatness = second(start, p1, p2).max(second(p1, p2, p3));
    let count = (0.75 * flatness / tolerance.max(1e-9))
        .sqrt()
        .ceil()
        .clamp(1.0, 512.0) as usize;
    (1..=count)
        .map(|k| {
            let t = k as f64 / count as f64;
            let u = 1.0 - t;
            let (b0, b1, b2, b3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
            [
                b0 * start[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
                b0 * start[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
            ]
        })
        .collect()
}

/// A polyline through a start point and its segments.
fn flatten_path(start: Pt, segments: &[PathSegment], tolerance: f64) -> Vec<Pt> {
    let mut points = vec![start];
    for segment in segments {
        let from = points.last().copied().unwrap_or(start);
        match segment {
            PathSegment::LineSegment(line) => points.push(pt(&line.end_nm)),
            PathSegment::ArcSegment(arc) => points.extend(flatten_arc(from, arc, tolerance)),
            PathSegment::CubicSegment(cubic) => {
                points.extend(flatten_cubic(from, cubic, tolerance));
            }
        }
    }
    points.dedup();
    points
}

fn contour_ring(contour: &Contour, tolerance: f64) -> Ring {
    let mut ring = flatten_path(pt(&contour.start_nm), &contour.segments, tolerance);
    if ring.len() > 1 && ring.first() == ring.last() {
        ring.pop();
    }
    ring
}

fn swept(path: &SweptPath2d, affine: &Affine2D, tolerance: f64) -> Result<Region, LowerError> {
    let points: Vec<Pt> = flatten_path(pt(&path.start_nm), &path.segments, tolerance)
        .into_iter()
        .map(|p| apply(affine, p))
        .collect();
    let width = path.width_nm.0 as f64;
    if points.len() < 2 {
        let centre = points.first().copied().unwrap_or([0.0, 0.0]);
        return Ok(match path.cap {
            PathCap::Round => vec![vec![circle(centre, width / 2.0, tolerance)]],
            PathCap::Flat => Vec::new(),
        });
    }
    let cap = match path.cap {
        PathCap::Round => Cap::Round,
        PathCap::Flat => Cap::Flat,
    };
    let join = match path.join {
        PathJoin::Round => Join::Round,
        PathJoin::Miter => Join::Miter,
    };
    Ok(poly::stroke(&points, width, cap, join, tolerance)?)
}

/// Orients rings so the outer ring is positive and holes negative, which
/// makes a non-zero union honour the holes.
fn oriented(mut polygon: Polygon) -> Polygon {
    for (position, ring) in polygon.iter_mut().enumerate() {
        let wanted = if position == 0 { 1.0 } else { -1.0 };
        if poly::ring_area(ring) * wanted < 0.0 {
            ring.reverse();
        }
    }
    polygon
}

fn placed(polygon: Polygon, affine: &Affine2D) -> Region {
    let polygon = polygon
        .into_iter()
        .map(|ring| ring.into_iter().map(|p| apply(affine, p)).collect())
        .collect();
    vec![oriented(polygon)]
}

/// The shape, placed by `affine`, as a normalized region.
pub fn lower(shape: &Shape2d, affine: &Affine2D, tolerance: f64) -> Result<Region, LowerError> {
    let local: Polygon = match shape {
        Shape2d::SweptPath2d(path) => return swept(path, affine, tolerance),
        Shape2d::Capsule2d(capsule) => {
            let path = [
                apply(affine, pt(&capsule.start_nm)),
                apply(affine, pt(&capsule.end_nm)),
            ];
            let diameter = 2.0 * capsule.radius_nm.0 as f64;
            if path[0] == path[1] {
                return Ok(vec![vec![circle(path[0], diameter / 2.0, tolerance)]]);
            }
            return Ok(poly::stroke(
                &path,
                diameter,
                Cap::Round,
                Join::Round,
                tolerance,
            )?);
        }
        Shape2d::Disk2d(disk) => vec![circle(
            pt(&disk.center_nm),
            disk.radius_nm.0 as f64,
            tolerance,
        )],
        Shape2d::Annulus2d(annulus) => {
            let centre = pt(&annulus.center_nm);
            vec![
                circle(centre, annulus.outer_radius_nm.0 as f64, tolerance),
                circle(centre, annulus.inner_radius_nm.0 as f64, tolerance),
            ]
        }
        Shape2d::Rect2d(rect) => {
            let mut ring = rounded_box(
                rect.width_nm.0 as f64,
                rect.height_nm.0 as f64,
                [Corner::Sharp; 4],
                tolerance,
            );
            shift(&mut ring, pt(&rect.center_nm));
            vec![ring]
        }
        Shape2d::RoundedRect2d(rect) => {
            let corner = corner_for(rect.radius_nm.0 as f64, false);
            let mut ring = rounded_box(
                rect.width_nm.0 as f64,
                rect.height_nm.0 as f64,
                [corner; 4],
                tolerance,
            );
            shift(&mut ring, pt(&rect.center_nm));
            vec![ring]
        }
        Shape2d::ChamferedRect2d(rect) => vec![chamfered_rect(rect, tolerance)],
        Shape2d::Trapezoid2d(shape) => vec![trapezoid(shape)],
        Shape2d::PlanarRegion2d(region) => std::iter::once(&region.outer)
            .chain(&region.holes)
            .map(|contour| contour_ring(contour, tolerance))
            .collect(),
    };
    Ok(poly::union(&placed(local, affine))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_geometry::model::{Disk2d, Nm, NmPoint, NonNegativeNm, Rect2d, RoundedRect2d};

    fn identity() -> Affine2D {
        Affine2D {
            m11: 1.0,
            m12: 0.0,
            m21: 0.0,
            m22: 1.0,
            tx_nm: Nm(0),
            ty_nm: Nm(0),
        }
    }

    fn at(x: i32, y: i32) -> NmPoint {
        NmPoint([Nm(x), Nm(y)])
    }

    fn area(region: &Region) -> f64 {
        region.iter().map(poly::polygon_area).sum()
    }

    #[test]
    fn rectangle_is_exact_and_placed() {
        let shape = Shape2d::Rect2d(Rect2d {
            center_nm: at(0, 0),
            height_nm: NonNegativeNm(2_000),
            kind: "rect_2d".into(),
            width_nm: NonNegativeNm(4_000),
        });
        let mut affine = identity();
        affine.tx_nm = Nm(-10_000);
        let region = lower(&shape, &affine, 10.0).unwrap();
        assert!((area(&region) - 8.0e6).abs() < 1.0);
        let bounds = poly::region_bounds(&region).unwrap();
        assert_eq!((bounds.min_x, bounds.max_x), (-12_000.0, -8_000.0));
    }

    #[test]
    fn disk_area_converges_within_the_chord_tolerance() {
        let shape = Shape2d::Disk2d(Disk2d {
            center_nm: at(500, -500),
            kind: "disk_2d".into(),
            radius_nm: NonNegativeNm(100_000),
        });
        let tolerance = 50.0;
        let region = lower(&shape, &identity(), tolerance).unwrap();
        let exact = std::f64::consts::PI * 1e10;
        // An inscribed polygon loses at most perimeter * tolerance.
        let lost = exact - area(&region);
        assert!(lost > 0.0 && lost < TAU * 1e5 * tolerance, "{lost}");
    }

    #[test]
    fn rounded_rect_loses_the_corner_area() {
        let shape = Shape2d::RoundedRect2d(RoundedRect2d {
            center_nm: at(0, 0),
            height_nm: NonNegativeNm(10_000),
            kind: "rounded_rect_2d".into(),
            radius_nm: NonNegativeNm(2_000),
            width_nm: NonNegativeNm(10_000),
        });
        let region = lower(&shape, &identity(), 1.0).unwrap();
        let exact = 1e8 - (4.0 - std::f64::consts::PI) * 4e6;
        assert!((area(&region) - exact).abs() / exact < 1e-3);
    }

    #[test]
    fn three_point_arc_follows_the_mid_point() {
        let arc = ArcSegment {
            end_nm: at(-1_000, 0),
            kind: "arc".into(),
            mid_nm: at(0, -1_000),
        };
        let points = flatten_arc([1_000.0, 0.0], &arc, 1.0);
        assert_eq!(points.last(), Some(&[-1_000.0, 0.0]));
        assert!(
            points.iter().all(|p| p[1] <= 1e-6),
            "went the long way round"
        );
        for p in &points {
            assert!((p[0].hypot(p[1]) - 1_000.0).abs() < 1e-6);
        }
    }
}
