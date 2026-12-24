//! Arc-preserving lowering against closed-form areas and against the
//! polygon lowering it sits beside.

#![allow(
    clippy::unwrap_used,
    reason = "integration test crate: a failed lowering fails the test"
)]

mod support;

use board_model::arcs::lower_curved;
use board_model::curve::{CurvedPolygon, CurvedShape, EdgeKind, Loop};
use board_model::{lower, poly};
use prism_geometry::model::{
    Affine2D, Annulus2d, Capsule2d, Nm, PathJoin, RoundedRect2d, Shape2d, Trapezoid2d,
};
use std::f64::consts::PI;
use support::{arc, at, disk, identity, line, nn, path, placed, polyline, region};

fn piece_area(piece: &CurvedPolygon) -> f64 {
    piece.loops().map(Loop::signed_area).sum()
}

fn area(shape: &CurvedShape) -> f64 {
    shape.pieces.iter().map(piece_area).sum()
}

fn region_area(region: &poly::Region) -> f64 {
    region.iter().map(poly::polygon_area).sum()
}

fn to_region(shape: &CurvedShape) -> poly::Region {
    let sampled = shape
        .pieces
        .iter()
        .map(|p| p.loops().map(|l| l.sample(1.0)).collect());
    poly::union(&sampled.collect()).unwrap()
}

fn arc_count(shape: &CurvedShape) -> usize {
    let edges = shape
        .pieces
        .iter()
        .flat_map(|p| p.loops().flat_map(|l| &l.edges));
    edges
        .filter(|e| matches!(e.kind, EdgeKind::Arc { .. }))
        .count()
}

/// The sampled union agrees with the polygon lowering to within the
/// chord loss of a fine tolerance.
fn agrees_with_polygons(shape: &Shape2d, affine: &Affine2D) {
    let curved = lower_curved(shape, affine, None, 1.0).unwrap();
    let sampled = region_area(&to_region(&curved));
    let polygon = region_area(&lower::lower(shape, affine, 1.0).unwrap());
    assert!(
        (sampled - polygon).abs() / polygon < 2e-3,
        "{sampled} vs {polygon}"
    );
}

#[test]
fn a_disk_is_four_exact_arcs_about_its_placed_centre() {
    let shape = disk(1_000, 0, 50_000);
    let curved = lower_curved(&shape, &placed(90.0, 10_000, 0), None, 10.0).unwrap();
    assert!(curved.exact);
    assert_eq!(arc_count(&curved), 4);
    assert!((area(&curved) - PI * 2.5e9).abs() < 1e-3);
    let EdgeKind::Arc { centre, radius, .. } = curved.pieces[0].outer.edges[0].kind else {
        unreachable!("a disk is arcs only")
    };
    assert!((centre[0] - 10_000.0).abs() < 1e-6 && (centre[1] - 1_000.0).abs() < 1e-6);
    assert!((radius - 50_000.0).abs() < 1e-9);
    agrees_with_polygons(&shape, &identity());
}

#[test]
fn rounded_rectangles_annuli_and_capsules_have_their_exact_areas() {
    let rounded = Shape2d::RoundedRect2d(RoundedRect2d {
        center_nm: at(0, 0),
        height_nm: nn(10_000),
        kind: "rounded_rect_2d".into(),
        radius_nm: nn(2_000),
        width_nm: nn(20_000),
    });
    let annulus = Shape2d::Annulus2d(Annulus2d {
        center_nm: at(5, 5),
        inner_radius_nm: nn(3_000),
        kind: "annulus_2d".into(),
        outer_radius_nm: nn(5_000),
    });
    let capsule = Shape2d::Capsule2d(Capsule2d {
        end_nm: at(30_000, 40_000),
        kind: "capsule_2d".into(),
        radius_nm: nn(1_000),
        start_nm: at(0, 0),
    });
    let cases = [
        (rounded, 2e8 - (4.0 - PI) * 4e6, 4),
        (annulus, PI * (25e6 - 9e6), 8),
        (capsule, 2_000.0 * 50_000.0 + PI * 1e6, 2),
    ];
    for (shape, exact, arcs) in cases {
        let curved = lower_curved(&shape, &placed(30.0, -7, 11), None, 10.0).unwrap();
        assert!(curved.exact);
        assert_eq!(arc_count(&curved), arcs);
        assert!((area(&curved) - exact).abs() / exact < 1e-12, "{exact}");
        agrees_with_polygons(&shape, &identity());
    }
}

#[test]
fn an_arc_track_is_a_sector_with_round_caps() {
    // A quarter turn of radius 10 um, 2 um wide.
    let track = path(
        (10_000, 0),
        vec![arc((7_071, 7_071), (0, 10_000))],
        2_000,
        PathJoin::Round,
    );
    let curved = lower_curved(&track, &identity(), None, 1.0).unwrap();
    assert!(curved.exact);
    assert_eq!(curved.pieces.len(), 3, "sector and two cap disks");
    let sector = piece_area(&curved.pieces[0]);
    let exact = PI / 2.0 * (11_000f64.powi(2) - 9_000f64.powi(2)) / 2.0;
    // The mid point is rounded to whole nanometres, which moves the circle.
    assert!((sector - exact).abs() / exact < 1e-4, "{sector} vs {exact}");
    agrees_with_polygons(&track, &identity());
}

#[test]
fn a_bent_track_is_bands_and_join_disks() {
    let track = path(
        (0, 0),
        vec![line(20_000, 0), line(20_000, 20_000)],
        1_000,
        PathJoin::Round,
    );
    let curved = lower_curved(&track, &identity(), None, 1.0).unwrap();
    assert!(curved.exact);
    assert_eq!(curved.pieces.len(), 5, "two bands, two caps, one join");
    agrees_with_polygons(&track, &identity());
    let mitred = path(
        (0, 0),
        vec![line(20_000, 0), line(20_000, 20_000)],
        1_000,
        PathJoin::Miter,
    );
    assert!(!lower_curved(&mitred, &identity(), None, 1.0).unwrap().exact);
}

#[test]
fn planar_regions_keep_arc_segments_and_holes() {
    // A 20 um square whose right side bulges out in a half circle, with a
    // square hole.
    let outer = support::contour(
        (0, 0),
        vec![
            line(20_000, 0),
            arc((30_000, 10_000), (20_000, 20_000)),
            line(0, 20_000),
            line(0, 0),
        ],
    );
    let hole = polyline(&[
        (2_000, 2_000),
        (4_000, 2_000),
        (4_000, 4_000),
        (2_000, 4_000),
    ]);
    let shape = region(outer, vec![hole]);
    let curved = lower_curved(&shape, &identity(), None, 1.0).unwrap();
    assert!(curved.exact);
    assert_eq!(arc_count(&curved), 1);
    assert_eq!(curved.pieces[0].holes.len(), 1);
    assert!(curved.pieces[0].holes[0].signed_area() < 0.0);
    let exact = 4e8 + PI * 1e8 / 2.0 - 4e6;
    assert!((area(&curved) - exact).abs() / exact < 1e-12);
    agrees_with_polygons(&shape, &identity());
}

#[test]
fn a_mirrored_placement_keeps_outer_loops_positive() {
    let mirror = Affine2D {
        m11: -1.0,
        m12: 0.0,
        m21: 0.0,
        m22: 1.0,
        tx_nm: Nm(0),
        ty_nm: Nm(0),
    };
    let curved = lower_curved(&disk(5_000, 0, 1_000), &mirror, None, 1.0).unwrap();
    assert!(curved.exact && area(&curved) > 0.0);
    let EdgeKind::Arc { centre, .. } = curved.pieces[0].outer.edges[0].kind else {
        unreachable!("a disk is arcs only")
    };
    assert!((centre[0] + 5_000.0).abs() < 1e-9);
}

#[test]
fn a_convex_offset_is_exact_and_others_fall_back_to_polygons() {
    let trapezoid = Shape2d::Trapezoid2d(Trapezoid2d {
        center_nm: at(0, 0),
        delta_x_nm: Nm(0),
        delta_y_nm: Nm(2_000),
        height_nm: nn(10_000),
        kind: "trapezoid_2d".into(),
        width_nm: nn(10_000),
    });
    let plain = lower_curved(&trapezoid, &identity(), None, 1.0).unwrap();
    // Straight edges only.
    let perimeter: f64 = plain.pieces[0]
        .outer
        .edges
        .iter()
        .map(|e| (e.to[0] - e.from[0]).hypot(e.to[1] - e.from[1]))
        .sum();
    let grown = lower_curved(&trapezoid, &identity(), Some(500), 1.0).unwrap();
    assert!(grown.exact);
    let exact = area(&plain) + perimeter * 500.0 + PI * 250_000.0;
    assert!((area(&grown) - exact).abs() / exact < 1e-12);

    let notched = region(
        polyline(&[
            (0, 0),
            (10_000, 0),
            (10_000, 10_000),
            (5_000, 5_000),
            (0, 10_000),
        ]),
        Vec::new(),
    );
    let fallback = lower_curved(&notched, &identity(), Some(500), 1.0).unwrap();
    assert!(!fallback.exact && arc_count(&fallback) == 0);
    assert!(area(&fallback) > 75e6);
}

#[test]
fn a_scaled_placement_falls_back_to_polygons() {
    let mut scaled = identity();
    scaled.m11 = 2.0;
    let curved = lower_curved(&disk(0, 0, 1_000), &scaled, None, 1.0).unwrap();
    assert!(!curved.exact);
    assert_eq!(arc_count(&curved), 0);
}
