//! Geometry classification and zone-fill resolution on synthetic
//! operations.

#![allow(
    clippy::unwrap_used,
    reason = "integration test crate: a failed resolution fails the test"
)]

mod support;

use board_model::classify::{GeometryClass, classify_operation};
use board_model::{fill, poly};
use prism_geometry::model::{
    BindingSourceKind as Kind, MaterialOperation, PathJoin, Shape2d, SurfaceMaterial,
};
use std::f64::consts::PI;
use support::{binding, disk, hole, identity, line, path, polyline, region, surface};

fn class(operation: &MaterialOperation, kinds: &[Kind]) -> GeometryClass {
    let bindings: Vec<_> = kinds.iter().map(|&k| binding(7, k)).collect();
    classify_operation(operation, &bindings)
}

fn track(width: i64) -> Shape2d {
    path((0, 0), vec![line(10_000_000, 0)], width, PathJoin::Round)
}

#[test]
fn source_kind_and_shape_decide_the_class() {
    let copper = |shape| surface(7, shape, SurfaceMaterial::Copper);
    let fill = region(polyline(&[(0, 0), (10, 0), (10, 10)]), Vec::new());
    let cases = [
        (copper(fill), vec![Kind::ZoneFill], GeometryClass::ZoneFill),
        (copper(disk(0, 0, 500)), vec![Kind::Pad], GeometryClass::Pad),
        (
            copper(disk(0, 0, 300)),
            vec![Kind::Via],
            GeometryClass::ViaLand,
        ),
        (hole(7, 150), vec![Kind::Via], GeometryClass::ViaBarrel),
        (hole(7, 500), vec![Kind::Pad], GeometryClass::Drill),
        (hole(7, 1_600), vec![], GeometryClass::Drill),
        (
            copper(track(1_000_000)),
            vec![Kind::Track],
            GeometryClass::Track,
        ),
        (
            copper(track(999_999)),
            vec![Kind::TrackArc],
            GeometryClass::Track,
        ),
        (
            surface(7, disk(0, 0, 1), SurfaceMaterial::Dielectric),
            vec![Kind::Profile],
            GeometryClass::BoardOutline,
        ),
        (
            copper(disk(0, 0, 1)),
            vec![Kind::BoardGraphic],
            GeometryClass::Other,
        ),
        (
            surface(7, disk(0, 0, 1), SurfaceMaterial::SolderMask),
            vec![Kind::Pad],
            GeometryClass::Other,
        ),
    ];
    for (operation, kinds, expected) in cases {
        assert_eq!(class(&operation, &kinds), expected, "{kinds:?}");
    }
}

/// A 10 um square whose 2 um square hole is cut in through a zero-width
/// bridge from the left edge, as KiCad stores a fill.
fn fractured() -> Shape2d {
    let outline = polyline(&[
        (0, 0),
        (10_000, 0),
        (10_000, 10_000),
        (0, 10_000),
        (0, 5_000),
        (4_000, 5_000),
        (4_000, 6_000),
        (6_000, 6_000),
        (6_000, 4_000),
        (4_000, 4_000),
        (4_000, 5_000),
        (0, 5_000),
    ]);
    region(outline, Vec::new())
}

fn area(region: &poly::Region) -> f64 {
    region.iter().map(poly::polygon_area).sum()
}

#[test]
fn a_fractured_fill_resolves_into_an_outline_with_an_explicit_hole() {
    let resolved = fill::resolve(&fractured(), &identity(), None, 1.0).unwrap();
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0].len(), 2, "outer ring and one hole");
    assert!((area(&resolved) - (1e8 - 4e6)).abs() < 1.0);
}

#[test]
fn a_fill_offset_grows_the_outline_and_shrinks_the_holes() {
    let resolved = fill::resolve(&fractured(), &identity(), Some(250), 0.5).unwrap();
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0].len(), 2);
    let exact = 1e8 + 4e4 * 250.0 + PI * 62_500.0 - 1_500.0 * 1_500.0;
    assert!(
        (area(&resolved) - exact).abs() / exact < 1e-4,
        "{}",
        area(&resolved)
    );
    let shrunk = fill::resolve(&fractured(), &identity(), Some(-250), 0.5).unwrap();
    let exact = 9_500.0 * 9_500.0 - (2_500.0 * 2_500.0 - (4.0 - PI) * 62_500.0);
    assert!(
        (area(&shrunk) - exact).abs() / exact < 1e-4,
        "{}",
        area(&shrunk)
    );
}

#[test]
fn a_resolved_fill_keeps_its_operation_and_offset() {
    let MaterialOperation::SurfaceOperation(mut operation) =
        surface(3, fractured(), SurfaceMaterial::Copper)
    else {
        unreachable!("a surface operation")
    };
    operation.offset_nm = Some(prism_geometry::model::Nm(125));
    let resolved = fill::resolve_surface(&operation, 1.0).unwrap();
    assert_eq!((resolved.index, resolved.offset_nm), (3, Some(125)));
    assert_eq!((resolved.region.len(), resolved.region[0].len()), (1, 2));
    assert_eq!(resolved.slice_key, "F.Cu");
}
