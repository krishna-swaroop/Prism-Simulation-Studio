//! The demo project's `.prism` bundle, built from the repo fixture and
//! read back through the bundle reader: every operation classified, every
//! non-fill shape lowered with its arcs and the fill resolved.

#![allow(
    clippy::unwrap_used,
    clippy::print_stdout,
    reason = "integration test crate: failures fail the test; the counts are the report"
)]

use board_model::arcs::lower_curved;
use board_model::classify::{GeometryClass, classify_board};
use board_model::curve::EdgeKind;
use prism_bundle::{BuildOptions, BundleReader, build_bundle};
use std::path::Path;

const TOLERANCE_NM: f64 = 1_000.0;

fn demo_bundle() -> Vec<u8> {
    let project = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../prism-bundle/tests/fixtures/demo/demo.kicad_pro");
    build_bundle(&project, &BuildOptions::default())
        .unwrap()
        .archive
}

#[test]
fn the_demo_bundle_classifies_lowers_and_resolves() {
    let archive = demo_bundle();
    let reader = BundleReader::open(&archive).unwrap();
    let geometry = reader.geometry().unwrap();
    let board = classify_board(&geometry, TOLERANCE_NM).unwrap();
    let count = |class| board.items.iter().filter(|i| i.class == class).count();
    assert_eq!(count(GeometryClass::ZoneFill), 1);
    assert_eq!(count(GeometryClass::ViaBarrel), 1);
    assert_eq!(count(GeometryClass::Track), 3);
    assert!(count(GeometryClass::Pad) >= 6);
    assert!(count(GeometryClass::BoardOutline) >= 1);

    let fill = &board.fills[0];
    assert_eq!(fill.region.len(), 1);

    let (mut arcs, mut inexact) = (0, 0);
    for item in &board.items {
        let Some(shape) = &item.shape else {
            assert_eq!(item.class, GeometryClass::ZoneFill);
            continue;
        };
        let curved =
            lower_curved(&shape.shape, &shape.affine, shape.offset_nm, TOLERANCE_NM).unwrap();
        let edges = curved
            .pieces
            .iter()
            .flat_map(|p| p.loops().flat_map(|l| &l.edges));
        arcs += edges
            .filter(|e| matches!(e.kind, EdgeKind::Arc { .. }))
            .count();
        inexact += usize::from(!curved.exact);
    }
    println!("non-fill shapes: {arcs} arc edges, {inexact} not exact");
    assert!(arcs > 0);
}
