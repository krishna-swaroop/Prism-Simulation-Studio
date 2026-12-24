//! The thermal mesh and coverage on the hand-calculation bundles in
//! `fixtures/handcalc`, read through the bundle reader as an engine would.

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;

use board_model::poly::{self, Region};
use board_thermal::board::ThermalBoard;
use board_thermal::mesh::{self, ThermalMesh};
use board_thermal::model;
use board_thermal::stack::RowKind;
use dc_grid::refine::Refinement;
use dc_grid::settings::DEFAULT_CHORD_TOLERANCE_UM;
use prism_bundle::EngineBundle;
use std::f64::consts::PI;
use support::{copper_area, repo_root};

const CASES: [&str; 9] = [
    "corner",
    "mounted-capacitor",
    "plane-pair",
    "plane-spreading",
    "series-tracks",
    "track-arc",
    "track-straight",
    "uniform-sheet",
    "via-ladder",
];

/// Lowering tolerance, nm: the DC engine's default.
const CHORD_NM: f64 = DEFAULT_CHORD_TOLERANCE_UM * 1e3;

fn board(case: &str) -> ThermalBoard {
    let path = repo_root()
        .join("fixtures/handcalc")
        .join(case)
        .join("board.prism");
    let bytes = std::fs::read(path).expect("bundle");
    let bundle = EngineBundle::open(&bytes).expect("open");
    let geometry = bundle.geometry().expect("geometry");
    ThermalBoard::from_geometry(&geometry, CHORD_NM).expect("board")
}

fn area_m2(region: &Region) -> f64 {
    region.iter().map(poly::polygon_area).sum::<f64>() / 1e18
}

fn perimeter_m(region: &Region) -> f64 {
    region
        .iter()
        .flatten()
        .map(|ring| {
            (0..ring.len())
                .map(|i| {
                    let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
                    (b[0] - a[0]).hypot(b[1] - a[1])
                })
                .sum::<f64>()
        })
        .sum::<f64>()
        / 1e9
}

#[test]
fn every_bundle_meshes_with_the_whole_stack_and_closed_areas() {
    for case in CASES {
        let board = board(case);
        // Every hand-calculation board is two copper layers on one laminate
        // with solder mask of stated thickness on both faces.
        let kinds: Vec<RowKind> = board.rows.iter().map(|r| r.kind).collect();
        assert_eq!(
            kinds,
            [
                RowKind::SolderMask,
                RowKind::Conductor,
                RowKind::Dielectric,
                RowKind::Conductor,
                RowKind::SolderMask
            ],
            "{case}"
        );
        let coarse = ThermalMesh::build(
            &board,
            model::lattice(&board).expect("lattice"),
            Refinement::default(),
        )
        .expect("mesh");
        let marks = mesh::contrast_marks(&coarse);
        let fine = ThermalMesh::build(
            &board,
            model::lattice(&board).expect("lattice"),
            mesh::split(&coarse, &marks),
        )
        .expect("mesh");
        for m in [&coarse, &fine] {
            // Booleans snap to whole nanometres: bound by perimeter x 1 nm.
            let outline_snap = perimeter_m(&board.outline) * 1e-9;
            assert!(
                (m.board_area_m2 - area_m2(&board.outline)).abs() <= outline_snap,
                "{case}"
            );
            for c in &m.coverage {
                let copper = &board.copper[c.row];
                let snap = perimeter_m(copper) * 1e-9;
                assert!(
                    (copper_area(m, c.row) - area_m2(copper)).abs() <= snap,
                    "{case}"
                );
                assert!(c.outside_m2 <= snap, "{case}: copper outside the outline");
                for i in 0..m.cells.len() {
                    let f = m.area_fraction(c.row, i);
                    assert!((0.0..=1.0).contains(&f));
                }
            }
        }
    }
}

/// Copper areas from the boards' own dimensions (`tests/pi_handcalc`):
/// - track-straight: 0.25 mm track between 1 x 0.25 mm pads whose centres
///   are 21 mm apart; the round track ends lie inside the pads, so the
///   copper is a 22 x 0.25 mm rectangle.
/// - track-arc: a half annulus of centreline radius 10 mm and width
///   0.25 mm, `pi * 10 * 0.25`, plus two 0.25 x 1 mm pads that hold the
///   track's round ends.
/// - uniform-sheet: a 36 x 10 mm zone plus the two 4 x 10.4 mm pads' 0.2 mm
///   overhang above and below it.
/// - plane-spreading: a 40 x 30 mm zone; the round pads lie inside it.
#[test]
fn copper_area_matches_the_analytic_area_within_the_chord_error() {
    let cases = [
        ("track-straight", 22.0 * 0.25),
        ("track-arc", PI * 10.0 * 0.25 + 2.0 * 0.25),
        ("uniform-sheet", 36.0 * 10.0 + 2.0 * 2.0 * 4.0 * 0.2),
        ("plane-spreading", 40.0 * 30.0),
    ];
    for (case, mm2) in cases {
        let board = board(case);
        let mesh = ThermalMesh::build(
            &board,
            model::lattice(&board).expect("lattice"),
            Refinement::default(),
        )
        .expect("mesh");
        let front = board
            .rows
            .iter()
            .position(|r| r.key == "copper.front")
            .expect("front");
        let analytic = mm2 * 1e-6;
        let copper = &board.copper[front];
        // Lowering keeps every boundary within the chord tolerance of the
        // exact curve, so the area moves by at most perimeter x tolerance;
        // the booleans add up to perimeter x 1 nm.
        let bound = perimeter_m(copper) * (CHORD_NM + 1.0) * 1e-9;
        let error = copper_area(&mesh, front) - analytic;
        println!(
            "{case}: copper {:.9} mm^2, analytic {mm2:.9} mm^2, error {:.3e} mm^2, bound {:.3e} mm^2",
            copper_area(&mesh, front) * 1e6,
            error * 1e6,
            bound * 1e6
        );
        assert!(
            error.abs() <= bound,
            "{case}: error {error:e} m^2, bound {bound:e} m^2"
        );
        let back = board
            .rows
            .iter()
            .position(|r| r.key == "copper.back")
            .expect("back");
        assert_eq!(copper_area(&mesh, back), 0.0);
    }
}

#[test]
fn the_bundle_mesh_is_deterministic() {
    let build = || {
        let board = board("via-ladder");
        let coarse = ThermalMesh::build(
            &board,
            model::lattice(&board).expect("lattice"),
            Refinement::default(),
        )
        .expect("mesh");
        let marks = mesh::contrast_marks(&coarse);
        ThermalMesh::build(
            &board,
            model::lattice(&board).expect("lattice"),
            mesh::split(&coarse, &marks),
        )
        .expect("mesh")
    };
    let a = build();
    let b = build();
    assert_eq!(a, b);
    // Cells and coverage serialize identically. (The refinement tree is a
    // hash set and serializes in hash order; it compares equal above.)
    let bytes =
        |m: &ThermalMesh| serde_json::to_vec(&(&m.grid, &m.cells, &m.coverage)).expect("json");
    assert_eq!(bytes(&a), bytes(&b));
}
