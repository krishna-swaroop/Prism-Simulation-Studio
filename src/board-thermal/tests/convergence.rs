//! The engine's defaults against an independent brute-force solution of the
//! same boards ([`voxel`]) and against finer rows of its own.

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;
#[path = "support/voxel.rs"]
mod voxel;

use board_thermal::model::{FIRST_ROW_M, ROW_GROWTH};
use serde_json::json;
use sim_contracts::SimSetup;
use support::repo_root;
use voxel::Piece;

/// High enough that a part's rise is spreading round it, not the whole piece
/// warming up, which any mesh gets right.
const H_W_PER_M2K: f64 = 100.0;
/// Pitch and laminate rows of the voxels.
const VOXELS: (f64, f64) = (0.08e-3, 0.1e-3);
const ROWS: (f64, f64) = (FIRST_ROW_M, ROW_GROWTH);

/// `part` of a fixture's board gives off 0.4 W; the board within `reach_m` of
/// `at_m`.
fn piece(case: &str, part: &str, (at_m, reach_m): ([f64; 2], f64)) -> (Piece, SimSetup) {
    let face = json!({"convection": {"kind": "fixed", "h_w_per_m2k": H_W_PER_M2K},
        "emissivity": 0.0});
    let setup = json!({
        "schema": "prism.sim.setup", "version": "a0", "name": "check",
        "bundle": {"board_id": "main"},
        "rails": [], "terminals": [], "sources": [], "loads": [],
        "part_facts": {format!("main:{part}"): {"dissipation_w": 0.4}},
        "thermal_environment": {"medium": "air", "ambient_c": 25.0, "top": face, "bottom": face,
            "edges": {"convection": {"kind": "none"}, "emissivity": 0.0}},
        "analyses": [{"id": "heat", "kind": "thermal"}]
    });
    let setup: SimSetup = serde_json::from_value(setup).expect("setup");
    let path = repo_root().join("fixtures").join(case).join("board.prism");
    let [x, y] = at_m;
    let window = [x - reach_m, y - reach_m, x + reach_m, y + reach_m];
    let bundle = std::fs::read(path).expect("bundle");
    (Piece::new(&bundle, &setup, Some(window)), setup)
}

fn within(what: &str, a: f64, b: f64, share: f64) {
    println!(
        "{what}: {a:.3} K against {b:.3} K, {:+.2} %",
        (a / b - 1.0) * 100.0
    );
    assert!((a / b - 1.0).abs() <= share, "{what}: {a} against {b}");
}

/// Pads in a ground flood: narrow gaps on the outer copper, a via in each pad.
#[test]
fn a_part_in_a_pour_agrees_with_the_voxels() {
    let (piece, setup) = piece("compare/cmp-outer-pours", "U1", ([0.1080, 0.1100], 5e-3));
    let engine = piece.engine(&setup, ROWS).0;
    within(
        "pour",
        engine,
        piece.voxels(&setup, H_W_PER_M2K, VOXELS).0,
        0.05,
    );
}

/// Pads over planes with a via in each: the heat leaves through the barrels.
#[test]
fn a_part_on_its_vias_agrees_with_the_voxels() {
    let (piece, setup) = piece("compare/cmp-usb-pd", "U2", ([0.1350, 0.1130], 5e-3));
    let engine = piece.engine(&setup, ROWS).0;
    within(
        "vias",
        engine,
        piece.voxels(&setup, H_W_PER_M2K, VOXELS).0,
        0.05,
    );
}

/// One row through a thick core overstates the rise (little here, where wide
/// pours spread the heat; by a third under a part on narrow traces); the
/// graded rows are within a hundredth of ones twice as fine.
#[test]
fn the_core_needs_rows_and_the_default_ones_are_enough() {
    let (piece, setup) = piece("handcalc/usb-pd-trigger", "P2", ([0.1340, 0.1100], 6e-3));
    let engine = piece.engine(&setup, ROWS).0;
    let finer = piece.engine(&setup, (0.5 * FIRST_ROW_M, 1.5)).0;
    let single = piece.engine(&setup, (1.0, 1.0)).0;
    println!("one row {single:.3} K");
    within("rows", engine, finer, 0.01);
    assert!(single > 1.01 * finer, "{single} against {finer}");
}
