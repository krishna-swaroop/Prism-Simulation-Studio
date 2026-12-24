//! A board held by screws, on standoffs and at a cold plate
//! (`fixtures/thermal/held-board`: two layers, 40 x 30 mm, ground copper on
//! the bottom only; H1 is a bare 3.2 mm hole, H2 a plated one with a 6 mm
//! pad, U1 sits on vias in the middle).

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;
#[path = "support/voxel.rs"]
mod voxel;

use board_thermal::ThermalError;
use board_thermal::board::ThermalBoard;
use board_thermal::engine::{self, Run};
use board_thermal::model::{FIRST_ROW_M, ROW_GROWTH};
use board_thermal::mounts;
use board_thermal::network::Face;
use dc_grid::engine::Observer;
use prism_bundle::EngineBundle;
use serde_json::{Value, json};
use sim_contracts::{SimSetup, SinkHeat, ThermalMount};
use support::repo_root;
use voxel::Piece;

struct Quiet;

impl Observer for Quiet {
    fn stage(&mut self, _: &str) {}
    fn fraction(&mut self, _: f64, _: &str) {}
}

fn bundle() -> Vec<u8> {
    let path = repo_root().join("fixtures/thermal/held-board/board.prism");
    std::fs::read(path).expect("bundle")
}

/// U1 gives off 1 W in a vacuum; faces that radiate as `emissivity`.
fn setup(emissivity: f64, region: &Value) -> Value {
    let face = json!({"convection": {"kind": "none"}, "emissivity": emissivity});
    json!({
        "schema": "prism.sim.setup", "version": "a0", "name": "held",
        "bundle": {"board_id": "main"},
        "part_facts": {"main:U1": {"dissipation_w": 1.0}},
        "thermal_environment": {"medium": "vacuum", "ambient_c": 20.0,
            "top": face, "bottom": face,
            "mounts": [{"id": "hold", "temperature_c": 20.0, "resistance_k_per_w": 1.0,
                        "region": region}]},
        "analyses": [{"id": "heat", "kind": "thermal"}]
    })
}

/// An M3 screw's head above and a standoff below.
fn screws(parts: &[&str]) -> Value {
    let one = |part: &&str| json!({"component": part, "contact_diameter_m": 5.5e-3});
    json!({"holes": parts.iter().map(one).collect::<Vec<_>>()})
}

fn run(setup: &Value) -> Result<Run, ThermalError> {
    let setup: SimSetup = serde_json::from_value(setup.clone()).expect("setup");
    let bytes = bundle();
    let bundle = EngineBundle::open(&bytes).expect("open");
    let geometry = bundle.geometry().expect("geometry");
    let analysis = setup.analysis("heat").expect("analysis");
    engine::run(&setup, analysis, &geometry, &mut Quiet)
}

fn sinks(run: &Run) -> &[SinkHeat] {
    run.summary.sinks.as_deref().expect("sinks")
}

fn error(setup: &Value) -> String {
    run(setup).err().expect("refused").to_string()
}

/// The engine against brute force: all the heat leaves through what holds
/// the board, so its rise is the mount's work.
fn against_voxels(what: &str, region: &Value, window: Option<[f64; 4]>, pitch_m: f64) {
    let setup: SimSetup = serde_json::from_value(setup(0.0, region)).expect("setup");
    let piece = Piece::new(&bundle(), &setup, window);
    let engine = piece.engine(&setup, (FIRST_ROW_M, ROW_GROWTH)).0;
    let (rise, spread) = piece.voxels(&setup, 0.0, (pitch_m, 0.2e-3));
    let off = engine / rise - 1.0;
    println!(
        "{what}: {engine:.2} K against {rise:.2} +- {spread:.2} K, {:+.1} %",
        100.0 * off
    );
    assert!(off.abs() < 0.05, "{what}");
}

#[test]
fn a_bare_hole_and_its_screw_agree_with_the_voxels() {
    against_voxels("bare hole", &screws(&["main:H1"]), None, 0.15e-3);
}

#[test]
fn a_plated_hole_and_its_screw_agree_with_the_voxels() {
    against_voxels("plated hole", &screws(&["main:H2"]), None, 0.15e-3);
}

#[test]
fn a_cold_plate_behind_the_part_agrees_with_the_voxels() {
    let behind = json!({"components": ["main:U1"], "face": "bottom"});
    let round_it = [0.112, 0.107, 0.128, 0.123];
    against_voxels("cold plate", &behind, Some(round_it), 0.08e-3);
}

#[test]
fn a_screw_presses_on_a_ring_on_both_faces() {
    let bytes = bundle();
    let bundle = EngineBundle::open(&bytes).expect("open");
    let board = ThermalBoard::from_geometry(&bundle.geometry().expect("geometry"), 1e3);
    let board = board.expect("board");
    let area = |r: &board_model::poly::Region| -> f64 {
        r.iter().map(board_model::poly::polygon_area).sum::<f64>() / 1e12
    };
    // The drills are cut out of the board.
    let drill = std::f64::consts::PI * 1.6 * 1.6;
    assert!((area(&board.outline) - (1200.0 - 2.0 * drill)).abs() < 0.1);
    let ring = std::f64::consts::PI * (2.75 * 2.75 - 1.6 * 1.6);
    let mount = |part: &str, face: Value| -> ThermalMount {
        let mut holes = screws(&[part]);
        if !face.is_null() {
            holes["holes"][0]["face"] = face;
        }
        serde_json::from_value(json!({"id": "m", "temperature_c": 20.0,
            "resistance_k_per_w": 1.0, "region": holes}))
        .expect("mount")
    };
    let spots = |part, face| mounts::spots(&mount(part, face), &board).expect("spots");
    let last = board.rows.len() - 1;
    // Bare: on the board's surface. Plated: on the copper under the mask.
    for (part, rows) in [("main:H1", [0, last]), ("main:H2", [1, last - 1])] {
        let both = spots(part, Value::Null);
        let found: Vec<_> = both.iter().map(|s| (s.face, s.row)).collect();
        assert_eq!(found, [(Face::Top, rows[0]), (Face::Bottom, rows[1])]);
        assert!(both.iter().all(|s| (area(&s.region) - ring).abs() < 0.05));
        assert_eq!(spots(part, json!("bottom")).len(), 1);
    }
}

#[test]
fn the_heat_is_told_by_where_it_leaves() {
    let mut both = setup(0.8, &screws(&["main:H1"]));
    let mounts = both["thermal_environment"]["mounts"].as_array_mut();
    mounts
        .expect("mounts")
        .push(json!({"id": "warm", "temperature_c": 30.0,
        "resistance_k_per_w": 0.5, "region": screws(&["main:H2"])}));
    let run = run(&both).expect("run");
    let balance = &run.summary.energy_balance;
    println!("{balance:?}\n{:?}", sinks(&run));
    let [bare, plated] = sinks(&run) else {
        panic!("two mounts");
    };
    assert_eq!(
        [&bare.mount, &plated.mount].map(Option::as_deref),
        [Some("hold"), Some("warm")]
    );
    // The warmer of the two takes less.
    assert!(bare.heat_w > plated.heat_w && plated.heat_w > 0.0);
    assert!(plated.contact_max_c > 30.0);
    assert!((bare.heat_w + plated.heat_w - balance.conduction_w).abs() < 1e-9);
    assert_eq!(balance.convection_w, 0.0);
    let losses = balance.radiation_w + balance.conduction_w;
    assert!((losses - 1.0).abs() < 1e-6 && balance.radiation_w > 0.0);
}

/// A gap pad of a given area is the same as its resistance as a whole.
#[test]
fn a_contact_by_area_is_the_same_as_one_as_a_whole() {
    let side = 8e-3;
    let corners = [(0.0, 0.0), (side, 0.0), (side, side), (0.0, side)];
    let points = corners.map(|(x, y)| json!({"x_m": 0.116 + x, "y_m": 0.111 + y}));
    let mut whole = setup(0.8, &json!({"polygon": points, "face": "bottom"}));
    let mut pad = whole.clone();
    let held = |s: &mut Value, whole: f64, by_area: f64| {
        let mount = &mut s["thermal_environment"]["mounts"][0];
        mount["resistance_k_per_w"] = json!(whole);
        mount["contact_k_m2_per_w"] = json!(by_area);
        run(s).expect("run").summary.max_temperature_c
    };
    let (a, b) = (
        held(&mut whole, 4.0, 0.0),
        held(&mut pad, 0.0, 4.0 * side * side),
    );
    assert!((a - b).abs() < 1e-6, "{a} {b}");
}

/// A part in a vacuum with no way out but its case and the board's faces.
#[test]
fn a_case_radiates_with_its_own_emissivity() {
    let with = |emissivity: Value| {
        let mut s = setup(0.8, &screws(&["main:H1"]));
        s["part_facts"]["main:U1"]["thermal"] = json!({"kind": "two-resistor",
            "theta_jc_k_per_w": 5.0, "theta_jb_k_per_w": 200.0});
        if !emissivity.is_null() {
            s["part_facts"]["main:U1"]["emissivity"] = emissivity;
        }
        let run = run(&s).expect("run");
        run.summary.components[0].case_c.expect("case")
    };
    let (face, same, metal) = (with(Value::Null), with(json!(0.8)), with(json!(0.05)));
    println!("case at {face:.1} C as the face, {metal:.1} C as bare metal");
    assert!((face - same).abs() < 1e-9);
    assert!(metal > face + 1.0);
}

#[test]
fn what_cannot_hold_the_board_is_refused() {
    let small = json!({"holes": [{"component": "main:H1", "contact_diameter_m": 3e-3}]});
    let cases = [
        (small, "falls through"),
        (screws(&["main:U1"]), "has no hole"),
        (screws(&["main:H9"]), "has no hole"),
        (json!({"components": ["main:H1"]}), "no part main:H1"),
        (json!({"pads": ["main:U1.1"], "face": "bottom"}), "no pad"),
    ];
    for (region, why) in cases {
        let text = error(&setup(0.8, &region));
        assert!(text.contains("mount hold") && text.contains(why), "{text}");
    }
    // A heatsink that needs air, in a vacuum.
    let mut s = setup(0.8, &screws(&["main:H1"]));
    s["part_facts"]["main:U1"]["thermal"] = json!({"kind": "two-resistor",
        "theta_jc_k_per_w": 5.0, "theta_jb_k_per_w": 20.0, "theta_sa_k_per_w": 10.0});
    let text = error(&s);
    assert!(
        text.contains("main:U1") && text.contains("attachments"),
        "{text}"
    );
    // Held at a temperature it works, and is told as the part's own.
    let model = s["part_facts"]["main:U1"]["thermal"].as_object_mut();
    model.expect("model").remove("theta_sa_k_per_w");
    s["thermal_environment"]["attachments"] = json!([{"component": "main:U1",
        "resistance_k_per_w": 2.0, "sink_c": 20.0}]);
    let run = run(&s).expect("run");
    let strap = &sinks(&run)[1];
    assert_eq!(strap.component.as_deref(), Some("main:U1"));
    assert!(strap.heat_w > 0.5);
}
