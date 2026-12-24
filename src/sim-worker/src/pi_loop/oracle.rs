//! The engine on real board files (a port part, a shorting part, and the
//! planes and vias between them) against a filament solver (FastHenry), whose
//! references are those of the impedance engine's golden cases, and against a
//! 3D finite-element solver (Palace).
//!
//! Debug builds skip it, the dense solves being too slow unoptimised. Run
//! `cargo test --release -p sim-worker oracle`.

use super::*;
use peec_loop::hotloop::{Part, PartClass, Switch};
use prism_bundle::EngineBundle;
use serde_json::Value;
use serde_json::json;
use std::collections::BTreeSet;
use std::path::Path;

const HOT: &str = "VDD";
const RETURN: &str = "GND";
/// Difference from the reference accepted, per cent: -2.8 to 10.6 when set.
const BAND_PCT: std::ops::Range<f64> = -5.0..13.0;
/// The loop of `cmp-u4-a` from U4 through R1 at 60 MHz by Palace 0.19 (pH):
/// solid copper with a surface impedance, second-order elements, both parts as
/// flat strips on their pads' facing edges.
const PALACE_PH: f64 = 424.4;

/// The loop from `port` through the short R1 at `f_hz` on a case's board (pH);
/// `ideal` as in [`Devices::ideal`].
fn inductance(bundle: &Path, port: &str, (ideal, f_hz): (bool, f64)) -> f64 {
    let bytes = std::fs::read(bundle).unwrap();
    let reader = EngineBundle::open(&bytes).unwrap();
    let geometry = reader.geometry().unwrap();
    let part = |name: &str| {
        let pads = [("1", HOT), ("2", RETURN)].map(|(p, n)| (p.to_owned(), n.to_owned()));
        let class = PartClass::Capacitor;
        let pads = pads.into_iter().collect();
        (name.to_owned(), Part { class, pads })
    };
    let mut board = Board::of([part(port), part("R1")].into_iter().collect(), &[]);
    let nets = BTreeSet::from([HOT, RETURN].map(str::to_owned));
    board.place(board::lowered(&geometry, &nets).unwrap());
    let hot = HotLoop {
        topology: Topology::Buck,
        hot_net: HOT.into(),
        switch_net: "SW".into(),
        return_net: RETURN.into(),
        inductors: Vec::new(),
        cell: Cell::Integrated(Switch {
            part: port.into(),
            upper: vec!["1".into()],
            lower: vec!["2".into()],
        }),
        capacitors: vec!["R1".into()],
    };
    let setup: SimSetup = serde_json::from_value(json!({
        "schema": "prism.sim.setup", "version": "a0", "name": "t",
        "bundle": {"board_id": "main"}, "analyses": []
    }))
    .unwrap();
    let mut request = Request {
        a: serde_json::from_value(json!({
            "id": "l", "kind": "loop-inductance", "converters": ["u1"],
            "frequencies": {"kind": "list", "values_hz": [f_hz]}
        }))
        .unwrap(),
        margin_nm: 15e6,
        budget: 6000,
        defaults: sim_contracts::Defaults::default(),
    };
    let electrics = Electrics::new(&setup, &geometry, &board.model, &mut request.defaults).unwrap();
    let mut devices = switches(&board, &hot);
    devices.capacitors = vec![board.capacitor("R1", &hot)];
    devices.ideal = ideal;
    let frame = Frame::new(&board, &devices, &request);
    let window = frame.window(&hot, &[], &request);
    let copper = electrics.copper(&board.model);
    let region = region::build(&copper, &window).unwrap();
    let stage = Stage::solve(region, devices, 0, &[f_hz]).unwrap();
    let answer = stage.answer(0, &[SHORT], &[]).unwrap();
    answer.inductance_h * 1e12
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow without optimisation")]
fn loops_on_real_boards_agree_with_a_filament_solver() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let cases = std::fs::read(root.join("fixtures/golden/ac-cell/cases.json")).unwrap();
    let cases: Value = serde_json::from_slice(&cases).unwrap();
    let cases = cases.get("cases").unwrap_or(&cases).as_object().unwrap();
    let mut compared = 0;
    for (name, case) in cases {
        for o in case["oracle"].as_array().into_iter().flatten() {
            let port = o["term"][0].as_str().unwrap();
            if o["term"][1] != port {
                continue;
            }
            let bundle = root.join(case["bundle"].as_str().unwrap());
            let own = inductance(&bundle, port, (true, 1e6));
            let reference = o["fasthenry_ph"].as_f64().unwrap();
            let off = 100.0 * (own / reference - 1.0);
            eprintln!("{name} {port}: {own:.1} pH, reference {reference:.1}, {off:+.1} %");
            compared += 1;
            assert!(BAND_PCT.contains(&off), "{name} {port}: {off:+.1} %");
        }
    }
    assert!(compared >= 12, "{compared} cases with a reference");
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow without optimisation")]
fn an_oracle_loop_with_parts_on_their_pads_agrees_with_a_3d_field_solver() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bundle = root.join("fixtures/compare/cmp-u4-a/board.prism");
    let own = inductance(&bundle, "U4", (false, 6e7));
    let off = 100.0 * (own / PALACE_PH - 1.0);
    eprintln!("cmp-u4-a U4: {own:.1} pH, reference {PALACE_PH}, {off:+.1} %");
    assert!((-12.0..12.0).contains(&off), "{off:+.1} %");
}
