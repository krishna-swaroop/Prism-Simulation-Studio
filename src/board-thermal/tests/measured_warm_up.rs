//! Six boards with two transistors each, one heated and one not, measured
//! from a tenth of a second to an hour (`fixtures/measured/warm_up.json`).

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;

use board_thermal::engine;
use dc_grid::engine::Observer;
use prism_bundle::EngineBundle;
use rayon::prelude::*;
use serde_json::{Value, json};
use sim_contracts::SimSetup;
use support::repo_root;

const POWER_W: f64 = 2.0;

struct Quiet;

impl Observer for Quiet {
    fn stage(&mut self, _: &str) {}
    fn fraction(&mut self, _: f64, _: &str) {}
}

fn numbers(v: &Value) -> Vec<f64> {
    let v = v.as_array().expect("list");
    v.iter().map(|x| x.as_f64().expect("number")).collect()
}

/// A TO-263: 0.35 K/W to the tab from its datasheet, and 3 mm of mould
/// compound over the chip. Nothing states its heat capacity.
fn transistor(refdes: &str, power_w: f64) -> Value {
    json!({
        "dissipation_w": power_w, "emissivity": 0.9,
        "body": {"x_mm": 10.2, "y_mm": 9.0, "height_mm": 4.4},
        "thermal": {"kind": "pad-resolved", "theta_jc_k_per_w": 42.0,
            "groups": [{"pads": [format!("{refdes}.4")], "theta_k_per_w": 0.35}]}
    })
}

/// As it was measured: hot and settled, then switched off.
fn setup(t_s: &[f64]) -> SimSetup {
    let face =
        json!({"convection": {"kind": "natural", "orientation": "horizontal"}, "emissivity": 0.9});
    let mut before = 0.0;
    let phase = |(k, t): (usize, &f64)| {
        let phase = json!({"id": format!("off-{k}"), "duration_s": t - before,
            "part_power": [{"component": "main:M1", "power_w": 0.0}]});
        before = *t;
        phase
    };
    let phases: Vec<Value> = t_s.iter().enumerate().map(phase).collect();
    let laminate = json!({"conductivity_w_per_mk": 0.8, "conductivity_z_w_per_mk": 0.35, "source": "datasheet"});
    let setup = json!({
        "schema": "prism.sim.setup", "version": "a0", "name": "bench",
        "bundle": {"board_id": "main"},
        "materials": {"slices": {"main:dielectric.1": {"thermal": laminate}}},
        "part_facts": {"main:M1": transistor("main:M1", POWER_W), "main:M2": transistor("main:M2", 0.0)},
        "thermal_environment": {"medium": "air", "ambient_c": 25.0, "top": face, "bottom": face},
        "analyses": [{"id": "heat", "kind": "thermal", "over_time": {"start": "steady", "phases": phases}}]
    });
    serde_json::from_value(setup).expect("setup")
}

/// How far each transistor has cooled at each time, per watt: heated, neighbour.
fn cooled(board: &str, t_s: &[f64]) -> [Vec<f64>; 2] {
    let setup = setup(t_s);
    let path = repo_root().join(format!("fixtures/measured/{board}.prism"));
    let bytes = std::fs::read(path).expect("bundle");
    let bundle = EngineBundle::open(&bytes).expect("open");
    let geometry = bundle.geometry().expect("geometry");
    let analysis = setup.analysis("heat").expect("analysis");
    let run = engine::run(&setup, analysis, &geometry, &mut Quiet).expect("run");
    let record = run.over_time.expect("record");
    ["main:M1", "main:M2"].map(|part| {
        let part = record.parts.iter().position(|p| p.reference == part);
        let part = part.expect("part");
        let junction = |r: &board_thermal::record::Row| r.parts[part].junction.expect("junction");
        let hot = junction(&record.rows[0]);
        let ends = record.rows.iter().filter(|r| r.ends_phase);
        ends.map(|r| (hot - junction(r)) / POWER_W).collect()
    })
}

/// The boards without vias read high: their wires carried off heat that the
/// board could not, and nothing says how much.
#[test]
fn two_transistors_cool_as_they_did_on_the_bench() {
    let path = repo_root().join("fixtures/measured/warm_up.json");
    let bench: Value = serde_json::from_slice(&std::fs::read(path).expect("read")).expect("bench");
    let t_s = numbers(&bench["t_s"]);
    let boards = bench["boards"].as_array().expect("boards");
    let own: Vec<_> = boards
        .par_iter()
        .map(|b| cooled(b["board"].as_str().expect("name"), &t_s))
        .collect();
    let row = |v: &[f64]| v.iter().map(|x| format!("{x:7.2}")).collect::<String>();
    println!("{:22}{}", "after, s", row(&t_s));
    for (board, [heated, neighbour]) in boards.iter().zip(own) {
        let known = numbers(&board["own_k_per_w"]);
        let beside = numbers(&board["neighbour_k_per_w"]);
        println!("{}", board["board"]);
        println!(
            "{:22}{}\n{:22}{}",
            "  heated",
            row(&heated),
            "  measured",
            row(&known)
        );
        println!(
            "{:22}{}\n{:22}{}",
            "  neighbour",
            row(&neighbour),
            "  measured",
            row(&beside)
        );
        for ((t, own), known) in t_s.iter().zip(&heated).zip(&known) {
            // Below a second what counts is inside the package.
            let (low, high) = if *t < 1.0 { (0.9, 1.5) } else { (0.9, 1.4) };
            assert!(
                (low..high).contains(&(own / known)),
                "{t} s: {own:.2} K/W against {known:.2}"
            );
        }
        let (own, known) = (heated[t_s.len() - 1], known[t_s.len() - 1]);
        assert!(
            (-0.05..0.20).contains(&(own / known - 1.0)),
            "settled: {own:.1} K/W against {known:.1}"
        );
        let (own, known) = (neighbour[t_s.len() - 1], beside[t_s.len() - 1]);
        assert!(
            (own / known - 1.0).abs() < 0.15,
            "neighbour: {own:.1} K/W against {known:.1}"
        );
    }
}
