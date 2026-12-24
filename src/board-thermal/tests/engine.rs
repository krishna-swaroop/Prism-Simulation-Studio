//! The engine on a real bundle (`fixtures/compare/cmp-usb-pd`): a four-layer
//! 40 x 20 mm board, U1 at one end of a VBUS pour and U2 at the other.

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;

use board_thermal::ThermalError;
use board_thermal::engine::{self, Run};
use dc_grid::engine::Observer;
use prism_bundle::EngineBundle;
use serde_json::{Value, json};
use sim_contracts::{ComponentTemperature, Finding, SimSetup};
use support::repo_root;

struct Quiet;

impl Observer for Quiet {
    fn stage(&mut self, _: &str) {}
    fn fraction(&mut self, _: f64, _: &str) {}
}

fn still_air() -> Value {
    json!({"convection": {"kind": "natural", "orientation": "horizontal"}, "emissivity": 0.9})
}

/// U1 feeds VBUS; U2 draws 1.5 A of it at 5 V, given as 0.4 W of heat.
fn setup() -> Value {
    json!({
        "schema": "prism.sim.setup", "version": "a0", "name": "heat",
        "bundle": {"board_id": "main"},
        "rails": [{"id": "vbus", "net": "main:VBUS", "voltage_v": 5.0, "tolerance_pct": 5.0}],
        "terminals": [
            {"id": "u1", "positive": ["main:U1.1"], "reference": ["main:U1.2"]},
            {"id": "u2", "positive": ["main:U2.1"], "reference": ["main:U2.2"]}],
        "sources": [{"id": "in", "rail": "vbus", "terminal": "u1"}],
        "loads": [{"id": "out", "rail": "vbus", "terminal": "u2", "current_a": 1.5,
                   "distribution": "uniform", "component": "main:U2"}],
        "part_facts": {"main:U2": {"dissipation_w": 0.4, "max_junction_c": 125.0,
            "thermal": {"kind": "two-resistor", "theta_jc_k_per_w": 20.0,
                        "theta_jb_k_per_w": 15.0}}},
        "limits": {"board_c": 105.0},
        "thermal_environment": {"medium": "air", "ambient_c": 25.0,
            "top": still_air(), "bottom": still_air()},
        "analyses": [
            {"id": "dc", "kind": "dc-drop", "rails": ["vbus"]},
            {"id": "heat", "kind": "thermal"},
            {"id": "heat-dc", "kind": "thermal", "dc": "dc"}]
    })
}

fn run(setup: &Value, analysis: &str) -> Result<Run, ThermalError> {
    let setup: SimSetup = serde_json::from_value(setup.clone()).expect("setup");
    let path = repo_root().join("fixtures/compare/cmp-usb-pd/board.prism");
    let bytes = std::fs::read(path).expect("bundle");
    let bundle = EngineBundle::open(&bytes).expect("open");
    let geometry = bundle.geometry().expect("geometry");
    let analysis = setup.analysis(analysis).expect("analysis");
    engine::run(&setup, analysis, &geometry, &mut Quiet)
}

fn part<'a>(run: &'a Run, name: &str) -> &'a ComponentTemperature {
    let mut parts = run.summary.components.iter();
    parts.find(|c| c.component == name).expect("part")
}

fn found<'a>(run: &'a Run, kind: &str) -> Vec<&'a Finding> {
    let all = run.summary.findings.iter().flatten();
    all.filter(|f| f.kind == kind).collect()
}

#[test]
fn a_part_heats_the_board_and_the_heat_balances() {
    let started = std::time::Instant::now();
    let run = run(&setup(), "heat").expect("run");
    println!(
        "{:.2} s; {:?}\n{:#?}",
        started.elapsed().as_secs_f64(),
        run.realization.mesh,
        run.summary
    );
    let s = &run.summary;
    assert!((s.energy_balance.sources_w - 0.4).abs() < 1e-12);
    assert!(s.energy_balance.relative_error.abs() < 1e-6);
    assert!(run.realization.mesh.converged);
    let u2 = part(&run, "main:U2");
    assert_eq!(u2.heat_from.as_deref(), Some("dissipation"));
    assert_eq!(u2.verdict.as_deref(), Some("pass"));
    let (tj, tc) = (u2.junction_c.expect("junction"), u2.case_c.expect("case"));
    assert!(tj > tc && tj > u2.board_c.expect("board"));
    assert!((u2.margin_k.expect("margin") - (125.0 - tj)).abs() < 1e-9);
    assert_eq!(s.verdict.as_deref(), Some("pass"));
    assert!(s.coupling.is_none());
    // Every slice was on the engine's defaults, and one warning per material
    // names its slices.
    let assumed = run.warnings.iter();
    let assumed = assumed.filter(|w| w.code == "thermal-material-assumed");
    let named: Vec<usize> = assumed.flat_map(|w| w.refs.iter().map(Vec::len)).collect();
    assert!(named.len() <= 3, "{named:?}");
    assert_eq!(named.iter().sum::<usize>(), run.realization.slices.len());
    assert!(
        run.realization
            .slices
            .iter()
            .all(|x| x.source == "engine-default")
    );
    assert_eq!(found(&run, "board-hottest")[0].objects, ["main:U2"]);
}

#[test]
fn copper_loss_adds_heat_and_heat_adds_copper_loss() {
    let started = std::time::Instant::now();
    let plain = run(&setup(), "heat").expect("run");
    let run = run(&setup(), "heat-dc").expect("run");
    println!("{:.2} s", started.elapsed().as_secs_f64());
    let c = run.summary.coupling.as_ref().expect("coupling");
    let loss = c.dc.copper_loss_w.expect("loss");
    println!("{} passes, loss {loss} W", c.iterations);
    assert!(c.converged && c.iterations >= 2);
    assert!(loss > 0.0);
    let balance = &run.summary.energy_balance;
    assert!(
        (balance.sources_w - 0.4 - loss).abs() < 1e-3 * loss,
        "{balance:?}"
    );
    assert!(balance.relative_error.abs() < 1e-6);
    assert!(run.summary.max_temperature_c > plain.summary.max_temperature_c);
}

#[test]
fn a_board_that_cannot_lose_heat_is_refused() {
    let closed = json!({"convection": {"kind": "none"}, "emissivity": 0.0});
    let mut s = setup();
    s["thermal_environment"]["top"] = closed.clone();
    s["thermal_environment"]["bottom"] = closed;
    let error = run(&s, "heat").err().expect("refused");
    assert_eq!(error.code(), "no-heat-path");
    assert!(error.to_string().contains("no path for heat to leave"));
    // A bolted corner is a way out, in a vacuum too.
    s["thermal_environment"]["medium"] = json!("vacuum");
    s["thermal_environment"]["mounts"] = json!([{"id": "bolt", "temperature_c": 20.0,
        "resistance_k_per_w": 2.0, "region": {"pads": ["main:U1.2"]}}]);
    let cooled = run(&s, "heat").expect("run");
    assert!(cooled.summary.energy_balance.relative_error.abs() < 1e-6);
    // No environment at all, and no emissivity anywhere.
    s.as_object_mut()
        .expect("setup")
        .remove("thermal_environment");
    let error = run(&s, "heat").err().expect("refused");
    assert_eq!(error.code(), "no-thermal-environment");
    let mut s = setup();
    s["thermal_environment"]["top"]
        .as_object_mut()
        .expect("top")
        .remove("emissivity");
    let error = run(&s, "heat").err().expect("refused");
    assert!(error.to_string().contains("emissivity"), "{error}");
}

fn junction(setup: &Value) -> f64 {
    let run = run(setup, "heat").expect("run");
    part(&run, "main:U2").junction_c.expect("junction")
}

#[test]
fn a_case_cools_by_its_own_size_and_sides() {
    let mut s = setup();
    let unknown = run(&s, "heat").expect("run");
    let warned = |r: &Run| r.warnings.iter().any(|w| w.code == "part-body-unknown");
    assert!(warned(&unknown));
    let mut with = |height: f64| {
        s["part_facts"]["main:U2"]["body"] = json!({"x_mm": 5.0, "y_mm": 4.0, "height_mm": height});
        junction(&s)
    };
    let (flat, tall) = (with(0.5), with(4.0));
    assert!(tall < flat - 0.1, "{tall} against {flat}");
    assert!(!warned(&run(&s, "heat").expect("run")));
}

#[test]
fn a_board_loses_heat_from_its_edges_unless_told_not_to() {
    let mut s = setup();
    let open = junction(&s);
    s["thermal_environment"]["edges"] = json!({"convection": {"kind": "none"}, "emissivity": 0.0});
    let sealed = junction(&s);
    assert!(sealed > open + 0.1, "{sealed} against {open}");
}

/// A junction joined to its pads and its case: the same part said two ways.
#[test]
fn a_pad_model_with_a_case_is_the_two_resistor_model() {
    let mut s = setup();
    let two = junction(&s);
    s["part_facts"]["main:U2"]["thermal"] = json!({"kind": "pad-resolved",
        "groups": [{"pads": ["main:U2.1", "main:U2.2"], "theta_k_per_w": 15.0}],
        "theta_jc_k_per_w": 20.0});
    let pads = junction(&s);
    assert!((pads - two).abs() < 0.2, "{pads} against {two}");
}

/// With fixed coefficients the board is linear, so what the table says a watt
/// does is what a watt more does.
#[test]
fn the_table_of_who_heats_whom_holds() {
    let face = json!({"convection": {"kind": "fixed", "h_w_per_m2k": 15.0}, "emissivity": 0.0});
    let mut s = setup();
    for side in ["top", "bottom"] {
        s["thermal_environment"][side] = face.clone();
    }
    let model = s["part_facts"]["main:U2"]["thermal"].clone();
    s["part_facts"]["main:U1"] = json!({"dissipation_w": 0.2, "thermal": model});
    let before = run(&s, "heat-dc").expect("run").summary;
    let [u1, u2] = &before.heating[..] else {
        panic!("{:?}", before.heating);
    };
    assert_eq!([&u1.component, &u2.component], ["main:U1", "main:U2"]);
    assert!((u1.by[1].k_per_w - u2.by[0].k_per_w).abs() < 1e-3 * u1.by[1].k_per_w);
    assert!(u1.by[0].k_per_w > 2.0 * u1.by[1].k_per_w);
    for part in [u1, u2] {
        assert!(part.held_k.abs() < 0.1, "{part:?}");
        assert!(part.copper_loss_k > 0.0, "{part:?}");
    }
    let plain = run(&s, "heat").expect("run").summary;
    s["part_facts"]["main:U1"]["dissipation_w"] = json!(1.2);
    let after = run(&s, "heat").expect("run").summary;
    for i in 0..2 {
        let more = after.heating[i].rise_k - plain.heating[i].rise_k;
        let told = plain.heating[i].by[0].k_per_w;
        assert!((more / told - 1.0).abs() < 0.01, "{more} against {told}");
    }
}
