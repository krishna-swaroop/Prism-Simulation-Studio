//! Temperatures through an analysis's phases: warm-ups against brute force
//! and against the steady state, overloads against their limits, cycles, and
//! copper that is loaded in one phase only.

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;
#[path = "support/voxel.rs"]
mod voxel;

use board_thermal::ThermalError;
use board_thermal::engine::{self, Run};
use dc_grid::engine::Observer;
use prism_bundle::EngineBundle;
use serde_json::{Value, json};
use sim_contracts::{ComponentPeak, Finding, SimSetup, ThermalOverTimeSummary};
use support::repo_root;
use voxel::Piece;

struct Quiet;

impl Observer for Quiet {
    fn stage(&mut self, _: &str) {}
    fn fraction(&mut self, _: f64, _: &str) {}
}

const SCREWED: &str = "fixtures/thermal/held-board/board.prism";
const POWERED: &str = "fixtures/compare/cmp-usb-pd/board.prism";

fn bytes(board: &str) -> Vec<u8> {
    std::fs::read(repo_root().join(board)).expect("bundle")
}

fn run(board: &str, setup: &Value) -> Result<Run, ThermalError> {
    let setup: SimSetup = serde_json::from_value(setup.clone()).expect("setup");
    let bytes = bytes(board);
    let bundle = EngineBundle::open(&bytes).expect("open");
    let geometry = bundle.geometry().expect("geometry");
    let analysis = setup.analysis("heat").expect("analysis");
    engine::run(&setup, analysis, &geometry, &mut Quiet)
}

/// U1 gives off 1 W on the board of `tests/mounts.rs`, held at 20 C by a
/// screw in each corner hole; long steps, for speed.
fn screwed(emissivity: f64, over_time: &Value) -> Value {
    let face = json!({"convection": {"kind": "none"}, "emissivity": emissivity});
    let hole = |part: &str| json!({"component": part, "contact_diameter_m": 5.5e-3});
    json!({
        "schema": "prism.sim.setup", "version": "a0", "name": "held",
        "bundle": {"board_id": "main"},
        "part_facts": {"main:U1": {"dissipation_w": 1.0}},
        "thermal_environment": {"medium": "vacuum", "ambient_c": 20.0,
            "top": face, "bottom": face,
            "mounts": [{"id": "screws", "temperature_c": 20.0, "resistance_k_per_w": 1.0,
                        "region": {"holes": [hole("main:H1"), hole("main:H2")]}}]},
        "analyses": [{"id": "heat", "kind": "thermal", "over_time": over_time,
                      "settings": {"over_time": {"tolerance_k": 0.4}}}]
    })
}

fn over_time(run: &Run) -> &ThermalOverTimeSummary {
    run.summary.over_time.as_ref().expect("over time")
}

fn peak(run: &Run) -> &ComponentPeak {
    &over_time(run).components[0]
}

fn found<'a>(run: &'a Run, kind: &str) -> Vec<&'a Finding> {
    let all = run.summary.findings.iter().flatten();
    all.filter(|f| f.kind == kind).collect()
}

fn warned(run: &Run, code: &str) -> bool {
    run.warnings.iter().any(|w| w.code == code)
}

#[test]
fn a_warm_up_agrees_with_the_voxels() {
    // Phases that end at the times compared.
    let times = [0.1, 1.0, 10.0];
    let mut before = 0.0;
    let phases = times.map(|t| {
        let phase = json!({"id": format!("to-{t}"), "duration_s": t - before});
        before = t;
        phase
    });
    let mut setup = screwed(0.0, &json!({"phases": phases}));
    setup["analyses"][0]["settings"] = Value::Null;
    let run = run(SCREWED, &setup).expect("run");
    let setup: SimSetup = serde_json::from_value(setup).expect("setup");
    let piece = Piece::new(&bytes(SCREWED), &setup, None);
    let voxels = piece.voxels_over_time((&setup, 0.0), (0.2e-3, 0.1e-3), (&times, 1));
    println!("{:?}", run.realization.over_time);
    let ends = over_time(&run).phases.iter().zip(voxels);
    let off: Vec<f64> = ends
        .map(|(phase, rise)| {
            let own = phase.board_c - 20.0;
            let off = 100.0 * (own / rise - 1.0);
            println!(
                "{:>5} s: {own:.2} K against {rise:.2} K, {off:+.1} %",
                phase.end_s
            );
            off
        })
        .collect();
    // Voxels this size read high, the most at first. At 0.1 mm they give
    // 29.4, 81.3 and 140.7 K: the engine is 5, 1 and 1 % under those.
    assert!(off.iter().all(|o| (-12.0..2.0).contains(o)), "{off:?}");
}

#[test]
fn a_long_warm_up_ends_in_the_steady_state() {
    let setup = screwed(
        0.8,
        &json!({"phases": [{"id": "on", "duration_s": 20_000.0}]}),
    );
    let run = run(SCREWED, &setup).expect("run");
    let (s, o) = (&run.summary, over_time(&run));
    println!("{o:?}\n{:?}", run.realization.over_time);
    assert!((o.board.max_temperature_c - s.max_temperature_c).abs() < 0.1);
    assert_eq!((o.start.as_str(), o.duration_s), ("ambient", 20_000.0));
    assert!((o.phases[0].heat_w - 1.0).abs() < 1e-9);
    assert!(o.cycle_drift_k.is_none());
    // Started there it stays there.
    let mut still = setup;
    still["analyses"][0]["over_time"]["start"] = json!("steady");
    let run = self::run(SCREWED, &still).expect("run");
    let record = run.over_time.as_ref().expect("record");
    for row in &record.rows {
        assert!((row.board_c - s.max_temperature_c).abs() < 0.05);
    }
    assert!(warned(&run, "part-heat-capacity-unknown"));
}

#[test]
fn an_overload_is_told_by_when_it_passes_the_limit() {
    // 60 s at five times the power, from the steady state at 1 W.
    let mut setup = screwed(
        0.8,
        &json!({"start": "steady", "phases": [
            {"id": "overload", "duration_s": 60.0,
             "part_power": [{"component": "main:U1", "power_w": 5.0}]},
            {"id": "rest", "duration_s": 60.0}]}),
    );
    let plain = run(SCREWED, &setup).expect("run");
    let (from, top) = (
        plain.summary.max_temperature_c,
        over_time(&plain).board.max_temperature_c,
    );
    assert!(top > from + 10.0);
    assert!(over_time(&plain).board.over_limit_from_s.is_none());
    // A limit half way up: judged by the time it is passed.
    let limit = 0.5 * (from + top);
    setup["limits"] = json!({"board_c": limit});
    let run = run(SCREWED, &setup).expect("run");
    let o = over_time(&run);
    println!("{o:?}");
    assert_eq!(run.summary.verdict.as_deref(), Some("pass"));
    assert_eq!(o.board.verdict.as_deref(), Some("fail"));
    assert_eq!(o.board.at_s, 60.0);
    let at = o.board.over_limit_from_s.expect("passed");
    let rows = &run.over_time.as_ref().expect("record").rows;
    let after = rows.iter().find(|r| r.t_s >= at).expect("row");
    let before = rows.iter().rfind(|r| r.t_s < at).expect("row");
    assert!(before.board_c <= limit && limit <= after.board_c);
    let told = found(&run, "board-too-hot-over-time");
    println!("{}", told[0].text);
    assert!(told[0].text.contains("during overload"));
    assert_eq!(told[0].at_s, Some(at));
}

#[test]
fn a_part_that_takes_heat_itself_warms_up_later() {
    let with = |capacity: Value| {
        let mut s = screwed(0.0, &json!({"phases": [{"id": "on", "duration_s": 2.0}]}));
        let facts = &mut s["part_facts"]["main:U1"];
        facts["thermal"] = json!({"kind": "two-resistor",
            "theta_jc_k_per_w": 5.0, "theta_jb_k_per_w": 20.0});
        facts["heat_capacity_j_per_k"] = capacity;
        let run = run(SCREWED, &s).expect("run");
        (
            peak(&run).junction_c.expect("junction"),
            run.summary.components[0].junction_c.expect("junction"),
            warned(&run, "part-heat-capacity-unknown"),
        )
    };
    let (light, steady, told) = with(Value::Null);
    let (heavy, same, silent) = with(json!(0.5));
    println!("junction after 2 s: {light:.1} C bare, {heavy:.1} C with 0.5 J/K");
    assert!(told && !silent);
    assert!((steady - same).abs() < 1e-9);
    // 5 K/W to the case: it holds the junction back by that much and more.
    assert!(heavy < light - 5.0);
}

#[test]
fn a_cycle_from_its_average_has_nearly_settled() {
    // A duty cycle of a quarter, far shorter than the board takes to warm up.
    let cycle = |start: &str, repeat: u32| {
        json!({"start": start, "repeat": repeat, "phases": [
            {"id": "on", "duration_s": 1.0,
             "part_power": [{"component": "main:U1", "power_w": 4.0}]},
            {"id": "off", "duration_s": 3.0,
             "part_power": [{"component": "main:U1", "power_w": 0.0}]}]})
    };
    let cold = run(SCREWED, &screwed(0.8, &cycle("ambient", 2))).expect("run");
    let warm = run(SCREWED, &screwed(0.8, &cycle("average", 4))).expect("run");
    let drift = |r: &Run| over_time(r).cycle_drift_k.expect("drift");
    println!(
        "drift {:.2} K cold, {:.2} K warm",
        drift(&cold),
        drift(&warm)
    );
    assert!(drift(&cold) > 2.0 && drift(&warm) < 1.0);
    assert_eq!(found(&cold, "cycle-not-settled").len(), 1);
    assert!(found(&warm, "cycle-not-settled").is_empty());
    // The mean of the cycle is the steady state at 1 W; its top is above it.
    let steady = warm.summary.max_temperature_c;
    let o = over_time(&warm);
    assert!(o.phases[0].board_c > steady + 1.0 && o.phases[1].board_c < steady);
    assert_eq!((o.phases[0].start_s, o.phases[1].end_s), (12.0, 16.0));
}

#[test]
fn what_holds_the_board_can_change() {
    // Nothing gives off heat: the board follows its screws.
    let phases = json!([
        {"id": "warm", "duration_s": 20_000.0, "held": [{"mount": "screws", "temperature_c": 50.0}],
         "part_power": [{"component": "main:U1", "power_w": 0.0}]},
        {"id": "back", "duration_s": 20_000.0,
         "part_power": [{"component": "main:U1", "power_w": 0.0}]}]);
    let run = run(SCREWED, &screwed(0.0, &json!({"phases": phases}))).expect("run");
    let ends: Vec<f64> = over_time(&run).phases.iter().map(|p| p.board_c).collect();
    assert!(
        (ends[0] - 50.0).abs() < 0.1 && (ends[1] - 20.0).abs() < 0.1,
        "{ends:?}"
    );
}

#[test]
fn a_phase_that_makes_no_sense_is_refused() {
    let one = |phase: Value| json!({"phases": [phase]});
    let cases = [
        (
            one(json!({"id": "a", "duration_s": 1.0, "loads": [{"load": "x", "current_a": 1.0}]})),
            "no load x",
        ),
        (
            one(
                json!({"id": "a", "duration_s": 1.0, "held": [{"mount": "x", "temperature_c": 1.0}]}),
            ),
            "holds x",
        ),
        (
            one(json!({"id": "a", "duration_s": 1.0, "held": [{"temperature_c": 1.0}]})),
            "either a mount or a component",
        ),
        (
            one(json!({"id": "a", "duration_s": 1.0,
             "part_power": [{"component": "main:U7", "power_w": 1.0}]})),
            "main:U7",
        ),
        (
            json!({"phases": [{"id": "a", "duration_s": 1.0}, {"id": "a", "duration_s": 1.0}]}),
            "two phases a",
        ),
    ];
    for (over_time, why) in cases {
        let refused = run(SCREWED, &screwed(0.8, &over_time)).err();
        let text = refused.expect("refused").to_string();
        assert!(text.contains(why), "{text}");
    }
}

/// VBUS from U1 to U2, 2 A in the tree; the copper is the only heat.
fn powered(over_time: &Value) -> Value {
    let face = json!({"convection": {"kind": "natural", "orientation": "horizontal"},
        "emissivity": 0.9});
    json!({
        "schema": "prism.sim.setup", "version": "a0", "name": "powered",
        "bundle": {"board_id": "main"},
        "rails": [{"id": "vbus", "net": "main:VBUS", "voltage_v": 5.0}],
        "terminals": [
            {"id": "u1", "positive": ["main:U1.1"], "reference": ["main:U1.2"]},
            {"id": "u2", "positive": ["main:U2.1"], "reference": ["main:U2.2"]}],
        "sources": [{"id": "in", "rail": "vbus", "terminal": "u1"}],
        "loads": [{"id": "out", "rail": "vbus", "terminal": "u2", "current_a": 2.0,
                   "distribution": "uniform", "component": "main:U2"}],
        "part_facts": {"main:U2": {"dissipation_w": 0.0}},
        "thermal_environment": {"medium": "air", "ambient_c": 25.0, "top": face, "bottom": face},
        "analyses": [{"id": "dc", "kind": "dc-drop", "rails": ["vbus"]},
                     {"id": "heat", "kind": "thermal", "dc": "dc", "over_time": over_time}]
    })
}

#[test]
fn copper_loss_follows_a_phases_current_and_its_own_temperature() {
    let setup = powered(&json!({"start": "steady", "phases": [
        {"id": "same", "duration_s": 100.0},
        {"id": "double", "duration_s": 20_000.0, "loads": [{"load": "out", "current_a": 4.0}]}]}));
    let run = run(POWERED, &setup).expect("run");
    let s = &run.summary;
    let o = over_time(&run);
    println!("{o:?}\n{:?}", s.energy_balance);
    // As it stands, nothing moves.
    let base = s.energy_balance.sources_w;
    assert!((o.phases[0].board_c - s.max_temperature_c).abs() < 0.02);
    assert!((o.phases[0].heat_w / base - 1.0).abs() < 1e-3);
    // Four times the loss, and more as the copper has warmed.
    let ratio = o.phases[1].heat_w / base;
    assert!(ratio > 4.0, "{ratio}");
    assert!(warned(&run, "phase-heat-stated"));
    // Where it ends is where the steady coupling at 4 A gets to.
    let mut direct = powered(&Value::Null);
    direct["loads"][0]["current_a"] = json!(4.0);
    let direct = self::run(POWERED, &direct).expect("run").summary;
    let rise = direct.max_temperature_c - 25.0;
    println!("{rise:.3} K coupled at 4 A, {ratio:.4} times the loss");
    assert!((o.phases[1].board_c - direct.max_temperature_c).abs() < 0.01 * rise + 0.05);
    assert!((o.phases[1].heat_w / direct.energy_balance.sources_w - 1.0).abs() < 0.01);
}

#[test]
fn a_converter_over_its_rating_and_molten_solder_are_said_first() {
    let mut setup = powered(&json!({"start": "steady", "phases": [
        {"id": "surge", "duration_s": 2_000.0, "loads": [{"load": "out", "current_a": 4.0}]},
        {"id": "less", "duration_s": 10.0, "loads": [{"load": "out", "current_a": 3.5}]}]}));
    setup["rails"]
        .as_array_mut()
        .expect("rails")
        .push(json!({"id": "vin", "net": "main:VIN", "voltage_v": 9.0}));
    setup["converters"] = json!([{"id": "ldo", "component": "main:U1", "input_rail": "vin",
        "input_terminal": "u1", "output_source": "in", "kind": "linear",
        "max_output_current_a": 3.0}]);
    setup["analyses"][1]
        .as_object_mut()
        .expect("analysis")
        .remove("dc");
    let run = run(POWERED, &setup).expect("run");
    let findings = run.summary.findings.as_ref().expect("findings");
    println!("{}\n{}", findings[0].text, findings[1].text);
    assert_eq!(findings[0].kind, "converter-over-rated");
    assert!(
        findings[0]
            .text
            .contains("U1 would have to give 4.00 A during surge, over the 3.00 A")
    );
    assert_eq!(found(&run, "converter-over-rated").len(), 1);
    assert_eq!(findings[1].kind, "past-solder-melting");
    assert!(
        findings[1]
            .text
            .contains("U1 is the hottest part, with 16.00 W")
    );
}
