//! `board-thermal` end to end: the built worker on a staged job with a real
//! bundle (`fixtures/compare/cmp-deep-stack`, ten layers, 50 x 40 mm).

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

use prism_bundle::manifest::sha256_hex;
use serde_json::{Value, json};
use sim_contracts::{
    AnalysisRealization, AnalysisSummary, ComponentTemperature, ResultField, SeriesValues,
    SimResult, ThermalSummary, quantity_pack,
};
use std::path::{Path, PathBuf};
use std::process::Command;

/// A staged job and what the worker made of it.
struct Job {
    root: PathBuf,
    progress: Vec<Value>,
    result: SimResult,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Runs `analysis` of `setup` in its own workspace, `name`.
fn run(name: &str, setup: &Value, analysis: &str) -> Job {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    if root.exists() {
        std::fs::remove_dir_all(&root).expect("the last run's results");
    }
    std::fs::create_dir_all(&root).expect("workspace");
    let bundle = repo_root().join("fixtures/compare/cmp-deep-stack/board.prism");
    let bundle = std::fs::read(bundle).expect("bundle");
    let setup = serde_json::to_vec(setup).expect("setup");
    let job = json!({
        "schema": "prism.sim.job", "version": "a0", "job_id": name,
        "engine": {"id": "board-thermal"},
        "bundle": {"path": "board.prism", "sha256": sha256_hex(&bundle)},
        "setup": {"path": "setup.json", "sha256": sha256_hex(&setup)},
        "analysis_id": analysis,
    });
    std::fs::write(root.join("board.prism"), bundle).expect("write");
    std::fs::write(root.join("setup.json"), setup).expect("write");
    let job_path = root.join("job.json");
    std::fs::write(&job_path, job.to_string()).expect("write");
    let started = std::time::Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_sim-worker"))
        .arg("run")
        .arg(&job_path)
        .output()
        .expect("worker");
    println!("{name}: {:.2} s", started.elapsed().as_secs_f64());
    let lines = String::from_utf8(output.stdout).expect("utf-8");
    let progress = lines
        .lines()
        .map(|l| serde_json::from_str(l).expect("progress line"));
    let progress: Vec<Value> = progress.collect();
    let result = std::fs::read(root.join("out/result.json"));
    let result = result.unwrap_or_else(|e| panic!("no result ({e}): {:?}", progress.last()));
    Job {
        progress,
        result: serde_json::from_slice(&result).expect("result"),
        root,
    }
}

impl Job {
    fn summary(&self) -> &ThermalSummary {
        let last = self.progress.last();
        match &self.result.summary {
            Some(AnalysisSummary::Thermal(s)) => s,
            other => panic!("no thermal summary: {other:?}; {last:?}"),
        }
    }

    fn part(&self, name: &str) -> &ComponentTemperature {
        let mut parts = self.summary().components.iter();
        parts.find(|c| c.component == name).expect("part")
    }

    fn watts(&self, name: &str) -> f64 {
        self.part(name).power_w.expect("power")
    }

    fn read(&self, path: &str) -> Vec<u8> {
        std::fs::read(self.root.join(path)).expect("artifact")
    }

    /// The failure the worker reported last.
    fn failure(&self) -> (&str, &str) {
        assert_eq!(self.result.status, "failed");
        assert!(self.result.failure.is_some());
        let last = self.progress.last().expect("progress");
        let text = |key: &str| last[key].as_str().expect("text");
        (text("code"), text("message"))
    }
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance, "{a} is not {b}");
}

/// 5 V in at U1; U2 turns it into 1.8 V (its output leaves at C2) for U3,
/// which draws 0.5 A; C1 stands for a part of known heat.
fn setup(converter: &Value) -> Value {
    let face = json!({"convection": {"kind": "natural", "orientation": "vertical",
        "up": "+y"}, "emissivity": 0.9});
    let terminal = |id: &str, part: &str| {
        json!({"id": id, "positive": [format!("main:{part}.1")],
            "reference": [format!("main:{part}.2")]})
    };
    let mut made = json!({"id": "buck", "component": "main:U2", "input_rail": "vdd",
        "input_terminal": "u2", "output_source": "vio-in"});
    let made_map = made.as_object_mut().expect("map");
    made_map.extend(converter.as_object().expect("map").clone());
    json!({
        "schema": "prism.sim.setup", "version": "a0", "name": "heat",
        "bundle": {"board_id": "main"},
        "rails": [{"id": "vdd", "net": "main:VDD", "voltage_v": 5.0, "tolerance_pct": 5.0},
                  {"id": "vio", "net": "main:VIO", "voltage_v": 1.8, "tolerance_pct": 5.0}],
        "terminals": [terminal("u1", "U1"), terminal("u2", "U2"), terminal("u3", "U3"),
                      terminal("c2", "C2")],
        "sources": [{"id": "in", "rail": "vdd", "terminal": "u1"},
                    {"id": "vio-in", "rail": "vio", "terminal": "c2"}],
        "loads": [{"id": "core", "rail": "vio", "terminal": "u3", "current_a": 0.5,
                   "distribution": "uniform", "component": "main:U3"}],
        "converters": [made],
        "part_facts": {"main:C1": {"dissipation_w": 0.2},
                       "main:U3": {"max_case_c": 100.0}},
        "thermal_environment": {"medium": "air", "ambient_c": 40.0, "top": face, "bottom": face},
        "analyses": [
            {"id": "dc", "kind": "dc-drop", "rails": ["vdd", "vio"]},
            {"id": "heat", "kind": "thermal"},
            {"id": "heat-dc", "kind": "thermal", "dc": "dc"},
            {"id": "given", "kind": "thermal", "heat_sources": [
                {"component": "main:U2", "power_w": 0.7}]}]
    })
}

fn switching() -> Value {
    json!({"kind": "switching", "efficiency": 0.9})
}

#[test]
fn each_heat_rule_gives_the_hand_computed_watts() {
    let job = run("thermal-switching", &setup(&switching()), "heat");
    // Load: 1.8 V x 0.5 A. Switching: 0.9 W out x (1 / 0.9 - 1).
    close(job.watts("main:U3"), 0.9, 1e-12);
    close(job.watts("main:U2"), 0.1, 1e-12);
    close(job.watts("main:C1"), 0.2, 1e-12);
    let balance = &job.summary().energy_balance;
    close(balance.sources_w, 1.2, 1e-9);
    close(balance.losses_w, 1.2, 1e-5);

    let given = run("thermal-given", &setup(&switching()), "given");
    close(given.watts("main:U2"), 0.7, 1e-12);

    // Linear: 3.2 V x 0.5 A + 10 mA x 5 V.
    let linear = json!({"kind": "linear", "quiescent_current_a": 0.01});
    let linear = run("thermal-linear", &setup(&linear), "heat");
    close(linear.watts("main:U2"), 1.65, 1e-12);
    let origin = |part: &str| linear.part(part).heat_from.clone().expect("origin");
    assert_eq!(
        [origin("main:U2"), origin("main:U3"), origin("main:C1")],
        ["converter", "loads", "dissipation"]
    );
}

#[test]
fn a_run_writes_fields_the_viewers_can_read() {
    let job = run("thermal-fields", &setup(&switching()), "heat");
    let summary = job.summary();
    let Some(AnalysisRealization::Thermal(made)) = &job.result.realization else {
        panic!("no realization");
    };
    assert!(made.mesh.converged);
    // The board's own limit is absent, so the board is not judged.
    assert_eq!(summary.verdict.as_deref(), Some("unjudged"));
    assert_eq!(job.part("main:U2").verdict.as_deref(), Some("unjudged"));

    let packs = |kind: &str| -> Vec<Vec<u8>> {
        let all = job.result.artifacts.iter();
        let some = all.filter(|a| a.kind == kind);
        some.map(|a| {
            let bytes = job.read(&a.path);
            assert_eq!(sha256_hex(&bytes), a.sha256);
            bytes
        })
        .collect()
    };
    let meshes = packs("mesh-pack");
    assert_eq!(meshes.len(), 10);
    for pack in &meshes {
        mesh_pack::check(pack).expect("mesh pack");
    }
    let fields = packs("quantity-pack");
    let bytes = mesh_pack::inflate(&fields[0]).expect("inflate");
    let (header, _) = quantity_pack::decode(&bytes).expect("quantity pack");
    let grid = header.grid.expect("grid");
    assert_eq!(grid.nets[0].rasters.len(), 10);
    let range = header.value_range.expect("range");
    assert!(range.min > 40.0);
    assert!(range.max <= summary.max_temperature_c + 1e-3);
    assert!(range.max > summary.max_temperature_c - 1.0);

    let Some([ResultField::Points(spots)]) = job.result.fields.as_deref() else {
        panic!("no hot spots");
    };
    let hottest = &spots.points[0];
    assert_eq!(hottest.refs.as_deref(), Some(&["main:U3".to_owned()][..]));
}

#[test]
fn with_dc_the_converter_follows_the_solved_board() {
    let job = run("thermal-dc", &setup(&switching()), "heat-dc");
    let coupling = job.summary().coupling.as_ref().expect("coupling");
    assert!(coupling.converged && coupling.iterations >= 2);
    let converters = coupling.dc.converters.as_ref().expect("converters");
    close(job.watts("main:U2"), converters[0].loss_w, 1e-6);
    // 0.5 A at just under 1.8 V, a tenth of a watt lost.
    close(job.watts("main:U2"), 0.1, 2e-3);
    let copper = coupling.dc.copper_loss_w.expect("loss");
    assert!(copper > 0.0);
    let parts = ["main:U2", "main:U3", "main:C1"].map(|p| job.watts(p));
    let balance = &job.summary().energy_balance;
    close(
        balance.sources_w,
        parts.iter().sum::<f64>() + copper,
        1e-3 * copper,
    );
    assert!(balance.relative_error.abs() < 1e-5);
}

#[test]
fn a_converter_loses_what_its_curve_says() {
    let points = |last_a: f64| {
        json!([{"input_v": 5.0, "points": [
            {"output_a": 0.1, "efficiency": 0.5},
            {"output_a": last_a, "efficiency": 0.8}]}])
    };
    let curve = |last_a: f64| json!({"kind": "switching", "efficiency": points(last_a)});
    let off = |job: &Job| {
        let findings = job.summary().findings.iter().flatten();
        let kinds = findings.map(|f| f.kind.clone());
        kinds.filter(|k| k == "converter-off-curve").count()
    };
    // 0.1 A lost per volt at 0.1 A and 0.225 A at 0.9 A: 0.1625 A at 0.5 A.
    let job = run("thermal-curve", &setup(&curve(0.9)), "heat-dc");
    let coupling = job.summary().coupling.as_ref().expect("coupling");
    let converters = coupling.dc.converters.as_ref().expect("converters");
    let c = &converters[0];
    close(c.output_current_a, 0.5, 1e-9);
    close(c.loss_w, 0.1625 * c.output_voltage_v, 1e-6);
    close(c.input_power_w - c.output_power_w, c.loss_w, 1e-6);
    close(job.watts("main:U2"), c.loss_w, 1e-6);
    assert_eq!(off(&job), 0);
    // The same curve cut short of the load.
    assert_eq!(
        off(&run("thermal-off-curve", &setup(&curve(0.4)), "heat")),
        1
    );
}

#[test]
fn phases_give_series_and_boards_over_time() {
    let mut over = setup(&switching());
    let phases: Vec<Value> = (0..9)
        .map(|i| json!({"id": format!("step-{i}"), "duration_s": 5.0}))
        .chain([json!({"id": "burst", "duration_s": 20.0,
            "part_power": [{"component": "main:C1", "power_w": 2.0}]})])
        .collect();
    let heat = json!({"id": "burst", "kind": "thermal", "over_time": {"phases": phases}});
    over["analyses"].as_array_mut().expect("list").push(heat);
    let job = run("thermal-over-time", &over, "burst");
    let told = job.summary().over_time.as_ref().expect("over time");
    assert_eq!(told.phases.len(), 10);
    close(told.board.at_s, 65.0, 1e-9);

    let fields = job.result.fields.as_deref().expect("fields");
    let series = fields.iter().filter_map(|f| match f {
        ResultField::Series(s) => Some(s),
        _ => None,
    });
    let board = series.clone().find(|s| s.id == "over-time.board");
    let board = board.expect("board");
    let SeriesValues::Real(values) = &board.values else {
        panic!("not real");
    };
    let times = &board.axes[0].values;
    assert_eq!(times.len(), values.values.len());
    assert_eq!((times[0], times.last()), (0.0, Some(&65.0)));
    close(values.values[0], 40.0, 1e-9);
    let top = values.values.last().expect("value");
    close(*top, told.board.max_temperature_c, 1e-9);
    let c1 = Some(vec!["main:C1".to_owned(), "board".to_owned()]);
    assert!(series.clone().any(|s| s.refs == c1));

    // The ends of the last phases, the hottest board being one of them.
    let path = "out/temperature_over_time_c.qpack";
    let bytes = mesh_pack::inflate(&job.read(path)).expect("inflate");
    let (header, _) = quantity_pack::decode(&bytes).expect("quantity pack");
    let axis = header.axis.expect("axis");
    assert_eq!(axis.values, [20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 65.0]);
    let range = header.value_range.expect("range");
    assert!((range.max - top).abs() < 1.0);
}

#[test]
fn a_setup_the_engine_cannot_answer_fails_with_its_reason() {
    let closed = json!({"convection": {"kind": "none"}, "emissivity": 0.0});
    let mut sealed = setup(&switching());
    sealed["thermal_environment"]["top"] = closed.clone();
    sealed["thermal_environment"]["bottom"] = closed;
    let job = run("thermal-sealed", &sealed, "heat");
    let (code, message) = job.failure();
    assert_eq!(code, "no-heat-path");
    assert!(message.contains("no path for heat to leave"), "{message}");

    let mut bare = setup(&switching());
    bare.as_object_mut()
        .expect("map")
        .remove("thermal_environment");
    let job = run("thermal-bare", &bare, "heat");
    assert_eq!(job.failure().0, "no-thermal-environment");
}

#[test]
fn the_catalogue_lists_the_engine() {
    let output = Command::new(env!("CARGO_BIN_EXE_sim-worker"))
        .arg("engines")
        .output()
        .expect("worker");
    let engines: Vec<Value> = serde_json::from_slice(&output.stdout).expect("json");
    let mut thermal = engines.iter().filter(|e| e["analyses"][0] == "thermal");
    let engine = thermal.next().expect("engine");
    assert_eq!(engine["id"], "board-thermal");
}
