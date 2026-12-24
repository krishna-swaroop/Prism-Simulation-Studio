//! Boards somebody built and measured (`fixtures/measured`): a part's
//! resistance to still and moving air, against the bench and, with the cooling
//! given, against finite elements that model the package too.

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;

use board_thermal::engine;
use dc_grid::engine::Observer;
use prism_bundle::EngineBundle;
use rayon::prelude::*;
use serde_json::{Value, json};
use sim_contracts::SimSetup;
use support::repo_root;

struct Quiet;

impl Observer for Quiet {
    fn stage(&mut self, _: &str) {}
    fn fraction(&mut self, _: f64, _: &str) {}
}

fn number(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

fn still_air(board: &Value) -> Value {
    let face = json!({"convection": {"kind": "natural", "orientation": "horizontal"},
        "emissivity": board["board_emissivity"]});
    json!({"medium": "air", "ambient_c": 25.0, "top": face, "bottom": face})
}

fn given_cooling(board: &Value) -> Value {
    let given = &board["given_cooling"];
    let face = |h: &str| {
        json!({"convection": {"kind": "fixed", "h_w_per_m2k": given[h]},
            "emissivity": given["emissivity"]})
    };
    json!({"medium": "air", "ambient_c": 25.0,
        "top": face("top_w_per_m2k"), "bottom": face("bottom_w_per_m2k")})
}

fn moving_air(board: &Value, speed_m_per_s: &Value) -> Value {
    let face = json!({"convection": {"kind": "forced", "air_speed_m_per_s": speed_m_per_s, "direction": "+x"},
        "emissivity": board["board_emissivity"]});
    json!({"medium": "air", "ambient_c": 25.0, "top": face, "bottom": face})
}

/// Junction above ambient per watt.
fn resistance(board: &Value, environment: &Value, power_w: &Value) -> f64 {
    let name = board["board"].as_str().expect("name");
    let slices: serde_json::Map<String, Value> = board["laminate_w_per_mk"]
        .as_object()
        .expect("laminate")
        .iter()
        .map(|(slice, k)| {
            let thermal = json!({"conductivity_w_per_mk": k, "source": "datasheet"});
            (slice.clone(), json!({ "thermal": thermal }))
        })
        .collect();
    let part = board["part"].as_str().expect("part");
    let setup = json!({
        "schema": "prism.sim.setup", "version": "a0", "name": "bench",
        "bundle": {"board_id": "main"}, "materials": {"slices": slices},
        "part_facts": {part: {"dissipation_w": power_w, "thermal": board["thermal"],
            "body": board["body"], "emissivity": board["part_emissivity"]}},
        "thermal_environment": environment,
        "analyses": [{"id": "heat", "kind": "thermal"}]
    });
    let setup: SimSetup = serde_json::from_value(setup).expect("setup");
    let path = repo_root().join(format!("fixtures/measured/{name}.prism"));
    let bytes = std::fs::read(path).expect("bundle");
    let bundle = EngineBundle::open(&bytes).expect("open");
    let geometry = bundle.geometry().expect("geometry");
    let analysis = setup.analysis("heat").expect("analysis");
    let run = engine::run(&setup, analysis, &geometry, &mut Quiet).expect("run");
    let junction = run.summary.components[0].junction_c.expect("junction");
    (junction - 25.0) / number(power_w)
}

fn boards() -> Vec<Value> {
    let path = repo_root().join("fixtures/measured/boards.json");
    let boards = std::fs::read_to_string(path).expect("boards");
    serde_json::from_str(&boards).expect("boards")
}

/// How far off each board is, %, with `environment`, from what `known` says.
fn compare(
    environment: fn(&Value) -> Value,
    known: impl Fn(&Value) -> f64 + Sync,
) -> Vec<(String, f64)> {
    let rows: Vec<(String, f64, f64)> = boards()
        .par_iter()
        .map(|b| {
            let name = b["board"].as_str().expect("name").to_owned();
            (
                name,
                resistance(b, &environment(b), &b["power_w"]),
                known(b),
            )
        })
        .collect();
    rows.into_iter().map(off).collect()
}

fn off((name, own, known): (String, f64, f64)) -> (String, f64) {
    let off = 100.0 * (own / known - 1.0);
    println!("{name:34} {own:6.1} K/W against {known:6.1} K/W, {off:+5.1} %");
    (name, off)
}

fn mean(off: &[(String, f64)]) -> f64 {
    let mean = off.iter().map(|o| o.1.abs()).sum::<f64>() / off.len() as f64;
    println!("mean |difference| {mean:.1} %");
    mean
}

/// The bench boards leave open what they were finished with and how their
/// packages are built, so no single one is held to better than 30 %.
#[test]
fn still_air_agrees_with_the_bench() {
    let off = compare(still_air, |b| number(&b["measured_k_per_w"]));
    assert!(mean(&off) < 14.0);
    for (board, off) in off {
        assert!((-20.0..30.0).contains(&off), "{board}: {off:+.1} %");
    }
}

/// With the cooling given, what is left is conduction. The insulated-metal
/// and leaded ones differ most: a second dielectric, and leads that carry heat.
#[test]
fn given_the_cooling_it_agrees_with_finite_elements() {
    let off = compare(given_cooling, |b| {
        number(&b["given_cooling"]["other_solver_k_per_w"])
    });
    assert!(mean(&off) < 5.0);
    for (board, off) in off {
        assert!(off.abs() < 15.0, "{board}: {off:+.1} %");
    }
}

/// The same boards with less heat, where still air cools worse, and in a fan's
/// air. Which way the air went is not published; the boards are square enough.
#[test]
fn less_heat_and_moving_air_agree_with_the_bench() {
    let boards = boards();
    let every: Vec<(&Value, &Value)> = boards
        .iter()
        .flat_map(|b| {
            b["also_measured"]
                .as_array()
                .into_iter()
                .flatten()
                .map(move |m| (b, m))
        })
        .collect();
    let rows: Vec<(String, f64, f64)> = every
        .par_iter()
        .map(|(board, at)| {
            let speed = &at["air_speed_m_per_s"];
            let environment = if speed.is_null() {
                still_air(board)
            } else {
                moving_air(board, speed)
            };
            let name = board["board"].as_str().expect("name");
            let name = format!("{name}, {} W, {speed} m/s", at["power_w"]);
            (
                name,
                resistance(board, &environment, &at["power_w"]),
                number(&at["measured_k_per_w"]),
            )
        })
        .collect();
    let (moving, still): (Vec<_>, Vec<_>) = rows
        .into_iter()
        .map(off)
        .partition(|(name, _)| !name.ends_with("null m/s"));
    assert!(mean(&still) < 14.0);
    assert!(mean(&moving) < 6.0);
    for (at, off) in still {
        assert!((-20.0..25.0).contains(&off), "{at}: {off:+.1} %");
    }
    for (at, off) in moving {
        assert!(off.abs() < 12.0, "{at}: {off:+.1} %");
    }
}
