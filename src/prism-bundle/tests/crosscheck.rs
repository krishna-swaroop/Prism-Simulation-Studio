//! Cross-check behaviour: mismatches between the binding table and the
//! design JSON, built from the demo project and edited per case.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration test crate: helpers outside #[test] fns fail loudly by design"
)]

mod support;

use kicad_monkey_contracts::generated::materialization_document::MaterializationDocumentA0;
use prism_bundle::crosscheck::{
    CrossCheckOutcome, CrossCheckStatus, DesignView, IssueKind, cross_check,
};
use prism_bundle::design::build_design_json;
use prism_bundle::materialize::materialize_complete;
use prism_bundle::sources::{ProjectSources, collect_sources};
use prism_bundle::{BuildOptions, BundleReader, build_bundle};
use serde::Deserialize;
use serde_json::{Value, json};
use support::demo_project;

struct Demo {
    sources: ProjectSources,
    board: String,
}

fn demo() -> Demo {
    let sources = collect_sources(&demo_project()).unwrap();
    let board = sources.board.text().unwrap().to_owned();
    Demo { sources, board }
}

impl Demo {
    fn header(&self) -> MaterializationDocumentA0 {
        let project = self.sources.project.text().unwrap();
        materialize_complete(&self.board, project, 10_000_000)
            .unwrap()
            .header
    }

    fn design(&self) -> Value {
        build_design_json(&self.sources, &self.board).unwrap()
    }
}

fn check(header: &MaterializationDocumentA0, design: &Value) -> CrossCheckOutcome {
    cross_check(header, &DesignView::deserialize(design).unwrap())
}

fn kinds(outcome: &CrossCheckOutcome) -> Vec<(IssueKind, String)> {
    outcome
        .errors
        .iter()
        .map(|issue| (issue.kind, issue.subject.clone()))
        .collect()
}

fn net_mut<'a>(design: &'a mut Value, name: &str) -> &'a mut Value {
    design["nets"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|net| net["name"] == name)
        .unwrap()
}

fn terminal_mut<'a>(design: &'a mut Value, refdes: &str, pin: &str) -> &'a mut Value {
    design["nets"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .flat_map(|net| net["terminals"].as_array_mut().unwrap().iter_mut())
        .find(|t| t["designator"] == refdes && t["pin"] == pin)
        .unwrap()
}

#[test]
fn agreeing_sources_pass() {
    let demo = demo();
    let outcome = check(&demo.header(), &demo.design());
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert!(outcome.report.errors.is_empty());
    assert_eq!(outcome.report.status, CrossCheckStatus::PassedWithWarnings);
}

#[test]
fn a_renamed_net_joining_the_same_pins_is_a_known_mapping() {
    // Netlister and board disagree on a hierarchical name, not on connectivity.
    let demo = demo();
    let mut design = demo.design();
    net_mut(&mut design, "VIN")["name"] = json!("VIN_RENAMED");
    let outcome = check(&demo.header(), &design);
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert!(
        outcome
            .report
            .mappings
            .iter()
            .any(|m| m.kind == "same-pins-net-name"
                && m.board == "VIN"
                && m.design == "VIN_RENAMED")
    );
}

#[test]
fn a_board_net_the_netlister_splits_is_a_known_mapping() {
    // The schematic names two nets where the board has one (a bus member
    // through a sheet pin): every pin stays within the board's net.
    let demo = demo();
    let mut design = demo.design();
    let vin = net_mut(&mut design, "VIN").clone();
    let mut piece = vin.clone();
    let terminals = vin["terminals"].as_array().unwrap().clone();
    assert!(terminals.len() >= 2);
    piece["name"] = json!("/sheet/VIN");
    piece["terminals"] = json!([terminals[0].clone()]);
    net_mut(&mut design, "VIN")["terminals"] = json!(terminals[1..].to_vec());
    design["nets"].as_array_mut().unwrap().push(piece);
    let outcome = check(&demo.header(), &design);
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert!(
        outcome
            .report
            .mappings
            .iter()
            .any(|m| m.kind == "split-net" && m.board == "VIN" && m.design == "/sheet/VIN")
    );
}

#[test]
fn a_pin_moved_to_another_net_is_a_net_mismatch() {
    // R1.1 joins GND in the schematic but VIN on the board: connectivity differs.
    let demo = demo();
    let mut design = demo.design();
    let moved = terminal_mut(&mut design, "R1", "1").clone();
    for net in design["nets"].as_array_mut().unwrap() {
        net["terminals"]
            .as_array_mut()
            .unwrap()
            .retain(|t| *t != moved);
    }
    net_mut(&mut design, "GND")["terminals"]
        .as_array_mut()
        .unwrap()
        .push(moved);
    let outcome = check(&demo.header(), &design);
    assert!(
        kinds(&outcome).contains(&(IssueKind::NetMismatch, "R1.1".to_owned())),
        "{:?}",
        kinds(&outcome)
    );
}

#[test]
fn a_missing_symbol_is_an_error_for_netted_footprints() {
    let demo = demo();
    let mut design = demo.design();
    let components = design["components"].as_array_mut().unwrap();
    components.retain(|c| c["designator"] != "C1");
    let outcome = check(&demo.header(), &design);
    assert_eq!(
        kinds(&outcome),
        [(IssueKind::ComponentMissingFromSchematic, "C1".to_owned())]
    );
}

#[test]
fn a_netted_footprint_the_design_never_names_is_board_only() {
    // A mounting hole tied to ground: no symbol and no pin anywhere in the
    // design, so its pads keep their board nets and the build goes on.
    let demo = demo();
    let mut design = demo.design();
    design["components"]
        .as_array_mut()
        .unwrap()
        .retain(|c| c["designator"] != "C1");
    for net in design["nets"].as_array_mut().unwrap() {
        net["terminals"]
            .as_array_mut()
            .unwrap()
            .retain(|t| t["designator"] != "C1");
    }
    let outcome = check(&demo.header(), &design);
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert!(
        outcome
            .report
            .warnings
            .iter()
            .any(|w| w.code == "board-only-component" && w.message.contains("C1"))
    );
}

#[test]
fn a_placed_symbol_without_footprint_is_an_error_unless_excluded() {
    let demo = demo();
    let mut design = demo.design();
    let components = design["components"].as_array_mut().unwrap();
    components.push(json!({ "designator": "U9", "parameters": { "kicad_on_board": "true" } }));
    components.push(json!({ "designator": "TP1", "parameters": { "kicad_on_board": "false" } }));
    let outcome = check(&demo.header(), &design);
    assert_eq!(
        kinds(&outcome),
        [(IssueKind::ComponentMissingFromBoard, "U9".to_owned())]
    );
}

#[test]
fn a_renumbered_pin_is_reported_from_both_sides() {
    let demo = demo();
    let mut design = demo.design();
    terminal_mut(&mut design, "C1", "2")["pin"] = json!("3");
    let outcome = check(&demo.header(), &design);
    assert_eq!(
        kinds(&outcome),
        [(IssueKind::PadMissingFromSchematic, "C1.2".to_owned())]
    );
    // The pin with no pad joins nothing, so it is a warning.
    assert!(
        outcome
            .report
            .warnings
            .iter()
            .any(|w| w.code == "pin-missing-from-board" && w.message.contains("C1.3"))
    );
}

#[test]
fn a_single_pin_unconnected_net_is_a_known_mapping() {
    let mut demo = demo();
    // On the board, C1.1 sits alone on KiCad's one-pin net; in the
    // schematic it is a one-pin net with the netlister's name.
    demo.board = demo
        .board
        .replace("(net 3 \"GND\")\n", "(net 3 \"GND\")\n  (net 4 \"unconnected-(C1-Pad1)\")\n")
        .replace(
            "(net 2 \"VOUT\") (pintype \"passive\") (uuid \"00000000-0000-4000-8000-000000001110\")",
            "(net 4 \"unconnected-(C1-Pad1)\") (pintype \"passive\") (uuid \"00000000-0000-4000-8000-000000001110\")",
        );
    let mut design = demo.design();
    let vout = net_mut(&mut design, "VOUT");
    vout["terminals"]
        .as_array_mut()
        .unwrap()
        .retain(|t| t["designator"] != "C1");
    design["nets"].as_array_mut().unwrap().push(json!({
        "name": "Net-(C1-Pad1)",
        "terminals": [{ "designator": "C1", "pin": "1" }]
    }));
    let outcome = check(&demo.header(), &design);
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    let mapping = &outcome.report.mappings[0];
    assert_eq!(mapping.kind, "single-pin-net-name");
    assert_eq!(mapping.board, "unconnected-(C1-Pad1)");
    assert_eq!(mapping.design, "Net-(C1-Pad1)");

    // The same rename on a net with two pins is a real mismatch.
    let outcome = check(&demo.header(), &demo.design());
    assert_eq!(
        kinds(&outcome),
        [(IssueKind::NetMismatch, "C1.1".to_owned())]
    );
}

#[test]
fn padless_and_unknown_nets_are_warnings() {
    let demo = demo();
    let mut design = demo.design();
    design["nets"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "name": "SPARE", "terminals": [] }));
    let mut header = demo.header();
    let mut stray = header.nets[1].clone();
    stray.key = "STRAY".to_owned();
    stray.name = "STRAY".to_owned();
    header.nets.push(stray);
    let outcome = check(&header, &design);
    assert!(outcome.errors.is_empty());
    let codes: Vec<&str> = outcome
        .report
        .warnings
        .iter()
        .map(|w| w.code.as_str())
        .collect();
    assert_eq!(
        codes,
        [
            "board-only-component",
            "board-net-not-in-schematic",
            "schematic-net-not-on-board"
        ]
    );
}

#[test]
fn cross_check_errors_fail_the_check_but_still_build_the_bundle() {
    let scratch = prism_bundle::scratch::ScratchDir::new("crosscheck-build").unwrap();
    let dir = scratch.path();
    let fixture = demo_project();
    let fixture_dir = fixture.parent().unwrap();
    std::fs::create_dir(dir.join("sub")).unwrap();
    for file in ["demo.kicad_pro", "demo.kicad_sch", "sub/power.kicad_sch"] {
        std::fs::copy(fixture_dir.join(file), dir.join(file)).unwrap();
    }
    let board = std::fs::read_to_string(fixture_dir.join("demo.kicad_pcb")).unwrap();
    // Swap R1's two nets on the board only.
    let swapped = board
        .replacen("(net 1 \"VIN\") (pintype", "(net 9 \"X\") (pintype", 1)
        .replacen("(net 2 \"VOUT\") (pintype", "(net 1 \"VIN\") (pintype", 1)
        .replacen("(net 9 \"X\") (pintype", "(net 2 \"VOUT\") (pintype", 1);
    std::fs::write(dir.join("demo.kicad_pcb"), swapped).unwrap();
    let built = build_bundle(&dir.join("demo.kicad_pro"), &BuildOptions::default()).unwrap();
    let check = &built.manifest.cross_check;
    assert_eq!(check.status, CrossCheckStatus::Failed);
    let codes: Vec<&str> = check.errors.iter().map(|e| e.code.as_str()).collect();
    assert_eq!(codes, ["net-mismatch", "net-mismatch"]);
    assert!(check.errors[0].message.contains("R1.1"));
    assert!(check.errors[1].message.contains("R1.2"));
    // Errors stay in the cross-check block, not among the build's warnings.
    assert!(
        built
            .manifest
            .warnings
            .iter()
            .all(|w| w.code != "net-mismatch")
    );
    let bundle = BundleReader::open(&built.archive).unwrap();
    assert_eq!(bundle.manifest().cross_check.errors, check.errors);
    let json = serde_json::to_value(&built.manifest).unwrap();
    assert_eq!(json["cross_check"]["status"], "failed");
    assert_eq!(json["cross_check"]["errors"].as_array().unwrap().len(), 2);
}
