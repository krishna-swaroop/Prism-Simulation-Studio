//! Engines open this crate's a1 bundles and Prism's design bundles (a3)
//! alike: the same materialization pack in a different wrapper.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration test crate: helpers outside #[test] fns fail loudly by design"
)]

mod support;

use prism_bundle::build::MATERIALIZATION_PATH;
use prism_bundle::crosscheck::CrossCheckStatus;
use prism_bundle::manifest::sha256_hex;
use prism_bundle::zip::{ZipMember, write_zip};
use prism_bundle::{BuildOptions, BundleReader, EngineBundle, build_bundle};
use serde_json::{Value, json};
use support::demo_project;

/// The demo project's pack, as both wrappers carry it.
fn pack() -> Vec<u8> {
    let built = build_bundle(&demo_project(), &BuildOptions::default()).unwrap();
    let reader = BundleReader::open(&built.archive).unwrap();
    reader.member(MATERIALIZATION_PATH).unwrap().to_vec()
}

/// A Prism design bundle around `pack` (none: parsed only), recorded with
/// `listed` as its hash; the board stage as `board`.
fn design_bundle(pack: Option<&[u8]>, listed: &str, board: Value) -> Vec<u8> {
    let source = b"(kicad_pcb)";
    let mut members = vec![
        json!({"path": "sources/demo.kicad_pcb", "role": "source-board", "stage": "parse",
                                  "sha256": sha256_hex(source), "bytes": source.len()}),
    ];
    if let Some(pack) = pack {
        members.insert(
            0,
            json!({"path": MATERIALIZATION_PATH, "role": "materialization", "stage": "board",
                                 "sha256": listed, "bytes": pack.len(),
                                 "member_schema": "kicad_monkey.materialization.a0"}),
        );
    }
    let manifest = json!({
        "schema": "prism.bundle.manifest.a3",
        "generator": {"crate_version": "0.6.1"},
        "config": {},
        "board_id": "main",
        "stages": {"parse": {"status": "complete", "warnings": [], "failed_members": []},
                   "board": board,
                   "models": {"status": "skipped", "warnings": [], "failed_members": []}},
        "read_set": {"probes": [], "listings": [], "gitlinks": []},
        "members": members,
    });
    let manifest = serde_json::to_vec(&manifest).unwrap();
    let mut zip = vec![ZipMember {
        name: "bundle.json",
        data: &manifest,
    }];
    if let Some(pack) = pack {
        zip.push(ZipMember {
            name: MATERIALIZATION_PATH,
            data: pack,
        });
    }
    zip.push(ZipMember {
        name: "sources/demo.kicad_pcb",
        data: source,
    });
    write_zip(&zip).unwrap()
}

fn board_stage(status: &str) -> Value {
    json!({
        "status": "complete",
        "warnings": [],
        "failed_members": [],
        "cross_check": {
            "status": status, "components_compared": 3, "pads_compared": 6, "nets_compared": 3,
            "mappings": [{"kind": "single-pin-net-name", "board": "Net-(R1-Pad1)", "design": "N1"}],
            "warnings": [{"code": "board-only-component", "message": "H1 is only on the board",
                          "location": {"refdes": "H1"}}],
            "errors": [],
        },
    })
}

#[test]
fn a_design_bundle_gives_the_engine_its_board_cross_check_and_geometry() {
    let pack = pack();
    let archive = design_bundle(
        Some(&pack),
        &sha256_hex(&pack),
        board_stage("passed-with-warnings"),
    );
    let bundle = EngineBundle::open(&archive).unwrap();
    assert_eq!(bundle.board_id(), "main");
    assert_eq!(
        bundle.materialization_schema(),
        "kicad_monkey.materialization.a0"
    );
    let check = bundle.cross_check();
    assert_eq!(check.status, CrossCheckStatus::PassedWithWarnings);
    assert_eq!(check.warnings[0].code, "board-only-component");
    assert_eq!(check.mappings[0].design, "N1");
    let geometry = bundle.geometry().unwrap();
    assert!(!geometry.binding().is_empty());
}

#[test]
fn a_design_bundle_without_its_board_stage_or_with_a_changed_pack_is_refused() {
    let pack = pack();
    let pending = json!({"status": "pending", "warnings": [], "failed_members": []});
    let parsed = design_bundle(None, "", pending);
    let error = EngineBundle::open(&parsed)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("no materialization yet (board stage pending)"),
        "{error}"
    );
    let tampered = design_bundle(Some(&pack), &"0".repeat(64), board_stage("passed"));
    let error = EngineBundle::open(&tampered)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(error.contains("does not match its hash"), "{error}");
}

#[test]
fn an_engine_bundle_still_opens_and_unknown_manifests_do_not() {
    let built = build_bundle(&demo_project(), &BuildOptions::default()).unwrap();
    let bundle = EngineBundle::open(&built.archive).unwrap();
    assert_eq!(bundle.board_id(), "main");
    assert_eq!(bundle.cross_check(), &built.manifest.cross_check);
    assert!(bundle.geometry().is_ok());
    let other = serde_json::to_vec(&json!({"schema": "prism.bundle.manifest.a9"})).unwrap();
    let archive = write_zip(&[ZipMember {
        name: "bundle.json",
        data: &other,
    }])
    .unwrap();
    let error = EngineBundle::open(&archive)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("unsupported manifest prism.bundle.manifest.a9"),
        "{error}"
    );
}
