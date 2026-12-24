//! End-to-end bundle builds from the synthetic demo project.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration test crate: helpers outside #[test] fns fail loudly by design"
)]

mod support;

use kicad_monkey_contracts::materialization_contract::validate_materialization_header;
use prism_bundle::build::{DESIGN_PATH, MATERIALIZATION_PATH};
use prism_bundle::crosscheck::CrossCheckStatus;
use prism_bundle::manifest::{BundleMember, FillProvenance, MemberRole, sha256_hex};
use prism_bundle::scratch::ScratchDir;
use prism_bundle::zip::{ZipMember, read_zip, write_zip};
use prism_bundle::{
    BuildOptions, BundleError, BundleManifest, BundleReader, KicadCli, PrefilledBoard, Refill,
    build_bundle,
};
use std::borrow::Cow;
use support::{FakeRefiller, SAVED_FILL, demo_project};

type Members = Vec<(String, Vec<u8>)>;

fn with_role(manifest: &BundleManifest, role: MemberRole) -> Vec<&BundleMember> {
    manifest.members.iter().filter(|m| m.role == role).collect()
}

fn saved_options() -> BuildOptions<'static> {
    BuildOptions::default()
}

#[test]
fn builds_a_complete_deterministic_bundle_from_saved_fills() {
    let built = build_bundle(&demo_project(), &saved_options()).unwrap();
    let again = build_bundle(&demo_project(), &saved_options()).unwrap();
    assert_eq!(
        built.archive, again.archive,
        "identical inputs give identical bytes"
    );

    let manifest = &built.manifest;
    assert_eq!(manifest.schema, "prism.bundle.manifest");
    assert_eq!(manifest.version, "a1");
    assert_eq!(manifest.board_id, "main");
    assert_eq!(manifest.fill_provenance, FillProvenance::Saved);
    assert!(manifest.kicad_cli_version.is_none());
    assert!(manifest.refilled_board.is_none() && manifest.fill_check.is_none());
    assert!(manifest.created_at.is_none());
    assert_eq!(
        manifest.materializer.schema,
        "kicad_monkey.materialization.a0"
    );
    assert_eq!(
        manifest.materializer.revision,
        prism_bundle::MATERIALIZER_REVISION
    );
    assert_eq!(manifest.materializer.tile_size_nm, 10_000_000);
}

#[test]
fn members_are_sorted_after_the_manifest() {
    let built = build_bundle(&demo_project(), &saved_options()).unwrap();
    let manifest = &built.manifest;
    let paths: Vec<&str> = manifest.members.iter().map(|m| m.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            DESIGN_PATH,
            MATERIALIZATION_PATH,
            "sources/demo.kicad_pcb",
            "sources/demo.kicad_pro",
            "sources/demo.kicad_sch",
            "sources/sub/power.kicad_sch",
        ]
    );
    assert_eq!(manifest.source_board.path, "sources/demo.kicad_pcb");
    assert_eq!(with_role(manifest, MemberRole::SourceSchematic).len(), 2);

    // The archive starts with bundle.json, then the members in path order.
    let entries = read_zip(&built.archive).unwrap();
    let names: Vec<&str> = entries.iter().map(|e| e.name).collect();
    assert_eq!(names[0], "bundle.json");
    assert_eq!(&names[1..], paths.as_slice());
    let stored: prism_bundle::BundleManifest = serde_json::from_slice(&entries[0].data).unwrap();
    assert_eq!(&stored, manifest);
}

#[test]
fn cross_check_passes_with_the_board_only_mounting_hole() {
    let built = build_bundle(&demo_project(), &saved_options()).unwrap();
    let check = &built.manifest.cross_check;
    assert_eq!(check.status, CrossCheckStatus::PassedWithWarnings);
    assert!(check.errors.is_empty());
    assert_eq!(check.components_compared, 3, "R1, C1, J1");
    assert_eq!(check.pads_compared, 6);
    assert_eq!(check.nets_compared, 3);
    assert!(check.mappings.is_empty());
    let codes: Vec<&str> = check.warnings.iter().map(|w| w.code.as_str()).collect();
    assert_eq!(codes, ["board-only-component"]);
    assert!(check.warnings[0].message.contains("H1"));
    assert_eq!(built.manifest.warnings, check.warnings);
}

#[test]
fn reader_verifies_members_and_opens_the_geometry() {
    let built = build_bundle(&demo_project(), &saved_options()).unwrap();
    let bundle = BundleReader::open(&built.archive).unwrap();
    let geometry = bundle.geometry().unwrap();
    assert_eq!(geometry.operation_count(), built.operation_count as u64);
    let full = geometry.document().unwrap();
    assert_eq!(full.operations.len(), built.operation_count);
    assert!(geometry.components().iter().any(|c| c.refdes == "C1"));

    // The binding table is read from the pack header; there is no
    // separate binding member.
    validate_materialization_header(geometry.header()).unwrap();
    assert!(!geometry.header().binding.is_empty());
    assert!(bundle.member("binding/binding.json").is_none());
    assert!(
        bundle
            .manifest()
            .members
            .iter()
            .all(|m| !m.path.starts_with("binding/"))
    );

    let design: serde_json::Value =
        serde_json::from_slice(bundle.member(DESIGN_PATH).unwrap()).unwrap();
    assert_eq!(design["schema"], "kicad_monkey.design.a0");
}

#[test]
fn members_are_deflated_and_read_back_whole() {
    let built = build_bundle(&demo_project(), &saved_options()).unwrap();
    let entries = read_zip(&built.archive).unwrap();
    let whole: usize = entries.iter().map(|e| e.data.len()).sum();
    assert!(
        built.archive.len() * 2 < whole,
        "archive {} of {whole} bytes",
        built.archive.len()
    );
    // Text members inflate back to exactly what the manifest hashed.
    let bundle = BundleReader::open(&built.archive).unwrap();
    assert!(bundle.member(DESIGN_PATH).is_some());
    assert_eq!(
        built.archive,
        build_bundle(&demo_project(), &saved_options())
            .unwrap()
            .archive
    );
}

#[test]
fn reader_rejects_tampered_and_incomplete_archives() {
    let built = build_bundle(&demo_project(), &saved_options()).unwrap();
    let entries = read_zip(&built.archive).unwrap();
    let owned: Members = entries
        .iter()
        .map(|e| (e.name.to_owned(), e.data.to_vec()))
        .collect();
    let rebuild = |edit: &dyn Fn(&mut Members)| {
        let mut copy = owned.clone();
        edit(&mut copy);
        let members: Vec<ZipMember<'_>> = copy
            .iter()
            .map(|(name, data)| ZipMember { name, data })
            .collect();
        write_zip(&members).unwrap()
    };
    let tampered = rebuild(&|m| m[3].1.push(b' '));
    assert!(matches!(
        BundleReader::open(&tampered),
        Err(BundleError::Archive(_))
    ));
    let missing = rebuild(&|m| {
        m.pop();
    });
    assert!(BundleReader::open(&missing).is_err());
    let reordered = rebuild(&|m| m.swap(0, 1));
    assert!(BundleReader::open(&reordered).is_err());
    let extra = rebuild(&|m| m.push(("notes.txt".to_owned(), b"x".to_vec())));
    assert!(BundleReader::open(&extra).is_err());
}

#[test]
fn refill_records_provenance_and_matching_fills() {
    let fake = FakeRefiller::unchanged();
    let options = BuildOptions {
        refill: Refill::With(&fake),
        ..BuildOptions::default()
    };
    let built = build_bundle(&demo_project(), &options).unwrap();
    let manifest = &built.manifest;
    assert_eq!(manifest.fill_provenance, FillProvenance::Refilled);
    assert_eq!(manifest.kicad_cli_version.as_deref(), Some("10.0.0-fake"));
    let refilled = manifest.refilled_board.as_ref().unwrap();
    assert_eq!(refilled.path, "refilled/demo.kicad_pcb");
    assert_eq!(
        refilled.sha256, manifest.source_board.sha256,
        "unchanged board"
    );
    let check = manifest.fill_check.as_ref().unwrap();
    assert!(!check.stale && check.differing_operations == 0 && check.saved_operations == 1);
    assert!(
        manifest
            .warnings
            .iter()
            .all(|w| w.code != "stale-saved-fills")
    );

    // The refill ran on a scratch copy with the project next to it.
    let calls = fake.calls.borrow();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].1, "project copied next to the board");
    assert_ne!(calls[0].0, demo_project().with_extension("kicad_pcb"));
    assert!(!calls[0].0.exists(), "scratch copy removed");
}

#[test]
fn stale_saved_fills_warn_and_the_refill_is_materialized() {
    let fake = FakeRefiller::rewriting(
        SAVED_FILL,
        "(xy 81.5 41.5) (xy 123.5 41.5) (xy 123.5 58.5) (xy 81.5 58.5)",
    );
    let options = BuildOptions {
        refill: Refill::With(&fake),
        ..BuildOptions::default()
    };
    let built = build_bundle(&demo_project(), &options).unwrap();
    let manifest = &built.manifest;
    let check = manifest.fill_check.as_ref().unwrap();
    assert!(check.stale);
    assert_eq!(check.differing_operations, 2);
    assert_eq!(manifest.warnings[0].code, "stale-saved-fills");
    let refilled = manifest.refilled_board.as_ref().unwrap();
    assert_ne!(refilled.sha256, manifest.source_board.sha256);

    // The materialized zone fill is the refilled one.
    let bundle = BundleReader::open(&built.archive).unwrap();
    let document = bundle.geometry().unwrap().document().unwrap();
    let text = serde_json::to_string(&document.operations).unwrap();
    assert!(text.contains("81500000") && !text.contains("81125000"));
}

#[test]
fn a_board_the_host_refilled_counts_as_the_refill() {
    let source = std::fs::read_to_string(demo_project().with_extension("kicad_pcb")).unwrap();
    let refilled = source.replace(
        SAVED_FILL,
        "(xy 81.5 41.5) (xy 123.5 41.5) (xy 123.5 58.5) (xy 81.5 58.5)",
    );
    let path = std::env::temp_dir().join(format!("prefilled-{}.kicad_pcb", std::process::id()));
    std::fs::write(&path, &refilled).unwrap();
    let host = PrefilledBoard::new(&path, "10.0.7-host");
    let options = BuildOptions {
        refill: Refill::With(&host),
        ..BuildOptions::default()
    };
    let built = build_bundle(&demo_project(), &options).unwrap();
    std::fs::remove_file(&path).unwrap();
    let manifest = &built.manifest;
    assert_eq!(manifest.fill_provenance, FillProvenance::Refilled);
    assert_eq!(manifest.kicad_cli_version.as_deref(), Some("10.0.7-host"));
    assert!(manifest.fill_check.as_ref().unwrap().stale);
    let document = BundleReader::open(&built.archive)
        .unwrap()
        .geometry()
        .unwrap()
        .document()
        .unwrap();
    let text = serde_json::to_string(&document.operations).unwrap();
    assert!(text.contains("81500000") && !text.contains("81125000"));
}

#[test]
fn refill_failure_is_a_typed_error() {
    let fake = FakeRefiller {
        fail: Some("exit status 3"),
        ..FakeRefiller::unchanged()
    };
    let options = BuildOptions {
        refill: Refill::With(&fake),
        ..BuildOptions::default()
    };
    let error = build_bundle(&demo_project(), &options).unwrap_err();
    assert!(matches!(error, BundleError::KicadCli { .. }), "{error}");
}

/// The demo project copied into a scratch directory, minus `skip`.
fn demo_copy(label: &str, skip: &[&str]) -> ScratchDir {
    let scratch = ScratchDir::new(label).unwrap();
    let fixture = demo_project();
    let fixture_dir = fixture.parent().unwrap();
    std::fs::create_dir(scratch.path().join("sub")).unwrap();
    for file in [
        "demo.kicad_pro",
        "demo.kicad_pcb",
        "demo.kicad_sch",
        "sub/power.kicad_sch",
    ] {
        if !skip.contains(&file) {
            std::fs::copy(fixture_dir.join(file), scratch.path().join(file)).unwrap();
        }
    }
    scratch
}

#[test]
fn a_project_without_schematic_still_builds_with_the_check_skipped() {
    let scratch = demo_copy("no-schematic", &["demo.kicad_sch", "sub/power.kicad_sch"]);
    let project = scratch.path().join("demo.kicad_pro");
    let built = build_bundle(&project, &saved_options()).unwrap();
    let manifest = &built.manifest;
    assert_eq!(manifest.cross_check.status, CrossCheckStatus::Skipped);
    assert!(manifest.cross_check.errors.is_empty());
    assert_eq!(manifest.cross_check.components_compared, 0);
    let paths: Vec<&str> = manifest.members.iter().map(|m| m.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            MATERIALIZATION_PATH,
            "sources/demo.kicad_pcb",
            "sources/demo.kicad_pro",
        ]
    );
    assert!(with_role(manifest, MemberRole::Design).is_empty());

    let bundle = BundleReader::open(&built.archive).unwrap();
    assert!(bundle.member(DESIGN_PATH).is_none());
    let geometry = bundle.geometry().unwrap();
    assert_eq!(geometry.operation_count(), built.operation_count as u64);
    let json = serde_json::to_value(manifest).unwrap();
    assert_eq!(json["cross_check"]["status"], "skipped");
    assert!(
        json["cross_check"].get("errors").is_none(),
        "empty errors omitted"
    );
    assert_eq!(
        build_bundle(&project, &saved_options()).unwrap().archive,
        built.archive
    );
}

#[test]
fn viewer_assets_are_bundled_hashed_and_read_back() {
    let viewer = ScratchDir::new("viewer").unwrap();
    let dir = viewer.path();
    std::fs::create_dir_all(dir.join("models/deep")).unwrap();
    let mut state = 0x2545_f491_u32;
    let noise: Vec<u8> = (0..4096)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()[0]
        })
        .collect();
    let files: [(&str, Vec<u8>); 3] = [
        ("noise.bin", noise),
        ("models/deep/r.step", b"ISO-10303-21;\n".repeat(200)),
        ("index.json", br#"{"meshes":[]}"#.to_vec()),
    ];
    for (path, bytes) in &files {
        std::fs::write(dir.join(path), bytes).unwrap();
    }
    let options = BuildOptions {
        viewer_dir: Some(dir),
        ..BuildOptions::default()
    };
    let built = build_bundle(&demo_project(), &options).unwrap();
    let manifest = &built.manifest;
    let viewer = with_role(manifest, MemberRole::ViewerAsset);
    let paths: Vec<&str> = viewer.iter().map(|m| m.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            "viewer/index.json",
            "viewer/models/deep/r.step",
            "viewer/noise.bin",
        ]
    );
    let bundle = BundleReader::open(&built.archive).unwrap();
    for (path, bytes) in &files {
        let name = format!("viewer/{path}");
        let listed = viewer.iter().find(|m| m.path == name).unwrap();
        assert_eq!(listed.sha256, sha256_hex(bytes));
        assert_eq!(listed.bytes, bytes.len() as u64);
        assert!(listed.member_schema.is_none());
        assert_eq!(bundle.member(&listed.path).unwrap(), bytes.as_slice());
    }
    // Viewer members sort after the sources, and the build stays deterministic.
    assert_eq!(manifest.members.last().unwrap().path, "viewer/noise.bin");
    assert_eq!(
        build_bundle(&demo_project(), &options).unwrap().archive,
        built.archive
    );
    // Deflated only when that is smaller: the repetitive text is, the
    // noise is not (a stored member reads back borrowed from the archive).
    let entries = read_zip(&built.archive).unwrap();
    let data = |name: &str| &entries.iter().find(|e| e.name == name).unwrap().data;
    assert!(matches!(data("viewer/models/deep/r.step"), Cow::Owned(_)));
    assert!(matches!(data("viewer/noise.bin"), Cow::Borrowed(_)));
}

#[cfg(unix)]
#[test]
fn viewer_symlinks_are_rejected() {
    let viewer = ScratchDir::new("viewer-link").unwrap();
    let dir = viewer.path();
    std::fs::write(dir.join("real.bin"), b"x").unwrap();
    std::os::unix::fs::symlink(dir.join("real.bin"), dir.join("link.bin")).unwrap();
    let options = BuildOptions {
        viewer_dir: Some(dir),
        ..BuildOptions::default()
    };
    let error = build_bundle(&demo_project(), &options).unwrap_err();
    assert!(
        matches!(&error, BundleError::ViewerAssetSymlink(path) if path.ends_with("link.bin")),
        "{error}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn viewer_paths_that_are_not_utf8_are_rejected() {
    use std::os::unix::ffi::OsStrExt;
    let viewer = ScratchDir::new("viewer-name").unwrap();
    let name = std::ffi::OsStr::from_bytes(b"bad-\xff.bin");
    std::fs::write(viewer.path().join(name), b"x").unwrap();
    let options = BuildOptions {
        viewer_dir: Some(viewer.path()),
        ..BuildOptions::default()
    };
    let error = build_bundle(&demo_project(), &options).unwrap_err();
    assert!(matches!(error, BundleError::ViewerAssetPath(_)), "{error}");
}

/// Opt-in check against a real project and the real `kicad-cli`:
/// `PRISM_BUNDLE_PROJECT=/path/to/board.kicad_pro cargo test -p prism-bundle
/// --release -- --ignored --nocapture real_project`. Nothing it produces is
/// written into the repository.
#[test]
#[ignore = "needs a local KiCad project and kicad-cli"]
fn real_project() {
    let Some(project) = std::env::var_os("PRISM_BUNDLE_PROJECT") else {
        eprintln!("PRISM_BUNDLE_PROJECT is not set; skipping");
        return;
    };
    let cli = KicadCli::discover();
    let options = BuildOptions {
        refill: cli
            .as_ref()
            .map_or(Refill::Disabled, |cli| Refill::With(cli)),
        ..BuildOptions::default()
    };
    let built = build_bundle(std::path::Path::new(&project), &options).unwrap();
    let manifest = &built.manifest;
    eprintln!(
        "{} bytes, {} operations, fills {:?} (kicad-cli {:?}), cross-check {:?}",
        built.archive.len(),
        built.operation_count,
        manifest.fill_provenance,
        manifest.kicad_cli_version,
        manifest.cross_check
    );
    for (stage, elapsed) in &built.timings {
        eprintln!("  {stage}: {:.3} s", elapsed.as_secs_f64());
    }
    BundleReader::open(&built.archive)
        .unwrap()
        .geometry()
        .unwrap()
        .document()
        .unwrap();
}
