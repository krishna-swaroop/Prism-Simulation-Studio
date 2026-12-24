//! Opening packs, version gating, chunk reads, and unit conversion, on
//! the synthetic demo board shared with prism-bundle's tests.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration test crate: helpers outside #[test] fns fail loudly by design"
)]

use kicad_monkey_core::board_materialization::materialize_project;
use kicad_monkey_materialization_pack::encode_pack;
use prism_geometry::header::{ACCEPTED_VERSIONS, with_header};
use prism_geometry::model::{MaterialOperation, MaterializationDocumentA0};
use prism_geometry::units::{body_slice_depths_m, bounds_m};
use prism_geometry::{GeometryError, PackCache};

const BOARD: &str = include_str!("../../prism-bundle/tests/fixtures/demo/demo.kicad_pcb");
const PROJECT: &str = include_str!("../../prism-bundle/tests/fixtures/demo/demo.kicad_pro");

fn complete() -> MaterializationDocumentA0 {
    let request = serde_json::from_value(serde_json::json!({
        "type": "kicad_monkey.materialization.request",
        "version": "a0",
        "products": ["components", "copper", "dielectric", "holes", "paste", "silkscreen", "solder_mask"],
        "tile_size_nm": 10_000_000,
        "max_source_bytes": "1048576",
        "max_operations": 1_000_000,
        "max_points": 10_000_000
    }))
    .unwrap();
    materialize_project(BOARD, Some(PROJECT), &request).unwrap()
}

fn index_of(operation: &MaterialOperation) -> u32 {
    match operation {
        MaterialOperation::SurfaceOperation(surface) => surface.index,
        MaterialOperation::HoleOperation(hole) => hole.index,
    }
}

#[test]
fn reads_what_the_pinned_materializer_writes() {
    let written = kicad_monkey_core::board_materialization::MATERIALIZATION_SCHEMA;
    assert_eq!(ACCEPTED_VERSIONS[0].0, written);
}

#[test]
fn chunk_reads_equal_the_complete_document() {
    let document = complete();
    let pack = encode_pack(&document).unwrap();
    let cache = PackCache::default();
    let geometry = cache.geometry(&pack).unwrap();
    assert_eq!(geometry.operation_count(), document.operations.len() as u64);
    assert_eq!(geometry.components().len(), 4);
    for (position, chunk) in geometry.chunks().iter().enumerate() {
        let read = geometry.operations_at(position).unwrap();
        let first = chunk.first_operation_index as usize;
        let expected = &document.operations[first..first + chunk.operation_count as usize];
        assert_eq!(
            serde_json::to_value(&read).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
    }
}

#[test]
fn selects_chunks_by_slice_and_net_and_binds_operations() {
    let pack = encode_pack(&complete()).unwrap();
    let cache = PackCache::default();
    let geometry = cache.geometry(&pack).unwrap();
    let gnd: Vec<usize> = geometry.chunks_with_net("GND").map(|(p, _)| p).collect();
    assert!(!gnd.is_empty());
    for position in gnd {
        let operations = geometry.operations_at(position).unwrap();
        assert!(!operations.is_empty());
    }
    let pad = geometry
        .binding()
        .iter()
        .find(|entry| {
            entry.refdes.as_deref() == Some("R1") && entry.pad_number.as_deref() == Some("1")
        })
        .unwrap();
    let bound = geometry.binding_of(pad.operation_index);
    assert!(
        bound
            .iter()
            .all(|entry| entry.operation_index == pad.operation_index)
    );
    let position = geometry
        .chunks()
        .iter()
        .position(|c| {
            pad.operation_index >= c.first_operation_index
                && pad.operation_index < c.first_operation_index + c.operation_count
        })
        .unwrap();
    let operations = geometry.operations_at(position).unwrap();
    assert!(
        operations
            .iter()
            .any(|op| index_of(op) == pad.operation_index)
    );
}

#[test]
fn rejects_other_pack_formats_and_schemas() {
    let pack = encode_pack(&complete()).unwrap();
    let mut future = pack.clone();
    future[8] = 7;
    assert!(matches!(
        PackCache::default().geometry(&future),
        Err(GeometryError::UnsupportedPackFormat(7))
    ));
    assert!(matches!(
        PackCache::default().geometry(b"not a pack"),
        Err(GeometryError::Pack(_))
    ));
    // Same-length schema edit inside the JSON header.
    let text = b"kicad_monkey.materialization.a0";
    let at = pack.windows(text.len()).position(|w| w == text).unwrap();
    let mut other = pack.clone();
    other[at + text.len() - 1] = b'9';
    assert!(matches!(
        PackCache::default().geometry(&other),
        Err(GeometryError::UnsupportedSchema { .. })
    ));
}

#[test]
fn converts_to_metres_and_derives_depths() {
    let pack = encode_pack(&complete()).unwrap();
    let cache = PackCache::default();
    let geometry = cache.geometry(&pack).unwrap();
    let depths = body_slice_depths_m(geometry.stack()).unwrap();
    let keys: Vec<&str> = depths.iter().map(|d| d.key.as_str()).collect();
    assert_eq!(keys.len(), 3, "{keys:?}");
    let last = depths.last().unwrap();
    assert!((last.bottom_depth_m - 1.58e-3).abs() < 1e-12, "{last:?}");
    assert_eq!(depths[0].top_depth_m, 0.0);
    assert!((depths[1].top_depth_m - 35e-6).abs() < 1e-12);
    let bounds = bounds_m(&geometry.chunks()[0].bounds);
    assert!(bounds.min_x_m <= bounds.max_x_m && bounds.max_x_m < 0.2);
}

/// `pack` with members added to its JSON header: `extra` at the top and
/// `nested` in the first net.
fn with_unknown_members(pack: &[u8]) -> Vec<u8> {
    let length = u32::from_le_bytes([pack[12], pack[13], pack[14], pack[15]]) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&pack[16..16 + length]).unwrap();
    header["zones_of_a_later_version"] = serde_json::json!([{"uid": "z", "priority": 2}]);
    header["nets"][0]["later_optional_field"] = serde_json::json!(1.5);
    with_header(pack, &serde_json::to_vec(&header).unwrap()).unwrap()
}

#[test]
fn unknown_header_members_are_ignored() {
    let pack = encode_pack(&complete()).unwrap();
    let extended = with_unknown_members(&pack);
    let (cache, plain) = (PackCache::default(), PackCache::default());
    let geometry = cache.geometry(&extended).unwrap();
    let original = plain.geometry(&pack).unwrap();
    // Everything else reads exactly as from the original pack.
    assert_eq!(geometry.operation_count(), original.operation_count());
    let json = |value: &dyn erased::Json| value.json();
    assert_eq!(json(&geometry.binding()), json(&original.binding()));
    assert_eq!(json(&geometry.chunks()), json(&original.chunks()));
    for position in 0..geometry.chunks().len() {
        assert_eq!(
            json(&geometry.operations_at(position).unwrap()),
            json(&original.operations_at(position).unwrap())
        );
    }
}

#[test]
fn an_unknown_version_is_refused_naming_what_is_accepted() {
    let pack = encode_pack(&complete()).unwrap();
    let length = u32::from_le_bytes([pack[12], pack[13], pack[14], pack[15]]) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&pack[16..16 + length]).unwrap();
    header["schema"] = serde_json::json!("kicad_monkey.materialization.a7");
    header["version"] = serde_json::json!("a7");
    let future = with_header(&pack, &serde_json::to_vec(&header).unwrap()).unwrap();
    let error = PackCache::default().geometry(&future).unwrap_err();
    let message = error.to_string();
    assert!(
        matches!(&error, GeometryError::UnsupportedSchema { schema, version, .. }
            if schema == "kicad_monkey.materialization.a7" && version == "a7"),
        "{message}"
    );
    assert!(
        message.contains("kicad_monkey.materialization.a0"),
        "{message}"
    );
}

/// The generated types have no `PartialEq`; compare their JSON.
mod erased {
    pub trait Json {
        fn json(&self) -> String;
    }

    impl<T: serde::Serialize> Json for T {
        fn json(&self) -> String {
            serde_json::to_string(self).unwrap()
        }
    }
}

// The producer's own a0 and a1 packs of one demo board: the viewer
// fixtures `demo-a0.kmpack` and `demo.kmpack` of KiCAD-Prism commit
// f49762963 (feature/pi-suite), copied unchanged.
const PRODUCER_A0: &[u8] = include_bytes!("fixtures/producer-a0.kmpack");
const PRODUCER_A1: &[u8] = include_bytes!("fixtures/producer-a1.kmpack");

#[test]
fn a_producer_a1_pack_has_the_operations_of_its_a0() {
    let (cache_a0, cache_a1) = (PackCache::default(), PackCache::default());
    let a0 = cache_a0.geometry(PRODUCER_A0).unwrap();
    let a1 = cache_a1.geometry(PRODUCER_A1).unwrap();
    let json = |value: &dyn erased::Json| value.json();
    assert_eq!(json(&a0.nets()), json(&a1.nets()));
    assert_eq!(json(&a0.binding()), json(&a1.binding()));
    assert_eq!(a0.chunks().len(), a1.chunks().len());
    for position in 0..a0.chunks().len() {
        assert_eq!(
            json(&a0.operations_at(position).unwrap()),
            json(&a1.operations_at(position).unwrap())
        );
    }
}

/// `design_facts` with the pads of a footprint, one of them without a net,
/// and members of a later version.
#[test]
fn footprint_pads_are_read_from_an_a1_header() {
    let pack = encode_pack(&complete()).unwrap();
    let length = u32::from_le_bytes([pack[12], pack[13], pack[14], pack[15]]) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&pack[16..16 + length]).unwrap();
    (header["schema"], header["version"]) = (ACCEPTED_VERSIONS[1].0.into(), "a1".into());
    header["design_facts"] = serde_json::json!({"footprint_pads": [
        {"source_uid": "c1", "later": 1, "pads": [
            {"source_uid": "p1", "number": "1", "net_key": "n1"},
            {"source_uid": "p2", "number": ""}]}]});
    let a1 = with_header(&pack, &serde_json::to_vec(&header).unwrap()).unwrap();
    let cache = PackCache::default();
    let geometry = cache.geometry(&a1).unwrap();
    let [part] = geometry.footprint_pads() else {
        panic!("one footprint");
    };
    assert_eq!(part.source_uid, "c1");
    assert_eq!(part.pads[0].net_key.as_deref(), Some("n1"));
    assert_eq!(part.pads[1].net_key, None);
    let plain = PackCache::default();
    assert!(plain.geometry(&pack).unwrap().footprint_pads().is_empty());
}
