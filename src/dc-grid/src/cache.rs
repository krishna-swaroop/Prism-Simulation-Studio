//! Meshes kept between runs, so a re-run that only changes values solves
//! once on the mesh an earlier run built.
//!
//! The board model, its planes and the adaptive mesh depend on the bundle,
//! the solved rails, the terminals' pads and the settings, not on how much
//! current flows: on a 12-layer board, with every load's current scaled by
//! 0.5-3 and one rail's by 10, a cold run refined to the same mesh, and one
//! solve on the stored mesh read every drop within 0.5 % of the largest
//! drop of a cold run. The key is the setup with those values left out, so
//! a change to anything else misses rather than reusing a mesh built for
//! something different. Whether a load draws current at all stays in the
//! key: a rail with no current is never refined.

use crate::engine::{BudgetRecord, Run};
use crate::mesh::Mesh;
use crate::vias::Classified;
use board_model::model::BoardModel;
use board_model::planes::PlaneNotes;
use serde_json::Value;
use sha2::{Digest, Sha256};
use sim_contracts::SimSetup;
use std::path::{Path, PathBuf};

/// Layout of a stored mesh; bump when the stored types change.
pub const FORMAT: u32 = 2;

/// zstd level for stored meshes: the fastest level stores a 12-layer
/// board's mesh in about a third of its 148 MB.
const LEVEL: i32 = 1;

/// Hash of the engine's mesh-deciding sources (see `build.rs`).
pub const SOURCE_HASH: &str = env!("DC_GRID_SOURCE_HASH");

/// What a re-run takes from the run that built the mesh.
#[derive(Debug, serde::Deserialize)]
pub struct Stored {
    pub format: u32,
    pub key: String,
    pub model: BoardModel,
    pub notes: PlaneNotes,
    pub vias: Classified,
    pub mesh: Mesh,
    pub budget: BudgetRecord,
    /// The data the bundle does not state (`Resolved::missing`).
    pub missing: Vec<(String, String)>,
}

/// The same fields borrowed from a finished run, for writing.
#[derive(serde::Serialize)]
struct Storing<'a> {
    format: u32,
    key: &'a str,
    model: &'a BoardModel,
    notes: &'a PlaneNotes,
    vias: &'a Classified,
    mesh: &'a Mesh,
    budget: &'a BudgetRecord,
    missing: &'a [(String, String)],
}

/// Fields that change what flows, not the copper or the mesh.
const VALUES: [(&str, &[&str]); 3] = [
    ("rails", &["voltage_v", "tolerance_pct", "inferred"]),
    ("converters", &["kind", "efficiency", "quiescent_current_a"]),
    ("loads", &["current_a"]),
];

/// Analysis settings that do not reach the mesh.
const OUTPUT_SETTINGS: [&str; 2] = ["outputs", "linear_solver"];

fn strip(setup: &mut Value, analysis_id: &str) {
    let Some(object) = setup.as_object_mut() else {
        return;
    };
    object.remove("name");
    for (list, fields) in VALUES {
        for item in object
            .get_mut(list)
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            let Some(item) = item.as_object_mut() else {
                continue;
            };
            let draws = item
                .get("current_a")
                .and_then(Value::as_f64)
                .map(|a| a > 0.0);
            for field in fields {
                item.remove(*field);
            }
            if let Some(draws) = draws {
                item.insert("draws".into(), Value::Bool(draws));
            }
        }
    }
    if let Some(analyses) = object.get_mut("analyses").and_then(Value::as_array_mut) {
        analyses.retain(|a| a.get("id").and_then(Value::as_str) == Some(analysis_id));
        for settings in analyses
            .iter_mut()
            .filter_map(|a| a.get_mut("settings").and_then(Value::as_object_mut))
        {
            for name in OUTPUT_SETTINGS {
                settings.remove(name);
            }
        }
    }
}

/// JSON with object keys in order, whatever map the build uses.
fn canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push(':');
                canonical(&map[key], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canonical(item, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// The key a mesh for `analysis_id` of `setup` on bundle `bundle_sha256` is
/// stored under.
///
/// # Errors
/// When the setup cannot be read back as JSON.
pub fn key(
    bundle_sha256: &str,
    setup: &SimSetup,
    analysis_id: &str,
) -> Result<String, serde_json::Error> {
    let mut value = serde_json::to_value(setup)?;
    strip(&mut value, analysis_id);
    let mut text = format!("dc-grid {FORMAT} {SOURCE_HASH} {bundle_sha256} {analysis_id} ");
    canonical(&value, &mut text);
    let digest = Sha256::digest(text.as_bytes());
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

fn path(dir: &Path, key: &str) -> PathBuf {
    dir.join(format!("{key}.dcmesh"))
}

fn encode(stored: &Storing<'_>) -> std::io::Result<Vec<u8>> {
    let bytes = postcard::to_stdvec(stored).map_err(std::io::Error::other)?;
    zstd::encode_all(bytes.as_slice(), LEVEL)
}

/// A stored mesh of this format; `None` for anything else.
fn decode(packed: &[u8]) -> Option<Stored> {
    let bytes = zstd::decode_all(packed).ok()?;
    let stored: Stored = postcard::from_bytes(&bytes).ok()?;
    (stored.format == FORMAT).then_some(stored)
}

/// The mesh stored under `key`, if there is a readable one of this format.
/// A hit marks the file used now, so a host that keeps the most recently
/// modified meshes keeps the ones in use.
#[must_use]
pub fn load(dir: &Path, key: &str) -> Option<Stored> {
    let file = path(dir, key);
    let stored = decode(&std::fs::read(&file).ok()?)?;
    if stored.key != key {
        return None;
    }
    if let Ok(handle) = std::fs::File::options().write(true).open(&file) {
        // Best effort: a read-only cache still serves the mesh.
        let _ = handle.set_modified(std::time::SystemTime::now());
    }
    Some(stored)
}

/// Stores `run`'s mesh under `key`, replacing any stored one at once.
///
/// # Errors
/// When the directory cannot be written.
pub fn store(dir: &Path, key: &str, run: &Run) -> std::io::Result<()> {
    let packed = encode(&Storing {
        format: FORMAT,
        key,
        model: &run.model,
        notes: &run.notes,
        vias: &run.vias,
        mesh: &run.mesh,
        budget: &run.budget,
        missing: &run.resolved.missing,
    })?;
    std::fs::create_dir_all(dir)?;
    let target = path(dir, key);
    let partial = dir.join(format!("{key}.{}.partial", std::process::id()));
    std::fs::write(&partial, packed)?;
    std::fs::rename(&partial, target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn setup(value: Value) -> SimSetup {
        serde_json::from_value(value).expect("setup")
    }

    fn base() -> Value {
        json!({
            "schema": "prism.sim.setup", "version": "a0", "name": "a",
            "bundle": {"board_id": "main"}, "materials": {"slices": {}}, "components": {},
            "rails": [{"id": "r", "net": "N", "voltage_v": 3.3}],
            "terminals": [{"id": "t", "positive": ["U1.1"], "reference": []}],
            "sources": [], "probes": [],
            "loads": [{"id": "l", "rail": "r", "terminal": "t", "current_a": 1.0, "distribution": "uniform"}],
            "converters": [],
            "analyses": [{"id": "dc", "kind": "dc-drop", "rails": ["r"],
                          "settings": {"outputs": {"via_currents": true}, "mesh": {"adaptive": true}}}]
        })
    }

    fn key_of(value: Value) -> String {
        key("bundle", &setup(value), "dc").expect("key")
    }

    #[test]
    fn values_that_do_not_reach_the_mesh_keep_the_key() {
        let mut edited = base();
        edited["name"] = json!("b");
        edited["loads"][0]["current_a"] = json!(7.5);
        edited["rails"][0]["voltage_v"] = json!(1.8);
        edited["analyses"][0]["settings"]["outputs"] = json!({"via_currents": false});
        assert_eq!(key_of(base()), key_of(edited));
    }

    #[test]
    fn copper_pads_settings_and_idle_loads_change_the_key() {
        let mut pads = base();
        pads["terminals"][0]["positive"] = json!(["U1.2"]);
        let mut mesh = base();
        mesh["analyses"][0]["settings"]["mesh"] = json!({"adaptive": true, "accuracy_level": 2});
        let mut idle = base();
        idle["loads"][0]["current_a"] = json!(0.0);
        let k = key_of(base());
        for other in [pads, mesh, idle] {
            assert_ne!(k, key_of(other));
        }
        assert_ne!(k, key("other-bundle", &setup(base()), "dc").expect("key"));
    }

    fn budget() -> BudgetRecord {
        BudgetRecord {
            target: 1,
            final_budget: 1,
            adaptive: None,
        }
    }

    fn solve(case: &crate::cases::Case, mesh: &Mesh) -> crate::circuit::Solution {
        crate::circuit::solve(
            &crate::circuit::Problem {
                model: &case.model,
                mesh,
                electrics: &case.electrics,
                plating: case.plating,
                supplies: &case.supplies,
                draws: &case.draws,
                couplings: &[],
                pin_resistance_ohm: crate::cases::PIN_OHM,
                drop_floating_islands: true,
                scale: None,
            },
            &crate::solve::FaerCholesky,
        )
        .expect("solve")
    }

    #[test]
    fn a_stored_mesh_solves_exactly_as_the_mesh_it_was_stored_from() {
        let case = crate::cases::via_spreading().expect("case");
        let options = crate::mesh::MeshOptions {
            budget: 2_000,
            accuracy_level: 16,
            pads: crate::mesh::PadAssociation::Touch,
            vias: crate::mesh::ViaContact::Wall,
            contact: crate::mesh::PadContact::Ideal,
        };
        let mesh = crate::mesh::build(&case.model, &options).expect("mesh");
        let (notes, vias, budget) = (PlaneNotes::default(), Classified::default(), budget());
        let storing = |key| Storing {
            format: FORMAT,
            key,
            model: &case.model,
            notes: &notes,
            vias: &vias,
            mesh: &mesh,
            budget: &budget,
            missing: &[],
        };
        let packed = encode(&storing("k")).expect("encode");
        let stored = decode(&packed).expect("decode");
        assert_eq!(stored.key, "k");
        assert_eq!(stored.model, case.model);
        assert_eq!(stored.budget, budget);
        // Same bytes again, and the same answer to the last bit.
        let again = encode(&Storing {
            mesh: &stored.mesh,
            model: &stored.model,
            ..storing("k")
        })
        .expect("encode");
        assert_eq!(packed, again);
        assert_eq!(
            solve(&case, &mesh).voltages,
            solve(&case, &stored.mesh).voltages
        );
    }

    #[test]
    fn unreadable_or_other_meshes_are_misses() {
        let dir = std::env::temp_dir().join(format!("dc-grid-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        assert!(load(&dir, "absent").is_none());
        std::fs::write(path(&dir, "junk"), b"not a mesh").expect("write");
        assert!(load(&dir, "junk").is_none());
        assert!(decode(&zstd::encode_all(&b"\x09"[..], LEVEL).expect("zstd")).is_none());
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn canonical_json_orders_keys() {
        let mut a = String::new();
        let mut b = String::new();
        canonical(&json!({"b": 1, "a": [{"d": 2, "c": 3}]}), &mut a);
        canonical(&json!({"a": [{"c": 3, "d": 2}], "b": 1}), &mut b);
        assert_eq!(a, b);
        assert_eq!(a, r#"{"a":[{"c":3,"d":2}],"b":1}"#);
    }
}
