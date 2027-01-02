//! End-to-end engine regression goldens extending `fixtures/golden`.
//!
//! Covers impedance (`pi-ac`), DC drop (`dc-drop`), droop (`pdn-transient`),
//! decoupling, thermal, part tolerances, multi-drive plane noise maps, and
//! Touchstone network export on boards already in `fixtures/`.
//!
//! Every case in `fixtures/golden/sim-worker/cases.json` is run through
//! `sim-worker` and compared against its frozen `<case>.json` using per-analysis
//! tolerances (1e-5 relative for impedance, Touchstone network samples, DC drop,
//! and noise-map voltages; 1e-3 relative for droop and thermal temperatures).
//! When a value moves, the failure names the board, quantity, old value, new
//! value, and tolerance.
//!
//! Run:
//!   `cargo test --locked -p sim-worker --test golden`
//! Update after an intended change (both `ac-cell` and `sim-worker` goldens):
//!   `UPDATE_GOLDENS=1 cargo test --locked --release -p ac-cell -p sim-worker --test golden`
//! Or update `sim-worker` goldens alone:
//!   `UPDATE_GOLDENS=1 cargo test --locked -p sim-worker --test golden`

mod compare;
mod schema;

use compare::{DC_REL_TOL, check_rel, compare_job};
use prism_bundle::manifest::sha256_hex;
use schema::{BoardGolden, extract_job};
use serde_json::{Value, json};
use sim_contracts::SimResult;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden_dir() -> PathBuf {
    root().join("fixtures/golden/sim-worker")
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn load_setup(case: &Value) -> Result<Value, String> {
    if let Some(path) = case["setup_file"].as_str() {
        read_json(&root().join(path))
    } else {
        Ok(case["setup"].clone())
    }
}

fn run_worker_job(
    ws: &Path,
    cache: &Path,
    bundle: &[u8],
    setup: &Value,
    job_spec: &Value,
) -> Result<SimResult, String> {
    if ws.exists() {
        std::fs::remove_dir_all(ws).map_err(|e| e.to_string())?;
    }
    std::fs::create_dir_all(ws).map_err(|e| e.to_string())?;
    let mut setup_doc = setup.clone();
    if let Some(remove) = job_spec["remove_components"].as_array()
        && let Some(comps) = setup_doc["components"].as_object_mut()
    {
        for key in remove.iter().filter_map(Value::as_str) {
            comps.remove(key);
        }
    }
    let setup_bytes = serde_json::to_vec(&setup_doc).map_err(|e| e.to_string())?;
    let mut job = json!({
        "schema": "prism.sim.job",
        "version": "a0",
        "job_id": job_spec["id"],
        "engine": { "id": job_spec["engine"] },
        "bundle": { "path": "board.prism", "sha256": sha256_hex(bundle) },
        "setup": { "path": "setup.json", "sha256": sha256_hex(&setup_bytes) },
        "analysis_id": job_spec["analysis"],
        "mesh_cache_dir": cache.to_string_lossy(),
    });
    if !job_spec["field"].is_null() {
        job["field"] = job_spec["field"].clone();
    }
    std::fs::write(ws.join("board.prism"), bundle).map_err(|e| e.to_string())?;
    std::fs::write(ws.join("setup.json"), &setup_bytes).map_err(|e| e.to_string())?;
    let job_path = ws.join("job.json");
    std::fs::write(&job_path, job.to_string()).map_err(|e| e.to_string())?;
    let out = Command::new(env!("CARGO_BIN_EXE_sim-worker"))
        .arg("run")
        .arg(&job_path)
        .output()
        .map_err(|e| format!("spawn sim-worker: {e}"))?;
    let res_bytes = std::fs::read(ws.join("out/result.json")).map_err(|e| {
        format!(
            "missing result.json ({e}); stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        )
    })?;
    let res: SimResult = serde_json::from_slice(&res_bytes).map_err(|e| e.to_string())?;
    if res.status != "succeeded" {
        return Err(format!("job failed: {:?}", res.failure));
    }
    Ok(res)
}

fn run_board(name: &str, case: &Value) -> Result<BoardGolden, String> {
    let bundle_path = root().join(case["bundle"].as_str().unwrap_or_default());
    let bundle = std::fs::read(&bundle_path)
        .map_err(|e| format!("{name}: {}: {e}", bundle_path.display()))?;
    let setup = load_setup(case)?;
    let work_root = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("sim-worker-goldens")
        .join(name);
    if work_root.exists() {
        std::fs::remove_dir_all(&work_root).map_err(|e| e.to_string())?;
    }
    let cache = work_root.join("cache");
    std::fs::create_dir_all(&cache).map_err(|e| e.to_string())?;
    let mut jobs = BTreeMap::new();
    for spec in case["jobs"].as_array().into_iter().flatten() {
        let id = spec["id"].as_str().unwrap_or("job").to_owned();
        let ws = work_root.join(&id);
        let t0 = std::time::Instant::now();
        let res = run_worker_job(&ws, &cache, &bundle, &setup, spec)
            .map_err(|e| format!("{name} / {id}: {e}"))?;
        eprintln!("{name} / {id}: {:.2} s", t0.elapsed().as_secs_f64());
        jobs.insert(id, extract_job(&res, &ws)?);
    }
    Ok(BoardGolden { jobs })
}

fn check_board(name: &str, got: &BoardGolden, path: &Path, failures: &mut Vec<String>) {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            failures.push(format!("{name}: {}: {e}", path.display()));
            return;
        }
    };
    let golden: BoardGolden = match serde_json::from_str(&text) {
        Ok(g) => g,
        Err(e) => {
            failures.push(format!("{name}: {}: {e}", path.display()));
            return;
        }
    };
    for (job_id, g_job) in &golden.jobs {
        match got.jobs.get(job_id) {
            Some(n_job) => failures.extend(compare_job(name, job_id, g_job, n_job)),
            None => failures.push(format!("{name} / {job_id}: missing in new run")),
        }
    }
}

fn check_all() -> Result<Vec<String>, String> {
    let spec = read_json(&golden_dir().join("cases.json"))?;
    let update = std::env::var_os("UPDATE_GOLDENS").is_some();
    let mut failures = Vec::new();
    for (name, case) in spec["cases"].as_object().into_iter().flatten() {
        let got = match run_board(name, case) {
            Ok(g) => g,
            Err(e) => {
                failures.push(e);
                continue;
            }
        };
        let path = golden_dir().join(format!("{name}.json"));
        if update {
            let text = serde_json::to_string_pretty(&got).map_err(|e| e.to_string())?;
            std::fs::write(&path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))?;
        } else {
            check_board(name, &got, &path, &mut failures);
        }
    }
    Ok(failures)
}

#[test]
fn moved_value_reports_board_quantity_old_new_and_tolerance() {
    let mut failures = Vec::new();
    check_rel(
        "cmp-bga-field / dc",
        "loads.u1.max_drop_v",
        (0.010, 0.0102),
        (DC_REL_TOL, 1e-12),
        &mut failures,
    );
    assert_eq!(failures.len(), 1);
    let msg = &failures[0];
    assert!(msg.contains("cmp-bga-field"), "{msg}");
    assert!(msg.contains("loads.u1.max_drop_v"), "{msg}");
    assert!(msg.contains("old="), "{msg}");
    assert!(msg.contains("new="), "{msg}");
    assert!(msg.contains("tol="), "{msg}");

    let old_curve = schema::CurveGolden {
        freqs: vec![1e6, 1e7],
        z: vec![[0.05, 0.10], [0.05, 0.20]],
    };
    let mut moved_curve = old_curve.clone();
    moved_curve.z[1][1] *= 1.0 + 2.0 * compare::IMPEDANCE_REL_TOL;
    let old_job = schema::JobGolden::PiAc(schema::PiAcGolden {
        unknowns: Some(100),
        loads: BTreeMap::new(),
        curves: BTreeMap::from([("z-u1".into(), old_curve)]),
        tolerances: None,
        network: None,
    });
    let new_job = schema::JobGolden::PiAc(schema::PiAcGolden {
        unknowns: Some(100),
        loads: BTreeMap::new(),
        curves: BTreeMap::from([("z-u1".into(), moved_curve)]),
        tolerances: None,
        network: None,
    });
    let z_fail = compare_job("cmp-bga-field", "z", &old_job, &new_job);
    assert_eq!(z_fail.len(), 1);
    assert!(
        z_fail[0].contains("cmp-bga-field / z / curve.z-u1"),
        "{z_fail:?}"
    );
    assert!(z_fail[0].contains("tol=rel 1.0e-5"), "{z_fail:?}");
}

#[test]
fn engine_goldens() {
    let failures = match check_all() {
        Ok(f) => f,
        Err(e) => vec![e],
    };
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
