//! Regression goldens and physics oracles for the cell engine.
//!
//! Every case in `fixtures/golden/ac-cell/cases.json` is run on a fixed
//! 40-point grid and compared with its frozen `<case>.json`: the model
//! counts must match exactly, and every impedance term within 1e-6 of its
//! matrix's scale at that frequency, `|ΔZij| ≤ 1e-6 · sqrt(|Zii| · |Zjj|)`
//! with the golden's diagonal, the larger of the point's own and its
//! neighbours' on the grid: at a dip a port's capacitance and inductance
//! cancel, and the rounding of both is left on the small remainder, which the
//! points beside it show the size of. A transfer term far below the ports' own
//! impedances (a near-zero coupling, a term at a dip) carries the rounding
//! of the whole matrix, so its error is judged against that matrix and not
//! against itself.
//!
//! The goldens are made on macOS (arm64) and pass on Windows (x86-64,
//! MSVC) too since the plate joins are solved as offsets from a group root.
//! Cases with an `oracle` also check their loop inductance at 1 MHz against
//! FastHenry on the same copper, within the case's accepted band.
//!
//! Run with `cargo test --release -p ac-cell --test golden` (CI does);
//! debug builds skip it, the engine being too slow unoptimised.
//! `UPDATE_GOLDENS=1` rewrites the goldens instead of comparing, for a
//! change meant to move results.

use ac_cell::api::{self, Options, Setup};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Runs share process-wide engine state, so one at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

const REL_TOL: f64 = 1e-6;
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden_dir() -> PathBuf {
    root().join("fixtures/golden/ac-cell")
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn freqs(spec: &Value) -> Vec<f64> {
    let (a, b) = (
        spec["from_hz"].as_f64().unwrap_or(1e6),
        spec["to_hz"].as_f64().unwrap_or(2e9),
    );
    let n = spec["points"].as_u64().unwrap_or(40) as usize;
    (0..n)
        .map(|k| a * (b / a).powf(k as f64 / (n - 1).max(1) as f64))
        .collect()
}

/// The library setup of `case` on `grid`: its ports, and its shorts as
/// zero-ohm parts.
fn setup_of(case: &Value, grid: &[f64]) -> Result<Setup, String> {
    let shorts: Vec<Value> = case["shorts"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|p| json!({"part": p, "c": 0, "r": 0, "l": 0}))
                .collect()
        })
        .unwrap_or_default();
    let v = json!({
        "rails": case["rails"], "reference": case["reference"],
        "ports": case["ports"], "components": shorts, "freqs": grid,
    });
    serde_json::from_value(v).map_err(|e| e.to_string())
}

/// Runs `case` through the library and returns its golden record: counts,
/// ports, frequencies, Z.
fn run_case(name: &str, case: &Value, grid: &[f64]) -> Result<Value, String> {
    let path = root().join(case["bundle"].as_str().unwrap_or_default());
    let bytes = std::fs::read(&path).map_err(|e| format!("{name}: {}: {e}", path.display()))?;
    let o = api::run(&bytes, &setup_of(case, grid)?, &Options::default(), &())
        .map_err(|e| e.to_string())?;
    let z: Vec<Vec<[f64; 2]>> =
        o.z.iter()
            .map(|m| m.iter().map(|c| [c.re, c.im]).collect())
            .collect();
    Ok(
        json!({"counts": o.counts, "ports": o.names.len(), "port_names": o.names, "freqs": o.freqs, "z": z}),
    )
}

/// Largest scaled difference between two Z records, and where: per term
/// `|ΔZij| / sqrt(|Zii| · |Zjj|)`, the diagonal from `a` (the golden) at
/// the same frequency.
fn worst_rel(a: &Value, b: &Value) -> (f64, String) {
    if let Some(why) = shape_differs(a, b) {
        return (f64::INFINITY, why);
    }
    let mut worst = (0.0, String::new());
    let p = a["ports"].as_u64().unwrap_or(1) as usize;
    let c = |v: &Value, i: usize| v[i].as_f64().unwrap_or(f64::NAN);
    let norm = |v: &Value| c(v, 0).hypot(c(v, 1));
    let (za, zb) = (a["z"].as_array(), b["z"].as_array());
    let points: Vec<&Value> = za.into_iter().flatten().collect();
    for (k, (pa, pb)) in points.iter().zip(zb.into_iter().flatten()).enumerate() {
        let terms: Vec<&Value> = pa.as_array().into_iter().flatten().collect();
        let near = &points[k.saturating_sub(1)..(k + 2).min(points.len())];
        let diag = |i: usize| {
            let own = near.iter().map(|z| norm(&z[i * p + i]));
            own.fold(0.0, f64::max)
        };
        for (j, (x, y)) in terms
            .iter()
            .zip(pb.as_array().into_iter().flatten())
            .enumerate()
        {
            let (dr, di) = (c(x, 0) - c(y, 0), c(x, 1) - c(y, 1));
            let scale = (diag(j / p) * diag(j % p)).sqrt();
            let r = dr.hypot(di) / scale.max(1e-300);
            if r.is_nan() || r > worst.0 {
                worst = (r, format!("point {k} term {j}"));
            }
        }
    }
    worst
}

/// One port of 1 nF and 1 nH in series on a grid through its resonance.
fn dip() -> Value {
    let freqs: Vec<f64> = (0..9).map(|i| 1e8 * 1.215f64.powi(i)).collect();
    let z: Vec<Value> = freqs
        .iter()
        .map(|f| {
            let w = 2.0 * std::f64::consts::PI * f;
            json!([[0.01, w * 1e-9 - 1.0 / (w * 1e-9)]])
        })
        .collect();
    json!({"ports": 1, "freqs": freqs, "z": z})
}

#[test]
fn rounding_at_a_dip_is_judged_by_the_points_beside_it() {
    let golden = dip();
    let size = |k: usize| golden["z"][k][0][1].as_f64().unwrap().abs();
    let at = (0..9).min_by(|&a, &b| size(a).total_cmp(&size(b))).unwrap();
    let mut other = golden.clone();
    let beside = size(at - 1).max(size(at + 1));
    other["z"][at][0][1] = json!(golden["z"][at][0][1].as_f64().unwrap() + 0.5e-6 * beside);
    assert!(worst_rel(&golden, &other).0 < REL_TOL);
}

#[test]
fn a_change_of_two_parts_per_million_is_caught() {
    let golden = dip();
    let mut other = golden.clone();
    for point in other["z"].as_array_mut().unwrap() {
        point[0][1] = json!(point[0][1].as_f64().unwrap() * (1.0 + 2e-6));
    }
    assert!(worst_rel(&golden, &other).0 > REL_TOL);
}

/// Why two records cannot be compared term by term: a different port
/// count, frequency grid, or number of points or terms. `None` when they
/// match (a shorter record would otherwise pass on the shared prefix).
fn shape_differs(a: &Value, b: &Value) -> Option<String> {
    if a["ports"] != b["ports"] {
        return Some(format!("ports {} vs {}", a["ports"], b["ports"]));
    }
    let fs = |v: &Value| -> Vec<f64> {
        v["freqs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_f64)
            .collect()
    };
    let (fa, fb) = (fs(a), fs(b));
    let same = fa.len() == fb.len()
        && fa
            .iter()
            .zip(&fb)
            .all(|(x, y)| (x - y).abs() <= 1e-12 * x.abs().max(y.abs()));
    if !same {
        return Some(format!(
            "frequency grids differ ({} vs {} points)",
            fa.len(),
            fb.len()
        ));
    }
    let lens = |v: &Value| -> Vec<usize> {
        v["z"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|t| t.as_array().map_or(0, Vec::len))
            .collect()
    };
    (lens(a) != lens(b)).then(|| "point or term counts differ".to_string())
}

/// Loop inductance (pH) of `term` at the first frequency (1 MHz).
fn loop_ph(record: &Value, term: [usize; 2]) -> f64 {
    let p = record["ports"].as_u64().unwrap_or(1) as usize;
    let f = record["freqs"][0].as_f64().unwrap_or(f64::NAN);
    let im = record["z"][0][term[0] * p + term[1]][1]
        .as_f64()
        .unwrap_or(f64::NAN);
    im / (2.0 * std::f64::consts::PI * f) * 1e12
}

fn port_index(case: &Value, part: &str) -> usize {
    case["ports"]
        .as_array()
        .and_then(|a| a.iter().position(|p| p["part"] == part))
        .unwrap_or(usize::MAX)
}

/// Oracle failures of `record` (empty: all inside their bands).
fn oracle_failures(name: &str, case: &Value, record: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for o in case["oracle"].as_array().into_iter().flatten() {
        let term = [0, 1].map(|i| port_index(case, o["term"][i].as_str().unwrap_or_default()));
        let fh = o["fasthenry_ph"].as_f64().unwrap_or(f64::NAN);
        let ours = loop_ph(record, term);
        let err = 100.0 * (ours / fh - 1.0);
        let band = o["band_pct"]
            .as_array()
            .map(|b| (b[0].as_f64(), b[1].as_f64()));
        eprintln!(
            "{name} {:?}: ours {ours:.1} pH, FastHenry {fh:.1} pH, {err:+.1} %",
            o["term"]
        );
        match band {
            Some((Some(lo), Some(hi))) if (lo..=hi).contains(&err) => {}
            Some(_) => out.push(format!(
                "{name} {}: {err:+.1} % outside {:?}",
                o["term"], o["band_pct"]
            )),
            None => out.push(format!("{name} {}: no band_pct set", o["term"])),
        }
    }
    out
}

/// Runs every case; returns the failures.
fn check_all() -> Result<Vec<String>, String> {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let spec = read_json(&golden_dir().join("cases.json"))?;
    let grid = freqs(&spec["freqs"]);
    let update = std::env::var_os("UPDATE_GOLDENS").is_some();
    let mut failures = Vec::new();
    for (name, case) in spec["cases"].as_object().into_iter().flatten() {
        let record = match run_case(name, case, &grid) {
            Ok(r) => r,
            Err(e) => {
                failures.push(format!("{name}: run failed: {e}"));
                continue;
            }
        };
        let path = golden_dir().join(format!("{name}.json"));
        if update {
            let text = serde_json::to_string(&record).map_err(|e| e.to_string())?;
            std::fs::write(&path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))?;
        } else {
            match read_json(&path) {
                Err(e) => failures.push(format!("{name}: {e}")),
                Ok(golden) => {
                    if golden["counts"] != record["counts"] {
                        failures.push(format!(
                            "{name}: counts {} != golden {}",
                            record["counts"], golden["counts"]
                        ));
                    }
                    let (r, at) = worst_rel(&golden, &record);
                    eprintln!("{name}: worst scaled |dZ| {r:.2e} at {at}");
                    if r.is_nan() || r > REL_TOL {
                        failures.push(format!("{name}: scaled |dZ| {r:.2e} at {at}"));
                    }
                }
            }
        }
        failures.extend(oracle_failures(name, case, &record));
    }
    Ok(failures)
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn goldens_and_oracles() {
    let failures = check_all().unwrap();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
