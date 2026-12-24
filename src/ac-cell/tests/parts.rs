//! Mounted parts: stamped into the nodal matrix they equal the same
//! elements across open ports, a table equals its RLC, and a variant equals
//! its own run.

#![allow(clippy::unwrap_used, clippy::panic, reason = "tests")]

use ac_cell::api::{self, Options, Setup};
use serde_json::{Value, json};
use sim_numerics::Complex64;

fn bundle() -> Vec<u8> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/compare/cmp-bga-field/board.prism");
    std::fs::read(path).unwrap_or_default()
}

const FREQS: [f64; 7] = [1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 5e8];
const PARTS: [&str; 4] = ["C1", "C2", "C3", "C4"];

/// 100 nF, 5 mΩ, 0.3 nH at `f`.
fn cap(f: f64) -> [f64; 2] {
    let w = std::f64::consts::TAU * f;
    [5e-3, w * 0.3e-9 - 1.0 / (w * 100e-9)]
}

fn rlc(c: f64, parts: &[&str]) -> Value {
    parts
        .iter()
        .map(|p| json!({"part": p, "c": c, "r": 5e-3, "l": 0.3e-9}))
        .collect()
}

/// A run of U1 with the capacitors as ports of their own, fitted by
/// `parts` (`components`, `tables`, `variants`).
fn run(parts: Value) -> api::Outcome {
    let mut setup = json!({
        "rails": ["VDD"], "reference": "GND", "freqs": FREQS,
        "ports": [{"part": "U1", "rail": "VDD"}, "C1", "C2", "C3", "C4"],
    });
    if let (Some(s), Value::Object(p)) = (setup.as_object_mut(), parts) {
        s.extend(p);
    }
    let setup: Setup = serde_json::from_value(setup).unwrap();
    api::run(&bundle(), &setup, &Options::default(), &()).unwrap()
}

/// `(a − b) / b` over the first port.
fn off(a: &[Complex64], b: &[Complex64]) -> f64 {
    ((a[0] - b[0]) / b[0]).norm()
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn a_stamped_part_is_its_element_across_the_open_port() {
    let (fitted, open) = (
        run(json!({"components": rlc(100e-9, &PARTS)})),
        run(json!({})),
    );
    assert_eq!(fitted.names, ["U1"]);
    let p = open.names.len();
    assert_eq!(p, 1 + PARTS.len());
    for ((f, s), z) in FREQS.iter().zip(&fitted.z).zip(&open.z) {
        // Z' = Z_00 − Z_0L (Z_LL + Z_e)⁻¹ Z_L0
        let n = p - 1;
        let [re, im] = cap(*f);
        let m = (0..n * n)
            .map(|k| {
                let (i, j) = (k / n, k % n);
                let e = if i == j { 1.0 } else { 0.0 };
                z[(i + 1) * p + j + 1] + Complex64::new(re, im) * e
            })
            .collect();
        let rhs = (1..p).map(|i| z[i * p]).collect();
        let x = sim_numerics::dense::solve(m, rhs, n, 1).unwrap();
        let across: Complex64 = (1..p).map(|j| z[j] * x[j - 1]).sum();
        let want = [z[0] - across];
        assert!(off(s, &want) < 1e-6, "{f} Hz: {} vs {}", s[0], want[0]);
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn parts_given_as_tables_equal_their_rlc() {
    let tables: Value = PARTS
        .iter()
        .map(|p| json!({"part": p, "f": FREQS, "z": FREQS.map(cap)}))
        .collect();
    let (t, r) = (
        run(json!({"tables": tables})),
        run(json!({"components": rlc(100e-9, &PARTS)})),
    );
    for (a, b) in t.z.iter().zip(&r.z) {
        assert!(off(a, b) < 1e-12, "{} vs {}", a[0], b[0]);
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn variants_equal_their_own_runs() {
    let (all, half) = (rlc(100e-9, &PARTS), rlc(1e-6, &PARTS[..2]));
    let both = run(json!({"components": all, "variants": [
        {"name": "bare"}, {"name": "half", "components": half}]}));
    let names: Vec<&str> = both.variants.iter().map(|v| v.0.as_str()).collect();
    assert_eq!(names, ["bare", "half"]);
    let own = [json!({}), json!({"components": half})].map(|parts| run(parts).z);
    // the bare board's own run solves the open parts as ports: equal to
    // roundoff, not to the bit
    for ((v, own), tol) in both.variants.iter().zip(&own).zip([1e-6, 1e-12]) {
        for (a, b) in v.1.iter().zip(own) {
            assert!(off(a, b) < tol, "{}: {} vs {}", v.0, a[0], b[0]);
        }
    }
}
