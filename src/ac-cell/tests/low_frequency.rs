//! Below 1 MHz the floating copper is solved on its common voltages: the
//! sweep reaches 1 kHz, joins the band above without a step, and the ports
//! and the plane voltage agree there.

#![allow(clippy::unwrap_used, reason = "tests")]

use ac_cell::api::{self, Options, Setup};

fn bundle(name: &str) -> Vec<u8> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../fixtures/compare/{name}/board.prism"));
    std::fs::read(path).unwrap()
}

fn setup(v: serde_json::Value) -> Setup {
    serde_json::from_value(v).unwrap()
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn a_bare_rail_is_its_capacitance_down_to_1_khz() {
    // the last pair straddles the change of unknowns at 1 MHz
    let freqs = [1e3, 1e4, 3e4, 1e5, 0.999_999e6, 1e6];
    let s = setup(serde_json::json!({
        "rails": ["VDD"], "reference": "GND",
        "ports": [{"part": "U1", "rail": "VDD"}], "freqs": freqs,
    }));
    let o = api::run(&bundle("cmp-bga-field"), &s, &Options::default(), &()).unwrap();
    let c: Vec<f64> = freqs
        .iter()
        .zip(&o.z)
        .map(|(f, z)| -1.0 / (std::f64::consts::TAU * f * z[0].im))
        .collect();
    eprintln!(
        "C (pF): {:?}",
        c.iter().map(|c| c * 1e12).collect::<Vec<_>>()
    );
    // the dielectric's permittivity falls slowly with frequency
    assert!(
        c.windows(2).all(|w| w[1] < w[0] && w[1] > 0.97 * w[0]),
        "{c:?}"
    );
    assert!((c[4] / c[5] - 1.0).abs() < 1e-5, "{} {}", c[4], c[5]);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn the_plane_voltage_reads_back_the_ports_at_30_khz() {
    let s = setup(serde_json::json!({
        "rails": ["VDD"], "reference": "GND",
        "ports": [{"part": "U1", "rail": "VDD"}],
    }));
    let spec = api_spec(3e4);
    let o = api::field(
        &bundle("cmp-bga-field"),
        &s,
        &spec,
        &Options::default(),
        &(),
    )
    .unwrap();
    for (a, b) in o.from_field.iter().zip(&o.nodal) {
        assert!((a - b).norm() <= 1e-6 * b.norm(), "{a} {b}");
    }
}

fn api_spec(f_hz: f64) -> ac_cell::field::FieldSpec {
    ac_cell::field::FieldSpec {
        f_hz,
        drive: "U1".into(),
        terminations: Vec::new(),
    }
}
