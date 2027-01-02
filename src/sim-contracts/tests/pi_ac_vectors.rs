//! The pi-ac contract vectors read into the Rust types and write back
//! unchanged.

#![allow(
    clippy::panic,
    reason = "integration test crate: helpers outside #[test] fns fail loudly by design"
)]

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use sim_contracts::{AnalysisSpec, AnalysisSummary, SimJob, SimResult, SimSetup};

fn vector(name: &str) -> Value {
    let path = format!(
        "{}/../../contracts/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// JSON equality where 3 and 3.0 are the same number.
fn same(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same(x, y))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len() && a.iter().all(|(k, x)| b.get(k).is_some_and(|y| same(x, y)))
        }
        _ => left == right,
    }
}

fn round_trip<T: Serialize + DeserializeOwned>(name: &str) -> T {
    let original = vector(name);
    let value: T =
        serde_json::from_value(original.clone()).unwrap_or_else(|e| panic!("{name}: {e}"));
    let written = serde_json::to_value(&value).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(same(&written, &original), "{name} changed on a round trip");
    value
}

#[test]
fn the_pi_ac_setup_reads_as_its_kind() {
    let setup: SimSetup = round_trip("SimSetup.valid.pi-ac.json");
    let a = setup
        .analyses
        .first()
        .unwrap_or_else(|| panic!("no analysis"));
    let Ok(Some(AnalysisSpec::PiAc(pi))) = a.spec() else {
        panic!("not pi-ac");
    };
    assert_eq!(pi.loads[0].part, "U1");
    let mut settings = pi.settings.unwrap_or_default();
    let mut defaults = sim_contracts::Defaults::default();
    let r = settings.resolve(&mut defaults);
    assert_eq!(settings.f_min_hz, Some(r.f_min_hz));
    // the setup's own start, and the contract's where it gives none
    assert!((r.f_min_hz - 3e4).abs() < 1e-9 && r.derate);
    let plain = sim_contracts::PiAcSettings::default().resolve(&mut defaults);
    assert!((plain.f_min_hz - 1e3).abs() < 1e-9);
}

#[test]
fn pi_ac_results_and_the_field_job_round_trip() {
    for name in [
        "SimResult.valid.pi-ac.json",
        "SimResult.valid.pi-ac-field.json",
        "SimResult.valid.pi-ac-field-multi.json",
        "SimResult.valid.pi-ac-network.json",
        "SimResult.valid.pi-ac-tolerances.json",
    ] {
        let r: SimResult = round_trip(name);
        assert!(
            matches!(r.summary, Some(AnalysisSummary::PiAc(_))),
            "{name}"
        );
    }
    let tol_setup: SimSetup = round_trip("SimSetup.valid.pi-tolerances.json");
    assert_eq!(tol_setup.analyses.len(), 2);
    let tol_droop: SimResult = round_trip("SimResult.valid.pdn-transient-tolerances.json");
    assert!(matches!(
        tol_droop.summary,
        Some(AnalysisSummary::PdnTransient(s)) if s.tolerances.is_some()
    ));
    let j: SimJob = round_trip("SimJob.valid.field.json");
    assert_eq!(j.field.and_then(|f| f.drive), Some("mcu".to_owned()));
    let jm: SimJob = round_trip("SimJob.valid.field-multi.json");
    assert_eq!(jm.field.and_then(|f| f.drives).map(|d| d.len()), Some(2));
}

#[test]
fn a_network_asked_for_without_settings_is_the_bare_board_at_50_ohm() {
    let setup: SimSetup = round_trip("SimSetup.valid.pi-ac-network.json");
    let resolved = |id: &str| {
        let a = setup.analysis(id).unwrap_or_else(|| panic!("no {id}"));
        let Ok(Some(AnalysisSpec::PiAc(pi))) = a.spec() else {
            panic!("not pi-ac");
        };
        let mut defaults = sim_contracts::Defaults::default();
        let network = pi.network.map(|mut n| n.resolve(&mut defaults));
        let network = network.unwrap_or_else(|| panic!("{id}: no network"));
        (network, defaults.0.len())
    };
    let (n, filled) = resolved("z-bare");
    assert_eq!((n.board.as_str(), n.parameter.as_str()), ("bare", "s"));
    assert!((n.reference_ohm - 50.0).abs() < 1e-12 && n.parts.is_none());
    assert_eq!(filled, 3);
    let (n, filled) = resolved("z");
    assert_eq!((n.board.as_str(), n.parameter.as_str()), ("fitted", "z"));
    assert_eq!(filled, 0);
}
