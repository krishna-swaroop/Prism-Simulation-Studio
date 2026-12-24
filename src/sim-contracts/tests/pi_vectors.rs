//! The power-integrity contract vectors read into the Rust types and write
//! back unchanged; the vectors that break a required setting are refused.

#![allow(
    clippy::panic,
    reason = "integration test crate: helpers outside #[test] fns fail loudly by design"
)]

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use sim_contracts::{
    AcDeviceModel, Analysis, AnalysisRealization, AnalysisSpec, AnalysisSummary, QuantityPack,
    ResultField, SimResult, SimSetup,
};

fn vector(name: &str) -> Value {
    let path = format!(
        "{}/../../contracts/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path}: {error}"));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{path}: {error}"))
}

fn typed<T: DeserializeOwned>(name: &str, value: &Value) -> T {
    serde_json::from_value(value.clone()).unwrap_or_else(|error| panic!("{name}: {error}"))
}

fn check_round_trip<T: Serialize + DeserializeOwned>(name: &str, original: &Value) {
    let value: T = typed(name, original);
    let written = serde_json::to_value(&value).unwrap_or_else(|error| panic!("{name}: {error}"));
    assert!(same(&written, original), "{name} changed on a round trip");
}

/// JSON equality where 3 and 3.0 are the same number.
fn same(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same(x, y))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, x)| b.get(key).is_some_and(|y| same(x, y)))
        }
        _ => left == right,
    }
}

const RESULT_KINDS: [&str; 5] = [
    "pi-ac",
    "decoupling",
    "pdn-transient",
    "thermal",
    "loop-inductance",
];

/// The kinds of the setup vector's analyses after `dc-drop`.
const SETUP_KINDS: [&str; 5] = [
    "pi-ac",
    "decoupling",
    "pdn-transient",
    "thermal",
    "loop-inductance",
];

#[test]
fn the_pi_setup_round_trips_and_every_analysis_reads_as_its_kind() {
    let name = "SimSetup.valid.pi.json";
    let original = vector(name);
    check_round_trip::<SimSetup>(name, &original);
    let setup: SimSetup = typed(name, &original);
    assert_eq!(setup.ports.as_ref().map(Vec::len), Some(3));
    assert!(setup.thermal_environment.is_some());
    let mut kinds = Vec::new();
    for analysis in &setup.analyses {
        let spec = analysis
            .spec()
            .unwrap_or_else(|error| panic!("{}: {error}", analysis.id));
        match spec {
            None => assert_eq!(analysis.kind, "dc-drop"),
            Some(spec) => {
                kinds.push(analysis.kind.clone());
                let written = match spec {
                    AnalysisSpec::PiAc(a) => serde_json::to_value(a),
                    AnalysisSpec::Decoupling(a) => serde_json::to_value(a),
                    AnalysisSpec::PdnTransient(a) => serde_json::to_value(a),
                    AnalysisSpec::Thermal(a) => serde_json::to_value(a),
                    AnalysisSpec::LoopInductance(a) => serde_json::to_value(a),
                };
                let original = serde_json::to_value(analysis).unwrap_or(Value::Null);
                let written = written.unwrap_or(Value::Null);
                assert!(same(&written, &original), "{} changed", analysis.id);
            }
        }
    }
    assert_eq!(kinds, SETUP_KINDS);
}

#[test]
fn component_snapshots_read_with_their_ac_models_and_round_trip() {
    let name = "SimSetup.valid.pi.json";
    let setup: SimSetup = typed(name, &vector(name));
    let components = setup
        .components()
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let ac = |refdes: &str| {
        components
            .get(refdes)
            .and_then(|c| c.model.as_ref())
            .and_then(|m| m.ac.clone())
    };
    assert!(matches!(ac("main:C5"), Some(AcDeviceModel::Rlc(m)) if m.capacitance_f == 1e-7));
    assert!(matches!(ac("main:C6"), Some(AcDeviceModel::Touchstone(m)) if m.file == "c6.s2p"));
    assert!(matches!(ac("main:R42"), Some(AcDeviceModel::Series(m)) if m.resistance_ohm == 0.01));
    assert!(matches!(ac("main:U2"), Some(AcDeviceModel::Vrm(m)) if m.phases.len() == 1));
    assert_eq!(
        components.get("main:C4").map(|c| c.source.as_str()),
        Some("ignored")
    );
    let original = setup
        .other
        .get("components")
        .cloned()
        .unwrap_or(Value::Null);
    let written = serde_json::to_value(&components).unwrap_or(Value::Null);
    assert!(
        same(&written, &original),
        "components changed on the way through"
    );
}

#[test]
fn the_dc_setup_is_unchanged_by_the_pi_additions() {
    let name = "SimSetup.valid.json";
    let setup: SimSetup = typed(name, &vector(name));
    assert!(setup.ports.is_none() && setup.thermal_environment.is_none());
    for analysis in &setup.analyses {
        assert!(matches!(analysis.spec(), Ok(None)));
    }
}

#[test]
fn a_pi_analysis_missing_a_required_setting_is_refused() {
    for (case, id) in [
        ("transient-no-impedance", "droop"),
        ("decoupling-no-impedance", "decap"),
    ] {
        let name = format!("SimSetup.invalid.{case}.json");
        let setup: SimSetup = typed(&name, &vector(&name));
        let analysis: &Analysis = setup
            .analysis(id)
            .unwrap_or_else(|| panic!("{name}: no {id}"));
        assert!(analysis.spec().is_err(), "{name} was accepted");
    }
}

#[test]
fn every_pi_result_round_trips_with_its_summary_realization_and_fields() {
    for kind in RESULT_KINDS {
        let name = format!("SimResult.valid.{kind}.json");
        let original = vector(&name);
        check_round_trip::<SimResult>(&name, &original);
        let result: SimResult = typed(&name, &original);
        let summary = result.summary.as_ref().unwrap_or_else(|| panic!("{name}"));
        assert!(!matches!(summary, AnalysisSummary::DcDrop(_)));
        let realization = result
            .realization
            .as_ref()
            .unwrap_or_else(|| panic!("{name}"));
        assert!(!matches!(realization, AnalysisRealization::DcDrop(_)));
        for field in result.fields.iter().flatten() {
            let value = serde_json::to_value(field).unwrap_or(Value::Null);
            check_round_trip::<ResultField>(&name, &value);
        }
    }
}

#[test]
fn the_dc_checks_round_trip() {
    let name = "SimResult.valid.dc-ports.json";
    let original = vector(name);
    check_round_trip::<SimResult>(name, &original);
    let result: SimResult = typed(name, &original);
    assert!(matches!(result.summary, Some(AnalysisSummary::DcDrop(s)) if s.checks.is_some()));
}

#[test]
fn the_dc_result_still_reads_as_a_dc_summary_and_realization() {
    let name = "SimResult.valid.json";
    let result: SimResult = typed(name, &vector(name));
    assert!(matches!(result.summary, Some(AnalysisSummary::DcDrop(_))));
    if let Some(realization) = &result.realization {
        assert!(matches!(realization, AnalysisRealization::DcDrop(_)));
    }
}

#[test]
fn an_unknown_summary_kind_is_refused() {
    let name = "SimResult.invalid.unknown-summary.json";
    assert!(serde_json::from_value::<SimResult>(vector(name)).is_err());
}

#[test]
fn the_quantity_pack_a1_round_trips() {
    for name in [
        "QuantityPackA1.valid.json",
        "QuantityPackA1.valid.no-axis.json",
    ] {
        check_round_trip::<QuantityPack>(name, &vector(name));
    }
}
