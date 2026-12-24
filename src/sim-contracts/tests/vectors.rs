//! The Rust types read the contract's accepted vectors and write them back unchanged.

#![allow(
    clippy::panic,
    reason = "integration test crate: helpers outside #[test] fns fail loudly by design"
)]

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use sim_contracts::{QuantityPack, SimJob, SimResult, SimSetup};

fn vector(name: &str) -> Value {
    let path = format!(
        "{}/../../contracts/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path}: {error}"));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{path}: {error}"))
}

fn round_trip<T: Serialize + DeserializeOwned>(name: &str) {
    let original = vector(name);
    let typed: T =
        serde_json::from_value(original.clone()).unwrap_or_else(|error| panic!("{name}: {error}"));
    let written = serde_json::to_value(&typed).unwrap_or_else(|error| panic!("{name}: {error}"));
    assert!(same(&written, &original), "{name} changed on a round trip");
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

#[test]
fn job_setup_result_and_quantity_pack_round_trip() {
    round_trip::<SimJob>("SimJob.valid.json");
    round_trip::<SimSetup>("SimSetup.valid.json");
    round_trip::<SimResult>("SimResult.valid.json");
    round_trip::<SimSetup>("SimSetup.valid.dc-ports.json");
    round_trip::<SimResult>("SimResult.valid.dc-ports.json");
    round_trip::<SimResult>("SimResult.valid.failed.json");
    round_trip::<QuantityPack>("QuantityPack.valid.json");
}
