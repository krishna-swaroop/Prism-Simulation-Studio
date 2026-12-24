//! Answers every product gives (`Finding`, `Fix`) and the DC rail checks
//! (`DcChecks`), as in `pi_result.tsp` and `result.tsp`. Verdicts are `pass`,
//! `fail` or `unjudged`; an absent limit is never a pass.

use crate::FieldPoint;
use serde::{Deserialize, Serialize};

/// `Fix`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Fix {
    pub kind: String,
    pub objects: Vec<String>,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    pub estimate: bool,
}

/// `Finding`; `severity` is `fail`, `warn` or `info`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct Finding {
    pub check: String,
    pub kind: String,
    pub severity: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load: Option<String>,
    #[serde(rename = "loop", default, skip_serializing_if = "Option::is_none")]
    pub loop_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_hz: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<FieldPoint>,
    pub objects: Vec<String>,
    pub fixes: Vec<Fix>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assumptions: Option<Vec<String>>,
}

/// `DcLoadCheck`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DcLoadCheck {
    pub load: String,
    pub rail: String,
    pub voltage_v: f64,
    pub drop_v: f64,
    pub supply_drop_v: f64,
    pub return_drop_v: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_drop_v: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_v: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_v: Option<f64>,
    pub verdict: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_pin: Option<String>,
}

/// `DropShare`; `kind` is `copper`, `via` or `series`, `path` is `supply` or
/// `return`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DropShare {
    pub kind: String,
    pub path: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop_v: Option<f64>,
    pub share: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<FieldPoint>,
}

/// `DropBudget`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DropBudget {
    pub rail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load: Option<String>,
    pub items: Vec<DropShare>,
}

/// `DcHotSpot`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DcHotSpot {
    pub net: String,
    pub slice_key: String,
    pub peak_a_per_mm2: f64,
    pub mean_a_per_mm2: f64,
    pub area_mm2: f64,
    pub width_mm: f64,
    pub current_a: f64,
    pub at: FieldPoint,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_a_per_mm2: Option<f64>,
    pub verdict: String,
}

/// `DcViaCheck`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DcViaCheck {
    pub operation_index: u32,
    pub net: String,
    pub at: FieldPoint,
    pub current_a: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_a: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crowding: Option<f64>,
    pub verdict: String,
}

/// `DcChecks`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DcChecks {
    pub loads: Vec<DcLoadCheck>,
    pub budgets: Vec<DropBudget>,
    pub hot_spots: Vec<DcHotSpot>,
    pub vias: Vec<DcViaCheck>,
    pub findings: Vec<Finding>,
}
