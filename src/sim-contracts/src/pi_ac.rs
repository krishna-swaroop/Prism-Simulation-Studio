//! The `pi-ac` analysis and its result: the impedance check and plane noise
//! on ac-cell. Mirrors `PiAc*` and `Pi*` in `contracts/contracts/pi_setup.tsp`
//! and `pi_result.tsp`.

use crate::{Defaults, FrequencyBand};
use serde::{Deserialize, Serialize};

/// `PiAcLoad`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiAcLoad {
    pub id: String,
    pub part: String,
    pub rail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
}

/// `PiAcSettings`; every field has its default in [`PiAcSettings::resolve`].
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct PiAcSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f_min_hz: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f_max_hz: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derate: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board_temperature_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_prominence_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redundant_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerances: Option<bool>,
}

/// [`PiAcSettings`] with the contract's defaults filled in.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PiAcResolved {
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    pub points: u32,
    pub derate: bool,
    pub board_temperature_c: f64,
    pub peak_prominence_db: f64,
    pub redundant_db: f64,
    pub tolerances: bool,
}

impl PiAcSettings {
    /// Fills in the contract's defaults, recording each.
    pub fn resolve(&mut self, d: &mut Defaults) -> PiAcResolved {
        PiAcResolved {
            f_min_hz: d.fill("/f_min_hz", &mut self.f_min_hz, 1e3),
            f_max_hz: d.fill("/f_max_hz", &mut self.f_max_hz, 2e9),
            points: d.fill("/points", &mut self.points, 210),
            derate: d.fill("/derate", &mut self.derate, true),
            board_temperature_c: d.fill(
                "/board_temperature_c",
                &mut self.board_temperature_c,
                25.0,
            ),
            peak_prominence_db: d.fill("/peak_prominence_db", &mut self.peak_prominence_db, 3.0),
            redundant_db: d.fill("/redundant_db", &mut self.redundant_db, 0.5),
            tolerances: self.tolerances.unwrap_or(false),
        }
    }
}

/// `PiAcNetwork`; every member but `parts` has its default in
/// [`PiAcNetwork::resolve`].
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct PiAcNetwork {
    /// `bare` or `fitted`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board: Option<String>,
    /// `s`, `z` or `y`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_ohm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parts: Option<Vec<String>>,
}

/// [`PiAcNetwork`] with the contract's defaults filled in.
#[derive(Clone, Debug, PartialEq)]
pub struct PiAcNetworkResolved {
    pub board: String,
    pub parameter: String,
    pub reference_ohm: f64,
    pub parts: Option<Vec<String>>,
}

impl PiAcNetwork {
    /// Fills in the contract's defaults, recording each.
    pub fn resolve(&mut self, d: &mut Defaults) -> PiAcNetworkResolved {
        PiAcNetworkResolved {
            board: d.fill("/network/board", &mut self.board, "bare".to_owned()),
            parameter: d.fill("/network/parameter", &mut self.parameter, "s".to_owned()),
            reference_ohm: d.fill("/network/reference_ohm", &mut self.reference_ohm, 50.0),
            parts: self.parts.clone(),
        }
    }
}

/// `PiAcAnalysis`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiAcAnalysis {
    pub id: String,
    pub kind: String,
    pub rails: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    pub loads: Vec<PiAcLoad>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vrm: Option<String>,
    /// The setup terminal the regulator's port stands at, when its own pads
    /// are not on the rail (a switching regulator behind its inductor).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vrm_terminal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probes: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network: Option<PiAcNetwork>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<PiAcSettings>,
}

/// `FieldDrive`: one simultaneous current drive.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FieldDrive {
    pub drive: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amplitude_a: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_deg: Option<f64>,
}

/// `FieldRequest` (a job's `field`).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct FieldRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f_hz: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequencies_hz: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drives: Option<Vec<FieldDrive>>,
}

/// `PiExtraction`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiExtraction {
    pub key: String,
    pub cached: bool,
    pub ports: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unknowns: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
}

/// `PiTreeTarget`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiTreeTarget {
    pub z_ohm: f64,
    pub f_max_hz: f64,
}

/// `PiLoadSummary`; `verdict` is `pass`, `fail` or `unjudged`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiLoadSummary {
    pub id: String,
    pub part: String,
    pub rail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tree_target: Option<PiTreeTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_margin_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_f_hz: Option<f64>,
    pub verdict: String,
}

/// `PiRemoval`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiRemoval {
    pub load: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_margin_db: Option<f64>,
}

/// `PiPartSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiPartSummary {
    pub part: String,
    pub site: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    pub derates: bool,
    pub if_removed: Vec<PiRemoval>,
}

/// `PiMode`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiMode {
    pub f_hz: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q: Option<f64>,
    pub port: String,
    pub z_ohm: f64,
    pub antinodes: Vec<String>,
}

/// `PiCoupling`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiCoupling {
    pub a: String,
    pub b: String,
    pub z_ohm: f64,
    pub f_hz: f64,
}

/// `PiFix`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiFix {
    pub kind: String,
    pub site: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_margin_db: Option<f64>,
}

/// `PiFinding`; `severity` is `fail`, `warn` or `info`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiFinding {
    pub check: String,
    pub kind: String,
    pub severity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_hz: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band_hz: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_ohm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_ohm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_db: Option<f64>,
    pub objects: Vec<String>,
    pub fixes: Vec<PiFix>,
}

/// `PiFieldDrive`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiFieldDrive {
    pub drive: String,
    pub port: String,
    pub amplitude_a: f64,
    pub phase_deg: f64,
}

/// `PiFieldPort`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiFieldPort {
    pub port: String,
    pub v_re: f64,
    pub v_im: f64,
    pub i_re: f64,
    pub i_im: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v_bound_abs: Option<f64>,
}

/// `PiFieldMap`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiFieldMap {
    pub f_hz: f64,
    pub source: String,
    pub max_v_abs: f64,
    pub max_v_bound_abs: f64,
    pub artifacts: Vec<String>,
    pub ports: Vec<PiFieldPort>,
}

/// `PiField`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiField {
    pub f_hz: f64,
    pub drive: String,
    pub ports: Vec<PiFieldPort>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drives: Option<Vec<PiFieldDrive>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maps: Option<Vec<PiFieldMap>>,
}

/// `PiNetworkPort`; `role` is a `PiPortRole`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiNetworkPort {
    pub name: String,
    pub part: String,
    pub rail: String,
    pub role: String,
}

/// `PiNetworkFile`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiNetworkFile {
    pub path: String,
    pub board: String,
    pub parameter: String,
    pub reference_ohm: f64,
    pub points: u32,
    pub ports: Vec<PiNetworkPort>,
    pub largest_gain: f64,
    pub largest_gain_hz: f64,
    pub asymmetry: f64,
}

/// `ToleranceCornerParam`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ToleranceCornerParam {
    pub part: String,
    pub parameter: String,
    pub end: String,
    pub pct: f64,
}

/// `ToleranceDriver`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ToleranceDriver {
    pub part: String,
    pub margin_impact: f64,
    pub unit: String,
}

/// `PiLoadTolerance`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiLoadTolerance {
    pub load: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nominal_margin_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_margin_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_f_hz: Option<f64>,
    pub worst_z_ohm: f64,
    pub verdict: String,
    pub drivers: Vec<ToleranceDriver>,
    pub corner: Vec<ToleranceCornerParam>,
}

/// `PiToleranceSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiToleranceSummary {
    pub loads: Vec<PiLoadTolerance>,
    pub unvaried_parts: Vec<String>,
    pub evaluations: u32,
}

/// `PiAcSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PiAcSummary {
    pub kind: String,
    pub band: FrequencyBand,
    pub validity_limit_hz: f64,
    pub extraction: PiExtraction,
    pub loads: Vec<PiLoadSummary>,
    pub parts: Vec<PiPartSummary>,
    pub modes: Vec<PiMode>,
    pub couplings: Vec<PiCoupling>,
    pub findings: Vec<PiFinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<PiField>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network: Option<PiNetworkFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerances: Option<PiToleranceSummary>,
}
