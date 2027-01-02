//! Component model snapshots (sim-adr-0011): where each component's model came
//! from and its values, DC and small-signal.
//!
//! Mirrors `ComponentAssignment`, `DeviceModelSnapshot` and `AcDeviceModel`
//! in `contracts/contracts/setup.tsp`. Setups carry them under `components`,
//! keyed by `board_id:refdes`; [`crate::SimSetup::components`] reads them.

use crate::tagged::tagged_union;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// `DcSeriesModel`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DcSeriesModel {
    pub resistance_ohm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pads: Option<Vec<String>>,
}

/// `RlcAcModel`: `esr + jω esl + 1 / (jωC (1 − j df))`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct RlcAcModel {
    pub capacitance_f: f64,
    pub esr_ohm: f64,
    pub esl_h: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dissipation_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dielectric: Option<String>,
}

/// `SeriesAcModel`: `resistance + jω inductance`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SeriesAcModel {
    pub resistance_ohm: f64,
    pub inductance_h: f64,
}

/// `TouchstoneAcModel`; `mount` is `series-through` (the default) or
/// `shunt-through`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct TouchstoneAcModel {
    pub file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mount: Option<String>,
}

/// `SpiceAcModel`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SpiceAcModel {
    pub file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subcircuit: Option<String>,
}

/// `RegulatorPhase`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct RegulatorPhase {
    pub percent: f64,
    pub r0_ohm: f64,
    pub l_out_h: f64,
    pub r_flat_ohm: f64,
    pub l_skew_h: f64,
}

/// `NetworkRegulatorModel` (tier 1).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NetworkRegulatorModel {
    pub phases: Vec<RegulatorPhase>,
}

/// `MeasuredRegulatorPoint`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct MeasuredRegulatorPoint {
    pub file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_current_a: Option<f64>,
}

/// `MeasuredRegulatorModel` (tiers 2 and 3).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct MeasuredRegulatorModel {
    pub points: Vec<MeasuredRegulatorPoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_current_a: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_impedance_ohm: Option<f64>,
}

/// `AvpRegulatorModel` (tier 4).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct AvpRegulatorModel {
    pub f_loop_lo_hz: f64,
    pub f_loop_hi_hz: f64,
    pub r_droop_ohm: f64,
    pub l_out_h: f64,
    pub l_skew_h: f64,
}

tagged_union! {
    /// `AcDeviceModel`.
    pub enum AcDeviceModel tag "kind" {
        "rlc" => Rlc(RlcAcModel),
        "series" => Series(SeriesAcModel),
        "touchstone" => Touchstone(TouchstoneAcModel),
        "spice" => Spice(SpiceAcModel),
        "vrm" => Vrm(NetworkRegulatorModel),
        "vrm-measured" => VrmMeasured(MeasuredRegulatorModel),
        "vrm-avp" => VrmAvp(AvpRegulatorModel),
    }
}

/// `ToleranceRange`: percent deviation from nominal, `low_pct` in (-100, 0]
/// and `high_pct` >= 0.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct ToleranceRange {
    pub low_pct: f64,
    pub high_pct: f64,
}

/// `PartTolerance`: stated manufacturing tolerances on a part's AC model.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct PartTolerance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacitance: Option<ToleranceRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub esr: Option<ToleranceRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub esl: Option<ToleranceRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resistance: Option<ToleranceRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inductance: Option<ToleranceRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub impedance: Option<ToleranceRange>,
}

/// `ConverterTolerance`: stated tolerances on a switching converter's averaged model.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ConverterTolerance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_inductance: Option<ToleranceRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_bandwidth: Option<ToleranceRange>,
}

/// `DeviceModelSnapshot`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DeviceModelSnapshot {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_sha256: Option<BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dc: Option<DcSeriesModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ac: Option<AcDeviceModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derating: Option<CapacitorDerating>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<PartTolerance>,
}

/// The kinds of part that pass a rail's current on to another.
const PASSING: [&str; 6] = [
    "resistor",
    "jumper",
    "connector-pin",
    "shunt",
    "inductor",
    "ferrite-bead",
];

impl DeviceModelSnapshot {
    /// Whether the part passes the current of one rail to another.
    #[must_use]
    pub fn passes(&self) -> bool {
        PASSING.contains(&self.kind.as_str())
    }

    /// Its resistance at DC, Ω, when it passes current.
    #[must_use]
    pub fn series_resistance(&self) -> Option<f64> {
        let of_ac = || match &self.ac {
            Some(AcDeviceModel::Series(s)) => Some(s.resistance_ohm),
            _ => None,
        };
        let given = self.dc.as_ref().map(|d| d.resistance_ohm).or_else(of_ac);
        given.filter(|_| self.passes())
    }
}

/// `BiasPoint`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct BiasPoint {
    pub v: f64,
    pub c_ratio: f64,
}

/// `TemperaturePoint`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct TemperaturePoint {
    pub t_c: f64,
    pub c_ratio: f64,
}

/// `CapacitorDerating`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct CapacitorDerating {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dc_bias: Option<Vec<BiasPoint>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<Vec<TemperaturePoint>>,
}

/// `ComponentAssignment`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ComponentAssignment {
    /// `component-db`, `override`, `assumed` or `ignored`.
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<DeviceModelSnapshot>,
}
