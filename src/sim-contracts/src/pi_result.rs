//! Power-integrity result additions: a summary and a realization per
//! analysis, series and points fields.
//!
//! Mirrors `contracts/contracts/pi_result.tsp`.

use crate::tagged::tagged_union;
use crate::{
    DcDropSummary, DecouplingSettings, Finding, FrequencyBand, LoopInductanceSettings,
    PdnTransientSettings, PiAcSettings, PiExtraction, PiLoadSummary, Quantity, RealizedDefault,
    SiteChange, ThermalSettings, ToleranceCornerParam, ToleranceDriver,
};
use serde::{Deserialize, Serialize};

// ------------------------------------------------------------- summaries

/// `PortInductance`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PortInductance {
    pub port: String,
    pub inductance_h: f64,
}

/// `CapacitorSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct CapacitorSummary {
    pub component: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<String>,
    pub effectiveness_db: f64,
    pub violation_area_db_decade: f64,
    pub idle: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mounted_inductance_h: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_inductance: Option<Vec<PortInductance>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band_of_action: Option<FrequencyBand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derated_capacitance_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flags: Option<Vec<String>>,
}

/// `DecouplingScore`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DecouplingScore {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_margin_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_load: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_f_hz: Option<f64>,
    pub violation_db_decades: f64,
    pub met: bool,
    pub count: u32,
    pub bom_lines: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub area_mm2: Option<f64>,
}

/// `DecouplingStep`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DecouplingStep {
    pub changes: Vec<SiteChange>,
    pub score: DecouplingScore,
}

/// `ParetoPoint`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ParetoPoint {
    pub changes: Vec<SiteChange>,
    pub score: DecouplingScore,
}

/// `OptimisationSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct OptimisationSummary {
    pub objective: String,
    pub met: bool,
    pub steps: Vec<DecouplingStep>,
    pub changes: Vec<SiteChange>,
    pub score: DecouplingScore,
    pub front: Vec<ParetoPoint>,
}

/// `DecouplingSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DecouplingSummary {
    pub kind: String,
    pub band: FrequencyBand,
    pub extraction: PiExtraction,
    pub loads: Vec<PiLoadSummary>,
    pub score: DecouplingScore,
    pub capacitors: Vec<CapacitorSummary>,
    pub suggestions: Vec<DecouplingStep>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimisation: Option<OptimisationSummary>,
    pub findings: Vec<Finding>,
}

/// `DroopExtreme`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DroopExtreme {
    pub min_v: f64,
    pub max_v: f64,
    pub droop_v: f64,
    pub overshoot_v: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_min_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_max_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_v: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converter_limited_s: Option<f64>,
}

/// `ResonanceContribution`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ResonanceContribution {
    pub frequency_hz: f64,
    pub q: f64,
    pub share: f64,
}

/// `DroopLoadSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DroopLoadSummary {
    pub id: String,
    pub part: String,
    pub rail: String,
    pub start_v: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<DroopExtreme>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release: Option<DroopExtreme>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_case: Option<DroopExtreme>,
    pub verdict: String,
    pub contributions: Vec<ResonanceContribution>,
}

/// `DroopConverter`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DroopConverter {
    pub converter: String,
    pub component: String,
    pub rail: String,
    pub bandwidth_hz: f64,
    pub bandwidth_assumed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crossover_hz: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_margin_deg: Option<f64>,
}

/// `CapacitorRipple`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct CapacitorRipple {
    pub component: String,
    pub rms_current_a: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dissipation_w: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_a: Option<f64>,
    pub verdict: String,
}

/// `DroopFit`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DroopFit {
    pub order: u32,
    pub f_max_hz: f64,
    pub rms_relative_error: f64,
    pub passive: bool,
    pub low_frequency: String,
}

/// `DroopLoadTolerance`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DroopLoadTolerance {
    pub load: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nominal_margin_v: Option<f64>,
    pub worst_case: DroopExtreme,
    pub verdict: String,
    pub drivers: Vec<ToleranceDriver>,
    pub corner: Vec<ToleranceCornerParam>,
}

/// `DroopToleranceSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DroopToleranceSummary {
    pub loads: Vec<DroopLoadTolerance>,
    pub unvaried_parts: Vec<String>,
    pub evaluations: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unfitted_corners: Option<u32>,
}

/// `PdnTransientSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PdnTransientSummary {
    pub kind: String,
    pub extraction: PiExtraction,
    pub loads: Vec<DroopLoadSummary>,
    pub converters: Vec<DroopConverter>,
    pub capacitors: Vec<CapacitorRipple>,
    pub fit: DroopFit,
    pub findings: Vec<Finding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerances: Option<DroopToleranceSummary>,
}

/// `EnergyBalance`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct EnergyBalance {
    pub sources_w: f64,
    pub losses_w: f64,
    pub convection_w: f64,
    pub radiation_w: f64,
    pub conduction_w: f64,
    pub relative_error: f64,
}

/// `ComponentTemperature`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ComponentTemperature {
    pub component: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub case_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub junction_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_w: Option<f64>,
    /// `HeatOrigin`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heat_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
}

/// `NetTemperature`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NetTemperature {
    pub net: String,
    pub max_temperature_c: f64,
}

/// `FaceCoefficients`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FaceCoefficients {
    pub face: String,
    pub convection_w_per_m2k: f64,
    pub radiation_w_per_m2k: f64,
}

/// `SinkHeat`: one of `mount` and `component`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SinkHeat {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mount: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<String>,
    pub temperature_c: f64,
    pub heat_w: f64,
    pub contact_max_c: f64,
}

/// `ThermalCoupling`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalCoupling {
    pub iterations: u32,
    pub converged: bool,
    pub dc: DcDropSummary,
}

/// `BoardPeak`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct BoardPeak {
    pub max_temperature_c: f64,
    pub at_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub over_limit_from_s: Option<f64>,
}

/// `ComponentPeak`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ComponentPeak {
    pub component: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub case_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub junction_c: Option<f64>,
    pub board_c: f64,
    pub at_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub over_limit_from_s: Option<f64>,
}

/// `PhaseResult`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PhaseResult {
    pub phase: String,
    pub start_s: f64,
    pub end_s: f64,
    pub heat_w: f64,
    pub board_c: f64,
}

/// `ThermalOverTimeSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalOverTimeSummary {
    pub start: String,
    pub duration_s: f64,
    pub board: BoardPeak,
    pub components: Vec<ComponentPeak>,
    pub phases: Vec<PhaseResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycle_drift_k: Option<f64>,
}

/// `PartInfluence`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PartInfluence {
    pub component: String,
    pub k_per_w: f64,
    pub rise_k: f64,
}

/// `PartHeating`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PartHeating {
    pub component: String,
    pub rise_k: f64,
    pub by: Vec<PartInfluence>,
    pub copper_loss_k: f64,
    pub held_k: f64,
}

/// `ThermalSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalSummary {
    pub kind: String,
    pub ambient_c: f64,
    pub max_temperature_c: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
    pub energy_balance: EnergyBalance,
    pub components: Vec<ComponentTemperature>,
    pub heating: Vec<PartHeating>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nets: Option<Vec<NetTemperature>>,
    pub faces: Vec<FaceCoefficients>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sinks: Option<Vec<SinkHeat>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupling: Option<ThermalCoupling>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub over_time: Option<ThermalOverTimeSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findings: Option<Vec<Finding>>,
}

/// `LoopSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LoopSummary {
    #[serde(rename = "loop")]
    pub loop_id: String,
    pub dc_resistance_ohm: f64,
    pub low_frequency_inductance_h: f64,
    pub high_frequency_inductance_h: f64,
}

/// `LoopPart`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LoopPart {
    pub component: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share_pct: Option<f64>,
}

/// `LoopImpedance`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LoopImpedance {
    pub f_hz: f64,
    pub resistance_ohm: f64,
    pub inductance_h: f64,
}

/// `LoopShare`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LoopShare {
    pub f_hz: f64,
    pub percent: f64,
    pub phase_deg: f64,
}

/// `LoopCapacitor`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LoopCapacitor {
    pub component: String,
    pub distance_m: f64,
    pub inductance_h: f64,
    pub resistance_ohm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub if_removed_h: Option<f64>,
    pub modelled: bool,
    pub shares: Vec<LoopShare>,
}

/// `ConverterLoop`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ConverterLoop {
    #[serde(rename = "loop")]
    pub loop_id: String,
    pub converter: String,
    pub topology: String,
    pub hot_net: String,
    pub switch_net: String,
    pub return_net: String,
    pub parts: Vec<LoopPart>,
    pub capacitors: Vec<LoopCapacitor>,
    pub shares_with_parts: bool,
    pub impedance: Vec<LoopImpedance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_h: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch_node_area_m2: Option<f64>,
    pub cell_m: f64,
    pub branches: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_out_slices: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_out_capacitors: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_paths: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_f_hz: Option<f64>,
}

/// `LoopInductanceSummary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LoopInductanceSummary {
    pub kind: String,
    pub loops: Vec<LoopSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converters: Option<Vec<ConverterLoop>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findings: Option<Vec<Finding>>,
}

// --------------------------------------------------------- realizations

/// The settings an analysis ran with and the defaults the engine filled in.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SettingsRealization<S> {
    pub kind: String,
    pub settings: S,
    pub defaults: Vec<RealizedDefault>,
}

/// `PiAcRealization`.
pub type PiAcRealization = SettingsRealization<PiAcSettings>;
/// `DecouplingRealization`.
pub type DecouplingRealization = SettingsRealization<DecouplingSettings>;
/// `PdnTransientRealization`.
pub type PdnTransientRealization = SettingsRealization<PdnTransientSettings>;
/// `ThermalOverTimeRealization`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalOverTimeRealization {
    pub steps: u32,
    pub rejected: u32,
    pub factorizations: u32,
}

/// `ThermalRealization`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalRealization {
    pub kind: String,
    pub settings: ThermalSettings,
    pub defaults: Vec<RealizedDefault>,
    pub slices: Vec<ThermalSliceRealization>,
    pub mesh: ThermalMeshRealization,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub over_time: Option<ThermalOverTimeRealization>,
}

/// `ThermalSliceRealization`; `kind` is `conductor`, `dielectric` or
/// `solder-mask`, `source` a `RealizedSource`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalSliceRealization {
    pub slice_key: String,
    pub kind: String,
    pub thickness_m: f64,
    pub rows: u32,
    pub conductivity_w_per_mk: f64,
    pub conductivity_z_w_per_mk: f64,
    pub volumetric_heat_capacity_j_per_m3k: f64,
    pub source: String,
}

/// `ThermalMeshPass`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalMeshPass {
    pub cells: u32,
    pub max_temperature_c: f64,
}

/// `ThermalMeshRealization`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalMeshRealization {
    pub cells: u32,
    pub rows: u32,
    pub pitch_m: f64,
    pub smallest_cell_m: f64,
    pub passes: Vec<ThermalMeshPass>,
    pub converged: bool,
}

/// `LoopInductanceRealization`.
pub type LoopInductanceRealization = SettingsRealization<LoopInductanceSettings>;

// ---------------------------------------------------------------- fields

/// `Axis`: the values a field is given at. `name` is one of `frequency`,
/// `time`, `mode`, `iteration`, `parameter`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Axis {
    pub name: String,
    pub unit: String,
    pub values: Vec<f64>,
}

/// `RealSeriesValues`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct RealSeriesValues {
    pub values: Vec<f64>,
}

/// `ComplexSeriesValues`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ComplexSeriesValues {
    pub re: Vec<f64>,
    pub im: Vec<f64>,
}

tagged_union! {
    /// `SeriesValues`.
    pub enum SeriesValues tag "type" {
        "real" => Real(RealSeriesValues),
        "complex" => Complex(ComplexSeriesValues),
    }
}

/// `SeriesField`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SeriesField {
    pub id: String,
    pub quantity: Quantity,
    pub axes: Vec<Axis>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs: Option<Vec<String>>,
    pub values: SeriesValues,
}

/// `FieldPoint`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FieldPoint {
    pub x_m: f64,
    pub y_m: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs: Option<Vec<String>>,
}

/// `PointsField`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PointsField {
    pub id: String,
    pub quantity: Quantity,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<String>,
    pub points: Vec<FieldPoint>,
}

tagged_union! {
    /// `ResultField`.
    pub enum ResultField tag "discretization" {
        "series" => Series(SeriesField),
        "points" => Points(PointsField),
    }
}
