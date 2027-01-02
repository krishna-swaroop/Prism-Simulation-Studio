//! Power-integrity setup additions: shared ports, targets, stimuli and
//! thermal environment, and the PI analyses with their settings.
//!
//! Mirrors `contracts/contracts/pi_setup.tsp`. Settings whose default the
//! engine specs leave open are required fields here as in the contract.

use crate::LinearSolverSettings;
use crate::tagged::tagged_union;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// `BoardPoint`: board frame, metres.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct BoardPoint {
    pub x_m: f64,
    pub y_m: f64,
}

/// `FrequencyBand`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FrequencyBand {
    pub f_min_hz: f64,
    pub f_max_hz: f64,
}

/// `Port`: either `terminal` or `positive` and `reference` is given.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Port {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub positive: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<Vec<String>>,
    /// `tie` or `uniform`.
    pub grouping: String,
}

/// `TargetPoint`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct TargetPoint {
    pub f_hz: f64,
    pub z_ohm: f64,
}

/// `FlatTarget`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FlatTarget {
    pub id: String,
    pub port: String,
    pub z_ohm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band: Option<FrequencyBand>,
}

/// `MaskTarget`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct MaskTarget {
    pub id: String,
    pub port: String,
    pub points: Vec<TargetPoint>,
}

tagged_union! {
    /// `Target`.
    pub enum Target tag "kind" {
        "flat" => Flat(FlatTarget),
        "mask" => Mask(MaskTarget),
    }
}

/// `StepStimulus`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct StepStimulus {
    pub id: String,
    pub port: String,
    pub i_initial_a: f64,
    pub i_final_a: f64,
    pub t_start_s: f64,
    pub rise_time_s: f64,
}

/// `PwlPoint`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PwlPoint {
    pub t_s: f64,
    pub i_a: f64,
}

/// `PwlStimulus`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PwlStimulus {
    pub id: String,
    pub port: String,
    pub points: Vec<PwlPoint>,
}

/// `BoundsStimulus`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct BoundsStimulus {
    pub id: String,
    pub port: String,
    pub i_min_a: f64,
    pub i_max_a: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slew_a_per_s: Option<f64>,
}

tagged_union! {
    /// `Stimulus`.
    pub enum Stimulus tag "kind" {
        "step" => Step(StepStimulus),
        "pwl" => Pwl(PwlStimulus),
        "bounds" => Bounds(BoundsStimulus),
    }
}

/// `SliceThermal`: a slice's heat conduction and storage; the copper's on a
/// conductor slice.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct SliceThermal {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductivity_w_per_mk: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductivity_z_w_per_mk: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volumetric_heat_capacity_j_per_m3k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissivity: Option<f64>,
    /// `PropertySource`.
    pub source: String,
}

/// `NoConvection`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct NoConvection {}

/// `FixedConvection`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FixedConvection {
    pub h_w_per_m2k: f64,
}

/// `NaturalConvection`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NaturalConvection {
    pub orientation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub up: Option<String>,
}

/// `ForcedConvection`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ForcedConvection {
    pub air_speed_m_per_s: f64,
    pub direction: String,
}

tagged_union! {
    /// `Convection`.
    pub enum Convection tag "kind" {
        "none" => None(NoConvection),
        "fixed" => Fixed(FixedConvection),
        "natural" => Natural(NaturalConvection),
        "forced" => Forced(ForcedConvection),
    }
}

/// `FaceBoundary`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FaceBoundary {
    pub convection: Convection,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissivity: Option<f64>,
}

/// `HoleContact`; `face` is `top`, `bottom` or both when absent.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct HoleContact {
    pub component: String,
    pub contact_diameter_m: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face: Option<String>,
}

/// `ThermalRegion`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalRegion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pads: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub components: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holes: Option<Vec<HoleContact>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polygon: Option<Vec<BoardPoint>>,
    /// `top` or `bottom`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face: Option<String>,
}

/// `ThermalMount`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalMount {
    pub id: String,
    pub region: ThermalRegion,
    pub temperature_c: f64,
    pub resistance_k_per_w: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contact_k_m2_per_w: Option<f64>,
}

/// `ComponentSink`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ComponentSink {
    pub component: String,
    pub resistance_k_per_w: f64,
    pub sink_c: f64,
}

/// `ThermalEnvironment`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalEnvironment {
    pub medium: String,
    pub ambient_c: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surroundings_c: Option<f64>,
    pub top: FaceBoundary,
    pub bottom: FaceBoundary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edges: Option<FaceBoundary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mounts: Option<Vec<ThermalMount>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attachments: Option<Vec<ComponentSink>>,
}

// ------------------------------------------------------------ decoupling

/// `DecouplingOptimiser`; `objective` is `min-cost` (the default) or
/// `min-violation`, `existing` is `fixed`, `swappable` or `removable`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DecouplingOptimiser {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub existing: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parts: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bom_lines: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<u32>,
}

/// `SiteChange`: neither `part` nor `like` empties the site.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SiteChange {
    pub site: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub like: Option<String>,
}

/// `DecouplingSettings`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DecouplingSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggestions: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_unpopulated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changes: Option<Vec<SiteChange>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimiser: Option<DecouplingOptimiser>,
}

/// `DecouplingAnalysis`; `impedance` names a `pi-ac` analysis.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DecouplingAnalysis {
    pub id: String,
    pub kind: String,
    pub impedance: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<DecouplingSettings>,
}

// --------------------------------------------------------- pdn-transient

/// `PdnTransientSettings`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct PdnTransientSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_tolerance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_order: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_points: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_stop_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_case: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerances: Option<bool>,
}

/// `PdnTransientAnalysis`; `impedance` names a `pi-ac` analysis.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PdnTransientAnalysis {
    pub id: String,
    pub kind: String,
    pub impedance: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stimuli: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<PdnTransientSettings>,
}

// --------------------------------------------------------------- thermal

/// `TwoResistorModel`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct TwoResistorModel {
    pub theta_jc_k_per_w: f64,
    pub theta_jb_k_per_w: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theta_sa_k_per_w: Option<f64>,
}

/// `PadGroupResistance`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PadGroupResistance {
    pub pads: Vec<String>,
    pub theta_k_per_w: f64,
}

/// `PadResolvedModel`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PadResolvedModel {
    pub groups: Vec<PadGroupResistance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theta_jc_k_per_w: Option<f64>,
}

tagged_union! {
    /// `CompactThermalModel`.
    pub enum CompactThermalModel tag "kind" {
        "two-resistor" => TwoResistor(TwoResistorModel),
        "pad-resolved" => PadResolved(PadResolvedModel),
    }
}

/// `HeatSource`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct HeatSource {
    pub component: String,
    pub power_w: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_model: Option<CompactThermalModel>,
}

/// `ThermalMeshSettings`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ThermalMeshSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_cells_across_footprint: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_power_fraction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_tolerance_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage_low: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage_high: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage_contrast: Option<f64>,
}

/// `ThermalNonlinearSettings`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ThermalNonlinearSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relaxation: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_rise_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<i32>,
}

/// `ThermalOverTimeSettings`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ThermalOverTimeSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance_k: Option<f64>,
}

/// `CouplingSettings`; `mode` is `two-way` (the default) or `one-way`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct CouplingSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relaxation: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voltage_tolerance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<i32>,
}

/// `ThermalSettings`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ThermalSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_solver: Option<LinearSolverSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<ThermalMeshSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonlinear: Option<ThermalNonlinearSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupling: Option<CouplingSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub over_time: Option<ThermalOverTimeSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_options: Option<BTreeMap<String, Value>>,
}

/// `PhaseLoad`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PhaseLoad {
    pub load: String,
    pub current_a: f64,
}

/// `PhasePower`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PhasePower {
    pub component: String,
    pub power_w: f64,
}

/// `PhaseHold`: one of `mount` and `component`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PhaseHold {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mount: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<String>,
    pub temperature_c: f64,
}

/// `ThermalPhase`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ThermalPhase {
    pub id: String,
    pub duration_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loads: Option<Vec<PhaseLoad>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part_power: Option<Vec<PhasePower>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambient_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surroundings_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<Vec<PhaseHold>>,
}

/// `ThermalOverTime`; `start` is `ambient` (the default), `steady` or
/// `average`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalOverTime {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<String>,
    pub phases: Vec<ThermalPhase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat: Option<u32>,
}

/// `ThermalAnalysis`; `dc` names the `dc-drop` analysis whose copper loss
/// heats the board.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ThermalAnalysis {
    pub id: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dc: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heat_sources: Option<Vec<HeatSource>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub over_time: Option<ThermalOverTime>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<ThermalSettings>,
}

// ------------------------------------------------------- loop-inductance

/// `LoopRegion`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct LoopRegion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nets: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_m: Option<f64>,
}

/// `FrequencyList`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FrequencyList {
    pub values_hz: Vec<f64>,
}

/// `FrequencyLogSweep`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FrequencyLogSweep {
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    pub points_per_decade: i32,
}

tagged_union! {
    /// `FrequencySet`.
    pub enum FrequencySet tag "kind" {
        "list" => List(FrequencyList),
        "log" => Log(FrequencyLogSweep),
    }
}

/// `LoopInductanceSettings`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct LoopInductanceSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dense_max_branches: Option<i32>,
}

/// `LoopInductanceAnalysis`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LoopInductanceAnalysis {
    pub id: String,
    pub kind: String,
    pub converters: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<LoopRegion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequencies: Option<FrequencySet>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switching_frequency_hz: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<LoopInductanceSettings>,
}
