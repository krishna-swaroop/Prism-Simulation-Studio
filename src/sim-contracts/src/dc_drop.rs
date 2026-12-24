//! `dc-drop` analysis settings and the realization a DC engine reports.
//!
//! Settings mirror `DcDropSettings` in `setup.tsp`: every field is
//! optional, and an engine records what it used in [`DcDropRealization`]
//! (`result.tsp`).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// `DcDropSettings`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DcDropSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowering: Option<LoweringSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_solver: Option<LinearSolverSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outputs: Option<OutputSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<DcMeshSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copper_cleanup: Option<DcCopperCleanupSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vias: Option<DcViaSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminals: Option<DcTerminalSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<DcTemperatureSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_options: Option<BTreeMap<String, Value>>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct LoweringSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chord_tolerance_um: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_feature_um: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct LinearSolverSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ordering: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preconditioner: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<i32>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct OutputSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_pitch_um: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub via_currents: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DcMeshSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accuracy_level: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_element_um: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_element_um: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_angle_deg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refine_near_terminals: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refine_near_vias: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_adaptive_passes: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence_tolerance: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DcCopperCleanupSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop_floating_islands: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_neck_um: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DcViaSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plating_um: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad_to_barrel: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge_arrays: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classes: Option<Vec<DcViaClass>>,
}

/// `DcViaClass`: properties of the plated holes its match takes.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DcViaClass {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "match")]
    pub matches: Option<DcViaMatch>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plating_um: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plating_conductivity_s_per_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill: Option<DcViaFill>,
}

/// `DcViaMatch`: every given field must hold.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DcViaMatch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sources: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spans: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_layers: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_layers: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_drill_um: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_drill_um: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nets: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filled: Option<bool>,
}

/// `DcViaFill`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DcViaFill {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductivity_s_per_m: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DcTerminalSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contact: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_pin_resistance_ohm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad_association: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct DcTemperatureSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board_c: Option<f64>,
}

/// `DcDropRealization`: what a DC engine actually did.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DcDropRealization {
    pub kind: String,
    pub settings: DcDropSettings,
    pub defaults: Vec<RealizedDefault>,
    pub grids: Vec<GridRealization>,
    pub mesh: MeshRealization,
    pub conductors: Vec<ConductorRealization>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vias: Option<ViaRealization>,
    pub solver: SolverRealization,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regulators: Vec<RegulatorRealization>,
    pub convergence_study: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct RealizedDefault {
    pub path: String,
    pub value: Value,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct GridRealization {
    pub group: String,
    pub slice_keys: Vec<String>,
    pub plane_count: u64,
    pub bbox_area_m2: f64,
    pub budget: u64,
    pub pitch_target_m: f64,
    pub pitch_min_m: f64,
    pub pitch_m: f64,
    pub pitch_rule: String,
    pub dx_m: f64,
    pub dy_m: f64,
    pub nx: u64,
    pub ny: u64,
    pub origin_x_m: f64,
    pub origin_y_m: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct MeshRealization {
    pub accuracy_level: i32,
    pub target_count: u64,
    pub final_budget: u64,
    pub count_metric: String,
    pub measured_count: u64,
    pub full_cells: u64,
    pub boundary_fragments: u64,
    pub discarded_fragments: u64,
    pub links: u64,
    pub pads: u64,
    pub via_contacts: u64,
    pub unknowns: u64,
    pub pad_association: String,
    pub geometry_factor: String,
    pub area_cutoff_m2: f64,
    pub min_extent_m: f64,
    pub min_shared_edge_m: f64,
    pub chord_tolerance_m: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive: Option<AdaptiveRealization>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reused: Option<bool>,
}

/// `AdaptiveRealization`: the adaptive loop's settings and passes.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct AdaptiveRealization {
    pub start_budget: u64,
    pub max_unknowns: u64,
    pub max_passes: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence_tolerance: Option<f64>,
    pub bulk_fraction: f64,
    pub min_cell_m: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_jump: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge: Option<bool>,
    pub indicator: String,
    pub hanging_faces: String,
    pub passes: Vec<AdaptivePassRealization>,
    pub stop: String,
}

/// `AdaptivePass`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct AdaptivePassRealization {
    pub unknowns: u64,
    pub max_level: i32,
    pub relative_estimate: f64,
    pub split_cells: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merged_cells: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_drop_change: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ConductorRealization {
    pub slice_key: String,
    pub thickness_m: f64,
    pub thickness_source: String,
    pub base_resistivity_ohm_m: f64,
    pub resistivity_source: String,
    pub reference_temperature_c: f64,
    pub temperature_coefficient_per_k: f64,
    pub board_temperature_c: f64,
    pub temperature_factor: f64,
    pub effective_resistivity_ohm_m: f64,
    pub sheet_resistance_ohm_per_sq: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ViaRealization {
    pub barrels: u64,
    pub segments: u64,
    pub plating_thickness_m: f64,
    pub plating_source: String,
    pub plating_resistivity_ohm_m: f64,
    pub pad_to_barrel: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classes: Option<Vec<ViaClassRealization>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unclassified_barrels: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backdrilled_segments: Option<u64>,
}

/// `ViaClassRealization`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ViaClassRealization {
    pub id: String,
    pub barrels: u64,
    pub plating_thickness_m: f64,
    pub plating_source: String,
    pub plating_resistivity_ohm_m: f64,
    pub fill: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill_resistivity_ohm_m: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SolverRealization {
    pub method: String,
    pub backend: String,
    pub ordering: String,
    pub formulation: String,
    pub unknowns: u64,
    pub nonzeros: u64,
    pub relative_residual: f64,
    pub max_kcl_error_a: f64,
    pub source_pin_resistance_ohm: f64,
    pub dropped_islands: u64,
    pub solves: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct RegulatorRealization {
    pub source: String,
    pub target_v: f64,
    pub unregulated_v: f64,
    pub source_gain: f64,
}
