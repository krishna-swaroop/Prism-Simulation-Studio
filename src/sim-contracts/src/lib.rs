//! Rust types for the `prism.sim` a0 contracts an engine reads and writes.
//!
//! The TypeSpec under `contracts/` is the authority. Readers here are
//! lenient where the contract allows growth (unknown settings are kept as
//! JSON); writers emit exactly the contract's fields. `tests/vectors.rs`
//! checks them against the contract's shared fixtures.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

mod defaults;
pub use defaults::Defaults;
mod dc_drop;
pub use dc_drop::*;
mod kinds;
mod tagged;
pub use kinds::*;
mod checks;
pub use checks::*;
mod pi_result;
pub use pi_result::*;
mod pi_setup;
pub use pi_setup::*;
mod devices;
pub use devices::*;
mod tree;
pub use tree::*;
mod efficiency;
pub use efficiency::*;
mod heat;
pub use heat::*;
mod links;
pub use links::*;
mod ratings;
pub use ratings::*;
mod pi_ac;
pub use pi_ac::*;
pub mod quantity_pack;

/// `prism.sim.job` a0: one analysis of one setup on one bundle.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SimJob {
    pub schema: String,
    pub version: String,
    pub job_id: String,
    pub engine: EngineSelector,
    pub bundle: FileRef,
    pub setup: FileRef,
    pub analysis_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_cache_dir: Option<String>,
    /// Workspace-relative directory of the files the setup's device-model
    /// snapshots name, each checked against its pinned hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_dir: Option<String>,
    /// A `pi-ac` job that writes the plane voltage at one frequency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<FieldRequest>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct EngineSelector {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
}

/// A workspace-relative file pinned by hash.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FileRef {
    pub path: String,
    pub sha256: String,
}

/// `prism.sim.setup` a0, as far as engines read it.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SimSetup {
    pub schema: String,
    pub version: String,
    pub name: String,
    pub bundle: SetupBundle,
    #[serde(default)]
    pub rails: Vec<Rail>,
    #[serde(default)]
    pub terminals: Vec<Terminal>,
    #[serde(default)]
    pub sources: Vec<Source>,
    #[serde(default)]
    pub loads: Vec<Load>,
    #[serde(default)]
    pub converters: Vec<Converter>,
    #[serde(default)]
    pub probes: Vec<Probe>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ports: Option<Vec<Port>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub targets: Option<Vec<Target>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stimuli: Option<Vec<Stimulus>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal_environment: Option<ThermalEnvironment>,
    /// Keyed by `board_id:refdes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part_facts: Option<BTreeMap<String, PartFacts>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library: Option<Vec<LibraryPart>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits: Option<BoardLimits>,
    /// Keyed by `<collection>/<id>/<field>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<BTreeMap<String, Provenance>>,
    pub analyses: Vec<Analysis>,
    /// Materials and component snapshots, read by the engines that need them.
    #[serde(flatten)]
    pub other: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SetupBundle {
    pub board_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Rail {
    pub id: String,
    /// `board_id:net_key`.
    pub net: String,
    pub voltage_v: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits: Option<RailLimits>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inferred: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Terminal {
    pub id: String,
    /// `board_id:refdes.pad` references.
    pub positive: Vec<String>,
    pub reference: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Source {
    pub id: String,
    pub rail: String,
    pub terminal: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sense_terminal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Load {
    pub id: String,
    pub rail: String,
    pub terminal: String,
    pub current_a: f64,
    pub distribution: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<LoadStep>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Converter {
    pub id: String,
    pub component: String,
    pub input_rail: String,
    pub input_terminal: String,
    pub output_source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub efficiency: Option<Efficiency>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quiescent_current_a: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_current_a: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switching_hz: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_loop_inductance_h: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_inductance_h: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_bandwidth_hz: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_step: Option<LoadStep>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<ConverterTolerance>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Probe {
    pub id: String,
    pub terminal: String,
}

/// One analysis; `kind` selects the engine family, settings stay JSON.
/// [`Analysis::spec`] reads it as its kind's typed model.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Analysis {
    pub id: String,
    pub kind: String,
    /// Absent (thermal, loop-inductance) reads as empty; empty is not written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rails: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<Value>,
    /// The kind's other members (ports, loops, heat sources, ...).
    #[serde(flatten)]
    pub other: BTreeMap<String, Value>,
}

impl SimSetup {
    /// The component model snapshots, keyed by `board_id:refdes`; empty when
    /// the setup has none.
    ///
    /// # Errors
    /// A snapshot that does not read as the contract's `ComponentAssignment`.
    pub fn components(&self) -> Result<BTreeMap<String, ComponentAssignment>, serde_json::Error> {
        match self.other.get("components") {
            Some(value) => serde_json::from_value(value.clone()),
            None => Ok(BTreeMap::new()),
        }
    }

    /// The thermal material properties the setup gives, keyed by
    /// `board_id:slice_key`; empty when it has none.
    ///
    /// # Errors
    /// An entry that does not read as the contract's `SliceThermal`.
    pub fn slice_thermals(&self) -> Result<BTreeMap<String, SliceThermal>, serde_json::Error> {
        let slices = self.other.get("materials").and_then(|m| m.get("slices"));
        let mut out = BTreeMap::new();
        for (key, slice) in slices.and_then(Value::as_object).into_iter().flatten() {
            if let Some(thermal) = slice.get("thermal") {
                out.insert(key.clone(), serde_json::from_value(thermal.clone())?);
            }
        }
        Ok(out)
    }

    #[must_use]
    pub fn analysis(&self, id: &str) -> Option<&Analysis> {
        self.analyses.iter().find(|analysis| analysis.id == id)
    }

    #[must_use]
    pub fn rail(&self, id: &str) -> Option<&Rail> {
        self.rails.iter().find(|rail| rail.id == id)
    }

    #[must_use]
    pub fn terminal(&self, id: &str) -> Option<&Terminal> {
        self.terminals.iter().find(|terminal| terminal.id == id)
    }
}

/// Splits `board:REF.PAD` into (`board`, `REF`, `PAD`); `None` when malformed.
#[must_use]
pub fn split_pin_ref(reference: &str) -> Option<(&str, &str, &str)> {
    let (board, rest) = reference.split_once(':')?;
    let (refdes, pad) = rest.split_once('.')?;
    Some((board, refdes, pad))
}

/// Splits `board:rest` into (`board`, `rest`).
#[must_use]
pub fn split_ref(reference: &str) -> Option<(&str, &str)> {
    reference.split_once(':')
}

/// Engine identity as results and progress record it.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct EngineIdentity {
    pub id: String,
    pub engine_version: String,
    pub runner: String,
}

/// `prism.sim.engine` a0.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct EngineDescriptor {
    pub schema: String,
    pub version: String,
    #[serde(flatten)]
    pub identity: EngineIdentity,
    pub display_name: String,
    pub analyses: Vec<String>,
    pub materialization_schemas: Vec<String>,
}

/// One `prism.sim.progress` a0 line.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ProgressEvent {
    pub schema: &'static str,
    pub version: &'static str,
    pub job_id: String,
    pub seq: u64,
    pub at: String,
    #[serde(flatten)]
    pub body: ProgressBody,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ProgressBody {
    Started {
        engine: EngineIdentity,
    },
    Stage {
        stage: String,
    },
    Progress {
        fraction: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
    Log {
        level: String,
        message: String,
    },
    Completed {
        result_path: String,
    },
    Failed {
        code: String,
        message: String,
        retryable: bool,
    },
}

/// `prism.sim.result` a0.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SimResult {
    pub schema: String,
    pub version: String,
    pub job_id: String,
    pub status: String,
    pub engine: EngineIdentity,
    pub bundle: ResultBundle,
    pub setup: ResultSetup,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<AnalysisSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<Vec<ResultField>>,
    pub artifacts: Vec<ResultArtifact>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub realization: Option<AnalysisRealization>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warnings: Option<Vec<ResultWarning>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<ResultFailure>,
}

/// What stopped a run.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ResultFailure {
    pub code: String,
    pub message: String,
}

/// A finding that did not stop the run.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ResultWarning {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs: Option<Vec<String>>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ResultBundle {
    pub sha256: String,
    pub board_id: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ResultSetup {
    pub sha256: String,
    pub analysis_id: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ResultArtifact {
    pub kind: String,
    pub path: String,
    pub media_type: String,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantity: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DcDropSummary {
    pub kind: String,
    pub loads: Vec<LoadResult>,
    pub sources: Vec<SourceResult>,
    pub probes: Vec<ProbeResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converters: Option<Vec<ConverterResult>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_current_density_a_per_m2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copper_loss_w: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pads: Option<Vec<PadResult>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nets: Option<Vec<NetResult>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ports: Option<Vec<DcPortResult>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port_resistance: Option<DcPortResistance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_balance: Option<DcPowerBalance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checks: Option<DcChecks>,
}

/// `DcPortResult`: a port's DC operating voltage.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DcPortResult {
    pub port: String,
    pub voltage_v: f64,
}

/// `DcPortResistance`: R_dc between ports, row-major.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DcPortResistance {
    pub ports: Vec<String>,
    pub r_ohm: Vec<Vec<f64>>,
}

/// `DcPowerBalance`: terminal power against the Joule loss.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DcPowerBalance {
    pub source_power_w: f64,
    pub load_power_w: f64,
    pub joule_loss_w: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NetResult {
    pub net: String,
    pub copper_loss_w: f64,
    pub max_current_density_a_per_m2: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PadResult {
    pub pad: String,
    pub voltage_v: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LoadResult {
    pub load: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rail: Option<String>,
    pub min_voltage_v: f64,
    pub max_voltage_v: f64,
    pub max_drop_v: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supply_drop_v: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_drop_v: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ConverterResult {
    pub converter: String,
    pub input_voltage_v: f64,
    pub input_current_a: f64,
    pub input_power_w: f64,
    pub output_voltage_v: f64,
    pub output_current_a: f64,
    pub output_power_w: f64,
    pub loss_w: f64,
    pub iterations: i32,
    pub converged: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SourceResult {
    pub source: String,
    pub current_a: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ProbeResult {
    pub probe: String,
    pub voltage_v: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct GeometryKey {
    pub bundle_sha256: String,
    pub board_id: String,
    pub materialization_schema: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Quantity {
    pub name: String,
    pub unit: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ValueRange {
    pub min: f64,
    pub max: f64,
}

/// `prism.sim.quantity-pack` a0 or a1: the header of a quantity pack
/// ([`quantity_pack`] frames and checks it).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct QuantityPack {
    pub schema: String,
    pub version: String,
    pub geometry: GeometryKey,
    pub quantity: Quantity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_range: Option<ValueRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<PackGrid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub items: Option<PackItems>,
    /// a1 only: the field is given at each of these values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<Axis>,
}

/// A field on the engine's background grid, per net and slice.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PackGrid {
    pub origin_x_m: f64,
    pub origin_y_m: f64,
    pub dx_m: f64,
    pub dy_m: f64,
    pub nets: Vec<PackNet>,
}

/// One net's rasters.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PackNet {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_range: Option<ValueRange>,
    pub rasters: Vec<PackRaster>,
}

/// One net's raster on one slice: `nx * ny` float32 at `offset`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PackRaster {
    pub slice_key: String,
    pub ix0: i32,
    pub iy0: i32,
    pub nx: i32,
    pub ny: i32,
    pub offset: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_range: Option<ValueRange>,
}

/// One value per materialization operation.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PackItems {
    pub count: u64,
    pub indices_offset: u64,
    pub values_offset: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_range: Option<ValueRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spans: Option<PackSpans>,
}

/// Per item, the slice pair of its via's busiest barrel segment.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PackSpans {
    pub slices: Vec<String>,
    pub offset: u64,
}
