import "@typespec/json-schema";
import "./engine.tsp";
import "./setup.tsp";

using TypeSpec.JsonSchema;

namespace Prism.Sim.Contracts.A0;

union ResultStatus {
  "succeeded",
  "failed",
  "cancelled",
}

union ArtifactKind {
  @doc("VTK XML unstructured grid (.vtu) of the discretization the engine solved, with per-cell values and operation_index.")
  "vtk-unstructured-grid",
  @doc("Every field of one quantity in one zlib-compressed binary: a prism.sim.quantity-pack header, then its rasters and per-operation values (sim-adr-0018).")
  "quantity-pack",
  @doc("A prism mesh pack: one slice's cells with per-cell values per frame (a pi-ac field job's plane voltage, frames v_abs and v_phase_deg; a thermal run's temperature on each conductor slice).")
  "mesh-pack",
  @doc("A Touchstone version 1 file (.sNp) of the ports' network over frequency, which other simulators read.")
  "touchstone",
}

model ResultArtifact {
  kind: ArtifactKind;
  @doc("Path relative to the result manifest.")
  path: string;
  media_type: string;
  sha256: Sha256;
  @doc("Quantity name of a quantity-pack artifact, e.g. voltage_v.")
  quantity?: string;
}

model LoadResult {
  load: Slug;
  @doc("The rail the load draws from.")
  rail?: Slug;
  @doc("Lowest voltage across the load's positive pads, relative to its reference pads when it has them.")
  min_voltage_v: float64;
  max_voltage_v: float64;
  @doc("Rail voltage minus min_voltage_v.")
  max_drop_v: float64;
  @doc("The part of max_drop_v on the supply side: the rail voltage minus the lowest positive pad, over the return pads of the source holding the rail.")
  supply_drop_v?: float64;
  @doc("The part of max_drop_v on the return side: the rise of the load's reference pads over the return pads of the source holding the rail. Present when the load has reference pads.")
  return_drop_v?: float64;
}

@doc("A converter's solved operating point; its input current follows its output power.")
model ConverterResult {
  converter: Slug;
  @doc("Across the input terminal's positive and reference pads.")
  input_voltage_v: float64;
  input_current_a: float64;
  input_power_w: float64;
  @doc("Across the output source's positive and reference pads.")
  output_voltage_v: float64;
  output_current_a: float64;
  output_power_w: float64;
  @doc("Input power minus output power: heat in the converter.")
  loss_w: float64;
  @doc("Solves of the coupled fixed point.")
  iterations: int32;
  converged: boolean;
}

model SourceResult {
  source: Slug;
  current_a: float64;
}

model ProbeResult {
  probe: Slug;
  voltage_v: float64;
}

model DcDropSummary {
  kind: "dc-drop";
  loads: LoadResult[];
  sources: SourceResult[];
  probes: ProbeResult[];
  converters?: ConverterResult[];
  max_current_density_a_per_m2?: float64;
  @doc("Total resistive loss in the solved copper.")
  copper_loss_w?: float64;
  @doc("Voltage of every pad the setup's terminals name, where the pad is on solved copper.")
  pads?: PadResult[];
  @doc("Per solved net (rails and their returns): copper loss and peak current density.")
  nets?: NetResult[];
  @doc("DC voltage across each port the analysis lists, e.g. the bias a decoupling capacitor sees.")
  ports?: DcPortResult[];
  @doc("DC resistance matrix between the ports the analysis lists.")
  port_resistance?: DcPortResistance;
  @doc("Power delivered and absorbed at the terminals against the Joule loss; present when the joule-loss output is requested.")
  power_balance?: DcPowerBalance;
  @doc("The answers: verdicts against the tree's limits, where the drop is spent, and what is over its limit.")
  checks?: DcChecks;
}

@doc("One load against its voltage limits.")
model DcLoadCheck {
  load: Slug;
  rail: Slug;
  voltage_v: float64;
  drop_v: float64;
  @doc("The parts of drop_v lost on the way out and on the way back.")
  supply_drop_v: float64;
  return_drop_v: float64;
  limit_drop_v?: float64;
  min_v?: float64;
  margin_v?: float64;
  verdict: PiVerdict;
  worst_pin?: PinRefString;
}

union DropElement {
  "copper",
  "via",
  "series",
}

union DropPath {
  "supply",
  "return",
}

@doc("One element's part of a rail's drop.")
model DropShare {
  kind: DropElement;
  path: DropPath;
  @doc("The slice key, the series part, or the via's hole as board_id:hole-<operation index>.")
  name: string;
  drop_v?: float64;
  @doc("Share of the rail's copper loss, 0 to 1.")
  share: float64;
  at?: FieldPoint;
}

model DropBudget {
  rail: Slug;
  @doc("The load drop_v is of; absent when the rail has several loads, so only shares are given.")
  load?: Slug;
  items: DropShare[];
}

@doc("A connected area of copper over the density limit, or among the densest when there is no limit.")
model DcHotSpot {
  net: string;
  slice_key: string;
  peak_a_per_mm2: float64;
  mean_a_per_mm2: float64;
  area_mm2: float64;
  width_mm: float64;
  current_a: float64;
  at: FieldPoint;
  limit_a_per_mm2?: float64;
  verdict: PiVerdict;
}

model DcViaCheck {
  @doc("The hole's operation index in the bundle.")
  operation_index: int32;
  net: string;
  at: FieldPoint;
  current_a: float64;
  limit_a?: float64;
  @doc("Current over the mean of its parallel group; above 1 it carries more than its share.")
  crowding?: float64;
  verdict: PiVerdict;
}

model DcChecks {
  loads: DcLoadCheck[];
  budgets: DropBudget[];
  hot_spots: DcHotSpot[];
  vias: DcViaCheck[];
  findings: Finding[];
}

@doc("A port's DC operating voltage: the positive pads' mean minus the reference pads' mean, measured as for loads.")
model DcPortResult {
  port: Slug;
  voltage_v: float64;
}

@doc("""
  R_dc between ports, ohms: entry (i, j) is the voltage across port i per
  ampere driven into port j, with every source's EMF set to zero behind its
  pin resistance, loads and converter inputs open, and no remote-sense
  adjustment. Symmetric and positive semi-definite. The two-terminal
  resistance between ports i and j is r(i,i) + r(j,j) - 2 r(i,j).
  """)
model DcPortResistance {
  @doc("Row and column order.")
  @minItems(1) ports: Slug[];
  @doc("Row-major, ports x ports.")
  r_ohm: float64[][];
}

@doc("Terminal power against the copper's Joule loss, watts.")
model DcPowerBalance {
  @doc("Sum over source contacts of contact current times contact voltage.")
  source_power_w: float64;
  @doc("Sum over load and converter-input contacts of drawn current times contact voltage.")
  load_power_w: float64;
  @doc("Sum of the Joule loss field over copper fragments and via barrels.")
  joule_loss_w: float64;
}

model NetResult {
  @doc("Net name as the board names it.")
  net: string;
  @doc("Resistive loss in this net's copper and barrels.")
  copper_loss_w: float64;
  max_current_density_a_per_m2: float64;
}

model PadResult {
  pad: PinRefString;
  voltage_v: float64;
}

@discriminated(#{ envelope: "none", discriminatorPropertyName: "kind" })
union AnalysisSummary {
  "dc-drop": DcDropSummary,
  "pi-ac": PiAcSummary,
  decoupling: DecouplingSummary,
  "pdn-transient": PdnTransientSummary,
  thermal: ThermalSummary,
  "loop-inductance": LoopInductanceSummary,
}

@doc("The bundle a result was computed from.")
model ResultBundle {
  @doc("SHA-256 of the .prism archive.")
  sha256: Sha256;
  @doc("Board the result belongs to; every spatial result is keyed to it.")
  board_id: Slug;
}

@doc("The setup file and the analysis in it that the job ran.")
model ResultSetup {
  @doc("SHA-256 of the setup file.")
  sha256: Sha256;
  analysis_id: Slug;
}

@doc("Written by sim-worker when a job ends.")
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/result/a0.json")
@extension("title", "Simulation result a0")
model SimResult {
  schema: "prism.sim.result";
  version: "a0";
  job_id: string;
  status: ResultStatus;
  engine: EngineIdentity;
  bundle: ResultBundle;
  setup: ResultSetup;
  summary?: AnalysisSummary;
  @doc("Series and points fields (sim-adr-0018). Grid and items fields are in quantity-pack artifacts.")
  fields?: ResultField[];
  artifacts: ResultArtifact[];
  @doc("What the engine actually did: resolved settings, discretization, materials and solver diagnostics (sim-adr-0016).")
  realization?: AnalysisRealization;
  @doc("Findings that did not stop the run.")
  warnings?: ResultWarning[];
  @doc("Why the run failed; only with status failed.")
  failure?: ResultFailure;
}

@doc("What stopped a run, as its progress stream reports it.")
model ResultFailure {
  @pattern("^[a-z][a-z0-9-]*$")
  code: string;
  @minLength(1) message: string;
}

@doc("A finding that did not stop the run.")
model ResultWarning {
  @pattern("^[a-z][a-z0-9-]*$")
  code: string;
  @minLength(1) message: string;
  @doc("References the finding is about, e.g. main:U1.5 or a slice key.")
  refs?: string[];
}

@discriminated(#{ envelope: "none", discriminatorPropertyName: "kind" })
union AnalysisRealization {
  "dc-drop": DcDropRealization,
  "pi-ac": PiAcRealization,
  decoupling: DecouplingRealization,
  "pdn-transient": PdnTransientRealization,
  thermal: ThermalRealization,
  "loop-inductance": LoopInductanceRealization,
}

@doc("Where a realized value came from.")
union RealizedSource {
  @doc("The setup gave it.")
  "setup",
  @doc("The bundle's stackup gave it.")
  "bundle",
  @doc("The setup left it out and the engine chose it.")
  "engine-default",
}

@doc("One setting the setup left out, and the value the engine used.")
model RealizedDefault {
  @doc("JSON Pointer into the analysis settings, e.g. /mesh/accuracy_level.")
  path: string;
  value: unknown;
}

union PitchRule {
  @doc("The nominal minimum pitch was coarse enough for the budget.")
  "nominal-minimum",
  @doc("The nominal minimum pitch would exceed the budget, so the budget pitch was used.")
  "budget",
}

@doc("One shared rectilinear background grid and the planes cut on it. Lengths in metres, board frame (X right, Y down).")
model GridRealization {
  @minLength(1) group: string;
  @minItems(1) slice_keys: string[];
  @minValue(1) plane_count: safeint;
  @doc("Sum of the planes' axis-aligned bounding-box areas.")
  bbox_area_m2: float64;
  @minValue(1) budget: safeint;
  pitch_target_m: float64;
  pitch_min_m: float64;
  pitch_m: float64;
  pitch_rule: PitchRule;
  dx_m: float64;
  dy_m: float64;
  @minValue(1) nx: safeint;
  @minValue(1) ny: safeint;
  origin_x_m: float64;
  origin_y_m: float64;
}

union CountMetric {
  @doc("Electrical unknowns: pad unknowns, via contact unknowns, and unmerged fragments.")
  "electrical-unknowns",
}

union GeometryFactorRule {
  @doc("alpha(i->j) = normal distance from i's centroid to the shared edge line / shared edge length.")
  "normal-distance-over-shared-edge",
}

model MeshRealization {
  @minValue(0) accuracy_level: int32;
  @minValue(1) target_count: safeint;
  @minValue(1) final_budget: safeint;
  count_metric: CountMetric;
  @minValue(0) measured_count: safeint;
  @minValue(0) full_cells: safeint;
  @minValue(0) boundary_fragments: safeint;
  @doc("Fragments discarded by the area cutoff or the minimum extent.")
  @minValue(0) discarded_fragments: safeint;
  @minValue(0) links: safeint;
  @minValue(0) pads: safeint;
  @minValue(0) via_contacts: safeint;
  @minValue(0) unknowns: safeint;
  pad_association: PadAssociation;
  geometry_factor: GeometryFactorRule;
  area_cutoff_m2: float64;
  min_extent_m: float64;
  min_shared_edge_m: float64;
  chord_tolerance_m: float64;
  @doc("Present when the mesh was refined adaptively.")
  adaptive?: AdaptiveRealization;
  @doc("True when this run solved on a mesh an earlier run built (SimJob.mesh_cache_dir); the adaptive passes are that run's.")
  reused?: boolean;
}

union AdaptiveStop {
  "target-error",
  @doc("The drops moved less than convergence_tolerance on two passes running.")
  "converged",
  "unknown-budget",
  "max-passes",
  @doc("Every remaining cell was at the smallest size.")
  "nothing-to-refine",
}

union RefinementIndicator {
  @doc("Recovered-gradient energy error on every link, plus the energy contact merges hide in their uncovered copper.")
  "recovered-gradient-energy",
}

union HangingFaceRule {
  @doc("A coarse cell couples to the conductance-weighted mean of the finer cells across a side.")
  "weighted-mean-coupling",
}

model AdaptivePass {
  @minValue(0) unknowns: safeint;
  @doc("Deepest quadtree level; 0 is the background grid.")
  @minValue(0) max_level: int32;
  @doc("Square root of the indicator total over the copper loss: an estimate, not a bound.")
  relative_estimate: float64;
  @doc("Cells split after this pass.")
  @minValue(0) split_cells: safeint;
  @doc("Families of four leaves merged back after this pass.")
  @minValue(0) merged_cells?: safeint;
  @doc("Largest change of a load's or converter input's drop since the previous pass, as a share of the largest drop.")
  @minValue(0) max_drop_change?: float64;
}

model AdaptiveRealization {
  @minValue(1) start_budget: safeint;
  @minValue(1) max_unknowns: safeint;
  @minValue(1) max_passes: int32;
  target_error?: float64;
  convergence_tolerance?: float64;
  bulk_fraction: float64;
  min_cell_m: float64;
  @doc("Largest refinement-level difference allowed across a cell side; 1 is 2:1 balance.")
  @minValue(1) max_jump?: int32;
  @doc("Whether low-error families of leaves were merged back.")
  merge?: boolean;
  indicator: RefinementIndicator;
  hanging_faces: HangingFaceRule;
  passes: AdaptivePass[];
  stop: AdaptiveStop;
}

model ConductorRealization {
  @minLength(1) slice_key: string;
  thickness_m: float64;
  thickness_source: RealizedSource;
  @doc("Resistivity at the reference temperature.")
  base_resistivity_ohm_m: float64;
  resistivity_source: RealizedSource;
  reference_temperature_c: float64;
  temperature_coefficient_per_k: float64;
  board_temperature_c: float64;
  @doc("1 + temperature_coefficient_per_k * (board_temperature_c - reference_temperature_c).")
  temperature_factor: float64;
  @doc("temperature_factor * base_resistivity_ohm_m.")
  effective_resistivity_ohm_m: float64;
  sheet_resistance_ohm_per_sq: float64;
}

model ViaRealization {
  @doc("Barrel segments join the via's contact on consecutive conductor slices of its span.")
  @minValue(0) barrels: safeint;
  @minValue(0) segments: safeint;
  @doc("Plating of holes no class takes.")
  plating_thickness_m: float64;
  plating_source: RealizedSource;
  plating_resistivity_ohm_m: float64;
  pad_to_barrel: PadToBarrel;
  classes?: ViaClassRealization[];
  @doc("Holes no class matched; they use the plating above and no fill.")
  @minValue(0) unclassified_barrels?: safeint;
  @doc("Barrel segments removed because a back-drill bores out their plating.")
  @minValue(0) backdrilled_segments?: safeint;
}

model ViaClassRealization {
  @minLength(1) id: string;
  @minValue(0) barrels: safeint;
  plating_thickness_m: float64;
  plating_source: RealizedSource;
  plating_resistivity_ohm_m: float64;
  fill: ViaFillKind;
  @doc("Core resistivity with the temperature factor; conductive fill only.")
  fill_resistivity_ohm_m?: float64;
}


union SystemFormulation {
  @doc("Nodal conductance matrix with the negative graph-Laplacian sign; sources are shunts -1/R on the diagonal and -V/R on the right-hand side.")
  "negative-laplacian-shunt",
}

model SolverRealization {
  method: LinearSolverMethod;
  @minLength(1) backend: string;
  @minLength(1) ordering: string;
  formulation: SystemFormulation;
  @minValue(0) unknowns: safeint;
  @minValue(0) nonzeros: safeint;
  @doc("||A x - b|| / (||A|| ||x|| + ||b||), infinity norms.")
  relative_residual: float64;
  @doc("Largest current imbalance at any unknown, amperes.")
  max_kcl_error_a: float64;
  source_pin_resistance_ohm: float64;
  @doc("Connected copper with no source and no load, removed before the solve.")
  @minValue(0) dropped_islands: safeint;
  @minValue(1) solves: safeint;
}

@doc("A source held at its sense terminal: its setting is moved until the voltage there is the rail's.")
model RegulatorRealization {
  source: Slug;
  target_v: float64;
  @doc("The sensed voltage with every source at its rail's voltage.")
  unregulated_v: float64;
  @doc("Source setting as a multiple of the rail voltage.")
  source_gain: float64;
}

union ConvergenceStudyStatus {
  @doc("This run solved one mesh. Its accuracy level is not backed by a convergence study.")
  "not-run",
}

model DcDropRealization {
  kind: "dc-drop";
  @doc("The settings used, with every default the engine filled in.")
  settings: DcDropSettings;
  @doc("Every value the engine filled in, by JSON Pointer.")
  defaults: RealizedDefault[];
  grids: GridRealization[];
  mesh: MeshRealization;
  conductors: ConductorRealization[];
  vias?: ViaRealization;
  solver: SolverRealization;
  @doc("Every source that senses elsewhere than at its output.")
  regulators?: RegulatorRealization[];
  convergence_study: ConvergenceStudyStatus;
}

@doc("A named physical quantity. The unit is also the suffix of the name, as everywhere in prism contracts (voltage_v, temperature_c, current_density_a_per_m2).")
model Quantity {
  @pattern("^[a-z][a-z0-9_]*$")
  name: string;
  @doc("Unit symbol, e.g. V, A, degC, A/m^2.")
  @minLength(1) unit: string;
}

@doc("Bundle geometry a spatial result is keyed to.")
model GeometryKey {
  @doc("SHA-256 of the .prism archive.")
  bundle_sha256: Sha256;
  board_id: Slug;
  @doc("Materialization schema of the bundle, e.g. kicad_monkey.materialization.a0.")
  @minLength(1) materialization_schema: string;
}

model ValueRange {
  min: float64;
  max: float64;
}

@doc("One net's raster on one copper slice. Cell (i, j) is grid cell (ix0 + i, iy0 + j); its nx * ny little-endian float32 values start at byte `offset` of the pack's data, rows of increasing board Y, each of increasing X. NaN marks a cell with no copper of the net.")
model PackRaster {
  @minLength(1) slice_key: string;
  ix0: int32;
  iy0: int32;
  @minValue(1) nx: int32;
  @minValue(1) ny: int32;
  @minValue(0) offset: safeint;
  value_range?: ValueRange;
}

@doc("A net's rasters, with its own colour range: rails and their return differ by volts. One entry without a net holds a field that does not follow nets, such as a temperature.")
model PackNet {
  @doc("Net key of the materialization; absent when the rasters cover the slices whatever the net.")
  @minLength(1) net?: string;
  value_range?: ValueRange;
  rasters: PackRaster[];
}

@doc("""
  A field on the engine's rectilinear background grid, shared by every
  slice. Cell (ix, iy) covers [origin_x_m + ix * dx_m, origin_x_m + (ix + 1)
  * dx_m) along board X and likewise along Y (KiCad's frame, Y down). A
  cell's value is the area-weighted mean over the net's copper in it.
  Viewers draw it on the slice's analytic copper of the net only, or on
  all of the slice's copper for an entry without a net.
  """)
model PackGrid {
  origin_x_m: float64;
  origin_y_m: float64;
  @minValueExclusive(0) dx_m: float64;
  @minValueExclusive(0) dy_m: float64;
  nets: PackNet[];
}

@doc("For each item, the slices the busiest barrel segment of that via joins: `count` pairs of uint8 indices into `slices`, upper then lower.")
model PackSpans {
  @minItems(1) slices: string[];
  @minValue(0) offset: safeint;
}

@doc("""
  One value per materialization operation (the items discretization): via
  barrels, and the area-weighted mean over each copper operation where the
  quantity is a field. `count` strictly increasing little-endian uint32
  operation indices start at byte `indices_offset` of the data, and `count`
  float32 values at `values_offset`.
  """)
model PackItems {
  @minValue(0) count: safeint;
  @minValue(0) indices_offset: safeint;
  @minValue(0) values_offset: safeint;
  value_range?: ValueRange;
  spans?: PackSpans;
}

@doc("The members common to every quantity pack version.")
model QuantityPackBody {
  geometry: GeometryKey;
  quantity: Quantity;
  @doc("Over every raster and item, at every axis index; absent when there is no value.")
  value_range?: ValueRange;
  grid?: PackGrid;
  items?: PackItems;
}

@doc("""
  Every field of one quantity of a run, for drawing over the bundle's
  analytic model (sim-adr-0018). The artifact is zlib-compressed (RFC 1950);
  inflated, it is the 8 bytes `PRSQPK01`, a little-endian uint32 header
  length, this header as UTF-8 JSON, zero padding to a multiple of 8 bytes,
  then the data. Every offset is from the start of the data and a multiple
  of 8, so a viewer takes typed-array views of the rasters and values
  without copying. Readers reject a version they do not know.
  """)
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/quantity-pack/a0.json")
@extension("title", "Quantity pack a0")
model QuantityPack {
  schema: "prism.sim.quantity-pack";
  version: "a0";
  ...QuantityPackBody;
}

@doc("""
  Quantity pack a1: a0 with an optional axis, so one pack carries a field
  at several frequencies or times and the viewer picks an index. Framing is
  a0's. Without an axis the data is a0's. With an axis of n values each
  raster block holds n consecutive planes of nx * ny float32 (plane k at
  offset + 4 * k * nx * ny), and the items value block holds n consecutive
  runs of count float32 (index k at values_offset + 4 * k * count); item
  indices and spans are given once. Writers emit a0 for a pack without an
  axis, so a0 readers keep reading it.
  """)
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/quantity-pack/a1.json")
@extension("title", "Quantity pack a1")
model QuantityPackA1 {
  schema: "prism.sim.quantity-pack";
  version: "a1";
  ...QuantityPackBody;
  axis?: Axis;
}
