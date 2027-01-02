import "@typespec/json-schema";
import "./common.tsp";

using TypeSpec.JsonSchema;

namespace Prism.Sim.Contracts.A0;

@doc("A pad reference: board_id:refdes.pad_number, e.g. main:U1.5.")
@pattern("^[a-z0-9][a-z0-9._-]{0,79}:[^:.\\s]+\\.[^:\\s]+$")
scalar PinRefString extends string;

@doc("A net reference: board_id:net_key, e.g. main:+3V3.")
@pattern("^[a-z0-9][a-z0-9._-]{0,79}:\\S(.*\\S)?$")
scalar NetRefString extends string;

@doc("A component reference: board_id:refdes, e.g. main:U7.")
@pattern("^[a-z0-9][a-z0-9._-]{0,79}:[^:.\\s]+$")
scalar ComponentRefString extends string;

@doc("A stack slice reference: board_id:slice_key, e.g. main:copper.in2.")
@pattern("^[a-z0-9][a-z0-9._-]{0,79}:\\S+$")
scalar SliceRefString extends string;

@doc("The bundle a setup is written against.")
model SetupBundle {
  board_id: Slug;
  @doc("SHA-256 of the .prism archive. A setup can be drafted before its bundle exists, but a job only runs with a pinned bundle.")
  sha256?: Sha256;
}

@doc("Where a material value came from.")
union PropertySource {
  "kicad",
  "datasheet",
  "measurement",
  "assumed",
}

@doc("Conductor properties a DC analysis needs. Every field records its source.")
model ConductorOverride {
  @minValueExclusive(0) conductivity_s_per_m?: float64;
  @doc("Temperature at which conductivity_s_per_m holds.")
  reference_temperature_c?: float64;
  @doc("Linear temperature coefficient of resistivity, per kelvin.")
  temperature_coefficient_per_k?: float64;
  @doc("Copper thickness to use instead of the stackup's.")
  @minValueExclusive(0) thickness_um?: float64;
  source: PropertySource;
}

@doc("""
  How a slice conducts and stores heat. On a conductor slice these are the
  copper's; between the copper the neighbouring dielectric's are used. A
  property left out is the engine's default, recorded in the result's
  realization and warned about.
  """)
model SliceThermal {
  @doc("In the plane of the board.")
  @minValueExclusive(0) conductivity_w_per_mk?: float64;
  @doc("Through the slice; absent means conductivity_w_per_mk.")
  @minValueExclusive(0) conductivity_z_w_per_mk?: float64;
  @doc("Density times specific heat.")
  @minValueExclusive(0) volumetric_heat_capacity_j_per_m3k?: float64;
  @doc("Grey-body emissivity, used on an outer slice whose face boundary gives none.")
  @minValue(0) @maxValue(1) emissivity?: float64;
  source: PropertySource;
}

model SliceMaterial {
  @doc("Material id in the prism.materials library.")
  material?: Slug;
  conductor?: ConductorOverride;
  thermal?: SliceThermal;
}

model MaterialLibraryRef {
  id: Slug;
  version: string;
  sha256: Sha256;
}

model SetupMaterials {
  library?: MaterialLibraryRef;
  @doc("Per stack slice, keyed by SliceRefString.")
  slices: Record<SliceMaterial>;
}

@doc("Where a component's model came from (sim-adr-0011).")
union ModelSource {
  "component-db",
  "override",
  "assumed",
  "ignored",
}

union DeviceModelKind {
  "resistor",
  "jumper",
  "connector-pin",
  "shunt",
  "inductor",
  "ferrite-bead",
  "capacitor",
  "regulator",
  "load",
}

@doc("DC behaviour of a two-terminal part between two of its pads.")
model DcSeriesModel {
  @minValue(0) resistance_ohm: float64;
  @doc("The pads the resistance connects; omitted means the part's only two pads.")
  pads?: string[];
}

@doc("""
  A capacitor without a measured file:
  Z = esr + j w esl + 1 / (j w C(w)). The dissipation factor df is the same at
  every frequency: the ESR rises as df / (w C) at low frequency, as an MLCC's
  does, and the capacitance falls slowly from its value at 1 kHz, by about 3.7%
  a decade at df = 2.5%.
  """)
model RlcAcModel {
  kind: "rlc";
  @doc("At 1 kHz.")
  @minValueExclusive(0) capacitance_f: float64;
  @minValue(0) esr_ohm: float64;
  @minValue(0) esl_h: float64;
  @doc("Absent means the dielectric class's datasheet maximum (recorded as assumed).")
  @minValue(0) dissipation_factor?: float64;
  @doc("Dielectric class for the default dissipation factor: c0g, np0 (0.1%), x5r, x7r, x6s, x7s, x8r (2.5%), none (ideal). Absent means class 2.")
  dielectric?: string;
}

@doc("""
  A part that joins two rails and holds no charge between them (a current-sense
  shunt, a 0 ohm link, a fuse, a net tie, a ferrite bead below its resonance):
  Z = resistance + j w inductance. A check that names both rails solves them as
  one supply.
  """)
model SeriesAcModel {
  kind: "series";
  @minValue(0) resistance_ohm: float64;
  @minValue(0) inductance_h: float64;
}

@doc("How a two-port part file was measured.")
union TouchstoneMount {
  @doc("The part in the line: Z = 2 Z0 (1 - S21) / S21.")
  "series-through",
  @doc("The part from the line to ground: every entry of Z is the part's; Z21 is used.")
  "shunt-through",
}

@doc("Measured two-terminal data: a one-port gives Z11, a two-port is read as `mount` says.")
model TouchstoneAcModel {
  kind: "touchstone";
  @doc("File name, a key of the snapshot's file_sha256.")
  file: string;
  @doc("How a two-port file was measured. Absent means series-through.")
  mount?: TouchstoneMount;
}

@doc("An R/L/C subcircuit.")
model SpiceAcModel {
  kind: "spice";
  @doc("File name, a key of the snapshot's file_sha256.")
  file: string;
  @doc("Subcircuit to use; absent means the file's only one.")
  subcircuit?: string;
}

@doc("One phase of a regulator's output impedance: r0 + j w l_out + (r_flat || j w l_skew).")
model RegulatorPhase {
  @doc("Share of the regulator's current, percent; the phases add up to 100.")
  @minValueExclusive(0) @maxValue(100) percent: float64;
  @minValue(0) r0_ohm: float64;
  @minValue(0) l_out_h: float64;
  @minValue(0) r_flat_ohm: float64;
  @minValue(0) l_skew_h: float64;
}

@doc("Regulator tier 1: phases in parallel.")
model NetworkRegulatorModel {
  kind: "vrm";
  @minItems(1) phases: RegulatorPhase[];
}

model MeasuredRegulatorPoint {
  @doc("File name, a key of the snapshot's file_sha256.")
  file: string;
  @doc("Load current of this measurement, amperes; required with two or more points.")
  load_current_a?: float64;
}

@doc("Regulator tiers 2 and 3: measured output impedance, one file or several operating points (vector-fitted on a shared pole set and interpolated at load_current_a).")
model MeasuredRegulatorModel {
  kind: "vrm-measured";
  @minItems(1) points: MeasuredRegulatorPoint[];
  @doc("Load current to use; required with two or more points.")
  load_current_a?: float64;
  @doc("Reference impedance of S-parameter files without one, ohms.")
  @minValueExclusive(0) reference_impedance_ohm?: float64;
}

@doc("Regulator tier 4: adaptive voltage positioning; r_droop inside the loop band, the network outside it.")
model AvpRegulatorModel {
  kind: "vrm-avp";
  @minValueExclusive(0) f_loop_lo_hz: float64;
  @minValueExclusive(0) f_loop_hi_hz: float64;
  @minValue(0) r_droop_ohm: float64;
  @minValue(0) l_out_h: float64;
  @minValue(0) l_skew_h: float64;
}

@doc("Small-signal behaviour of a part on a rail (sim-adr-0011).")
@discriminated(#{ envelope: "none", discriminatorPropertyName: "kind" })
union AcDeviceModel {
  rlc: RlcAcModel,
  series: SeriesAcModel,
  touchstone: TouchstoneAcModel,
  spice: SpiceAcModel,
  vrm: NetworkRegulatorModel,
  `vrm-measured`: MeasuredRegulatorModel,
  `vrm-avp`: AvpRegulatorModel,
}

@doc("Manufacturing tolerance band as percent of nominal: low_pct in (-100, 0], high_pct >= 0.")
model ToleranceRange {
  @minValueExclusive(-100) @maxValue(0) low_pct: float64;
  @minValue(0) high_pct: float64;
}

@doc("Stated manufacturing tolerances on a part's AC model parameters. Only stated fields are varied; absent fields stay nominal.")
model PartTolerance {
  @doc("Capacitor (rlc) capacitance tolerance.")
  capacitance?: ToleranceRange;
  @doc("Capacitor (rlc) ESR tolerance.")
  esr?: ToleranceRange;
  @doc("Capacitor (rlc) ESL tolerance.")
  esl?: ToleranceRange;
  @doc("Regulator (vrm, vrm-avp) or series part resistance tolerance.")
  resistance?: ToleranceRange;
  @doc("Regulator (vrm, vrm-avp) or series part inductance tolerance.")
  inductance?: ToleranceRange;
  @doc("Overall impedance magnitude scale tolerance (for touchstone, spice or measured models).")
  impedance?: ToleranceRange;
}

@doc("Stated manufacturing tolerances on a switching step-down converter's averaged model.")
model ConverterTolerance {
  @doc("Output inductor tolerance (affects inductor current slew limits).")
  output_inductance?: ToleranceRange;
  @doc("Control-loop gain / crossover bandwidth tolerance.")
  control_bandwidth?: ToleranceRange;
}

@doc("A snapshot of the model values a setup uses, so jobs stay reproducible after the Component Database changes.")
model DeviceModelSnapshot {
  kind: DeviceModelKind;
  @doc("Component Database revision the values came from.")
  revision_id?: string;
  @doc("Hashes of model files (e.g. Touchstone), keyed by file name.")
  file_sha256?: Record<Sha256>;
  dc?: DcSeriesModel;
  @doc("Small-signal model for AC analyses; absent means the part does not load the PDN.")
  ac?: AcDeviceModel;
  @doc("A capacitor's capacitance against DC bias and temperature, from the vendor or the user. Absent means the part is not derated; there are no built-in curves.")
  derating?: CapacitorDerating;
  @doc("Manufacturing tolerances on the part's parameters. Only stated fields are varied; absent means held nominal.")
  tolerance?: PartTolerance;
}

@doc("C/C0 at one DC bias.")
model BiasPoint {
  @minValue(0) v: float64;
  @minValueExclusive(0) c_ratio: float64;
}

@doc("C/C0 at one temperature.")
model TemperaturePoint {
  t_c: float64;
  @minValueExclusive(0) c_ratio: float64;
}

@doc("A capacitor's derating tables: linear between points, held at the ends. Applied to an RLC model's capacitance at the rail's nominal voltage and the board temperature.")
model CapacitorDerating {
  @minItems(1) dc_bias?: BiasPoint[];
  @minItems(1) temperature?: TemperaturePoint[];
}

model ComponentAssignment {
  source: ModelSource;
  @doc("Absent exactly when source is ignored.")
  `model`?: DeviceModelSnapshot;
}

@doc("What a rail's loads accept, beyond its tolerance. Percentages are of the rail's nominal voltage.")
model RailLimits {
  @doc("Share the DC drop to a load may use. Absent: tolerance_pct less ripple_pct when both are given, else tolerance_pct.")
  @minValueExclusive(0) @maxValue(100) dc_drop_pct?: float64;
  @doc("Largest deviation, plus or minus, that changes of load current may cause. With a load's step it gives the load's target impedance, and it judges droop. Absent: neither is judged.")
  @minValueExclusive(0) @maxValue(100) ripple_pct?: float64;
  @doc("Lowest voltage at the load pins; wins over tolerance_pct.")
  min_v?: float64;
  @doc("Highest voltage at the load pins; wins over tolerance_pct.")
  max_v?: float64;
}

@doc("A named supply voltage on one net.")
model Rail {
  id: Slug;
  net: NetRefString;
  @minValueExclusive(0) voltage_v: float64;
  @minValue(0) tolerance_pct?: float64;
  limits?: RailLimits;
  @doc("Prism proposed this rail from the project; the UI shows it as an assumption until someone edits it.")
  inferred?: boolean;
}

@doc("""
  A set of positive pads and a set of reference pads. DC sources, loads and
  probes, and AC ports, are all built from terminals.
  """)
model Terminal {
  id: Slug;
  @minItems(1) positive: PinRefString[];
  @doc("Return pads. Empty means the analysis does not model the return path at this terminal.")
  reference: PinRefString[];
}

@doc("A regulated supply holding a rail at its voltage at a terminal.")
model Source {
  id: Slug;
  rail: Slug;
  terminal: Slug;
  @doc("Remote-sense terminal on the source's rail; when present the source regulates there, in the DC, impedance, decoupling and droop answers.")
  sense_terminal?: Slug;
  component?: ComponentRefString;
}

union LoadDistribution {
  @doc("The load current divides equally over the terminal's positive pads.")
  "uniform",
}

@doc("""
  The largest fast change of the current a load, or a converter's input, takes
  from its rail. It gives that part's target impedance on the rail (the rail's
  ripple limit over the amplitude, up to 0.35 over the rise time), its droop
  waveform and the bounds of its worst case. The droop takes the edge as smooth:
  from 10 to 90 % it lasts as long as a straight ramp of rise_time_s.
  """)
model LoadStep {
  @minValueExclusive(0) amplitude_a: float64;
  @minValueExclusive(0) rise_time_s: float64;
  @doc("Current before the step. Absent: the current the tree gives (a load's current_a, a converter's input current) less the amplitude, not below zero.")
  @minValue(0) from_a?: float64;
}

@doc("A load drawing a fixed current from a rail at a terminal.")
model Load {
  @doc("Unique among the loads and the converters together: results name what draws from a rail by it.")
  id: Slug;
  rail: Slug;
  terminal: Slug;
  @minValue(0) current_a: float64;
  distribution: LoadDistribution;
  component?: ComponentRefString;
  @doc("Absent: the load is not judged for impedance or droop unless it has an explicit target or stimulus.")
  step?: LoadStep;
}

union ConverterKind {
  @doc("Input power is output power over efficiency, or output power and the loss its efficiency curves give.")
  "switching",
  @doc("A linear regulator: input current is output current plus quiescent current. With a component that has a series model it is that part: it joins the two rails with its resistance and holds no voltage. Parts with pads in both of its terminals share the current.")
  "linear",
}

@doc("Output power over input power.")
@minValueExclusive(0)
@maxValue(1)
scalar EfficiencyFraction extends float64;

@doc("A point of an efficiency curve.")
model EfficiencyPoint {
  @minValueExclusive(0) output_a: float64;
  efficiency: EfficiencyFraction;
}

@doc("Efficiency against output current at one input voltage and the converter's own output voltage, as a datasheet plots it.")
model EfficiencyCurve {
  @minValueExclusive(0) input_v: float64;
  @doc("By rising current.")
  @minItems(2) points: EfficiencyPoint[];
}

@doc("By rising input voltage.")
@minItems(1)
model EfficiencyCurves is EfficiencyCurve[];

@doc("""
  Output power over input power: one fraction for every load, or curves by
  rising input voltage. Between points the loss is interpolated, by current and
  by input voltage. Below a curve's first point the loss is that of the first
  point; past its last it goes on rising as between the last two, with a
  finding. Outside the curves' voltages the nearest holds, with a finding.
  """)
union ConverterEfficiency {
  fraction: EfficiencyFraction,
  curves: EfficiencyCurves,
}

@doc("A converter: its output is a source; its input draws at a terminal on the input rail what its output delivers, by its kind.")
model Converter {
  @doc("Unique among the converters and the loads together.")
  id: Slug;
  component: ComponentRefString;
  input_rail: Slug;
  input_terminal: Slug;
  output_source: Slug;
  @doc("Absent means switching.")
  kind?: ConverterKind;
  @doc("Switching converters: required for them; unused by linear ones.")
  efficiency?: ConverterEfficiency;
  @doc("Linear converters: current the regulator itself takes from its input (default 0).")
  @minValue(0) quiescent_current_a?: float64;
  @doc("Highest output current the converter is rated for. Absent: its current is not judged.")
  @minValueExclusive(0) max_output_current_a?: float64;
  @doc("Switching converters: the switching frequency, for the hot loop and, with output_inductance_h, for the model of how a step-down converter holds its output.")
  @minValueExclusive(0) switching_hz?: float64;
  @doc("Switching converters: the highest inductance allowed for the copper of the hot loop, as the loop answer reports it at the highest frequency solved. The parts' own inductance is not in it. Absent: the loop is not judged.")
  @minValueExclusive(0) max_loop_inductance_h?: float64;
  @doc("Switching step-down converters: inductance of the output inductor, all phases in parallel. With it and switching_hz the converter is an averaged model in the impedance, decoupling and droop answers: its control loop, and an inductor whose current changes no faster than the voltage across it lets it. A measured output impedance of the part goes before it. Absent: the part's own model is used.")
  @minValueExclusive(0) output_inductance_h?: float64;
  @doc("Switching step-down converters: the frequency the control loop crosses over at with the capacitors on the rail, as its designer laid it out or measured it. Below half of switching_hz. Absent: a tenth of it.")
  @minValueExclusive(0) control_bandwidth_hz?: float64;
  @doc("Fast change of the input current when the output load steps; how fast is set by the converter's control loop. Absent: the input is not judged for impedance or droop unless it has an explicit target or stimulus.")
  input_step?: LoadStep;
  @doc("Manufacturing tolerances on the converter's averaged model. Only stated fields are varied; absent means held nominal.")
  tolerance?: ConverterTolerance;
}

@doc("The box round a part's body as it sits on the board, centred on its pads.")
model PartBody {
  @doc("Along the board's x axis.")
  @minValueExclusive(0) x_mm: float64;
  @doc("Along the board's y axis.")
  @minValueExclusive(0) y_mm: float64;
  @minValueExclusive(0) height_mm: float64;
}

@doc("Facts about one part that are not its electrical model. Every member is the user's, a datasheet's or a measurement's; nothing is built in.")
model PartFacts {
  @doc("Heat the part gives off on this board. Absent: a load's voltage times its current, and a converter's loss from its efficiency. A connector that feeds something off the board is 0.")
  @minValue(0) dissipation_w?: float64;
  @doc("Absent: heat enters uniformly over the pads and no junction is reported.")
  thermal?: CompactThermalModel;
  @doc("Size of the body, for a thermal model with a case. Absent: the case is as large as the box round the pads and loses nothing from its sides.")
  body?: PartBody;
  @doc("Emissivity of the part's case, for a thermal model that has one. Absent: that of the board face it sits on.")
  @minValue(0) @maxValue(1) emissivity?: float64;
  @doc("Heat capacity of the whole part, for temperatures over time. Absent: worked out from its body, or none without one, so that it warms up faster than it does.")
  @minValueExclusive(0) heat_capacity_j_per_k?: float64;
  @doc("Highest junction temperature allowed.")
  max_junction_c?: float64;
  @doc("Highest case or body temperature allowed.")
  max_case_c?: float64;
  @minValueExclusive(0) max_voltage_v?: float64;
  @doc("Rated current of a connector, or of an inductor at a converter's output. A converter's own is on the converter.")
  @minValueExclusive(0) max_current_a?: float64;
  @doc("A capacitor's ripple current rating, RMS.")
  @minValueExclusive(0) max_ripple_current_a?: float64;
}

@doc("A capacitor the decoupling optimiser may use.")
model LibraryPart {
  id: Slug;
  @doc("Manufacturer part number or Component Database reference.")
  @minLength(1) part: string;
  `model`: DeviceModelSnapshot;
  @doc("Footprints it fits, as library ids. Absent: any site.")
  @minItems(1) footprints?: string[];
  @minValue(0) cost?: float64;
  @minValueExclusive(0) area_mm2?: float64;
  @doc("Rated voltage; the part is not proposed on a rail above it. Absent: proposals with it say the rating is unknown.")
  @minValueExclusive(0) max_voltage_v?: float64;
}

@doc("Limits for the whole board. An absent limit is not judged.")
model BoardLimits {
  @minValueExclusive(0) current_density_a_per_mm2?: float64;
  @doc("Current through one via.")
  @minValueExclusive(0) via_current_a?: float64;
  @doc("Highest board temperature.")
  board_c?: float64;
}

@doc("Where a value on the power tree came from.")
union FactSource {
  "user",
  "datasheet",
  "measurement",
  @doc("Worked out by the maker's design tool: an estimate, not a measurement.")
  "vendor-tool",
  @doc("Read from the project: a net name, a symbol, a field.")
  "project",
  @doc("A guess nobody has confirmed; every result that rests on it says so.")
  "assumed",
}

model Provenance {
  source: FactSource;
  @doc("For example the document and page.")
  note?: string;
}

@doc("A point the results report a voltage at.")
model Probe {
  id: Slug;
  terminal: Slug;
}

@doc("Shared: how analytic geometry is flattened for the solver.")
model LoweringSettings {
  @minValueExclusive(0) chord_tolerance_um?: float64;
  @minValue(0) min_feature_um?: float64;
}

union LinearSolverMethod {
  "direct",
  "iterative",
}

@doc("Shared: the sparse linear solve.")
model LinearSolverSettings {
  method?: LinearSolverMethod;
  @minLength(1) backend?: string;
  @minLength(1) ordering?: string;
  @minLength(1) preconditioner?: string;
  @minValueExclusive(0) tolerance?: float64;
  @minValue(1) max_iterations?: int32;
}

union OutputField {
  "voltage",
  "current-density",
  "power-density",
  @doc("Ohmic loss per unit copper area (joule_loss_w_per_m2) on each slice, the per-via barrel loss (via_power_w), and the summary's power_balance.")
  "joule-loss",
}

@doc("Shared: what the result writes.")
model OutputSettings {
  fields?: OutputField[];
  @minValueExclusive(0) field_pitch_um?: float64;
  via_currents?: boolean;
}

@doc("dc-drop: the conductor mesh. Triangle engines read the element fields; grid engines read accuracy_level and the refinement fields.")
model DcMeshSettings {
  @doc("""
    Grid engines: mesh resolution level. It sets the nominal minimum pitch
    25.4 um / 2^max(level - 1, 0) and selects the cell budget. It is not a
    solver tolerance and carries no accuracy guarantee by itself.
    """)
  @minValue(0) @maxValue(16) accuracy_level?: int32;
  @minValueExclusive(0) max_element_um?: float64;
  @minValueExclusive(0) min_element_um?: float64;
  @minValueExclusive(0) @maxValueExclusive(60) min_angle_deg?: float64;
  refine_near_terminals?: boolean;
  refine_near_vias?: boolean;
  @doc("""
    Grid engines: solution-adaptive refinement. The grid starts at one
    sixty-fourth of the accuracy level's budget; each pass splits
    the cells carrying half of the estimated energy error, each net's error
    read against that net's own loss, until the drops have converged
    (convergence_tolerance), or the unknowns reach that budget,
    max_adaptive_passes, or target_error.
    """)
  adaptive?: boolean;
  @doc("Solves, the first uniform one included.")
  @minValue(1) max_adaptive_passes?: int32;
  @doc("Stop once the worst net's relative energy-error estimate is at or below this.")
  @minValueExclusive(0) target_error?: float64;
  @doc("""
    Stop once, for two passes running, no load's drop and no converter
    input's drop moved by more than this share of the largest drop on the
    board since the pass before: 0.03 is 3 %. Default 0.03.
    """)
  @minValueExclusive(0) @maxValue(1) convergence_tolerance?: float64;
}

@doc("dc-drop: copper the solver keeps.")
model DcCopperCleanupSettings {
  drop_floating_islands?: boolean;
  @minValue(0) min_neck_um?: float64;
}

union PadToBarrel {
  @doc("The plating meets only the copper on the drill wall; the land's spreading resistance is meshed.")
  "annular-ring",
  @doc("Every piece of the via's land on a slice is one node.")
  "ideal",
}

@doc("dc-drop: plated holes.")
model DcViaSettings {
  @doc("Barrel plating thickness; KiCad does not record it. A class's plating_um wins over it.")
  @minValueExclusive(0) plating_um?: float64;
  pad_to_barrel?: PadToBarrel;
  merge_arrays?: boolean;
  @doc("Hole classes, tried in order; a hole takes the first class it matches.")
  classes?: DcViaClass[];
}

union ViaSource {
  @doc("A free via.")
  "via",
  @doc("The hole of a plated through-hole pad.")
  "pad",
}

union ViaSpan {
  @doc("From the first conductor slice to the last.")
  "through",
  @doc("From one outer conductor slice to an inner one.")
  "blind",
  @doc("Between inner conductor slices only.")
  "buried",
}

@doc("Which holes a via class takes. Every given field must match; an empty match takes every plated hole.")
model DcViaMatch {
  sources?: ViaSource[];
  spans?: ViaSpan[];
  @doc("Number of conductor slices the plating spans, inclusive bounds.")
  @minValue(2) min_layers?: int32;
  @minValue(2) max_layers?: int32;
  @doc("Finished hole diameter bounds, inclusive.")
  @minValueExclusive(0) min_drill_um?: float64;
  @minValueExclusive(0) max_drill_um?: float64;
  @doc("Net names or keys.")
  nets?: string[];
  @doc("The bundle's filled flag.")
  filled?: boolean;
}

union ViaFillKind {
  @doc("Empty, or filled with something that carries no current.")
  "none",
  @doc("Resin or another non-conductive plug: no current, recorded for thermal use.")
  "non-conductive",
  @doc("A conductive core (copper, silver epoxy) in parallel with the plating.")
  "conductive",
}

model DcViaFill {
  kind: ViaFillKind;
  @doc("Core conductivity at the reference temperature; required for conductive fill.")
  @minValueExclusive(0) conductivity_s_per_m?: float64;
}

@doc("dc-drop: properties of a group of plated holes.")
model DcViaClass {
  @minLength(1) id: string;
  match?: DcViaMatch;
  @minValueExclusive(0) plating_um?: float64;
  @doc("Plating conductivity at the reference temperature; engine-default copper when absent.")
  @minValueExclusive(0) plating_conductivity_s_per_m?: float64;
  fill?: DcViaFill;
}

union TerminalContact {
  @doc("Each pad is one equipotential node.")
  "ideal-pad",
  @doc("Current enters over the pad's copper area.")
  "distributed",
}

@doc("dc-drop: how terminals attach to copper.")
model DcTerminalSettings {
  contact?: TerminalContact;
  @doc("Series resistance between each source pad and its ideal supply voltage.")
  @minValueExclusive(0) source_pin_resistance_ohm?: float64;
  @doc("Grid engines: which mesh pieces a pad's node takes.")
  pad_association?: PadAssociation;
}

union PadAssociation {
  @doc("Every piece the pad touches.")
  "touch",
  @doc("Pieces at least half covered by the pad, or the one it covers most; the pad no longer grows with the cell size.")
  "majority",
}

@doc("dc-drop: uniform board temperature when not coupled to thermal.")
model DcTemperatureSettings {
  board_c?: float64;
}

@doc("Every field is optional; the engine chooses what is left out and records what it used (sim-adr-0016).")
model DcDropSettings {
  lowering?: LoweringSettings;
  linear_solver?: LinearSolverSettings;
  outputs?: OutputSettings;
  mesh?: DcMeshSettings;
  copper_cleanup?: DcCopperCleanupSettings;
  vias?: DcViaSettings;
  terminals?: DcTerminalSettings;
  temperature?: DcTemperatureSettings;
  @doc("Engine-specific extras, keyed by engine id.")
  engine_options?: Record<unknown>;
}

@doc("DC IR drop over the rails it names, using the setup's sources, loads, converters and probes on those rails.")
model DcDropAnalysis {
  id: Slug;
  kind: "dc-drop";
  @doc("Rails to solve. Converters between two listed rails couple them. A draft may list none; validation then reports it.")
  rails: Slug[];
  @doc("Setup ports to report: the DC voltage across each (summary ports) and the DC resistance matrix between them (summary port_resistance). Absent means none.")
  ports?: Slug[];
  settings?: DcDropSettings;
}

@discriminated(#{ envelope: "none", discriminatorPropertyName: "kind" })
union Analysis {
  "dc-drop": DcDropAnalysis,
  "pi-ac": PiAcAnalysis,
  decoupling: DecouplingAnalysis,
  "pdn-transient": PdnTransientAnalysis,
  thermal: ThermalAnalysis,
  "loop-inductance": LoopInductanceAnalysis,
}

@doc("""
  One scenario's simulation setup (sim-adr-0012): the board's power tree,
  defined once, and the questions asked of it. Every fact an analysis needs
  is on the tree; an analysis names what to ask, never a fact of its own.
  Analyses refer to the shared definitions by id; a job runs one analysis.
  """)
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/setup/a0.json")
@extension("title", "Simulation setup a0")
model SimSetup {
  schema: "prism.sim.setup";
  version: "a0";
  @minLength(1) name: string;
  bundle: SetupBundle;
  materials: SetupMaterials;
  @doc("Keyed by ComponentRefString.")
  components: Record<ComponentAssignment>;
  rails: Rail[];
  terminals: Terminal[];
  sources: Source[];
  loads: Load[];
  converters: Converter[];
  probes: Probe[];
  @doc("Ports a dc-drop analysis reports; absent means none.")
  ports?: Port[];
  @doc("Impedance targets at ports; absent means none.")
  targets?: Target[];
  @doc("Load-current stimuli at ports; absent means none.")
  stimuli?: Stimulus[];
  @doc("How heat leaves the board; required by thermal analyses.")
  thermal_environment?: ThermalEnvironment;
  @doc("Keyed by ComponentRefString.")
  part_facts?: Record<PartFacts>;
  @doc("Capacitors the optimiser may choose from. Absent: the modelled capacitors already on the board.")
  library?: LibraryPart[];
  limits?: BoardLimits;
  @doc("Sources of the tree's values, keyed by `<collection>/<id>/<field>`, e.g. loads/u7/step or part_facts/main:U7/thermal.")
  provenance?: Record<Provenance>;
  @minItems(1) analyses: Analysis[];
}

union IssueSeverity {
  "error",
  "warning",
}

@doc("One finding about a setup. Errors block submission; warnings do not.")
model SetupIssue {
  severity: IssueSeverity;
  @doc("Stable machine-readable code, e.g. unknown-pin or rail-net-mismatch.")
  @pattern("^[a-z][a-z0-9-]*$")
  code: string;
  @doc("JSON Pointer into the setup, e.g. /loads/0/terminal.")
  path: string;
  @minLength(1) message: string;
  @doc("References the finding is about, e.g. main:U1.5.")
  refs?: string[];
}

@doc("The result of validating or preflighting a setup.")
@jsonSchema
@id("https://kicad-prism.local/schemas/sim/setup-report/a0.json")
@extension("title", "Setup report a0")
model SetupReport {
  schema: "prism.sim.setup-report";
  version: "a0";
  @doc("validate checks the setup against its schema and the board's references; preflight also checks copper connectivity.")
  stage: "validate" | "preflight";
  @doc("SHA-256 of the canonical setup JSON that was checked.")
  setup_sha256: Sha256;
  @doc("True when there are no errors.")
  ok: boolean;
  issues: SetupIssue[];
}
