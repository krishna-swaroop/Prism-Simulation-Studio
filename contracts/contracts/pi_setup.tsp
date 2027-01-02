import "./common.tsp";
import "./setup.tsp";

namespace Prism.Sim.Contracts.A0;

// Power-integrity setup additions. Shared entities
// (ports, targets, stimuli, thermal environment) sit beside the DC ones in
// SimSetup; each analysis below refers to them by id. Every settings field
// that has an engine default says so; fields whose default the engine specs
// leave open are required instead (no invented numbers).

@doc("A position in the board frame, metres (X right, Y down).")
model BoardPoint {
  x_m: float64;
  y_m: float64;
}

@doc("A frequency interval, both ends inclusive.")
model FrequencyBand {
  @minValueExclusive(0) f_min_hz: float64;
  @minValueExclusive(0) f_max_hz: float64;
}

union PortGrouping {
  @doc("All positive pins are joined by an ideal conductor, likewise all reference pins.")
  "tie",
  @doc("The port current divides equally over its pins.")
  "uniform",
}

@doc("A port built on an existing terminal pair.")
model TerminalPort {
  id: Slug;
  terminal: Slug;
  grouping: PortGrouping;
}

@doc("A port given by its pads.")
model PinPort {
  id: Slug;
  @minItems(1) positive: PinRefString[];
  @minItems(1) reference: PinRefString[];
  grouping: PortGrouping;
}

@doc("""
  A port of a dc-drop analysis: positive pins on a rail, reference pins on
  its return. Give either a terminal id or the pads, not both.
  """)
union Port {
  TerminalPort,
  PinPort,
}

@doc("One corner of an impedance mask.")
model TargetPoint {
  @minValueExclusive(0) f_hz: float64;
  @minValueExclusive(0) z_ohm: float64;
}

@doc("A flat target impedance.")
model FlatTarget {
  id: Slug;
  port: Slug;
  kind: "flat";
  @minValueExclusive(0) z_ohm: float64;
  @doc("Where the target applies; absent means the whole band of the analysis that checks it.")
  band?: FrequencyBand;
}

@doc("A mask: piecewise linear in log frequency and log impedance between its points, which are in increasing frequency.")
model MaskTarget {
  id: Slug;
  port: Slug;
  kind: "mask";
  @minItems(2) points: TargetPoint[];
}

@discriminated(#{ envelope: "none", discriminatorPropertyName: "kind" })
union Target {
  flat: FlatTarget,
  mask: MaskTarget,
}

@doc("A load-current step from i_initial_a to i_final_a on a smooth edge: from 10 to 90 % it takes as long as a straight ramp of rise_time_s. 0 is a jump, which only a path without inductance allows.")
model StepStimulus {
  id: Slug;
  port: Slug;
  kind: "step";
  i_initial_a: float64;
  i_final_a: float64;
  @minValue(0) t_start_s: float64;
  @minValue(0) rise_time_s: float64;
}

model PwlPoint {
  @minValue(0) t_s: float64;
  i_a: float64;
}

@doc("A piecewise-linear load current; points are in strictly increasing time and the current holds its last value afterwards.")
model PwlStimulus {
  id: Slug;
  port: Slug;
  kind: "pwl";
  @minItems(2) points: PwlPoint[];
}

@doc("Bounds on an unknown load current, for worst-case analysis.")
model BoundsStimulus {
  id: Slug;
  port: Slug;
  kind: "bounds";
  i_min_a: float64;
  i_max_a: float64;
  @doc("How fast the current changes between its bounds: it switches on smooth edges as long as (i_max_a - i_min_a) over this. Absent: it jumps, which only a path without inductance allows.")
  @minValueExclusive(0) slew_a_per_s?: float64;
}

@discriminated(#{ envelope: "none", discriminatorPropertyName: "kind" })
union Stimulus {
  step: StepStimulus,
  pwl: PwlStimulus,
  bounds: BoundsStimulus,
}

union ThermalMedium {
  "air",
  @doc("No convection.")
  "vacuum",
}

@doc("No convection on this face.")
model NoConvection {
  kind: "none";
}

model FixedConvection {
  kind: "fixed";
  @minValue(0) h_w_per_m2k: float64;
}

union BoardOrientation {
  "horizontal",
  "vertical",
}

union BoardAxis {
  "+x",
  "-x",
  "+y",
  "-y",
}

@doc("Natural convection correlation for a plate at the board's orientation, re-evaluated at the surface temperature.")
model NaturalConvection {
  kind: "natural";
  orientation: BoardOrientation;
  @doc("Vertical boards: the board axis that points up. Required for them.")
  up?: BoardAxis;
}

@doc("Forced convection over a flat plate.")
model ForcedConvection {
  kind: "forced";
  @minValueExclusive(0) air_speed_m_per_s: float64;
  @doc("Board axis the air flows along.")
  direction: BoardAxis;
}

@discriminated(#{ envelope: "none", discriminatorPropertyName: "kind" })
union Convection {
  none: NoConvection,
  fixed: FixedConvection,
  natural: NaturalConvection,
  forced: ForcedConvection,
}

model FaceBoundary {
  convection: Convection;
  @doc("Grey-body emissivity of the face; absent means the outer slice's (materials.slices). A run with neither fails. 0 turns radiation off.")
  @minValue(0) @maxValue(1) emissivity?: float64;
}

@doc("""
  A screw, standoff or rivet through a part's hole. It touches the board in a
  ring from the edge of the hole to `contact_diameter_m`, on copper and on
  laminate alike; the hole need not be plated.
  """)
model HoleContact {
  @doc("The part the hole belongs to, a mounting hole's own reference for one. Its widest hole is meant, and any other as wide.")
  component: ComponentRefString;
  @doc("Diameter of what presses on the board: the screw's head, the washer or the standoff.")
  @minValueExclusive(0) contact_diameter_m: float64;
  @doc("The face it presses on; absent means both.")
  face?: "top" | "bottom";
}

@doc("Board area a mount covers; at least one member must be given. The covered area loses no heat to the air or by radiation.")
model ThermalRegion {
  pads?: PinRefString[];
  components?: ComponentRefString[];
  @minItems(1) holes?: HoleContact[];
  @minItems(3) polygon?: BoardPoint[];
  @doc("The board face the polygon, pads and components are held on. Absent: the bottom for a polygon; for pads and components, wherever they show on an outer face.")
  face?: "top" | "bottom";
}

@doc("A region held at a fixed temperature through a resistance (0 is an ideal contact).")
model ThermalMount {
  id: Slug;
  region: ThermalRegion;
  temperature_c: float64;
  @doc("Of the region as a whole, shared over its parts by their area.")
  @minValue(0) resistance_k_per_w: float64;
  @doc("Of the contact itself by area, in series with resistance_k_per_w: a gap pad's thickness over its conductivity. Absent: none.")
  @minValue(0) contact_k_m2_per_w?: float64;
}

@doc("A component case tied to a sink through a thermal resistance. A part whose model has no case is tied at its junction, and one without a model at the board under it.")
model ComponentSink {
  component: ComponentRefString;
  @minValueExclusive(0) resistance_k_per_w: float64;
  sink_c: float64;
}

@doc("How heat leaves the board (sim-adr-0013). A setup with no path for heat to leave is rejected.")
model ThermalEnvironment {
  medium: ThermalMedium;
  ambient_c: float64;
  @doc("Radiation sink temperature; absent means ambient_c.")
  surroundings_c?: float64;
  top: FaceBoundary;
  bottom: FaceBoundary;
  @doc("Board edges. Absent: as the top face, natural convection on the edges' own height. For edges that lose nothing, convection none and emissivity 0.")
  edges?: FaceBoundary;
  mounts?: ThermalMount[];
  attachments?: ComponentSink[];
}

// ----------------------------------------------------------------- pi-ac

@doc("pi-ac: a load the impedance check judges.")
model PiAcLoad {
  @doc("The load's id: its curves, findings and target name it.")
  id: Slug;
  @doc("The part (reference designator) whose pads on the rail and the reference are the port.")
  part: string;
  rail: Slug;
  @doc("Target to judge it against (a setup target id). Absent: the target the tree load of this id gives with its step and the rail's ripple limit; without those, curves only.")
  target?: Slug;
}

@doc("pi-ac settings. Every field has the default it names.")
model PiAcSettings {
  @doc("Sweep start, Hz. Default 1 kHz.")
  @minValueExclusive(0) f_min_hz?: float64;
  @doc("Sweep end, Hz. Default 2 GHz.")
  @minValueExclusive(0) f_max_hz?: float64;
  @doc("Log-spaced points; the check adds its own around the peaks between them. Default 210.")
  @minValue(2) points?: int32;
  @doc("Apply the parts' derating tables. Default true.")
  derate?: boolean;
  @doc("Board temperature for temperature derating, degrees C. Default 25.")
  board_temperature_c?: float64;
  @doc("Least prominence of a reported peak, dB. Default 3.")
  @minValue(0) peak_prominence_db?: float64;
  @doc("A part is redundant when removing it keeps the margin and costs less than this, dB. Default 0.5.")
  @minValue(0) redundant_db?: float64;
  @doc("Evaluate worst-case impedance margin over stated part tolerances. Off when absent or false.")
  tolerances?: boolean;
}

union PiNetworkBoard {
  @doc("The bare board: a port at every load, regulator, probe and two-pin site, no part fitted, for a receiver that fits its own. Only the parts that join two rails are in it.")
  "bare",
  @doc("The board with every modelled part fitted, seen from the loads and probes.")
  "fitted",
}

union PiNetworkParameter {
  "s",
  "z",
  "y",
}

@doc("""
  The rails' multi-port network, written as a Touchstone version 1 file for other
  simulators. Its points are the sweep's: there is none at DC.
  """)
model PiAcNetwork {
  @doc("Default bare. It takes a solve with more ports than the check's, which the droop and decoupling of this check then re-use.")
  board?: PiNetworkBoard;
  @doc("Default s. The file holds Z and Y normalised to the reference, as its version asks: Z / R and Y R.")
  parameter?: PiNetworkParameter;
  @doc("Reference impedance of every port, ohms. Default 50.")
  @minValueExclusive(0) reference_ohm?: float64;
  @doc("Write only the ports of these parts (reference designators); the ports left out stay open. Absent: every port. A file grows with the square of its ports.")
  @minItems(1) parts?: string[];
}

@doc("""
  pi-ac: the impedance check and plane noise of rails on ac-cell. The board is
  extracted once with a port at every load, the regulator and every two-pin
  footprint between the rails and the reference (populated or not); the
  setup's part models are attached to that extraction, so a change of parts
  re-uses it. Rails joined by a part with a model (a shunt, a 0 ohm resistor)
  are one supply: name them all, and the regulator that feeds the first.
  """)
model PiAcAnalysis {
  id: Slug;
  kind: "pi-ac";
  @minItems(1) rails: Slug[];
  @doc("Reference net. Default GND.")
  reference?: string;
  @minItems(1) loads: PiAcLoad[];
  @doc("The regulator's output part (reference designator), when it is modelled.")
  vrm?: string;
  @doc("The setup terminal the regulator's port stands at, for a regulator whose own pads are not on the rail (a switching regulator behind its output inductor): its positive pins on the rail, its reference pins on the reference. Absent: the part's own pads.")
  vrm_terminal?: Slug;
  @doc("Extra observed parts, for transfer impedance and mode shapes.")
  probes?: string[];
  @doc("Present: also write the rails' network as a Touchstone file.")
  network?: PiAcNetwork;
  settings?: PiAcSettings;
}

// ------------------------------------------------------------ decoupling

union DecouplingObjective {
  @doc("Meet every load's target at minimum cost, in priority order.")
  "min-cost",
  @doc("With at most `count` parts, the best worst margin.")
  "min-violation",
}

union ExistingParts {
  @doc("The fitted parts stay; parts are only added.")
  "fixed",
  "swappable",
  "removable",
}

union CostTerm {
  "count",
  "bom-lines",
  "area",
  "cost",
}

@doc("Present: search for a better set of capacitors.")
model DecouplingOptimiser {
  @doc("Default min-cost.")
  objective?: DecouplingObjective;
  @doc("Default removable.")
  existing?: ExistingParts;
  @doc("Library parts allowed. Absent: all of them.")
  @minItems(1) parts?: Slug[];
  @doc("Absent: no limit.")
  @minValue(0) max_count?: int32;
  @doc("Absent: no limit.")
  @minValue(1) max_bom_lines?: int32;
  @doc("min-cost: the cost order. Default count, then bom-lines.")
  @minItems(1) priority?: CostTerm[];
  @doc("min-violation: the part limit; required for it.")
  @minValue(0) count?: int32;
}

@doc("What to put on a site: a library part, a fitted part's designator to copy, or nothing.")
model SiteChange {
  @doc("The site's reference designator.")
  @minLength(1) site: string;
  @doc("A library part's id. Absent with no `like`: the site is emptied.")
  part?: Slug;
  @doc("A part on the board whose model is used.")
  like?: string;
}

@doc("Every field has the default it names.")
model DecouplingSettings {
  @doc("Margin to keep above the target, dB. Default 0.")
  @minValue(0) guard_db?: float64;
  @doc("A part is idle when removing it costs less than this, dB. Default 0.5.")
  @minValue(0) idle_db?: float64;
  @doc("Changes to propose, one at a time: those that take off most of a missed target, or, with every target met, parts that can go. Default 5.")
  @minValue(0) suggestions?: int32;
  @doc("Unpopulated two-pin footprints on the rail are candidate sites. Default true.")
  use_unpopulated?: boolean;
  @doc("What-if: evaluate the board with these changes first.")
  changes?: SiteChange[];
  optimiser?: DecouplingOptimiser;
}

@doc("Which capacitors matter, what to change, and the cheapest set that meets the targets, on the extraction of the impedance check it names.")
model DecouplingAnalysis {
  id: Slug;
  kind: "decoupling";
  @doc("The pi-ac analysis whose rails, loads, regulator, sweep and conditions it uses.")
  impedance: Slug;
  settings?: DecouplingSettings;
}

// --------------------------------------------------------- pdn-transient

@doc("Every field has the default it names.")
model PdnTransientSettings {
  @doc("RMS relative error allowed in the model fitted to the impedance. Default 1e-3, loosened to 1e-2 at most when the parts' models allow no better.")
  @minValueExclusive(0) fit_tolerance?: float64;
  @doc("Order limit of the fit. Default 60.")
  @minValue(1) max_order?: int32;
  @doc("Cap on output samples per waveform. Default 2000.")
  @minValue(2) max_points?: int32;
  @doc("End of the response. Absent: until the slowest pole has decayed.")
  @minValueExclusive(0) t_stop_s?: float64;
  @doc("Also find the worst load pattern within each load's step size and rise time. Default true.")
  worst_case?: boolean;
  @doc("Evaluate worst-case droop over stated part tolerances, combined with the worst load pattern. Off when absent or false.")
  tolerances?: boolean;
}

@doc("Droop at the loads of the impedance check it names, for the steps on the power tree.")
model PdnTransientAnalysis {
  id: Slug;
  kind: "pdn-transient";
  @doc("The pi-ac analysis whose rails, loads, regulator, parts and sweep it uses.")
  impedance: Slug;
  @doc("Setup stimuli to use instead of the loads' steps; a stimulus's port is then a load id of the impedance check.")
  @minItems(1) stimuli?: Slug[];
  settings?: PdnTransientSettings;
}

// --------------------------------------------------------------- thermal

model TwoResistorModel {
  kind: "two-resistor";
  @doc("Junction to case; the case faces the air with the part's body (PartFacts.body).")
  @minValueExclusive(0) theta_jc_k_per_w: float64;
  @doc("Junction to board, into the soldered pads by their area.")
  @minValueExclusive(0) theta_jb_k_per_w: float64;
  @doc("Heatsink between the case and the ambient air; absent means none. Refused in a vacuum, where a heatsink needs a held temperature: thermal_environment.attachments.")
  @minValueExclusive(0) theta_sa_k_per_w?: float64;
}

model PadGroupResistance {
  @minItems(1) pads: PinRefString[];
  @minValueExclusive(0) theta_k_per_w: float64;
}

model PadResolvedModel {
  kind: "pad-resolved";
  @minItems(1) groups: PadGroupResistance[];
  @doc("Junction to case, as in the two-resistor model. Absent: no case, and the board under the part faces the air.")
  @minValueExclusive(0) theta_jc_k_per_w?: float64;
}

@discriminated(#{ envelope: "none", discriminatorPropertyName: "kind" })
union CompactThermalModel {
  "two-resistor": TwoResistorModel,
  "pad-resolved": PadResolvedModel,
}

@doc("Fixed dissipation in a component. Without a compact model it enters uniformly over the part's pads.")
model HeatSource {
  component: ComponentRefString;
  @minValue(0) power_w: float64;
  compact_model?: CompactThermalModel;
}

model ThermalMeshSettings {
  @doc("Footprints span at least this many cells across their short side. Default 4.")
  @minValue(1) min_cells_across_footprint?: int32;
  @doc("Split a cell holding more than this share of total Joule power. Absent: the engine's, recorded in the realization.")
  @minValueExclusive(0) @maxValue(1) source_power_fraction?: float64;
  @doc("Split where the recovered temperature-gradient jump exceeds this. Absent: the engine's, recorded in the realization.")
  @minValueExclusive(0) gradient_tolerance_k?: float64;
  @doc("Copper-contrast refinement applies between these coverages. Default 0.1.")
  @minValue(0) @maxValue(1) coverage_low?: float64;
  @doc("Default 0.9.")
  @minValue(0) @maxValue(1) coverage_high?: float64;
  @doc("Neighbour coverage difference that triggers contrast refinement. Default 0.5.")
  @minValue(0) @maxValue(1) coverage_contrast?: float64;
}

model ThermalNonlinearSettings {
  @doc("Stop when max |dT| is below this. Default 0.05 K.")
  @minValueExclusive(0) tolerance_k?: float64;
  @doc("Boundary coefficient under-relaxation on sign change. Default 0.7.")
  @minValueExclusive(0) @maxValue(1) relaxation?: float64;
  @doc("First estimate above ambient. Default 20 K.")
  @minValue(0) initial_rise_k?: float64;
  @doc("Reaching it is a failed result. Default 50.")
  @minValue(1) max_iterations?: int32;
}

model ThermalOverTimeSettings {
  @doc("Largest error one time step may make, K. Absent: the engine's, recorded in the realization.")
  @minValueExclusive(0) tolerance_k?: float64;
}

union CouplingMode {
  "two-way",
  @doc("DC once, then thermal; resistivity is not updated.")
  "one-way",
}

@doc("How the DC solve and the temperatures are iterated.")
model CouplingSettings {
  @doc("Default two-way.")
  mode?: CouplingMode;
  @doc("Fragment temperature relaxation, halved on a non-monotone residual. Default 1.0.")
  @minValueExclusive(0) @maxValue(1) relaxation?: float64;
  @doc("Stop when load voltages change less than this share. Default 1e-4.")
  @minValueExclusive(0) voltage_tolerance?: float64;
  @doc("Reaching it is a failed result. Default 20.")
  @minValue(1) max_iterations?: int32;
}

@doc("Every field has the default it names.")
model ThermalSettings {
  linear_solver?: LinearSolverSettings;
  mesh?: ThermalMeshSettings;
  nonlinear?: ThermalNonlinearSettings;
  coupling?: CouplingSettings;
  over_time?: ThermalOverTimeSettings;
  engine_options?: Record<unknown>;
}

union ThermalStart {
  @doc("Everything at ambient_c: just switched on.")
  "ambient",
  @doc("The steady state of the setup as it stands.")
  "steady",
  @doc("The steady state of the phases' mean heat and surroundings: a cycle that has been running for long.")
  "average",
}

@doc("A load's current during a phase.")
model PhaseLoad {
  @doc("A load's id.")
  load: Slug;
  @minValue(0) current_a: float64;
}

@doc("A part's heat during a phase, in place of what the tree gives.")
model PhasePower {
  component: ComponentRefString;
  @minValue(0) power_w: float64;
}

@doc("What a mount or a part's heatsink is held at during a phase. Exactly one of mount and component is given.")
model PhaseHold {
  @doc("A thermal_environment.mounts id.")
  mount?: Slug;
  @doc("The part of a thermal_environment.attachments entry.")
  component?: ComponentRefString;
  temperature_c: float64;
}

@doc("A stretch of time with the same loads and surroundings. What it leaves out is as the setup has it.")
model ThermalPhase {
  id: Slug;
  @minValueExclusive(0) duration_s: float64;
  @doc("Copper loss, converter loss and the heat of the parts that draw these currents follow. A part whose heat is stated (part_facts.dissipation_w, heat_sources) keeps it unless part_power names it.")
  @minItems(1) loads?: PhaseLoad[];
  @minItems(1) part_power?: PhasePower[];
  ambient_c?: float64;
  @doc("Radiation sink temperature. Absent: thermal_environment.surroundings_c, else this phase's ambient_c.")
  surroundings_c?: float64;
  @minItems(1) held?: PhaseHold[];
}

@doc("Temperature through a sequence of phases, one after another: a warm-up, an overload, a duty cycle.")
model ThermalOverTime {
  @doc("Default ambient.")
  start?: ThermalStart;
  @minItems(1) phases: ThermalPhase[];
  @doc("Times the sequence is run. Default 1.")
  @minValue(1) repeat?: int32;
}

@doc("""
  Board and part temperatures in the setup's thermal environment. Heat comes
  from the tree: each part's dissipation (part_facts, else its loads and
  converters) and, with `dc`, the copper losses of that DC analysis.
  """)
model ThermalAnalysis {
  id: Slug;
  kind: "thermal";
  @doc("The dc-drop analysis whose copper loss heats the board; absent means no copper loss.")
  dc?: Slug;
  @doc("Used instead of the tree's heat, for the parts it names.")
  heat_sources?: HeatSource[];
  @doc("Beside the steady state of the setup as it stands, the temperatures through these phases.")
  over_time?: ThermalOverTime;
  settings?: ThermalSettings;
}

// ------------------------------------------------------- loop-inductance

model LoopRegion {
  @doc("Nets besides the loops' own whose copper is solved with them: a plane under a loop carries eddy currents that lower its inductance.")
  nets?: NetRefString[];
  @doc("How far beyond the loops' parts the copper is taken, metres. Default 5e-3.")
  @minValue(0) margin_m?: float64;
}

model LoopInductanceSettings {
  @doc("Dense assembly and LU up to this many branches. Default 6000.")
  @minValue(1) dense_max_branches?: int32;
}

model FrequencyList {
  kind: "list";
  @minItems(1) values_hz: float64[];
}

model FrequencyLogSweep {
  kind: "log";
  @minValueExclusive(0) f_min_hz: float64;
  @minValueExclusive(0) f_max_hz: float64;
  @minValue(1) points_per_decade: int32;
}

@discriminated(#{ envelope: "none", discriminatorPropertyName: "kind" })
union FrequencySet {
  list: FrequencyList,
  log: FrequencyLogSweep,
}

@doc("Inductance, resistance and current sharing of the converters' hot loops (06).")
model LoopInductanceAnalysis {
  id: Slug;
  kind: "loop-inductance";
  @doc("Tree converters whose hot loops are found from the board: input capacitors, switches and their return.")
  @minItems(1) converters: Slug[];
  region?: LoopRegion;
  @doc("Absent: 0, the switching frequency, 10x and 100x it when known; otherwise 0, 100 kHz, 1 MHz and 10 MHz.")
  frequencies?: FrequencySet;
  @minValueExclusive(0) switching_frequency_hz?: float64;
  settings?: LoopInductanceSettings;
}
