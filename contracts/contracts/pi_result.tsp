import "@typespec/json-schema";
import "./common.tsp";
import "./setup.tsp";
import "./pi_setup.tsp";
import "./result.tsp";

using TypeSpec.JsonSchema;

namespace Prism.Sim.Contracts.A0;

// Power-integrity result additions (sim-adr-0018).

// ------------------------------------------------------------- summaries

@doc("The stored extraction a pi-ac run used.")
model PiExtraction {
  @doc("Key of the extraction: the bundle, rails, ports, sweep and engine.")
  key: Sha256;
  @doc("Taken from the cache, not solved by this run.")
  cached: boolean;
  @minValue(0) ports: int32;
  unknowns?: int32;
  @doc("Seconds the field solve took (absent when cached).")
  seconds?: float64;
}

union PiVerdict {
  "pass",
  "fail",
  @doc("No target, or no judged point.")
  "unjudged",
}

@doc("A load's target as the power tree gives it: the rail's ripple limit over the step's amplitude, up to 0.35 over the rise time.")
model PiTreeTarget {
  @minValueExclusive(0) z_ohm: float64;
  @minValueExclusive(0) f_max_hz: float64;
}

model PiLoadSummary {
  id: Slug;
  part: string;
  rail: Slug;
  target?: Slug;
  @doc("Present when the load was judged against the power tree's target.")
  tree_target?: PiTreeTarget;
  worst_margin_db?: float64;
  worst_f_hz?: float64;
  @doc("A rail whose regulator has no model is judged from 100 kHz up, where the capacitors hold it. unjudged: no target there.")
  verdict: PiVerdict;
}

@doc("One load's worst margin with a part removed.")
model PiRemoval {
  load: Slug;
  worst_margin_db?: float64;
}

model PiPartSummary {
  part: string;
  @doc("Its port in the extraction.")
  site: string;
  @doc("Content id of the attached model; absent for an unmodelled site (left open).")
  model_id?: string;
  derates: boolean;
  if_removed: PiRemoval[];
}

model PiMode {
  @minValueExclusive(0) f_hz: float64;
  q?: float64;
  @doc("The observed port where it is strongest, and |Z| there.")
  port: string;
  z_ohm: float64;
  @doc("Observed ports within 3 dB of the strongest.")
  antinodes: string[];
}

model PiCoupling {
  a: string;
  b: string;
  z_ohm: float64;
  f_hz: float64;
}

union PiSeverity {
  "fail",
  "warn",
  "info",
}

@doc("A change the stored solve predicts exactly, and the margin it gives.")
model PiFix {
  kind: string;
  site: string;
  predicted_margin_db?: float64;
}

@doc("An annotation on a pi-ac result: about objects, at a frequency, with its evidence in the result's curves.")
model PiFinding {
  @doc("impedance or plane_noise.")
  check: string;
  @doc("over_target, anti_resonance, vrm_peak, redundant_part, above_validity, unmodelled_part, unmodelled_regulator, regulator_oscillates, sense_ignored, mode_at_load, coupling, tolerance_over_target, tolerance_coarse_grid, no_part_tolerance.")
  kind: string;
  severity: PiSeverity;
  load?: string;
  at_hz?: float64;
  band_hz?: float64[];
  value_ohm?: float64;
  limit_ohm?: float64;
  margin_db?: float64;
  objects: string[];
  fixes: PiFix[];
}

@doc("A resolved current drive applied to a plane-noise map.")
model PiFieldDrive {
  drive: string;
  port: string;
  @minValueExclusive(0) amplitude_a: float64;
  phase_deg: float64;
}

model PiFieldPort {
  port: string;
  @doc("Coherent (phased) port voltage, V.")
  v_re: float64;
  v_im: float64;
  @doc("Coherent (phased) port current, A.")
  i_re: float64;
  i_im: float64;
  @doc("Unknown-phase upper bound on |V| (sum of single-drive |V|), V.")
  v_bound_abs?: float64;
}

union PiFieldFrequencySource {
  "requested",
  "impedance_peak",
  "cavity_mode",
  "max_impedance",
}

@doc("""
  One frequency of a plane-noise map. `ports` and mesh-pack frames `v_abs` and
  `v_phase_deg` give the coherent (phased / in-phase) superposition; `v_bound_abs`
  and `max_v_bound_abs` give the unknown-phase upper bound (sum of single-drive
  magnitudes).
  """)
model PiFieldMap {
  @minValueExclusive(0) f_hz: float64;
  source: PiFieldFrequencySource;
  @doc("Peak coherent (phased) plane voltage magnitude across all rail slices, V.")
  max_v_abs: float64;
  @doc("Peak unknown-phase upper bound (sum of single-drive magnitudes) across all rail slices, V.")
  max_v_bound_abs: float64;
  @doc("Workspace-relative paths of the mesh-pack artifacts for this frequency.")
  artifacts: string[];
  ports: PiFieldPort[];
}

@doc("A field job's plane noise maps. Legacy single-frequency jobs read f_hz, drive and ports; multi-frequency or multi-drive jobs also populate drives and maps.")
model PiField {
  @minValueExclusive(0) f_hz: float64;
  drive: string;
  ports: PiFieldPort[];
  drives?: PiFieldDrive[];
  maps?: PiFieldMap[];
}

union PiPortRole {
  "load",
  "probe",
  "regulator",
  @doc("Where a regulator senses, when no other port stands there.")
  "sense",
  @doc("A two-pin footprint between the rail and the reference, fitted or not.")
  "site",
}

@doc("A port of a written network: from the part's pads on the rail to its pads on the reference.")
model PiNetworkPort {
  @doc("Its name in the file.")
  name: string;
  @doc("Reference designator.")
  part: string;
  rail: Slug;
  role: PiPortRole;
}

@doc("The Touchstone file a pi-ac analysis was asked for.")
model PiNetworkFile {
  @doc("The artifact's path.")
  path: string;
  board: PiNetworkBoard;
  parameter: PiNetworkParameter;
  reference_ohm: float64;
  @doc("Frequency points, rising.")
  @minValue(1) points: int32;
  @doc("In the file's order.")
  @minItems(1) ports: PiNetworkPort[];
  @doc("The largest singular value of S over the sweep, as solved: above 1 the network is not passive.")
  largest_gain: float64;
  largest_gain_hz: float64;
  @doc("The largest |S_ij - S_ji| over the sweep, as solved: 0 for a reciprocal network.")
  asymmetry: float64;
}

@doc("A part parameter held at one end of its tolerance in a worst-case corner.")
model ToleranceCornerParam {
  @doc("Part reference designator or converter id.")
  part: string;
  @doc("Parameter name: capacitance, esr, esl, resistance, inductance, impedance, output_inductance or control_bandwidth.")
  parameter: string;
  @doc("Which end of the tolerance: low or high.")
  end: "low" | "high";
  @doc("Deviation applied, percent (e.g. -20 or 10).")
  pct: float64;
}

@doc("One part's share in the worst-case loss.")
model ToleranceDriver {
  part: string;
  @doc("How much the worst margin (or peak swing when unjudged) improves when this part alone returns to nominal.")
  margin_impact: float64;
  @doc("Unit of margin_impact: dB, ohm or V.")
  unit: string;
}

@doc("Worst-case impedance over part tolerances for one load.")
model PiLoadTolerance {
  load: Slug;
  nominal_margin_db?: float64;
  worst_margin_db?: float64;
  worst_f_hz?: float64;
  worst_z_ohm: float64;
  verdict: PiVerdict;
  @doc("Parts that moved the worst margin most, largest impact first.")
  drivers: ToleranceDriver[];
  @doc("The corner that produced the worst margin.")
  corner: ToleranceCornerParam[];
}

@doc("Worst-case impedance summary over stated part tolerances.")
model PiToleranceSummary {
  loads: PiLoadTolerance[];
  @doc("Modelled parts on the rails that had no stated tolerance and stayed nominal.")
  unvaried_parts: string[];
  @doc("Corner evaluations the search performed.")
  @minValue(0) evaluations: int32;
}

@doc("""
  pi-ac result. Curves are series fields: z-<load> (with parts), z-<load>-bare,
  z-<load>-nominal (parts without derating, when any part derates),
  z-<load>-worst (worst-case tolerance corner, when settings.tolerances is true)
  and zt-<a>-<b> (transfer between observed ports).
  """)
model PiAcSummary {
  kind: "pi-ac";
  band: FrequencyBand;
  validity_limit_hz: float64;
  extraction: PiExtraction;
  loads: PiLoadSummary[];
  parts: PiPartSummary[];
  modes: PiMode[];
  couplings: PiCoupling[];
  findings: PiFinding[];
  field?: PiField;
  @doc("Present when the analysis asks for its network.")
  network?: PiNetworkFile;
  @doc("Present when settings.tolerances is true.")
  tolerances?: PiToleranceSummary;
}

@doc("A change and the outcome predicted for it, exact when the stored solve covers it, else a first-order estimate.")
model Fix {
  @doc("For example add-capacitor, remove-capacitor, swap-capacitor, widen, add-via.")
  @minLength(1) kind: string;
  objects: string[];
  @doc("What to do, in one plain sentence.")
  @minLength(1) text: string;
  @doc("The finding's value after it.")
  value?: float64;
  estimate: boolean;
}

@doc("One answer to a check: what, where, how far from its limit, and what would help. Values are in SI units of the check's quantity.")
model Finding {
  @doc("dc, impedance, decoupling, droop, thermal or loop.")
  @minLength(1) check: string;
  @doc("Stable code, e.g. load-under-voltage, via-over-current, droop-over-limit, part-too-hot, idle-capacitor.")
  @minLength(1) kind: string;
  severity: PiSeverity;
  @minLength(1) text: string;
  rail?: Slug;
  load?: Slug;
  @doc("The loop a loop finding is about, as the summary's converters name it; the converter's id when its loop was not found.")
  loop?: Slug;
  value?: float64;
  limit?: float64;
  @doc("Unit symbol of value and limit.")
  unit?: string;
  @doc("Distance to the limit as a share of the limit, percent; negative is a violation.")
  margin_pct?: float64;
  at_hz?: float64;
  at_s?: float64;
  at?: FieldPoint;
  @doc("References the finding is about: board_id:refdes, board_id:refdes.pad or board_id:net.")
  objects: string[];
  fixes: Fix[];
  @doc("Keys of provenance entries marked assumed that this answer rests on.")
  assumptions?: string[];
}

model PortInductance {
  port: Slug;
  inductance_h: float64;
}

@doc("Leave-one-out metrics of one placed or proposed capacitor.")
model CapacitorSummary {
  component: ComponentRefString;
  @doc("Site port id in the extraction.")
  site?: string;
  @doc("Increase of the worst mask violation if removed.")
  effectiveness_db: float64;
  @doc("Increase of the mask-violation area if removed.")
  violation_area_db_decade: float64;
  @doc("Removing it changes nothing.")
  idle: boolean;
  mounted_inductance_h?: float64;
  loop_inductance?: PortInductance[];
  band_of_action?: FrequencyBand;
  derated_capacitance_f?: float64;
  @doc("Findings such as no-bias-derating or synthetic-site.")
  flags?: string[];
}

@doc("How well a set of capacitors meets the targets.")
model DecouplingScore {
  worst_margin_db?: float64;
  @doc("The load with the worst margin.")
  worst_load?: Slug;
  worst_f_hz?: float64;
  @doc("Excess over the targets integrated over decades of frequency.")
  violation_db_decades: float64;
  met: boolean;
  @minValue(0) count: int32;
  @minValue(0) bom_lines: int32;
  cost?: float64;
  area_mm2?: float64;
}

@doc("A change and the board's score after it.")
model DecouplingStep {
  @doc("One site, or two when a part moves from one to the other.")
  @minItems(1) changes: SiteChange[];
  score: DecouplingScore;
}

model ParetoPoint {
  changes: SiteChange[];
  score: DecouplingScore;
}

model OptimisationSummary {
  objective: DecouplingObjective;
  @doc("Every target is met with the guard margin.")
  met: boolean;
  steps: DecouplingStep[];
  @doc("The whole proposal, as changes from the evaluated board.")
  changes: SiteChange[];
  score: DecouplingScore;
  @doc("Sets no other visited set beats on both cost and margin.")
  front: ParetoPoint[];
}

@doc("""
  decoupling result. Curves are series fields: z-<load> as evaluated,
  z-<load>-proposed with the optimiser's set.
  """)
model DecouplingSummary {
  kind: "decoupling";
  band: FrequencyBand;
  extraction: PiExtraction;
  loads: PiLoadSummary[];
  @doc("The board as fitted, or with the settings' changes.")
  score: DecouplingScore;
  capacitors: CapacitorSummary[];
  suggestions: DecouplingStep[];
  optimisation?: OptimisationSummary;
  findings: Finding[];
}

@doc("The rail's extremes at one load. Voltages include the DC voltage used.")
model DroopExtreme {
  min_v: float64;
  max_v: float64;
  @doc("Largest dip below and rise above the voltage before the step.")
  droop_v: float64;
  overshoot_v: float64;
  t_min_s?: float64;
  t_max_s?: float64;
  @doc("Smallest distance to the limits; negative is a violation.")
  margin_v?: float64;
  @doc("How long a converter of the rail ran its inductor's current up or down as fast as its input and output voltage let it, and still fell behind its control loop. 0 when it kept up; absent on a rail without such a model.")
  @minValue(0) converter_limited_s?: float64;
}

@doc("Approximate share of one conjugate pole pair in the integral of |h|.")
model ResonanceContribution {
  frequency_hz: float64;
  q: float64;
  share: float64;
}

model DroopLoadSummary {
  id: Slug;
  part: string;
  rail: Slug;
  @doc("The voltage before the step: the DC drop's, when a DC result was given, else nominal.")
  start_v: float64;
  @doc("Every load steps together, as the tree gives them.")
  step?: DroopExtreme;
  @doc("Every load falls back together after its step has settled, as fast as it rose. Counted from the voltage before the step too. Absent for named stimuli.")
  release?: DroopExtreme;
  worst_case?: DroopExtreme;
  verdict: PiVerdict;
  contributions: ResonanceContribution[];
}

model CapacitorRipple {
  component: ComponentRefString;
  rms_current_a: float64;
  dissipation_w?: float64;
  limit_a?: float64;
  verdict: PiVerdict;
}

model DroopFit {
  @minValue(0) order: int32;
  @doc("Highest frequency the model covers: one over the loads' fastest edge, above which they draw next to nothing from the board, or the extraction's validity limit when that is lower.")
  @minValueExclusive(0) f_max_hz: float64;
  rms_relative_error: float64;
  passive: boolean;
  @doc("What was assumed below the first solved frequency.")
  @minLength(1) low_frequency: string;
}

@doc("""
  A switching step-down converter that holds a rail in this answer, as an
  averaged model: no ripple, light-load mode, switched-off phases or current
  limit.
  """)
model DroopConverter {
  @doc("The converter in the power tree.")
  converter: Slug;
  component: ComponentRefString;
  rail: Slug;
  @doc("What its control loop is laid out to cross over at.")
  @minValueExclusive(0) bandwidth_hz: float64;
  @doc("The power tree gives no control_bandwidth_hz: a tenth of its switching frequency.")
  bandwidth_assumed: boolean;
  @doc("Where the loop crosses over on this board, sensing where it does.")
  crossover_hz?: float64;
  @doc("The phase left there before it would oscillate.")
  phase_margin_deg?: float64;
}

@doc("Worst-case droop over part tolerances (combined with the worst load pattern) for one load.")
model DroopLoadTolerance {
  load: Slug;
  nominal_margin_v?: float64;
  worst_case: DroopExtreme;
  verdict: PiVerdict;
  @doc("Parts that moved the worst margin (or peak swing when unjudged) most, largest impact first.")
  drivers: ToleranceDriver[];
  @doc("The corner that produced the worst droop.")
  corner: ToleranceCornerParam[];
}

@doc("Worst-case droop summary over stated part tolerances.")
model DroopToleranceSummary {
  loads: DroopLoadTolerance[];
  @doc("Modelled parts on the rails that had no stated tolerance and stayed nominal.")
  unvaried_parts: string[];
  @doc("Corner evaluations the search performed.")
  @minValue(0) evaluations: int32;
  @doc("Evaluated tolerance corners whose rational fit failed and were skipped; omitted when zero.")
  @minValue(1) unfitted_corners?: int32;
}

@doc("""
  pdn-transient result. Waveforms are series fields: v-<load> and i-<load> for
  the step, with -release after them for the loads falling back and -worst for
  the worst case. l-<load> with the same endings is the current of the output
  inductors that feed the load's rail, without their ripple and without loads
  that do not step.
  """)
model PdnTransientSummary {
  kind: "pdn-transient";
  extraction: PiExtraction;
  loads: DroopLoadSummary[];
  converters: DroopConverter[];
  capacitors: CapacitorRipple[];
  fit: DroopFit;
  findings: Finding[];
  @doc("Present when settings.tolerances is true.")
  tolerances?: DroopToleranceSummary;
}

model EnergyBalance {
  sources_w: float64;
  losses_w: float64;
  @doc("The share of losses_w the air takes, W.")
  convection_w: float64;
  @doc("The share that leaves by radiation, W.")
  radiation_w: float64;
  @doc("The share that leaves through mounts and heatsinks, W.")
  conduction_w: float64;
  @doc("|sources - losses| / sources; must be below 1e-6.")
  relative_error: float64;
}

union ComponentThermalModelUsed {
  "uniform",
  "two-resistor",
  "pad-resolved",
}

@doc("Which rule gave a part's heat (sim-adr-0023).")
union HeatOrigin {
  @doc("The analysis's heat_sources.")
  "override",
  @doc("part_facts.dissipation_w.")
  "dissipation",
  @doc("Its loads: rail voltage times current.")
  "loads",
  @doc("Its converters' loss.")
  "converter",
}

model ComponentTemperature {
  component: ComponentRefString;
  `model`: ComponentThermalModelUsed;
  @doc("Only for components with a case node.")
  case_c?: float64;
  @doc("Only for components with a junction node.")
  junction_c?: float64;
  @doc("Highest board temperature under the part.")
  board_c?: float64;
  @doc("Absent: the setup does not say how much heat it gives off, and it was solved with none.")
  power_w?: float64;
  heat_from?: HeatOrigin;
  @doc("Smallest distance to the part's limits; negative is a violation. A part without a thermal model is measured at the board under it.")
  margin_k?: float64;
  @doc("unjudged: no limit, or a fact is missing (its heat, or the thermal model of a part that gives off heat) and the temperature known without it is within the limit.")
  verdict?: PiVerdict;
}

model NetTemperature {
  net: string;
  max_temperature_c: float64;
}

union BoardFace {
  "top",
  "bottom",
  "edges",
}

@doc("Realised mean boundary coefficients on one face.")
model FaceCoefficients {
  face: BoardFace;
  convection_w_per_m2k: float64;
  radiation_w_per_m2k: float64;
}

@doc("How much one part's heat warms another place.")
model PartInfluence {
  component: ComponentRefString;
  @doc("Rise per watt in this part.")
  k_per_w: float64;
  @doc("Rise by the heat this part gives off now; 0 where that is unknown.")
  rise_k: float64;
}

@doc("What is behind one part's rise above ambient, at its junction, else at the hottest place of the board under it. It holds for the settled board's cooling: with much more or less heat the air cools differently.")
model PartHeating {
  component: ComponentRefString;
  rise_k: float64;
  @doc("Every part of components, itself too.")
  by: PartInfluence[];
  @doc("Rise by the copper loss of the coupled DC analysis; 0 without one.")
  copper_loss_k: float64;
  @doc("The rest: mounts, heatsinks and surroundings that are not at ambient.")
  held_k: float64;
}

@doc("Heat that leaves through one mount or heatsink. Exactly one of mount and component is given.")
model SinkHeat {
  @doc("thermal_environment.mounts id.")
  mount?: Slug;
  @doc("The part a heatsink sits on.")
  component?: ComponentRefString;
  @doc("What it is held at.")
  temperature_c: float64;
  @doc("Out of the board; negative where it heats the board.")
  heat_w: float64;
  @doc("Highest temperature it touches.")
  contact_max_c: float64;
}

@doc("The DC solve of a coupled run.")
model ThermalCoupling {
  @minValue(1) iterations: int32;
  converged: boolean;
  dc: DcDropSummary;
}

@doc("The board's highest temperature over time.")
model BoardPeak {
  max_temperature_c: float64;
  @doc("When it is reached, from the start.")
  at_s: float64;
  @doc("Below limits.board_c; absent without that limit.")
  margin_k?: float64;
  verdict?: PiVerdict;
  @doc("When it first passes the limit; absent when it does not.")
  over_limit_from_s?: float64;
}

@doc("A part's highest temperatures over time, against the same limits as the steady ones.")
model ComponentPeak {
  component: ComponentRefString;
  @doc("Only for components with a case node.")
  case_c?: float64;
  @doc("Only for components with a junction node.")
  junction_c?: float64;
  @doc("Highest board temperature under the part.")
  board_c: float64;
  @doc("When the hottest of these is reached, from the start.")
  at_s: float64;
  margin_k?: float64;
  verdict?: PiVerdict;
  @doc("When it first passes a limit; absent when it does not.")
  over_limit_from_s?: float64;
}

@doc("One phase as it was run, the last time when the sequence repeats.")
model PhaseResult {
  phase: Slug;
  start_s: float64;
  end_s: float64;
  @doc("Heat given off at its end by the parts and the copper, W.")
  heat_w: float64;
  @doc("The board's highest temperature at its end.")
  board_c: float64;
}

@doc("The answer to over_time.")
model ThermalOverTimeSummary {
  start: ThermalStart;
  duration_s: float64;
  board: BoardPeak;
  components: ComponentPeak[];
  phases: PhaseResult[];
  @doc("Largest change of a reported temperature from the end of the last cycle but one to the end of the last; absent unless the sequence repeats.")
  cycle_drift_k?: float64;
}

model ThermalSummary {
  kind: "thermal";
  ambient_c: float64;
  @doc("Highest temperature of the board itself; junctions and cases are in components.")
  max_temperature_c: float64;
  @doc("max_temperature_c below limits.board_c; absent without that limit.")
  margin_k?: float64;
  @doc("The board against limits.board_c.")
  verdict?: PiVerdict;
  energy_balance: EnergyBalance;
  components: ComponentTemperature[];
  @doc("Who heats whom: one entry for each of components.")
  heating: PartHeating[];
  nets?: NetTemperature[];
  faces: FaceCoefficients[];
  @doc("Every mount and heatsink; absent without any.")
  sinks?: SinkHeat[];
  coupling?: ThermalCoupling;
  @doc("Absent without over_time in the analysis.")
  over_time?: ThermalOverTimeSummary;
  findings?: Finding[];
}

model LoopSummary {
  loop: Slug;
  dc_resistance_ohm: float64;
  low_frequency_inductance_h: float64;
  high_frequency_inductance_h: float64;
}

union LoopTopology {
  @doc("The loop is on the input: input capacitors and both switches.")
  "buck",
  @doc("The loop is on the output: output capacitors and both switches.")
  "boost",
}

union LoopPartRole {
  "high-side",
  "low-side",
  @doc("Both switches in one package.")
  "switch-pair",
  @doc("On the switch node, outside the loop.")
  "inductor",
}

@doc("A part of a loop other than its capacitors, with its share of the loop current at the frequency of the current field.")
model LoopPart {
  component: ComponentRefString;
  role: LoopPartRole;
  @doc("Percent of the loop current, for switches in parallel.")
  share_pct?: float64;
}

@doc("The copper of a loop at one frequency, with every part standing as a flat short between its pads. What a part's own body adds to that is not in it.")
model LoopImpedance {
  @minValue(0) f_hz: float64;
  resistance_ohm: float64;
  inductance_h: float64;
}

@doc("One capacitor's part of the loop current at one frequency. Shares can exceed 100 when capacitors resonate against each other.")
model LoopShare {
  @minValue(0) f_hz: float64;
  @minValue(0) percent: float64;
  @doc("Phase against the loop current.")
  phase_deg: float64;
}

model LoopCapacitor {
  component: ComponentRefString;
  @doc("Shortest distance between its pads and the switches' in the plane of the board (m). It is 0 for a part on the other side, under the switches.")
  @minValue(0) distance_m: float64;
  @doc("The copper loop through this capacitor alone, at the highest frequency solved.")
  inductance_h: float64;
  resistance_ohm: float64;
  @doc("The loop's inductance without this capacitor, at the same frequency; absent for the only one.")
  if_removed_h?: float64;
  @doc("The setup has an impedance model of the part.")
  modelled: boolean;
  shares: LoopShare[];
}

@doc("The commutation loop of one phase of a switching converter: the capacitors, the switches and the copper between them.")
model ConverterLoop {
  @doc("The converter's id, with -2, -3 and so on for its further phases.")
  loop: Slug;
  converter: Slug;
  topology: LoopTopology;
  @doc("The rail the switch node is chopped from: the input of a buck, the output of a boost.")
  hot_net: NetRefString;
  switch_net: NetRefString;
  return_net: NetRefString;
  parts: LoopPart[];
  @doc("By inductance through each alone, lowest first.")
  capacitors: LoopCapacitor[];
  @doc("The shares include the capacitors' own impedance. Only when every one of them has a model; otherwise the copper alone divides the current.")
  shares_with_parts: boolean;
  impedance: LoopImpedance[];
  @doc("The power tree's limit for the loop's inductance; absent when it gives none.")
  @minValueExclusive(0) limit_h?: float64;
  @doc("The inductance at the highest frequency solved against the limit; unjudged without one.")
  verdict?: PiVerdict;
  @doc("Copper of the switch node over all layers (m2).")
  switch_node_area_m2?: float64;
  @doc("Cell size at the switches and nearest capacitors (m).")
  @minValueExclusive(0) cell_m: float64;
  @minValue(0) branches: int32;
  @doc("Slices with copper of the loop's nets left out to stay within the branch budget; those nearest the parts are kept.")
  left_out_slices?: string[];
  @doc("Capacitors on the same nets too far from the switches to be part of the loop.")
  left_out_capacitors?: ComponentRefString[];
  @doc("Paths of this loop's quantity packs: the current density at field_f_hz for one ampere of loop current, and its X and Y components in phase with that current.")
  field_paths?: string[];
  field_f_hz?: float64;
}

model LoopInductanceSummary {
  kind: "loop-inductance";
  loops: LoopSummary[];
  @doc("The converters' loops, in more detail than their entries in loops.")
  converters?: ConverterLoop[];
  findings?: Finding[];
}

// --------------------------------------------------------- realizations

@doc("Settings used, with every default the engine filled in (sim-adr-0016).")
model PiAcRealization {
  kind: "pi-ac";
  settings: PiAcSettings;
  defaults: RealizedDefault[];
}

model DecouplingRealization {
  kind: "decoupling";
  settings: DecouplingSettings;
  defaults: RealizedDefault[];
}

model PdnTransientRealization {
  kind: "pdn-transient";
  settings: PdnTransientSettings;
  defaults: RealizedDefault[];
}

union ThermalRowKind {
  "conductor",
  "dielectric",
  "solder-mask",
}

@doc("One stack slice of the thermal model and the properties it was solved with.")
model ThermalSliceRealization {
  @minLength(1) slice_key: string;
  kind: ThermalRowKind;
  thickness_m: float64;
  @doc("Equal sub-rows the slice was split into.")
  @minValue(1) rows: int32;
  @doc("Copper's on a conductor slice.")
  conductivity_w_per_mk: float64;
  conductivity_z_w_per_mk: float64;
  volumetric_heat_capacity_j_per_m3k: float64;
  @doc("Where the conductivity came from.")
  source: RealizedSource;
}

@doc("One mesh of the refinement and the highest temperature solved on it.")
model ThermalMeshPass {
  @minValue(1) cells: int32;
  max_temperature_c: float64;
}

model ThermalMeshRealization {
  @doc("Cells across the board, each a column of `rows` nodes.")
  @minValue(1) cells: int32;
  @minValue(1) rows: int32;
  @doc("Edge of an unsplit cell.")
  pitch_m: float64;
  smallest_cell_m: float64;
  passes: ThermalMeshPass[];
  @doc("The last refinement moved the board's and every part's temperature rise by less than the engine's tolerance.")
  converged: boolean;
}

model ThermalOverTimeRealization {
  steps: int32;
  @doc("Steps taken again, shorter, for their error.")
  rejected: int32;
  factorizations: int32;
}

model ThermalRealization {
  kind: "thermal";
  settings: ThermalSettings;
  defaults: RealizedDefault[];
  slices: ThermalSliceRealization[];
  mesh: ThermalMeshRealization;
  over_time?: ThermalOverTimeRealization;
}

model LoopInductanceRealization {
  kind: "loop-inductance";
  settings: LoopInductanceSettings;
  defaults: RealizedDefault[];
}

// ---------------------------------------------------------------- fields

union AxisName {
  "frequency",
  "time",
}

@doc("A named axis of a field: the values a field is given at (sim-adr-0018).")
model Axis {
  name: AxisName;
  @doc("Unit symbol, e.g. Hz or s.")
  @minLength(1) unit: string;
  @minItems(1) values: float64[];
}

model RealSeriesValues {
  type: "real";
  values: float64[];
}

model ComplexSeriesValues {
  type: "complex";
  re: float64[];
  im: float64[];
}

@discriminated(#{ envelope: "none", discriminatorPropertyName: "type" })
union SeriesValues {
  real: RealSeriesValues,
  complex: ComplexSeriesValues,
}

@doc("""
  Arrays over named axes, no geometry: Z(f), v(t). Values are row-major over axes (the last axis varies fastest);
  their count is the product of the axis lengths.
  """)
model SeriesField {
  discretization: "series";
  id: Slug;
  quantity: Quantity;
  @minItems(1) axes: Axis[];
  @doc("Entities the series belongs to, e.g. the port ids of a matrix entry (row then column), or a component.")
  refs?: string[];
  values: SeriesValues;
}

union PointRole {
  "hot-spot",
  "suggested-site",
  @doc("The points in order are a route, e.g. the path of a loop's current.")
  "path",
}

model FieldPoint {
  @doc("Board frame, metres.")
  x_m: float64;
  y_m: float64;
  slice_key?: string;
  value?: float64;
  @doc("Position on the field's axis.")
  axis_value?: float64;
  @doc("Entities at the point, e.g. a component or port id.")
  refs?: string[];
}

@doc("Values at positions: hot spots, suggested sites, a route.")
model PointsField {
  discretization: "points";
  id: Slug;
  quantity: Quantity;
  role: PointRole;
  @doc("Name of the axis axis_value is on.")
  axis?: AxisName;
  points: FieldPoint[];
}

@discriminated(#{ envelope: "none", discriminatorPropertyName: "discretization" })
union ResultField {
  series: SeriesField,
  points: PointsField,
}


