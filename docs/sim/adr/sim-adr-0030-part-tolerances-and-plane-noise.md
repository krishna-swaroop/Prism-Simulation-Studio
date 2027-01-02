+++
type = "adr"
id = "sim-adr-0030"
domain = "sim"
status = "accepted"
title = "Worst-Case Part Tolerances And Multi-Drive Plane Noise Maps"
created = "2027-01-02"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0016", "sim-adr-0023", "sim-adr-0024"]
+++

# Worst-Case Part Tolerances Over One Board Extraction

Capacitors and regulators ship with manufacturing tolerances (for example
±10 % or ±20 % capacitance, asymmetric ESR, inductor tolerance, and control-loop
gain spread). Setting every part low or every part high does not find the worst
resonance: an anti-resonance peak between a regulator or bulk capacitor and a
smaller decoupling capacitor peaks when inductance is high, capacitance is low,
and ESR is low, while two nominally identical capacitors split apart into a new
anti-resonance when one moves low and the other moves high.

## Setup And Defaults

- Tolerances are facts on the power tree (sim-adr-0023):
  `DeviceModelSnapshot.tolerance` (`capacitance`, `esr`, `esl`, `resistance`,
  `inductance`, `impedance`) and `Converter.tolerance` (`output_inductance`,
  `control_bandwidth`), each a percent range `{ low_pct, high_pct }` with
  `low_pct ∈ (−100, 0]` and `high_pct ≥ 0`.
- An analysis asks for tolerance evaluation explicitly with
  `settings.tolerances: true` (off when absent, leaving existing runs
  unchanged).
- Only tolerances stated in the setup are varied. The engine never invents a
  default tolerance; every modelled part on the rails with no stated tolerance
  stays nominal and is listed in `tolerances.unvaried_parts` and an
  informational finding.

## Algebraic Reuse

- Both `pi-ac` (when `settings.tolerances` is true) and `pdn-transient` reuse
  the single bare-board every-site extraction (`pi_network::solve`,
  sim-adr-0024) and attach every part corner by dense algebra (`pdn::impedance::attach`).
  No second board solve is performed.
- For `pi-ac`, the smooth bare extraction is densified via `Extraction::finer`
  (1 % frequency step) so narrow shifted resonances do not slip between log
  sweep samples.
- Single-part parameter flips and per-part attribution use the exact rank-1
  Woodbury update on `Attached` (`Z''_kk = Z'_kk + ΔZ u_kj x_jk / (1 + ΔZ W_jj)`),
  derived directly from `W' = (W⁻¹ + ΔZ e_j e_jᵀ)⁻¹` in `O(F)` time per flip.

## Search Method

### Impedance (`pi-ac`)

For each load, the objective maximizes `-margin_db` over the judged band (or
`|Z|` when unjudged):

1. **Seed corners**: evaluate all-low, all-high, worst-Q (C/ESR/bandwidth low,
   ESL/R/L/Z high), worst-R (C/bandwidth low, ESR/ESL/R/L/Z high), and up to
   10 frequency-seeded corners built at the nominal worst frequency and
   prominent peaks by setting each parameter to whichever end raises `|Z(f)|`
   via the exact rank-1 update.
2. **Multi-start refinement**: take the 4 worst seeds. For each, perform one
   iterated frequency-seeded step at the start's shifted peak, followed by
   steepest single-parameter coordinate ascent using exact rank-1 updates.
3. **Pair escape (2-opt)**: after multi-start coordinate ascent, test
   simultaneous 2-parameter flips among the 8 most sensitive parameters on the
   best corner (up to 2 rounds), catching symmetric resonance-splitting pairs
   (such as two identical capacitors moving in opposite directions).
4. **Drivers**: at the winning corner, return each toleranced part alone to
   nominal via the exact rank-1 update and rank parts by the recovered margin.

### Droop (`pdn-transient`)

Every evaluated tolerance corner runs the full existing droop pipeline
(`Fit::new`, `step`, `release`, `pdn::transient::worst` worst load pattern, and
converter inductor slew limits):

1. **Stage 1 (frequency-domain surrogates)**: on the bare extraction (without
   vector fitting), generate candidate corners from global physics corners,
   edge-weighted peak impedance `max_f |Z(f) E(f)|`, edge-weighted `L₂`
   impedance energy, and low-frequency/DC impedance, plus both ends of
   `output_inductance` (which governs inductor slew limits rather than small-signal `Z`).
2. **Stage 2 (exact transient evaluation & refinement)**: evaluate all Stage-1
   candidates through the full transient fit and `worst.rs` (cached across
   loads), run direct transient single-parameter refinement over the top 3
   most sensitive parameters (up to 2 steps), and attribute driver impact by
   returning each top part (up to 5) to nominal in the full transient model.

## What The Search Can Miss And What Is Unproven

- **Interior optima**: the search inspects tolerance endpoints `{low, high}`.
  A parameter at an interior value can be strictly worse than either endpoint
  when shifting a resonance slightly aligns it with a bare-board cavity mode or
  moves a peak across a steep step in a mask target.
- **Higher-order coupled escapes**: if escaping a local optimum requires
  flipping 3 or more parameters simultaneously from every seed corner, 2-opt
  can miss the global corner on large networks.
- **Droop surrogate gap**: Stage 1 ranks candidates by linear frequency-domain
  surrogates; nonlinear converter slew-limiting interactions across many
  coupled parts could have a worst corner outside the Stage-1 candidates and
  the top-3 Stage-2 refinement neighborhood.
- **Unproven**: tolerance predictions have been checked against closed forms
  and exhaustive `2^N` corner searches on small networks, and timed on public
  boards with example tolerances, not yet against Monte Carlo bench
  measurements of hardware builds.

## Plane Noise Maps Over Frequency

A `pi-ac` field job (`SimJob.field`) can excite several switching chips at once
(`drives`, each with amplitude and phase) across multiple frequencies
(`frequencies_hz`, or defaults chosen automatically):

- **Single board build, one factor per frequency**: `ac_cell::api::field_maps`
  builds the board model once and reuses the nodal `LDLᵀ` factorization across
  all drives at each frequency (`x_m = A⁻¹ B I_m`).
- **Coherent (phased) vs unknown-phase bound**:
  - `v_abs` and `v_phase_deg` (and port `v_re`, `v_im`) report the exact linear
    superposition `V(k, l) = Σ_m V_m(k, l)` for the given amplitudes and phases
    (the in-phase answer when phases are 0°).
  - `v_bound_abs` (and `max_v_bound_abs`, port `v_bound_abs`) reports the
    phase-independent upper bound `Σ_m |V_m(k, l)|` by the triangle inequality,
    achievable at any point where the chips' switching phases happen to align
    constructively.
- **Default frequencies**: when `f_hz` and `frequencies_hz` are omitted, up to
  5 frequencies are chosen from the check's loaded impedance peaks (`peaks.rs`,
  up to 3) and bare-board cavity modes (`modes.rs`, filling remaining slots),
  merged within 2 % and recorded in `realization.defaults`. Flat rails with no
  prominent peaks or modes fall back to the frequency of maximum `|Z|`.
- **Unproven**: plane noise maps have been verified for linear superposition,
  triangle-inequality bounds, and port-voltage consistency (`bᵀ x = (Z I)_nodal`)
  on `ac-cell` models, not yet against near-field probe scans of hardware boards.
