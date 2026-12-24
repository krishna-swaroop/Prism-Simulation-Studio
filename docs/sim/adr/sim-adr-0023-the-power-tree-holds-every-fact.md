+++
type = "adr"
id = "sim-adr-0023"
domain = "sim"
status = "accepted"
title = "The Power Tree Holds Every Fact; Analyses Only Ask"
created = "2026-12-23"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0011", "sim-adr-0012", "sim-adr-0013", "sim-adr-0016", "sim-adr-0017"]
+++

# The Power Tree Holds Every Fact; Analyses Only Ask

A board's power tree is defined once, by the user or by a setup agent. Every
power-integrity question is then answered from it. This changes what a setup
holds and what an analysis may ask for.

- The shared part of a setup is the power tree. Next to rails, sources,
  loads and converters it holds what the other questions need: a rail's
  limits, a load's current step, a converter's switching frequency, each
  part's heat, ratings and thermal model, the capacitors that may be used,
  board-wide limits, and how heat leaves the board.
- An analysis names what to ask and how hard to try. It never holds a fact
  about the board. `heat_sources`, `stimuli`, `targets` and `loops` remain
  as explicit overrides, for what the tree cannot say.
- Engines derive what they need by fixed rules, in one place
  (`sim-contracts/src/tree.rs`; a part's heat in `heat.rs`):
  - a load's target impedance is its rail's ripple limit over its step's
    amplitude, up to 0.35 over the rise time;
  - its droop waveform and worst case come from the same step;
  - a converter's input is a load of its input rail like any other: its
    `input_step` gives its target and droop. The step is a fact of its own
    and not derived from the loads below, because how fast it is depends on
    the converter's control loop and output capacitors;
  - the allowed DC drop is `dc_drop_pct`, else the tolerance less the
    ripple limit;
  - a part's heat is `dissipation_w`, else its load power or converter loss;
  - a switching converter's loss comes from its `efficiency`: a fraction, or
    curves against output current at one or more input voltages. The same loss
    sets its input current in the DC drop and its heat on the board. Between
    points the loss is interpolated, not the efficiency, because at light load
    the loss hardly moves while the efficiency falls away. Working past the end
    of a curve, or more than 5 % outside its input voltages, is a finding.
- A missing fact is a gap in the tree. The check that needs it says
  `unjudged` and names the fact. No default stands in for it.
- `provenance` records where a value came from. A finding lists the assumed
  values it rests on.
- `decoupling` and `pdn-transient` name a `pi-ac` analysis and work on its
  extraction, so one field solve serves the impedance check, the capacitor
  proposals and the droop.
- `electro-thermal` is no longer its own kind: a `thermal` analysis that
  names a `dc-drop` analysis is the coupled run.

These kinds were never released, so nothing needs migrating.
