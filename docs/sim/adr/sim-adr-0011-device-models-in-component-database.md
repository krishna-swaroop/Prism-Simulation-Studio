+++
type = "adr"
id = "sim-adr-0011"
domain = "sim"
status = "accepted"
title = "Device Models Live In Prism's Component Database"
created = "2026-10-12"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0012"]
+++

# Device Models Live In Prism's Component Database

Electrical and thermal models of components are stored on component
revisions in Prism's Component Database. They go through the same release
and two-person approval as symbols and footprints. There is no separate
device library.

- The database gains a `touchstone` asset type and a typed block of
  simulation parameters for each revision.
- Version 1 model kinds:
  - capacitors: C, ESR, and ESL, or Touchstone, with optional derating;
  - resistive parts;
  - inductors and ferrite beads;
  - regulators: DC source, efficiency, and an R/L output model;
  - loads: current, power, and target impedance;
  - package thermal: two-resistor θJC and θJB.
- Binding uses the MPN from the design JSON by default. The setup file
  may override the model for a single component.
- The setup file stores a snapshot of each model it uses: the values, the
  revision ID, and the file hashes. `sim-worker` never queries the
  database, and jobs stay reproducible after the database changes.
- Mounting and via inductance come from board geometry. A model's ESL is
  the part's own ESL.
- Generic suggested models are labelled `assumed`, and results
  list them. A component on an analysed net with no model
  fails validation unless it is marked `ignored`.
