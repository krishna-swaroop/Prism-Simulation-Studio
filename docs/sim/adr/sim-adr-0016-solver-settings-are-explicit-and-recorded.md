+++
type = "adr"
id = "sim-adr-0016"
domain = "sim"
status = "accepted"
title = "Solver Settings Are Explicit, Optional, Declared, And Recorded"
created = "2026-10-12"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0004"]
+++

# Solver Settings Are Explicit, Optional, Declared, And Recorded

Every analysis exposes its numerical choices as settings groups, so that a
result can be repeated, questioned and refined.

- Shared groups (`lowering`, `linear_solver`, `outputs`) sit beside each
  analysis's own (mesh, sweep, search, nonlinear and so on).
- Every field is optional, and the engine chooses when it is left out. A
  default is set where a finer setting no longer changes the answer that
  matters, or is stated to be empirical.
- The contract holds only settings an engine reads. A choice an engine cannot
  make is an error, and a setting that has no effect in a run is reported,
  never dropped in silence.
- Every result's `realization` records the settings the engine ran with, each
  default it filled in and each value it assumed of the board, as JSON
  Pointers (`sim_contracts::Defaults`).
