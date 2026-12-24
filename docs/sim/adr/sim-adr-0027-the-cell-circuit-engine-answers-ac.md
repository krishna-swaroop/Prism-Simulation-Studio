+++
type = "adr"
id = "sim-adr-0027"
domain = "sim"
status = "accepted"
title = "The Cell-Circuit Engine Is The Only AC Engine"
created = "2026-12-24"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0016", "sim-adr-0021", "sim-adr-0024", "sim-adr-0025"]
+++

# The Cell-Circuit Engine Is The Only AC Engine

`ac-cell` answers every impedance question. A field solver on an unfitted mesh
was tried before it and removed: two engines for one question need two sets of
tests, and two explanations when they differ.

## Scope

- The analysis kind is `pi-ac`.
- The board model `ac-cell` solves (planes and gaps, pads, barrels, tracks and
  ports) is in the crate itself, under `board`.

## The model

- Each conductor layer is cut into quadtree cells, refined only where the
  copper asks for it. A cell's copper shape sets its conductance through a
  local boundary-element solve.
- Overlapping cells of two layers form a cavity element: series inductance
  and resistance, shunt capacitance. Vias, ports and parts are circuit
  elements.
- One sparse direct solve per frequency.

## Why

- A circuit of cells is much smaller than a field mesh of the same copper, so
  a sweep of a real board takes seconds to minutes.
- Its answers agree with closed forms where a plane pair has one
  (`fixtures/oracles/ac-pdn`) and, on the boards of `fixtures/compare`, with
  another solver.
- Part of the model is empirical: which pads count, how cells couple to vias,
  and some constants were set by comparison with other solvers and not derived.
  `docs/research/ac-cell-modelling.md` says which, and what physics stands
  behind the rest.

## Limits

- Small converter loops are not a plane problem: this engine was from 27 % low
  to about three times the loop engine's inductance there. `peec-loop` answers
  them (sim-adr-0025).
- Nothing has been compared with a measured board.
