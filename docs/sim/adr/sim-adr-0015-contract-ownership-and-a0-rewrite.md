+++
type = "adr"
id = "sim-adr-0015"
domain = "sim"
status = "accepted"
title = "The Materializer Owns Geometry Contracts; Simulation a0 Is Rewritten In Place"
created = "2026-10-12"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0008", "sim-adr-0009"]
+++

# The Materializer Owns Geometry Contracts; Simulation a0 Is Rewritten In Place

- The materializer crates on the kicad_monkey fork
  (`kicad-monkey-core` `board_materialization`, `kicad-monkey-contracts`,
  and `kicad-monkey-materialization-pack`) own the contract for geometry,
  stack, binding, and the packed encoding
  (`kicad_monkey.materialization.a0`), and list the schema versions they
  accept. Prism's 3D viewer and this repository share the crates. When
  upstream closes kicad_monkey issue #20, the schema ID moves upstream, and
  the crates become the upstream PR or a thin adapter.
- The TypeSpec in this repository owns the bundle manifest, setup file,
  `prism.materials`, job, progress, result and engine descriptor contracts.
- The bundle manifest pins the materializer schema and crate versions.
  `prism-geometry` rejects any version it does not accept.
- The existing a0 contracts are rewritten in place, because nothing
  outside this repository consumes them. a0 freezes when the first
  external consumer reads it, either Prism's `sim` handler or the
  viewer. Changes after that go to a1.
