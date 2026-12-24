+++
type = "adr"
id = "sim-adr-0009"
domain = "sim"
status = "accepted"
title = "Geometry Is Integer Nanometres In KiCad's Frame, Packed By Slice And Tile"
created = "2026-10-12"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0008"]
+++

# Geometry Is Integer Nanometres In KiCad's Frame, Packed By Slice And Tile

Geometry is stored as integer nanometres in KiCad's board frame, with X
to the right and Y down, and this is stated explicitly in the data.

- Integers are exact for KiCad, which uses nanometres internally. Boolean
  operations on integers are robust, and hashes are deterministic. Y is
  never flipped, because a flip is a mirror, and mirrors cause side and
  rotation bugs.
- The canonical encoding is columnar. Each shape kind gets its own set of
  arrays, with 32-bit signed nanometre coordinates, which cover about
  ±2.14 m, the same limit as KiCad. The encoding is chunked by (slice,
  tile). Each chunk carries its bounds, net keys, byte size, and
  operation-index range. Operation indices are stable across the
  materialization, the binding table, and render instance IDs.
- The JSON and S-expression forms are debug views.
- Z is derived from the ordered stack of slice thicknesses and is never
  stored.
- Physical properties are SI floats, and each field name includes its
  unit.
- Engines convert to f64 SI metres once, on load. Renderers convert to
  f32 relative to a tile or camera origin.
- The chunk layout keeps the 3D viewer's memory optimizations: inner
  layers loaded on demand, loading by lit net, tile residency and
  eviction, and GPU budget accounting.
