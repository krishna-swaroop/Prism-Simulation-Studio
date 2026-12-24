+++
type = "adr"
id = "sim-adr-0018"
domain = "sim"
status = "accepted"
title = "Results Are Fields Of Five Discretization Kinds, On VTK's Data Model"
created = "2026-10-14"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0004", "sim-adr-0008", "sim-adr-0017"]
+++

# Results Are Fields Of Five Discretization Kinds, On VTK's Data Model

This replaces the results section of the board-model design. Under that
section, spatial results were either per-operation values or field tiles
(board-space rasters), and engine-native meshes were for debugging only.
Rasters resample every engine's solution onto a grid of fixed resolution,
so detail at necks is lost and size grows with area instead of with the
solution. Engines also discretize differently: triangles, rectangular
cells, structured grids, tetrahedra and voxels. Results need a generic
scheme that works for every analysis without a renderer per engine.

- The analytic materialization gives a result its context: exact shapes,
  identity (slice, net, KiCad item, pad) for picking, isolation and
  references, and the stencil that clips drawn values to real copper.
  Values come from the engine in whatever discretization it actually
  computed. They are not resampled for display.
- A result is a set of fields. Each field has four parts:
  - **Support:** the bundle and board, and the slices, region or volume
    the field covers, optionally limited to nets.
  - **Discretization:** exactly one kind of a closed set (below).
  - **Values:** point data or cell data with a quantity name and unit. A
    value is a scalar, vector, tensor or complex number. Optional named
    axes (frequency, time, mode, iteration, sweep parameter) add
    dimensions.
  - **Storage:** chunked on the materialization's (slice, tile) grid where
    the field is on board slices, with coarser levels of detail, so it
    streams and evicts with the geometry it overlays.
- The discretization kinds are:
  - **`items`:** one value per entity. Entities are materialization
    operations, pads, components, nets, net pairs, and setup definitions
    (rails, terminals, ports, sources, loads, probes). Examples are via
    current, load voltage, component temperature, net resistance and
    crosstalk for each pair. Per-operation values are this kind.
  - **`points`:** values at positions in the board frame or in 3D.
    Examples are probes, hot spots, target-mask violations, suggested
    capacitor placements and sampled data.
  - **`grid`:** a structured grid in one, two or three dimensions,
    rectilinear or curvilinear (for example spherical for far fields).
    Board rasters, thermal voxels and FDTD fields are grids.
  - **`mesh`:** unstructured cells of VTK's types: lines, triangles,
    quads, tetrahedra, hexahedra, wedges and pyramids. A mesh is placed
    on a board slice (board frame, at the slice's height) or in 3D.
    Examples are DC and AC solver meshes, current return paths,
    streamlines, 3D conductors and thermal volumes.
  - **`series`:** arrays with named axes and no geometry. Examples are
    Z(f), S-parameters, TDR, eye-diagram histograms and convergence
    history.
- These cover every analysis planned so far: DC IR drop, AC PDN,
  decoupling, thermal, electro-thermal, SI, and power-electronics
  conductors and fields. A new analysis adds quantities, not
  discretization kinds. Adding a kind needs a new ADR.
- The `grid` and `mesh` kinds use VTK's data model as it is: dataset
  kinds, cell-type codes, point and cell data, and blocks grouped into
  collections. Prism's extensions are only `items`, named non-time axes,
  and binding to the materialization's tiles. Every run's fields can be
  exported as VTKHDF or `.vtu` and `.vtp` for inspection in ParaView.
- The pipeline from engine to screen is:
  1. An engine meshes the bundle's analytic geometry for its own solver
     (through `prism-geometry`, at its own tolerance). Because it meshes
     per operation, it knows the operation every element came from.
  2. The engine writes its fields as standard VTK datasets (`.vtu`,
     `.vti`, `.vtp`), with a per-cell `operation_index` array wherever
     elements come from materialization operations. Any existing
     open-source solver that writes VTK can be wrapped as an engine.
  3. The output adapter, the last stage of the sim-worker job, runs VTK
     (Python, in the worker) filters: surface extraction, cuts at slice
     heights, contours, streamlines, glyph seeds and decimation into
     levels of detail. It packs the results into display chunks on the
     materialization's (slice, tile) grid: positions in board nanometres
     or world metres, indices, values, and the carried
     `operation_index`.
  4. The Studio's viewer draws those chunks. The VTK datasets stay with
     the run and export to ParaView.
- The display path uses Prism's own WebGPU renderer, not ParaView's or
  vtk.js's, so that fields draw inside the analytic board, clipped by its
  stencil, with Prism's nets, picking and isolation. The renderer
  implements a fixed set of field draws:
  - entity lookup (`items`);
  - markers (`points`);
  - surface fields (`grid` and `mesh` on slices, interpolated over each
    cell and clipped to the analytic shapes);
  - volume fields (cut planes and exterior surfaces);
  - plots (`series`).
  Colour maps, contours, vector glyphs, height extrusion, probes, axis
  scrubbing and run differences work on any field. A surface field draws
  over its slice's analytic copper with the copper's stencil mark, so
  colour appears only on real copper and edges come from the analytic
  shapes. Picking a field cell follows its `operation_index` through the
  binding table to the net, pad and KiCad item.
- Interactive filtering in the browser (for example dragging a cut plane
  through a thermal volume) is deferred. VTK.wasm is the expected route
  once VTK 10 completes its WASM and WebGPU work. An embedded trame or
  ParaView view is a fallback only if users need interactive filters
  before then.
- Engines are compared at probe points, because they solve on different
  meshes. A visual difference of two runs resamples both onto one common support, and
  only on request.
- `prism.sim.fieldmap` and `prism.sim.operation-values` are replaced by
  one `prism.sim.field` contract (support, discretization, values, axes,
  storage). Field tiles become a `grid`. The a0 contracts are rewritten
  in place (sim-adr-0015).

## Addendum 2026-10-19: one binary per quantity, read in place

The grid and items fields of a run were 486 files on a 12-layer board: a
JSON document and a float32 file per (quantity, net, slice), JSON
per-operation values per quantity, and a 2.9 MB per-segment via table.
Opening a result cost a request per file, and switching quantity a round
of them. Each quantity is now one `prism.sim.quantity-pack`:

- zlib-compressed (the browser inflates it natively); inflated, a magic,
  a JSON header, then the data;
- the header gives each net's raster per copper slice on the engine's
  display grid (a net per raster, so no cell mixes two nets' values and
  each net has its own range) and the per-operation values (the `items`
  kind, by materialization operation index), with every range written by
  the engine;
- every block starts at a multiple of 8 bytes, so the viewer takes
  typed-array views of the rasters and uploads them as the `r32float`
  textures it samples under the analytic copper, uncopied; the barrels
  are coloured from the items through the operation indices it already
  picks by.

On that board the eight packs are 3.3 MB in all (rasters are mostly NaN
outside a net's copper and fold to a tenth), small enough to load every
quantity when a result opens. The rasters are bit for bit those of the
earlier files and the per-operation values equal to float32. Drawn over
a board's analytic copper in Prism's viewer, each pack decodes in 20-40 ms.

## Addendum 2026-12-24: no mesh fields

No engine wrote the `mesh` kind, and it is no longer in the contract. A mesh
an engine solved on is a `prism.sim.mesh-pack` artifact, which holds the
copper of each layer cut exactly at the elements. The other kinds stand.
