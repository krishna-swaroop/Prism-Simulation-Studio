+++
type = "adr"
id = "sim-adr-0010"
domain = "sim"
status = "accepted"
title = "Material Properties Live In Three Layers"
created = "2026-10-12"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0008"]
+++

# Material Properties Live In Three Layers

Material data is split between the bundle, a material library, and the
setup file.

- The bundle holds only what KiCad states about each stack slice:
  thickness, material name, εr, tanδ, and mask data. Any value KiCad does
  not give is explicitly unknown. The bundle stays a reproducible
  extraction.
- `prism.materials` is a library of named materials, with versions, and
  it is scoped to Simulation Studio. It holds conductor properties
  (conductivity and its temperature coefficient, roughness, etch factor,
  and outer-layer plating), dielectric properties (εr and tanδ at a stated
  frequency, and a frequency model), mask properties, and thermal
  properties (in-plane and through-plane conductivity, density, specific
  heat, and emissivity). Every property records its source.
- The setup file maps each slice to a library material. It may override
  individual properties for that slice.
- An engine refuses to run when a property it needs is still unknown.
  Results record the material values that were actually used.
