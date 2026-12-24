+++
type = "adr"
id = "sim-adr-0008"
domain = "sim"
status = "accepted"
title = "The Materialized Bundle Is The Engine Input"
created = "2026-10-12"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0007", "sim-adr-0009", "sim-adr-0020"]
+++

# The Materialized Bundle Is The Engine Input

Engines consume a `.prism` bundle whose board content is an analytic
materialization of the KiCad project, plus a setup file. Every reference in
both names its board, so that a system of boards can follow without a
breaking change; today a bundle holds one.

- The bundle holds the KiCad sources (original, and refilled when a
  refill ran), the complete materialization, the binding table, the
  design JSON, and `bundle.json` with hashes and producer versions.
- The materialization uses the analytic vocabulary of kicad_monkey issue
  #20: closed 2D shapes with an affine, add and subtract operations with a
  material role, slice, and net, hole operations with plating and slice
  span, and one ordered material stack. It covers copper, holes, mask,
  paste, silkscreen, board profile, and dielectric regions.
- Shapes stay analytic in the bundle. Each consumer lowers them to
  polygons or meshes at its own tolerance.
- The bundle always holds the complete materialization. Consumers read
  subsets through a chunk index. A subset must equal the same filter
  applied to the complete result.
- The binding table is required. It maps each operation to its
  `source_uid`, `refdes`, and `pad_number`, and it joins to the design
  JSON on `refdes` plus `pad_number`. Bundle builds cross-check
  reference designators, pad numbers, and net names. Mismatches are
  reported errors.
- The bundle does not depend on any simulation. One bundle serves any
  number of setup files and the 3D viewer.
- Engines still never parse KiCad files.

Note (2026-10-13): mismatches that change a pin-to-pad join stop the
bundle build. Findings that cannot change one (a footprint with no symbol
and no netted pad, a net with no pad on one side) are warnings recorded in
the manifest. The rules are listed in `docs/sim/design/board-model.html`.
The binding member is the materializer's own header document, so the
materializer stays the single owner of the binding contract.

Note (2026-10-15): running every board in Prism's database through the
build applied that rule to three more findings, now warnings or known
mappings because none can change a join: a footprint the design never
names (a mounting hole tied to GND), a symbol pin with no pad (a cage's
merged shield pins), and a net the board and the netlister name
differently while joining the same pins (`same-pins-net-name`). A pad
whose net differs in connectivity is still an error. A board that states
no stackup is materialized with KiCad's own default stackup and a
`kicad-default-stackup` warning, which keeps sim-adr-0010's rule that
engines refuse unknown properties.

Note (2026-10-16): sim-adr-0020 supersedes two rules above. Cross-check
errors no longer stop the build; the manifest records them with status
`failed`, and simulation refuses the bundle. The binding member
(`binding/binding.json`) is dropped, because the pack header already
carries the binding table.
