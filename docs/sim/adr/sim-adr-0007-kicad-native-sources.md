+++
type = "adr"
id = "sim-adr-0007"
domain = "sim"
status = "accepted"
title = "Simulation Sources Are KiCad Project Files"
created = "2026-10-12"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0008", "sim-adr-0020"]
+++

# Simulation Sources Are KiCad Project Files

Every simulation starts from the KiCad project itself: `.kicad_pro`,
`.kicad_pcb`, and the full schematic (`.kicad_sch` and its sub-sheets).
A bundle without a schematic is still built, and is refused only for
simulation (sim-adr-0020).

- Zone fills are recomputed with `kicad-cli` before materialization.
  When `kicad-cli` is not available, the fills saved in the file are used
  instead. The manifest records which source was used and the
  `kicad-cli` version. If the saved fills differ from a fresh refill, the
  build warns.
- We do not write our own zone filler. A filler that does not match
  KiCad's would simulate different copper from what is fabricated.
- `kicad-cli` is a dependency of the bundle builder only, not of the
  engines.
