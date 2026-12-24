+++
type = "adr"
id = "sim-adr-0012"
domain = "sim"
status = "accepted"
title = "One Setup File Per Scenario, Single Board In Version 1"
created = "2026-10-12"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0008", "sim-adr-0011"]
+++

# One Setup File Per Scenario, Single Board In Version 1

The simulation setup is a JSON file, one per scenario, that pins its
bundle by hash.

- It holds shared definitions: material mapping, component model
  snapshots, rails, terminals, ports, sources, loads, converters, and the
  thermal environment. It also holds a list of analyses that refer to the
  shared definitions by ID. A job runs one analysis.
- One terminal and port definition, a set of positive references, a set
  of reference references, and a reference impedance, serves DC, AC PDN,
  and later SI.
- Version 1 simulates one board for each bundle. Every reference is
  board-qualified anyway (`board_id:refdes.pad`,
  `board_id:net`). `interconnects` stays reserved for connectors and
  harnesses between boards. Multi-board systems can then be added from
  System Builder data without changing any reference.
