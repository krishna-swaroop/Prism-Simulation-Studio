+++
type = "adr"
id = "sim-adr-0013"
domain = "sim"
status = "accepted"
title = "Thermal Is Coupled Two-Way With DC, In Air Or Vacuum"
created = "2026-10-12"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0012", "sim-adr-0016"]
+++

# Thermal Is Coupled Two-Way With DC, In Air Or Vacuum

Version 1 includes a steady-state `electro-thermal` analysis with
two-way coupling. One-way coupling is available as a setting.

- The loop works as follows. DC is solved with resistivity at the current
  temperature map. Heat comes from copper and barrel Joule heating,
  converter and linear-regulator losses, and fixed component power. Then
  thermal is solved, resistivity is updated with ρ(T) = ρ0(1 + α(T − T0)),
  and the loop repeats until the ΔT and ΔV criteria hold. Reaching the
  iteration limit without converging is a failed result.
- Heat moves from the DC mesh to the thermal mesh in a way that conserves
  power. This is checked, and results include a heat balance.
- The thermal environment supports `air` and `vacuum`:
  - convection coefficients for each face (air only);
  - radiation to a sink temperature, with emissivity taken from materials;
  - conductive mounts, which couple a region (screws and standoffs through
    holes, a drawn area, pads) to a fixed temperature through a resistance;
  - component attachments to a sink through a thermal resistance.
  A setup with no path for heat to leave the board is rejected.
- Temperature over time was added later (sim-adr-0026).
- Deferred: airflow, enclosures, and power that depends on temperature.
