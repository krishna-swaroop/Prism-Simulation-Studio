+++
type = "adr"
id = "sim-adr-0006"
domain = "sim"
status = "accepted"
title = "Simulation Studio Is Gated Off By Default"
created = "2026-10-12"
design_refs = ["docs/architecture.html"]
+++

# Simulation Studio Is Gated Off By Default

The Simulation Studio tab and its backend routes are part of Prism and are
enabled only when
`PRISM_SIM_STUDIO_ENABLED=true`. The default is `false`. The frontend reads
the flag from a backend config endpoint, following Prism's existing pattern
for runtime flags.

Engines are not part of Prism. They are released from this repository
(`docs/releases/README.md`), and Prism pins one release.
