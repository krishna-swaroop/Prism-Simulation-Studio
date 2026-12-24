+++
type = "adr"
id = "sim-adr-0017"
domain = "sim"
status = "accepted"
title = "Simulation Setup Is Authored In Prism's Web UI Through One Setup API"
created = "2026-10-14"
design_refs = ["docs/architecture.html"]
adr_refs = ["sim-adr-0003", "sim-adr-0004", "sim-adr-0006", "sim-adr-0012"]
+++

# Simulation Setup Is Authored In Prism's Web UI Through One Setup API

The alternative was a desktop application in which simulations are set up and
run, with Prism handing off board snapshots and showing published results.

- Setup happens in Prism's web UI, in the Simulation Studio tab of each
  project. Prism already holds the board, schematic, component data and
  revision, so it can propose most of a setup. Browser UI is also cheap to
  iterate on.
- The tab lists the analyses that have engines. Choosing one opens a
  setup flow built for that analysis alone, instead of one generic setup
  screen. Flows reuse shared UI parts: pin, net, rail and component
  pickers, and the assumptions panel. They also share the definitions in
  the setup file (sim-adr-0012), so a rail defined for DC carries over to
  AC PDN.
- The setup file's TypeSpec schema is the product surface. A single
  backend API drafts, patches, validates, preflights and submits setups.
  It returns structured errors. The web UI is its client. The setup UI
  also exposes a script API in the browser page, which calls the same
  endpoints with the signed-in session, so a setup can be built quickly
  during testing without clicking through the flow. MCP tools may wrap
  the API later.
- Values Prism infers, such as rails, sources, sinks and load currents,
  are shown as editable assumptions. Values that cannot be inferred, such
  as contact and package resistance, are never filled in silently.
- A submitted setup runs as a job (sim-adr-0003). The engines are our own
  (sim-adr-0004). Results return as data keyed to bundle geometry
  identities, along with plot specifications. The analytic viewer in Prism
  renders overlays, isolated-net views and scalar extrusions on the
  client.
