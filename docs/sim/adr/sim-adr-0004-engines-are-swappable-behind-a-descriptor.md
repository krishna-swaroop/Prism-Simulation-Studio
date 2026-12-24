+++
type = "adr"
id = "sim-adr-0004"
domain = "sim"
status = "accepted"
title = "Engines Are Swappable Behind A Descriptor"
created = "2026-10-12"
design_refs = ["docs/architecture.html"]
+++

# Engines Are Swappable Behind A Descriptor

Every engine publishes a `prism.sim.engine` descriptor: its identity,
version, the analyses it supports and the materialization schemas it accepts.

- Engines run inside `sim-worker` as a `process`. All take the same job
  request and return the same result manifest, so a host does not know which
  engine answers beyond its id.
- An engine is accepted on evidence, in this order: closed forms, boards worked
  by hand, independent solvers, and boards measured on the bench. The limits of
  that evidence are stated in the engine's own record.
- Results of other solvers are evidence, not a gate, and are not committed.
