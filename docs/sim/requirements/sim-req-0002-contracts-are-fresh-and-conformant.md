+++
type = "requirement"
id = "sim-req-0002"
domain = "sim"
status = "active"
title = "Contract Projections Are Fresh And Conformant"
created = "2026-10-12"
adr_refs = ["sim-adr-0003", "sim-adr-0004", "sim-adr-0015"]
design_refs = ["docs/architecture.html"]

[[verification_refs]]
kind = "local_pytest"
target = "tests/L99_signoff/test_L99_002_contracts.py::test_contracts_signoff"
+++

# Contract Projections Are Fresh And Conformant

The generated JSON Schema, OpenAPI, and TypeScript projections match the
TypeSpec sources. The shared conformance vectors are accepted or rejected
identically by the Node consumer and the Python consumer.
