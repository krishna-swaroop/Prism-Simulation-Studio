+++
type = "requirement"
id = "sim-req-0001"
domain = "sim"
status = "active"
title = "Workspace Signoff Gates Are Enforced"
created = "2026-10-12"
adr_refs = ["sim-adr-0003"]
design_refs = ["docs/architecture.html"]

[[verification_refs]]
kind = "local_pytest"
target = "tests/L99_signoff/test_L99_001_rust_quality.py::test_cargo_clippy"

[[verification_refs]]
kind = "local_pytest"
target = "tests/L99_signoff/test_L99_003_governance.py::test_dev_std_audit"
+++

# Workspace Signoff Gates Are Enforced

Every change passes formatting, Clippy with `-D warnings`, rustdoc with
`-D warnings`, the structural hygiene limits, and the dev-std audit before it
is merged.
