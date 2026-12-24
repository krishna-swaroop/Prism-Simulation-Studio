# Conformance Vectors

Each model with a JSON Schema projection has `fixtures/<Model>.valid.json`
(must be accepted) and `fixtures/<Model>.invalid.json` (must be rejected) by
both the Node/Ajv and Python/jsonschema consumers. Each invalid vector breaks
exactly one rule (two boards in a0, efficiency above 1, malformed hash,
unknown progress event, unknown status, empty analyses) so
a permissive schema cannot pass by accident.

A model may also have named variants, `fixtures/<Model>.valid.<case>.json`
and `fixtures/<Model>.invalid.<case>.json`; both consumers check every one.
The power-integrity additions use them for each analysis kind and for the
rules that make a spec-open setting required. The Python consumer also
checks every oracle sidecar under the repository's `fixtures/oracles/`
against `OracleFixture`.
