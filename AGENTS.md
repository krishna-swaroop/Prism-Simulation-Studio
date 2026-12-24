# Agent Notes

- Standard: wn-dev-std 2026.10.8, `rust-app` profile, configured in
  `dev-std.toml`. Run `uv run dev-std audit .` and `uv run rack run --all`
  before review.
- Layout: virtual Cargo workspace under `src/`; TypeSpec contract unit
  under `contracts/` (structural authority — never hand-edit
  `contracts/generated/`).
- Architecture and decisions: `docs/architecture.html`, ADRs in
  `docs/sim/adr/`. Read them before changing a boundary.
- Engines consume only the materialized `.prism` bundle and a setup file
  (`docs/sim/design/board-model.html`). They never parse KiCad files and
  never query the Component Database.
- Every JSON payload carries `schema` and `version` and is defined in
  TypeSpec first. A setting or type no engine uses does not belong there.
  Engine progress is JSONL on stdout (`prism.sim.progress`).
- An engine records every default it fills in and every value it assumes
  of the board with `sim_contracts::Defaults`.
- Hygiene limits (`rust-hygiene.toml`): max 7 args, 100 prod / 150 test
  lines per function, cyclomatic 10, nesting 4, 1000 lines per file.
  `unsafe_code` is forbidden; `unwrap`/`expect`/`panic` are denied outside
  tests.
- Say where a method comes from: the paper, the derivation, or that it is
  empirical and how it was set. An engine's ADR states what is unproven.
- Code or data taken from elsewhere keeps its licence and is listed in
  `THIRD-PARTY-NOTICES.md`.
- Do not commit outputs of commercial tools, or boards that are not public.
