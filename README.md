# Prism Simulation Studio

Simulation engines for printed circuit boards designed in KiCad: DC drop,
impedance of the power rails, decoupling, droop, converter hot loops and board
temperature. They run on their own from the command line, and behind the
Simulation Studio of [KiCAD Prism](https://github.com/krishna-swaroop/KiCAD-Prism).

| Question | Analysis | Checked against |
|---|---|---|
| How much voltage is lost, where, and which vias and necks carry it? | `dc-drop` | Closed forms, boards worked by hand |
| What impedance does each load see, and does it meet its target? | `pi-ac` | Closed forms, other solvers |
| Which capacitors matter, and what is the cheapest set that works? | `decoupling` | The impedance above, exhaustive search on small cases |
| How far does a rail dip when a load steps? | `pdn-transient` | Closed forms, independent time integration |
| How much inductance is in a converter's hot loop? | `loop-inductance` | Closed forms, numerical integration |
| How hot do the board and its parts get, settled and over time? | `thermal` | Closed forms, 28 published boards measured on the bench |

Impedance, droop and loop inductance have not been compared with a measured
board yet, and some rules of the impedance model are empirical
([what each step stands for](docs/research/ac-cell-modelling.md)). Every result
says which values it assumed because the board or the setup did not give them.

## How it fits together

1. The sources are the KiCad project, board, and schematic. `kicad-cli`
   refills zones.
2. The kicad_monkey fork's materializer (`board_materialization` in
   `kicad-monkey-core`, contract in `kicad-monkey-contracts`, packed
   encoding in `kicad-monkey-materialization-pack`) produces the analytic
   materialization and the binding table; kicad_monkey produces the design
   JSON. `prism-bundle` cross-checks them and packs everything into a
   `.prism` bundle with a hashed manifest.
3. Prism's Simulation Studio tab (gated by `PRISM_SIM_STUDIO_ENABLED`, off by
   default) builds a setup file for each scenario.
4. Prism's `sim` worker pool runs `sim-worker`, which runs the selected
   engine against the bundle and setup file and streams
   `prism.sim.progress` JSONL.

See `docs/architecture.html`, `docs/sim/design/board-model.html`, and the
ADRs in `docs/sim/adr/`.

## Repository shape

| Path | Role |
|---|---|
| `contracts/` | TypeSpec authority and generated projections |
| `src/prism-bundle/` | `.prism` bundle builder (`prism-bundle` CLI) and verifying reader |
| `src/prism-geometry/` | Engine-side reader of the materialization pack: version gate, header, (slice, tile) chunks, nm to SI metres |
| `src/board-model/` | The copper of each slice and net, lowered from the analytic shapes |
| `src/dc-grid/` | DC drop |
| `src/ac-cell/` | Impedance of the rails between ports |
| `src/pdn/` | Part models, impedance checks, decoupling and droop on that impedance |
| `src/peec-loop/` | Loop inductance of converter hot loops |
| `src/board-thermal/` | Board temperature |
| `src/sim-numerics/`, `src/sim-contracts/`, `src/mesh-pack/` | Shared solver, contract types, meshes for the viewer |
| `src/sim-worker/` | Job runner CLI |
| `fixtures/` | `oracles/`: closed-form curves (CSV + JSON sidecar); `handcalc/`: hand-calculation boards (KiCad project, `.prism` bundle, setup, expected values); `compare/`: boards for solver comparisons; `golden/`: impedances the AC engine must keep; `measured/`: published boards with measured temperatures |
| `docs/` | Architecture, design, ADRs, requirements, test strategy, [releases](docs/releases/README.md) |
| `tests/` | Rack suite (`L0_foundation`, `L1_oracles`, `L2_handcalc`, `L99_signoff`); `tests/pi_oracles/` is the closed-form oracle library, `tests/pi_handcalc/` the hand-calculation board generator |

## Building A Bundle

```sh
cargo run --release -p prism-bundle -- build path/to/board.kicad_pro -o board.prism
cargo run --release -p prism-bundle -- verify board.prism
```

`build` refills zones with `kicad-cli` when it finds one (`--kicad-cli
<path>`, then `PATH`, then the macOS application bundle) and otherwise uses
the saved fills; `--no-refill` forces the saved fills and
`--tile-size-mm <mm>` sets the chunk grid (default 10 mm);
`--viewer-dir <dir>` bundles the 3D viewer's assets under `viewer/`. A bundle
is written even when the cross-check finds errors (status `failed`, each
error printed) or the project has no schematic (status `skipped`);
`sim-worker` refuses such bundles (sim-adr-0020). Bundle members and
cross-check rules: `docs/sim/design/board-model.html`.

## Running An Analysis

`sim-worker run WORKSPACE/job.json` runs one analysis of a setup file on a
bundle and writes `out/result.json` with its artifacts. The job, setup and
result are defined in `contracts/`; `fixtures/handcalc/*/setup.json` are small
examples. `sim-worker engines` lists the engines.

## Development

The toolchain is pinned in `rust-toolchain.toml` (1.98.0, the kicad_monkey
fork's toolchain). The materializer crates come from the public fork
`https://github.com/krishna-swaroop/kicad_monkey.git`, pinned to one revision
in `Cargo.toml`; bump all three together with `MATERIALIZER_REVISION` in
`src/prism-bundle/src/lib.rs` (a test checks they agree).

```sh
uv sync
npm --prefix contracts ci
cargo test --locked --workspace
uv run rack run --all
```

Opt-in check against a real project and `kicad-cli` (nothing is written
to the repository):

```sh
PRISM_BUNDLE_PROJECT=/path/to/board.kicad_pro \
  cargo test --release -p prism-bundle --test bundle_build -- --ignored --nocapture real_project
```

## Licence

AGPL-3.0-or-later, see [LICENSE](LICENSE). Code and boards taken from
elsewhere keep their own licences, listed in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
