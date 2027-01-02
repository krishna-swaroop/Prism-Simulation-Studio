# Prism Simulation Studio

Simulation engines for printed circuit boards designed in KiCad: DC drop,
impedance of the power rails, decoupling, droop, converter hot loops and board
temperature. They run on their own from the command line, and behind the
Simulation Studio of [KiCAD Prism](https://github.com/krishna-swaroop/KiCAD-Prism).

[![Four public KiCad boards: ground current on three, temperature on one](docs/showcase/images/overview.png)](docs/showcase/README.md)

[Example results, accuracy and solve times](docs/showcase/README.md)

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

## Usage

**Command line.** `prism-bundle` turns a KiCad project into one file, and
`sim-worker` solves it. Both are plain command-line programs: JSON in, JSON and
field data out, no server and no account. They fit in a script, in CI or behind
another tool.

A `pi-ac` analysis with `"network": {}` also writes its rails as an
S-parameter file (`.sNp`) for another simulator: the bare board with a named
port at every load, regulator and capacitor site, or the fitted board
([what is in it](docs/sim/adr/sim-adr-0029-a-rail-network-is-written-as-touchstone.md)).

**KiCAD Prism.** Simulation Studio is a tab in
[KiCAD Prism](https://github.com/krishna-swaroop/KiCAD-Prism). You set up the
power tree in the browser, run an analysis, and see the result on the 3D board.
It is off by default: set `PRISM_SIM_STUDIO_ENABLED=true`. Prism downloads a
pinned release of these engines, so it can be behind `main`.

## Quick start

This solves one of the hand-calculated boards from this repository, a 20 mm
track carrying 1 A, with the released engines. Builds exist for `macos-arm64`,
`linux-x64` and `linux-arm64`.

```sh
git clone https://github.com/krishna-swaroop/Prism-Simulation-Studio
cd Prism-Simulation-Studio
V=v0.5.1; P=macos-arm64
curl -LO https://github.com/krishna-swaroop/Prism-Simulation-Studio/releases/download/$V/prism-sim-$V-$P.tar.gz
tar xzf prism-sim-$V-$P.tar.gz
BIN=$PWD/prism-sim-$V-$P/bin

mkdir -p demo/input
cp fixtures/handcalc/track-straight/setup.json demo/input/
$BIN/prism-bundle build fixtures/handcalc/track-straight/track-straight.kicad_pro -o demo/input/board.prism

cd demo
python3 - <<'EOF'
import hashlib, json
ref = lambda p: {"path": p, "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
job = {"schema": "prism.sim.job", "version": "a0", "job_id": "demo",
       "engine": {"id": "dc-drop-grid"}, "analysis_id": "dc",
       "bundle": ref("input/board.prism"), "setup": ref("input/setup.json")}
json.dump(job, open("job.json", "w"), indent=1)
EOF
$BIN/sim-worker run job.json
python3 -c "import json; print(json.load(open('out/result.json'))['summary']['loads'][0]['max_drop_v'])"
```

It prints a drop of 39.41 mV (0.0394 V), as Ohm's law gives by hand. For your
own board, install KiCad so that `prism-bundle` can refill the zones, and write
a setup file with its sources, loads and currents.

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
