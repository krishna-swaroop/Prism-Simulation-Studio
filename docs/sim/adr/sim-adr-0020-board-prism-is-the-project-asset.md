+++
type = "adr"
id = "sim-adr-0020"
domain = "sim"
status = "accepted"
title = "board.prism Is The Project Asset"
created = "2026-10-16"
design_refs = ["docs/sim/design/board-model.html"]
adr_refs = ["sim-adr-0007", "sim-adr-0008", "sim-adr-0015"]
+++

# board.prism Is The Project Asset

`board.prism` is the one asset the KiCAD-Prism web app stores and caches
for each project revision. The web app builds it with `prism-bundle build`
when a project is imported and after every sync. The 3D viewer and
Simulation Studio both read their parts out of it. The manifest moves to
`prism.bundle.manifest` a1.

- The 3D viewer's assets are bundle members under `viewer/`, role
  `viewer-asset`, taken from `--viewer-dir <dir>`. Every regular file in
  that directory is bundled under its `/`-separated relative path. Symbolic
  links are rejected, and so are paths that are not UTF-8 or that hold a
  backslash or colon. The members are hashed and compressed like every
  other member. The viewer unpacks them into a cache stored beside the
  archive, under the same key, the first time it opens that revision.
- A bundle is always built, so every revision has a viewer asset.
  - Cross-check errors no longer stop the build. The manifest records
    `cross_check.status: "failed"` and lists each error, with its code and
    message, in `cross_check.errors`.
  - A project with no root schematic is accepted. It has no `design.json`
    member, and the status is `skipped`. A root schematic that names a
    missing sub-sheet still fails the build.
  - `failed` and `skipped` gate simulation only. `sim-worker` refuses such
    a bundle before it runs an engine and reports the first error, or that
    the project has no schematic.
  - The CLI prints each error and still exits 0.
- `binding/binding.json` is dropped. It duplicated the pack header, which
  engines already read through `prism-geometry`. The materializer still
  owns the binding contract (sim-adr-0015).
- The host may refill zones itself and pass the board in with
  `--refilled-board` and `--refill-tool`. That board counts as the refill,
  so the viewer and the engines see the same copper.

This supersedes the no-schematic rejection in sim-adr-0007, the rule in
sim-adr-0008 that cross-check errors stop the build, and the binding member
in sim-adr-0008.

## Addendum 2026-10-19: engines read Prism's design bundle as it is

Prism now builds every revision's design bundle itself (Prism's
`prism-kicad`, `prism.bundle.manifest.a3`), with the same materialization
pack as this crate writes (`kicad_monkey.materialization.a0`, pack format
0; Prism's pack crate differs only by an owned reader). `sim-worker` opens
either kind through `prism_bundle::EngineBundle`: the board id, the
cross-check (in a3 under `stages.board.cross_check`), and the pack, which
alone is checked against its manifest record; the job already pins the
whole archive. A design bundle whose board stage has not run is refused
as having no materialization yet. So Prism no longer builds a second
bundle per commit for simulation (223 s on a 12-layer board): it hands
the run its design bundle. On a 10-layer board, the a3 bundle built by Prism's CLI
and the a1 bundle built here gave the same mesh and every drop the same.
The a1 builder stays for standalone runs and tests.
