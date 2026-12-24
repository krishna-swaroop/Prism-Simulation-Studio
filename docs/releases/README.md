# Engine releases

Hosts such as KiCAD Prism run the engines as executables (`sim-worker`, and
`prism-bundle` for board packs). They do not build this repository: they pin a
**release** and download its archive for their platform. Engine work merges
and releases on its own schedule; a host moves only when it bumps its pin.

## Cutting a release

1. Merge the work to be released.
2. Tag it `v<version>` (for example `v0.2.0`) and push the tag.
   `.github/workflows/release.yml` builds, packs and publishes.
   To rebuild an existing tag, run the workflow by hand with that tag.

The workflow only packs what three ordinary builds produce, so a release can
also be made by hand when the hosted runners are not available: build
`sim-worker` and `prism-bundle` with `cargo build --release --locked` from a
clean checkout of the tag, the Linux ones inside `rust:<pinned>-bookworm`,
pack them as below, and upload the assets with `gh release create`.

## What a release holds

| Asset | Contents |
|---|---|
| `prism-sim-<tag>-<platform>.tar.gz` | `prism-sim-<tag>-<platform>/bin/{sim-worker,prism-bundle}`, `engines.json` (`sim-worker engines`), `build.json` (tag, commit, platform, rustc), `LICENSE`, `THIRD-PARTY-NOTICES.md` and `THIRD-PARTY-LICENCES.txt` (the licence texts of the linked crates, from `.github/licences.py`) |
| `prism-sim-<tag>-<platform>.tar.gz.sha256` | its sha256 |
| `manifest.json` | `prism.sim.release.a0`: tag, commit, each platform's archive and sha256, and the engines the release carries |

Platforms: `linux-x64` and `linux-arm64` (built in Debian bookworm, glibc
2.36, so they run on any newer glibc) and `macos-arm64` (for local hosts).

## Pinning one in a host

Record the tag and each platform's sha256 from `manifest.json`. Download the
archive for the host's platform, check the sha256, and unpack `bin/` where the
host looks for engines (Prism: `PRISM_SIM_BIN_DIR`).
