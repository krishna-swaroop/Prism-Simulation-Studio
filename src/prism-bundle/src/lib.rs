//! `.prism` bundles: build, read, and validate.
//!
//! A bundle is a zip archive holding a KiCad project's sources, the
//! complete analytic materialization of its board (the materializer's
//! packed encoding), the design JSON when the project has a schematic, the
//! 3D viewer's assets when given, and the `bundle.json` manifest
//! (`prism.bundle.manifest` a1) with the SHA-256 of every member
//! (sim-adr-0007, sim-adr-0008, sim-adr-0020).
//!
//! | Archive path | Role |
//! |---|---|
//! | `bundle.json` | manifest; always the first member |
//! | `sources/<project-relative path>` | `.kicad_pro`, `.kicad_pcb` as saved, every `.kicad_sch` sheet, optional `.kicad_dru` |
//! | `refilled/<stem>.kicad_pcb` | the board after the `kicad-cli` zone refill, when one ran |
//! | `materialization/board.kmpack` | complete materialization, packed (`kicad_monkey.materialization.a0`) |
//! | `design.json` | `kicad_monkey.design.a0`; absent without a schematic |
//! | `viewer/<relative path>` | 3D viewer assets, when a viewer directory was given |
//!
//! The binding table lives in the pack header, which `prism-geometry`
//! reads; the materializer owns that contract (sim-adr-0015).
//!
//! A bundle is built even when the cross-check finds errors or there is no
//! schematic; the manifest records `failed` or `skipped` and engines refuse
//! such bundles (sim-adr-0020).
//!
//! Engines open these bundles, and Prism's design bundles
//! (`prism.bundle.manifest.a3`), which carry the same pack, through
//! [`EngineBundle`].
//!
//! Builds are deterministic: members are sorted by path after
//! `bundle.json`, timestamps are fixed, and the manifest has no build time
//! unless a caller sets one.

pub mod build;
pub mod crosscheck;
pub mod design;
pub mod engine;
pub mod error;
pub mod manifest;
pub mod materialize;
pub mod reader;
pub mod refill;
pub mod scratch;
pub mod sheets;
pub mod sources;
pub mod stackup;
pub mod zip;

pub use build::{BuildOptions, BuildOutput, Refill, build_bundle};
pub use engine::EngineBundle;
pub use error::BundleError;
pub use manifest::BundleManifest;
pub use reader::BundleReader;
pub use refill::{KicadCli, PrefilledBoard, ZoneRefiller};

/// Repository of the kicad_monkey fork the materializer crates come from.
/// Must match the `git` source in the workspace `Cargo.toml`.
pub const MATERIALIZER_REPOSITORY: &str = "https://github.com/krishna-swaroop/kicad_monkey.git";
/// Revision of the materializer crates. Must match the workspace `Cargo.toml`.
pub const MATERIALIZER_REVISION: &str = "b6316117901b344114385242b0ad13be45dfefae";

#[cfg(test)]
mod tests {
    #[test]
    fn pinned_revision_matches_the_workspace_manifest() {
        let cargo = include_str!("../../../Cargo.toml");
        let pin = format!(
            "git = \"{}\", rev = \"{}\"",
            super::MATERIALIZER_REPOSITORY,
            super::MATERIALIZER_REVISION
        );
        assert_eq!(
            cargo.matches(&pin).count(),
            3,
            "all three crates use the pinned revision"
        );
    }
}
