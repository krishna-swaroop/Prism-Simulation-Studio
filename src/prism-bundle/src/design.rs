//! Design JSON (`kicad_monkey.design.a0`) built by kicad_monkey from the
//! project file, every schematic sheet, and the board.

use crate::error::BundleError;
use crate::sources::{ProjectSources, SourceFile};
use kicad_monkey_contracts::generated::source_bundle_manifest::{
    SourceBundleManifestA0, SourceBundleSource, SourceKind,
};
use kicad_monkey_core::{
    KiCadDesignJsonPaths, KiCadDesignPcb, KiCadDesignSourcePath, KiCadNetlistLimits, PcbLimits,
    PcbView, ProjectLimits, SchematicBundleIndex, SchematicBundleLimits, SourceBundle,
    SourceBundleLimits, build_kicad_design_facts, build_kicad_design_json,
};
use serde_json::Value;

/// Schema id kicad_monkey writes into the design JSON.
pub const DESIGN_SCHEMA: &str = kicad_monkey_core::design_json::KICAD_DESIGN_JSON_SCHEMA;

fn design_error(error: impl std::fmt::Display) -> BundleError {
    BundleError::Design(error.to_string())
}

fn descriptor(
    file: &SourceFile,
    kind: SourceKind,
    slot: usize,
) -> Result<SourceBundleSource, BundleError> {
    let value = serde_json::json!({
        "kind": kind,
        "path": file.path,
        "slot": slot,
        "source_bytes": file.bytes.len().to_string(),
    });
    Ok(serde_json::from_value(value)?)
}

fn source_bundle(sources: &ProjectSources) -> Result<SourceBundle, BundleError> {
    let files = std::iter::once((&sources.project, SourceKind::Project)).chain(
        sources
            .sheets
            .iter()
            .map(|sheet| (sheet, SourceKind::Schematic)),
    );
    let mut descriptors = Vec::new();
    let mut buffers = Vec::new();
    for (slot, (file, kind)) in files.enumerate() {
        descriptors.push(descriptor(file, kind, slot)?);
        buffers.push(file.bytes.clone());
    }
    let manifest = SourceBundleManifestA0 {
        project_path: Some(sources.project.path.clone()),
        root_schematic_path: sources.root_schematic().to_owned(),
        schema: "kicad_monkey.source_bundle_manifest.a0".to_owned(),
        sources: descriptors,
        type_: "kicad_monkey.source_bundle_manifest".to_owned(),
        version: "a0".to_owned(),
    };
    SourceBundle::from_manifest(manifest, buffers, SourceBundleLimits::default())
        .map_err(design_error)
}

fn paths(sources: &ProjectSources) -> KiCadDesignJsonPaths {
    let file_name = |path: &str| path.rsplit('/').next().unwrap_or(path).to_owned();
    KiCadDesignJsonPaths {
        project_name: Some(sources.stem.clone()),
        project_filename: Some(sources.project.path.clone()),
        project_path: Some(sources.project.path.clone()),
        schematic_paths: sources
            .sheets
            .iter()
            .map(|sheet| {
                let path = KiCadDesignSourcePath {
                    filename: file_name(&sheet.path),
                    path: sheet.path.clone(),
                };
                (sheet.path.clone(), path)
            })
            .collect(),
    }
}

/// Build the design JSON for the project, using `board` (the board the
/// bundle materializes) for placement facts.
pub fn build_design_json(sources: &ProjectSources, board: &str) -> Result<Value, BundleError> {
    let bundle = source_bundle(sources)?;
    let index = SchematicBundleIndex::build(&bundle, SchematicBundleLimits::default())
        .map_err(design_error)?;
    let facts = build_kicad_design_facts(
        &index,
        &bundle,
        ProjectLimits::default(),
        Default::default(),
        KiCadNetlistLimits::default(),
    )
    .map_err(design_error)?;
    let view = PcbView::parse(board, PcbLimits::default()).map_err(design_error)?;
    let pcb = KiCadDesignPcb {
        source_filename: &sources.board.path,
        view: &view,
    };
    build_kicad_design_json(&index, &facts, &paths(sources), Some(pcb), true).map_err(design_error)
}
