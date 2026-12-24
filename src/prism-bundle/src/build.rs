//! Bundle build: sources, refill, materialization, design JSON,
//! cross-check, viewer assets, manifest, and the deterministic archive.
//!
//! A bundle is written whatever the cross-check finds: errors, or no
//! schematic to compare against, are recorded in the manifest and gate
//! simulation only (sim-adr-0020).

use crate::crosscheck::{CrossCheckReport, DesignView, cross_check};
use crate::design::{DESIGN_SCHEMA, build_design_json};
use crate::error::BundleError;
use crate::manifest::{
    BundleManifest, BundleMember, BundleWarning, FillCheck, FillProvenance, MANIFEST_PATH,
    MANIFEST_SCHEMA, MANIFEST_VERSION, MaterializerPin, MemberRole, ProducerVersion,
    SourceBoardHash, sha256_hex,
};
use crate::materialize::{
    DEFAULT_TILE_SIZE_NM, FillComparison, Materialized, compare_fills, materialize_complete,
};
use crate::refill::{ZoneRefiller, refill_board};
use crate::sources::{ProjectSources, collect_sources};
use crate::zip::{ZipMember, write_zip};
use crate::{MATERIALIZER_REPOSITORY, MATERIALIZER_REVISION};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Archive path of the packed materialization.
pub const MATERIALIZATION_PATH: &str = "materialization/board.kmpack";
/// Archive path of the design JSON.
pub const DESIGN_PATH: &str = "design.json";
/// Archive directory of the 3D viewer's assets.
pub const VIEWER_DIR: &str = "viewer";
/// Board id of single-board bundles.
pub const DEFAULT_BOARD_ID: &str = "main";

/// Whether and how zones are refilled.
#[derive(Clone, Copy)]
pub enum Refill<'a> {
    /// Use the fills saved in the board.
    Disabled,
    /// Refill with this tool.
    With(&'a dyn ZoneRefiller),
}

/// Build settings.
#[derive(Clone, Copy)]
pub struct BuildOptions<'a> {
    /// Zone refill.
    pub refill: Refill<'a>,
    /// Chunk grid edge in nanometres.
    pub tile_size_nm: i64,
    /// Board id written to the manifest.
    pub board_id: &'a str,
    /// Directory whose regular files are bundled under `viewer/`.
    pub viewer_dir: Option<&'a Path>,
}

impl Default for BuildOptions<'_> {
    fn default() -> Self {
        Self {
            refill: Refill::Disabled,
            tile_size_nm: DEFAULT_TILE_SIZE_NM,
            board_id: DEFAULT_BOARD_ID,
            viewer_dir: None,
        }
    }
}

/// A built bundle.
#[derive(Debug)]
pub struct BuildOutput {
    /// The `.prism` archive bytes.
    pub archive: Vec<u8>,
    /// Its manifest.
    pub manifest: BundleManifest,
    /// Wall time of each stage, in order.
    pub timings: Vec<(&'static str, Duration)>,
    /// Number of materialization operations.
    pub operation_count: usize,
}

struct Stopwatch {
    timings: Vec<(&'static str, Duration)>,
    at: Instant,
}

impl Stopwatch {
    fn lap(&mut self, stage: &'static str) {
        let now = Instant::now();
        self.timings.push((stage, now - self.at));
        self.at = now;
    }
}

/// The board that is materialized, and how its fills were obtained.
struct ChosenBoard {
    text: String,
    refilled: Option<Vec<u8>>,
    tool_version: Option<String>,
    fills: Option<FillComparison>,
}

fn choose_board(sources: &ProjectSources, refill: Refill<'_>) -> Result<ChosenBoard, BundleError> {
    let saved = sources.board.text()?;
    let Refill::With(refiller) = refill else {
        return Ok(ChosenBoard {
            text: saved.to_owned(),
            refilled: None,
            tool_version: None,
            fills: None,
        });
    };
    let refilled = refill_board(sources, refiller)?;
    let text = String::from_utf8(refilled.board.clone())
        .map_err(|_| BundleError::NotText("refilled board".to_owned()))?;
    let fills = compare_fills(saved, &text, sources.project.text()?)?;
    Ok(ChosenBoard {
        text,
        refilled: Some(refilled.board),
        tool_version: Some(refilled.tool_version),
        fills: Some(fills),
    })
}

struct Member {
    role: MemberRole,
    path: String,
    bytes: Vec<u8>,
    schema: Option<&'static str>,
}

fn member(role: MemberRole, path: String, bytes: Vec<u8>, schema: Option<&'static str>) -> Member {
    Member {
        role,
        path,
        bytes,
        schema,
    }
}

fn source_members(sources: &ProjectSources, board: &ChosenBoard) -> Vec<Member> {
    let source = |role, file: &crate::sources::SourceFile| {
        member(
            role,
            format!("sources/{}", file.path),
            file.bytes.clone(),
            None,
        )
    };
    let mut members = vec![
        source(MemberRole::SourceProject, &sources.project),
        source(MemberRole::SourceBoard, &sources.board),
    ];
    members.extend(
        sources
            .rules
            .iter()
            .map(|rules| source(MemberRole::SourceDesignRules, rules)),
    );
    members.extend(
        sources
            .sheets
            .iter()
            .map(|sheet| source(MemberRole::SourceSchematic, sheet)),
    );
    if let Some(refilled) = &board.refilled {
        let path = format!("refilled/{}", sources.board.path);
        members.push(member(
            MemberRole::RefilledBoard,
            path,
            refilled.clone(),
            None,
        ));
    }
    members
}

fn derived_members(materialized: Materialized, design: Option<Vec<u8>>) -> Vec<Member> {
    let mut members = vec![member(
        MemberRole::Materialization,
        MATERIALIZATION_PATH.to_owned(),
        materialized.pack,
        Some(kicad_monkey_core::board_materialization::MATERIALIZATION_SCHEMA),
    )];
    members.extend(design.map(|design| {
        member(
            MemberRole::Design,
            DESIGN_PATH.to_owned(),
            design,
            Some(DESIGN_SCHEMA),
        )
    }));
    members
}

/// Regular files under `dir`, recursively, with their `/`-separated paths
/// relative to `root`. Symbolic links and names that are not archive paths
/// (not UTF-8, or holding a backslash or colon) are rejected; other special
/// files are skipped.
fn viewer_files(
    root: &Path,
    dir: &Path,
    files: &mut Vec<(String, PathBuf)>,
) -> Result<(), BundleError> {
    let entries = std::fs::read_dir(dir).map_err(|source| BundleError::io("read", dir, source))?;
    for entry in entries {
        let path = entry
            .map_err(|source| BundleError::io("read", dir, source))?
            .path();
        let kind = std::fs::symlink_metadata(&path)
            .map_err(|source| BundleError::io("read", &path, source))?
            .file_type();
        if kind.is_symlink() {
            return Err(BundleError::ViewerAssetSymlink(path));
        }
        if kind.is_dir() {
            viewer_files(root, &path, files)?;
        } else if kind.is_file() {
            let relative = path.strip_prefix(root).unwrap_or(&path);
            let parts: Option<Vec<&str>> = relative
                .components()
                .map(|part| part.as_os_str().to_str())
                .map(|part| part.filter(|name| !name.contains(['\\', ':'])))
                .collect();
            let parts = parts.ok_or_else(|| BundleError::ViewerAssetPath(path.clone()))?;
            files.push((parts.join("/"), path));
        }
    }
    Ok(())
}

/// Every regular file under `dir` as a `viewer/` member, in path order.
fn viewer_members(dir: &Path) -> Result<Vec<Member>, BundleError> {
    let mut files = Vec::new();
    viewer_files(dir, dir, &mut files)?;
    files.sort();
    files
        .into_iter()
        .map(|(relative, path)| {
            let bytes =
                std::fs::read(&path).map_err(|source| BundleError::io("read", &path, source))?;
            let path = format!("{VIEWER_DIR}/{relative}");
            Ok(member(MemberRole::ViewerAsset, path, bytes, None))
        })
        .collect()
}

fn fill_check(fills: FillComparison, warnings: &mut Vec<BundleWarning>) -> FillCheck {
    let stale = !fills.matches();
    if stale {
        warnings.push(BundleWarning {
            code: "stale-saved-fills".to_owned(),
            message: format!(
                "saved zone fills are stale: {} zone-fill operations differ between the saved \
                 fills ({} operations) and a fresh refill ({} operations); the refilled board \
                 was materialized",
                fills.differing_operations, fills.saved_operations, fills.refilled_operations
            ),
        });
    }
    let wide = |value: usize| u64::try_from(value).unwrap_or(u64::MAX);
    FillCheck {
        saved_operations: wide(fills.saved_operations),
        refilled_operations: wide(fills.refilled_operations),
        differing_operations: wide(fills.differing_operations),
        stale,
    }
}

fn board_hash(members: &[BundleMember], role: MemberRole) -> Option<SourceBoardHash> {
    members
        .iter()
        .find(|m| m.role == role)
        .map(|m| SourceBoardHash {
            path: m.path.clone(),
            sha256: m.sha256.clone(),
        })
}

struct ManifestParts<'a> {
    options: &'a BuildOptions<'a>,
    board: &'a ChosenBoard,
    producer: ProducerVersion,
    members: Vec<BundleMember>,
    cross_check: CrossCheckReport,
    /// The board stated no stackup, so KiCad's default one was used.
    default_stackup: bool,
}

fn manifest(parts: ManifestParts<'_>) -> Result<BundleManifest, BundleError> {
    let mut warnings = Vec::new();
    let fill_check = parts
        .board
        .fills
        .map(|fills| fill_check(fills, &mut warnings));
    warnings.extend(parts.cross_check.warnings.iter().cloned());
    if parts.default_stackup {
        warnings.push(BundleWarning {
            code: "kicad-default-stackup".to_owned(),
            message: format!(
                "The board states no stackup; KiCad's default was used ({} um copper, {} um mask). Set the stackup in Board Setup to record your own.",
                crate::stackup::COPPER_MM * 1000.0,
                crate::stackup::MASK_MM * 1000.0,
            ),
        });
    }
    let source_board = board_hash(&parts.members, MemberRole::SourceBoard)
        .ok_or(BundleError::Archive("no source board member".to_owned()))?;
    Ok(BundleManifest {
        schema: MANIFEST_SCHEMA.to_owned(),
        version: MANIFEST_VERSION.to_owned(),
        board_id: parts.options.board_id.to_owned(),
        created_by: ProducerVersion {
            name: "prism-bundle".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
        },
        created_at: None,
        materializer: MaterializerPin {
            schema: kicad_monkey_core::board_materialization::MATERIALIZATION_SCHEMA.to_owned(),
            pack_format_version: kicad_monkey_materialization_pack::PACK_FORMAT_VERSION,
            producer: parts.producer,
            repository: MATERIALIZER_REPOSITORY.to_owned(),
            revision: MATERIALIZER_REVISION.to_owned(),
            tile_size_nm: parts.options.tile_size_nm,
        },
        design: ProducerVersion {
            name: kicad_monkey_core::design_json::KICAD_DESIGN_JSON_GENERATOR.to_owned(),
            version: kicad_monkey_core::ENGINE_VERSION.to_owned(),
        },
        fill_provenance: if parts.board.refilled.is_some() {
            FillProvenance::Refilled
        } else {
            FillProvenance::Saved
        },
        kicad_cli_version: parts.board.tool_version.clone(),
        refilled_board: board_hash(&parts.members, MemberRole::RefilledBoard),
        source_board,
        fill_check,
        cross_check: parts.cross_check,
        members: parts.members,
        warnings,
    })
}

fn archive(manifest: &BundleManifest, members: &[Member]) -> Result<Vec<u8>, BundleError> {
    let manifest_json = serde_json::to_vec_pretty(manifest)?;
    let mut entries = vec![ZipMember {
        name: MANIFEST_PATH,
        data: &manifest_json,
    }];
    entries.extend(members.iter().map(|m| ZipMember {
        name: &m.path,
        data: &m.bytes,
    }));
    write_zip(&entries)
}

fn describe(members: &[Member]) -> Vec<BundleMember> {
    members
        .iter()
        .map(|m| BundleMember {
            role: m.role,
            path: m.path.clone(),
            sha256: sha256_hex(&m.bytes),
            bytes: u64::try_from(m.bytes.len()).unwrap_or(u64::MAX),
            member_schema: m.schema.map(str::to_owned),
        })
        .collect()
}

/// Build the `.prism` bundle of the project at `project` (a `.kicad_pro`).
///
/// Cross-check errors and a missing schematic do not fail the build; the
/// manifest's `cross_check` records them as `failed` or `skipped`.
pub fn build_bundle(
    project: &Path,
    options: &BuildOptions<'_>,
) -> Result<BuildOutput, BundleError> {
    let mut clock = Stopwatch {
        timings: Vec::new(),
        at: Instant::now(),
    };
    let sources = collect_sources(project)?;
    clock.lap("collect sources");
    let board = choose_board(&sources, options.refill)?;
    clock.lap(if board.refilled.is_some() {
        "refill and compare fills"
    } else {
        "saved fills"
    });
    // A board that states no stackup is materialized with KiCad's default one.
    let implicit = crate::stackup::with_default_stackup(&board.text);
    let materialized = materialize_complete(
        implicit.as_deref().unwrap_or(&board.text),
        sources.project.text()?,
        options.tile_size_nm,
    )?;
    clock.lap("materialize and pack");
    // No schematic: no design JSON, and nothing to cross-check against.
    let design = if sources.sheets.is_empty() {
        None
    } else {
        Some(build_design_json(&sources, &board.text)?)
    };
    clock.lap("design JSON");
    let report = match &design {
        Some(design) => cross_check(&materialized.header, &DesignView::deserialize(design)?).report,
        None => CrossCheckReport::skipped(),
    };
    clock.lap("cross-check");
    let producer = ProducerVersion {
        name: materialized.header.producer.name.clone(),
        version: materialized.header.producer.version.clone(),
    };
    let operation_count = materialized.operation_count;
    let mut members = source_members(&sources, &board);
    let design = design.as_ref().map(serde_json::to_vec).transpose()?;
    members.extend(derived_members(materialized, design));
    if let Some(dir) = options.viewer_dir {
        members.extend(viewer_members(dir)?);
        clock.lap("viewer assets");
    }
    members.sort_by(|a, b| a.path.cmp(&b.path));
    let manifest = manifest(ManifestParts {
        options,
        board: &board,
        producer,
        members: describe(&members),
        cross_check: report,
        default_stackup: implicit.is_some(),
    })?;
    let archive = archive(&manifest, &members)?;
    clock.lap("hash and archive");
    Ok(BuildOutput {
        archive,
        manifest,
        timings: clock.timings,
        operation_count,
    })
}
