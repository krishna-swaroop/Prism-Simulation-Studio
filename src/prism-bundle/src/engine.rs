//! What engines read from a bundle, whichever manifest it carries: this
//! crate's `prism.bundle.manifest` a1, or Prism's design bundle
//! (`prism.bundle.manifest.a3`, written by Prism's `prism-kicad`). Both hold
//! the same materialization pack (`kicad_monkey.materialization.a0`, pack
//! format 0), so only the wrapper differs: the board id, the cross-check
//! (in a3 under `stages.board.cross_check`), and where the pack is listed.
//!
//! An a3 bundle also holds sources, projections and 3D models the engine
//! never reads. The job pins the whole archive by SHA-256, so only the
//! member read here, the pack, is checked against its manifest record.

use crate::build::MATERIALIZATION_PATH;
use crate::crosscheck::{CrossCheckMapping, CrossCheckReport, CrossCheckStatus};
use crate::error::BundleError;
use crate::manifest::{BundleWarning, MANIFEST_PATH, MANIFEST_SCHEMA, sha256_hex};
use crate::reader::BundleReader;
use crate::zip::read_zip;
use prism_geometry::{Geometry, GeometryError, PackCache};
use serde::Deserialize;
use std::borrow::Cow;

/// Manifest schema of Prism's design bundles.
const DESIGN_MANIFEST_SCHEMA: &str = "prism.bundle.manifest.a3";

/// A bundle as an engine sees it.
#[derive(Debug)]
pub struct EngineBundle<'a> {
    board_id: String,
    cross_check: CrossCheckReport,
    materialization_schema: String,
    pack: Cow<'a, [u8]>,
    cache: PackCache,
}

#[derive(Deserialize)]
struct Schema {
    schema: String,
}

#[derive(Deserialize)]
struct DesignManifest {
    board_id: String,
    stages: DesignStages,
    members: Vec<DesignMember>,
}

#[derive(Deserialize)]
struct DesignStages {
    board: DesignBoardStage,
}

#[derive(Deserialize)]
struct DesignBoardStage {
    status: String,
    #[serde(default)]
    cross_check: Option<DesignCrossCheck>,
}

#[derive(Deserialize)]
struct DesignCrossCheck {
    status: CrossCheckStatus,
    components_compared: u64,
    pads_compared: u64,
    nets_compared: u64,
    mappings: Vec<CrossCheckMapping>,
    warnings: Vec<DesignFinding>,
    #[serde(default)]
    errors: Vec<DesignFinding>,
}

/// A finding; a3 may add where it was found, which engines do not need.
#[derive(Deserialize)]
struct DesignFinding {
    code: String,
    message: String,
}

#[derive(Deserialize)]
struct DesignMember {
    path: String,
    role: String,
    sha256: String,
    bytes: u64,
    #[serde(default)]
    member_schema: Option<String>,
}

fn invalid(message: impl Into<String>) -> BundleError {
    BundleError::Archive(message.into())
}

fn findings(list: Vec<DesignFinding>) -> Vec<BundleWarning> {
    list.into_iter()
        .map(|f| BundleWarning {
            code: f.code,
            message: f.message,
        })
        .collect()
}

impl From<DesignCrossCheck> for CrossCheckReport {
    fn from(check: DesignCrossCheck) -> Self {
        Self {
            status: check.status,
            components_compared: check.components_compared,
            pads_compared: check.pads_compared,
            nets_compared: check.nets_compared,
            mappings: check.mappings,
            warnings: findings(check.warnings),
            errors: findings(check.errors),
        }
    }
}

impl<'a> EngineBundle<'a> {
    /// Opens `bytes`, an a1 bundle or a Prism design bundle (a3).
    ///
    /// # Errors
    /// When the archive or manifest is unreadable, the manifest is of
    /// another kind, or the materialization is missing or does not match
    /// its record.
    pub fn open(bytes: &'a [u8]) -> Result<Self, BundleError> {
        let mut entries = read_zip(bytes)?;
        let first = entries.first().ok_or_else(|| invalid("empty archive"))?;
        if first.name != MANIFEST_PATH {
            return Err(invalid(format!(
                "first member is {}, not {MANIFEST_PATH}",
                first.name
            )));
        }
        let schema: Schema = serde_json::from_slice(&first.data)?;
        if schema.schema == MANIFEST_SCHEMA {
            return Self::from_a1(BundleReader::from_entries(entries)?);
        }
        if schema.schema != DESIGN_MANIFEST_SCHEMA {
            return Err(invalid(format!("unsupported manifest {}", schema.schema)));
        }
        let manifest: DesignManifest = serde_json::from_slice(&first.data)?;
        let listed = manifest
            .members
            .iter()
            .find(|m| m.role == "materialization" && m.path == MATERIALIZATION_PATH)
            .ok_or_else(|| {
                invalid(format!(
                    "the design bundle has no materialization yet (board stage {})",
                    manifest.stages.board.status
                ))
            })?;
        let position = entries
            .iter()
            .position(|e| e.name == listed.path)
            .ok_or_else(|| invalid(format!("{} is missing", listed.path)))?;
        let pack = entries.swap_remove(position).data;
        let size = u64::try_from(pack.len()).unwrap_or(u64::MAX);
        if size != listed.bytes || sha256_hex(&pack) != listed.sha256 {
            return Err(invalid(format!("{} does not match its hash", listed.path)));
        }
        let materialization_schema = listed
            .member_schema
            .clone()
            .ok_or_else(|| invalid("the materialization names no schema"))?;
        // A board stage that materialized always cross-checked (skipped
        // without a schematic).
        let cross_check = manifest
            .stages
            .board
            .cross_check
            .map_or_else(CrossCheckReport::skipped, CrossCheckReport::from);
        Ok(Self {
            board_id: manifest.board_id,
            cross_check,
            materialization_schema,
            pack,
            cache: PackCache::default(),
        })
    }

    fn from_a1(reader: BundleReader<'a>) -> Result<Self, BundleError> {
        let manifest = reader.manifest();
        let (board_id, cross_check, materialization_schema) = (
            manifest.board_id.clone(),
            manifest.cross_check.clone(),
            manifest.materializer.schema.clone(),
        );
        let pack = reader
            .into_member(MATERIALIZATION_PATH)
            .ok_or_else(|| invalid(format!("{MATERIALIZATION_PATH} is missing")))?;
        Ok(Self {
            board_id,
            cross_check,
            materialization_schema,
            pack,
            cache: PackCache::default(),
        })
    }

    /// Board id used in references.
    #[must_use]
    pub fn board_id(&self) -> &str {
        &self.board_id
    }

    /// Whether the schematic and the board agree (sim-adr-0020).
    #[must_use]
    pub fn cross_check(&self) -> &CrossCheckReport {
        &self.cross_check
    }

    /// Schema id of the materialization, e.g. `kicad_monkey.materialization.a0`.
    #[must_use]
    pub fn materialization_schema(&self) -> &str {
        &self.materialization_schema
    }

    /// The materialization for engines.
    ///
    /// # Errors
    /// When the pack does not open.
    pub fn geometry(&self) -> Result<Geometry<'_>, GeometryError> {
        self.cache.geometry(&self.pack)
    }
}
