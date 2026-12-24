//! `prism.bundle.manifest` a1 (`bundle.json`), the Rust projection of
//! `contracts/contracts/bundle.tsp`. The TypeSpec is the authority; keep
//! these types in step with it.

use crate::crosscheck::CrossCheckReport;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;

/// Manifest schema id.
pub const MANIFEST_SCHEMA: &str = "prism.bundle.manifest";
/// Manifest version.
pub const MANIFEST_VERSION: &str = "a1";
/// Archive path of the manifest.
pub const MANIFEST_PATH: &str = "bundle.json";

/// Lowercase hex SHA-256 of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest.iter() {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Role of a bundle member.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MemberRole {
    /// The `.kicad_pro`.
    SourceProject,
    /// The board as saved.
    SourceBoard,
    /// A schematic sheet.
    SourceSchematic,
    /// The `.kicad_dru` custom rules.
    SourceDesignRules,
    /// The board after the zone refill.
    RefilledBoard,
    /// The packed materialization.
    Materialization,
    /// The design JSON.
    Design,
    /// A file of the 3D viewer's assets, under `viewer/`.
    ViewerAsset,
}

/// One archive member with its hash.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleMember {
    /// What the member is.
    pub role: MemberRole,
    /// Archive path.
    pub path: String,
    /// SHA-256 of the member bytes.
    pub sha256: String,
    /// Member size.
    pub bytes: u64,
    /// Schema id of a structured member.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub member_schema: Option<String>,
}

/// Fill provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FillProvenance {
    /// Zones were refilled by `kicad-cli`.
    Refilled,
    /// The saved fills were used.
    Saved,
}

/// A producer name and version.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerVersion {
    /// Producer name.
    pub name: String,
    /// Producer version.
    pub version: String,
}

/// The pinned materializer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterializerPin {
    /// Materialization schema id.
    pub schema: String,
    /// Pack format version.
    pub pack_format_version: u16,
    /// Producer recorded in the materialization.
    pub producer: ProducerVersion,
    /// Repository of the materializer crates.
    pub repository: String,
    /// Git revision of the materializer crates.
    pub revision: String,
    /// Chunk grid edge in nanometres.
    pub tile_size_nm: i64,
}

/// A board file and its hash.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceBoardHash {
    /// Archive path.
    pub path: String,
    /// SHA-256 of the file.
    pub sha256: String,
}

/// Saved fills compared with the refill.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FillCheck {
    /// Zone-fill operations from the saved board.
    pub saved_operations: u64,
    /// Zone-fill operations from the refilled board.
    pub refilled_operations: u64,
    /// Operations in one and not the other.
    pub differing_operations: u64,
    /// Whether the saved fills are stale.
    pub stale: bool,
}

/// A warning that did not stop the build.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleWarning {
    /// Stable code.
    pub code: String,
    /// Human-readable message.
    pub message: String,
}

/// `bundle.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleManifest {
    /// Always [`MANIFEST_SCHEMA`].
    pub schema: String,
    /// Always [`MANIFEST_VERSION`].
    pub version: String,
    /// Board id used in references.
    pub board_id: String,
    /// The bundle builder.
    pub created_by: ProducerVersion,
    /// Optional build time (RFC 3339); omitted by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
    /// Every member except `bundle.json`, sorted by path.
    pub members: Vec<BundleMember>,
    /// The pinned materializer.
    pub materializer: MaterializerPin,
    /// Design JSON producer.
    pub design: ProducerVersion,
    /// Where the fills came from.
    pub fill_provenance: FillProvenance,
    /// `kicad-cli` version when it ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kicad_cli_version: Option<String>,
    /// The board as saved.
    pub source_board: SourceBoardHash,
    /// The refilled board.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refilled_board: Option<SourceBoardHash>,
    /// Saved-versus-refilled comparison.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill_check: Option<FillCheck>,
    /// Binding table against design JSON.
    pub cross_check: CrossCheckReport,
    /// Every warning of the build.
    pub warnings: Vec<BundleWarning>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_are_lowercase_sha256() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn roles_serialize_as_the_contract_spells_them() {
        let roles = [
            (MemberRole::SourceDesignRules, "\"source-design-rules\""),
            (MemberRole::RefilledBoard, "\"refilled-board\""),
            (MemberRole::Materialization, "\"materialization\""),
            (MemberRole::ViewerAsset, "\"viewer-asset\""),
        ];
        for (role, text) in roles {
            assert_eq!(serde_json::to_string(&role).unwrap(), text);
        }
        assert_eq!(
            serde_json::to_string(&FillProvenance::Saved).unwrap(),
            "\"saved\""
        );
    }
}
