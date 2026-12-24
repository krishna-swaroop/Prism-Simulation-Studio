//! Opening a `.prism` bundle: archive, manifest, and member hashes.

use crate::build::MATERIALIZATION_PATH;
use crate::error::BundleError;
use crate::manifest::{
    BundleManifest, MANIFEST_PATH, MANIFEST_SCHEMA, MANIFEST_VERSION, sha256_hex,
};
use crate::zip::{ReadMember, read_zip};
use prism_geometry::{Geometry, GeometryError, PackCache};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// An opened bundle whose members all match the manifest.
#[derive(Debug)]
pub struct BundleReader<'a> {
    manifest: BundleManifest,
    /// Borrowed from the archive when stored, owned once inflated.
    members: BTreeMap<&'a str, Cow<'a, [u8]>>,
    /// The materialization's header, read on first use.
    pack: PackCache,
}

fn invalid(message: String) -> BundleError {
    BundleError::Archive(message)
}

impl<'a> BundleReader<'a> {
    /// Open `bytes`: `bundle.json` must come first, every member it lists
    /// must be present with the recorded size and SHA-256, and nothing
    /// else may be in the archive.
    pub fn open(bytes: &'a [u8]) -> Result<Self, BundleError> {
        Self::from_entries(read_zip(bytes)?)
    }

    /// [`BundleReader::open`] on members already read from the archive.
    pub(crate) fn from_entries(entries: Vec<ReadMember<'a>>) -> Result<Self, BundleError> {
        let (first, rest) = entries
            .split_first()
            .ok_or_else(|| invalid("empty archive".to_owned()))?;
        if first.name != MANIFEST_PATH {
            return Err(invalid(format!(
                "first member is {}, not {MANIFEST_PATH}",
                first.name
            )));
        }
        let manifest: BundleManifest = serde_json::from_slice(&first.data)?;
        if manifest.schema != MANIFEST_SCHEMA || manifest.version != MANIFEST_VERSION {
            return Err(invalid(format!(
                "unsupported manifest {} {}",
                manifest.schema, manifest.version
            )));
        }
        let members: BTreeMap<&str, Cow<'a, [u8]>> =
            rest.iter().map(|m| (m.name, m.data.clone())).collect();
        if members.len() != manifest.members.len() {
            return Err(invalid(
                "archive members differ from the manifest".to_owned(),
            ));
        }
        for listed in &manifest.members {
            let data = members
                .get(listed.path.as_str())
                .ok_or_else(|| invalid(format!("{} is missing", listed.path)))?;
            let size = u64::try_from(data.len()).unwrap_or(u64::MAX);
            if size != listed.bytes || sha256_hex(data) != listed.sha256 {
                return Err(invalid(format!("{} does not match its hash", listed.path)));
            }
        }
        Ok(Self {
            manifest,
            members,
            pack: PackCache::default(),
        })
    }

    /// The manifest.
    #[must_use]
    pub fn manifest(&self) -> &BundleManifest {
        &self.manifest
    }

    /// Bytes of the member at `path`.
    #[must_use]
    pub fn member(&self, path: &str) -> Option<&[u8]> {
        self.members.get(path).map(AsRef::as_ref)
    }

    /// The member at `path`, taken out of the reader.
    #[must_use]
    pub fn into_member(mut self, path: &str) -> Option<Cow<'a, [u8]>> {
        self.members.remove(path)
    }

    /// Open the materialization for engines.
    pub fn geometry(&self) -> Result<Geometry<'_>, GeometryError> {
        let pack = self
            .member(MATERIALIZATION_PATH)
            .ok_or(GeometryError::MissingMaterialization)?;
        self.pack.geometry(pack)
    }
}
