//! Version gate and tolerant reading of the pack's JSON header.
//!
//! The pack decoder (`kicad-monkey-materialization-pack`) decodes the
//! header through the materializer's generated types, which are sealed
//! (`deny_unknown_fields`) and describe one version, a0. This module stands
//! in front of it:
//!
//! 1. The pack format and the header's `schema`/`version` must be known
//!    ([`ACCEPTED_VERSIONS`]); anything else is refused, naming what was
//!    found and what is accepted.
//! 2. The pads of every footprint, which a1 adds in `design_facts`, are read
//!    ([`FootprintPads`]).
//! 3. Every other member the decoder's types do not name, at any depth, is
//!    removed, and the header is relabelled as a0.
//!
//! When any of that changed the header, the pack is rewritten with the new
//! header ([`with_header`]); its sections are copied unchanged. A version
//! that changes the binary layout needs a new pack format and a decoder that
//! reads it.

use kicad_monkey_materialization_pack::{PACK_FORMAT_VERSION, PACK_MAGIC, PackError};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::GeometryError;
use crate::model::MaterializationDocumentA0;
use crate::strip::strip_unknown;

/// The materialization versions this crate reads, as `(schema, version)`:
/// first the one the decoder's types describe, then a1, which adds the
/// `design_facts` header table.
pub const ACCEPTED_VERSIONS: [(&str, &str); 2] = [
    ("kicad_monkey.materialization.a0", "a0"),
    ("kicad_monkey.materialization.a1", "a1"),
];

/// One footprint's pads, in the board file's order.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct FootprintPads {
    /// The component's `source_uid`.
    pub source_uid: String,
    /// The pads.
    #[serde(default)]
    pub pads: Vec<FootprintPad>,
}

/// One pad of a footprint, with or without copper.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct FootprintPad {
    /// The pad's binding `source_uid`.
    pub source_uid: String,
    /// The pad number; may be empty.
    #[serde(default)]
    pub number: String,
    /// The pad's net key; `None` for no net.
    #[serde(default)]
    pub net_key: Option<String>,
}

/// `design_facts` of the header, as far as engines read it.
#[derive(Default, Deserialize)]
struct DesignFacts {
    /// Empty when the producer predates it.
    #[serde(default)]
    footprint_pads: Vec<FootprintPads>,
}

/// What this crate takes from a pack's header itself, with the rewritten
/// pack when the header had to change.
#[derive(Clone, Debug)]
pub(crate) struct Projection {
    pub(crate) bytes: Option<Vec<u8>>,
    pub(crate) footprint_pads: Vec<FootprintPads>,
}

/// Bytes of the preamble: magic (8), format (2), flags (2), header length (4).
const PREAMBLE_BYTES: usize = 16;
/// Alignment of the section directory after the header.
const ALIGNMENT: usize = 8;
/// Section directory: four sections (offset, length), then the block count.
const SECTIONS: usize = 4;

fn aligned(offset: usize) -> usize {
    offset.div_ceil(ALIGNMENT) * ALIGNMENT
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    let b = bytes.get(at..at + 2)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    let b = bytes.get(at..at + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn u64_at(bytes: &[u8], at: usize) -> Option<u64> {
    let b = bytes.get(at..at + 8)?;
    Some(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

/// Pack format version from the preamble, when the bytes start like a pack.
pub(crate) fn pack_format_version(bytes: &[u8]) -> Option<u16> {
    let magic = bytes.get(..PACK_MAGIC.len())?;
    (magic == PACK_MAGIC).then(|| u16_at(bytes, 8)).flatten()
}

/// The JSON header and where it ends.
fn header_json(bytes: &[u8]) -> Result<(&[u8], usize), GeometryError> {
    let truncated = || GeometryError::Pack(PackError::Truncated);
    let length =
        usize::try_from(u32_at(bytes, 12).ok_or_else(truncated)?).map_err(|_| truncated())?;
    let end = PREAMBLE_BYTES.checked_add(length).ok_or_else(truncated)?;
    Ok((bytes.get(PREAMBLE_BYTES..end).ok_or_else(truncated)?, end))
}

/// `pack` with its JSON header replaced by `json`: the preamble's length
/// is updated and every section and chunk offset in the directory moves by
/// the change in header size, so the sections themselves are unchanged.
///
/// # Errors
/// When `pack` is not a well-formed pack.
pub fn with_header(pack: &[u8], json: &[u8]) -> Result<Vec<u8>, GeometryError> {
    let corrupt = |what| GeometryError::Pack(PackError::Corrupt(what));
    let truncated = || GeometryError::Pack(PackError::Truncated);
    let (_, old_end) = header_json(pack)?;
    let old_directory = aligned(old_end);
    let length = u32::try_from(json.len()).map_err(|_| corrupt("header too large"))?;
    let new_directory = aligned(PREAMBLE_BYTES + json.len());
    let rest = pack.get(old_directory..).ok_or_else(truncated)?;
    let mut out = Vec::with_capacity(new_directory + rest.len());
    out.extend_from_slice(&pack[..12]);
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(json);
    out.resize(new_directory, 0);
    out.extend_from_slice(rest);
    let shift = |offset: u64| -> Result<u64, GeometryError> {
        let moved = i128::from(offset) + new_directory as i128 - old_directory as i128;
        u64::try_from(moved).map_err(|_| corrupt("section offset"))
    };
    let entry = |out: &mut Vec<u8>, at: usize| -> Result<(), GeometryError> {
        let offset = shift(u64_at(out, at).ok_or_else(truncated)?)?;
        out[at..at + 8].copy_from_slice(&offset.to_le_bytes());
        Ok(())
    };
    for section in 0..SECTIONS {
        entry(&mut out, new_directory + section * 16)?;
    }
    let blocks_at = new_directory + SECTIONS * 16;
    let blocks = usize::try_from(u64_at(&out, blocks_at).ok_or_else(truncated)?)
        .map_err(|_| corrupt("block count"))?;
    for block in 0..blocks {
        entry(&mut out, blocks_at + 8 + block * 16)?;
    }
    Ok(out)
}

fn text(header: &Map<String, Value>, key: &str) -> String {
    header
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

/// Reads the header of `pack`.
///
/// # Errors
/// When the pack format or the header's version is not accepted, or the
/// header is not valid JSON of the materialization's shape.
pub(crate) fn project(pack: &[u8]) -> Result<Projection, GeometryError> {
    let format = pack_format_version(pack).ok_or(GeometryError::Pack(PackError::BadMagic))?;
    if format != PACK_FORMAT_VERSION {
        return Err(GeometryError::UnsupportedPackFormat(format));
    }
    let (json, _) = header_json(pack)?;
    let header_error = |e| GeometryError::Pack(PackError::Header(e));
    let mut value: Value = serde_json::from_slice(json).map_err(header_error)?;
    let Value::Object(header) = &mut value else {
        let what = "the header is not a JSON object";
        return Err(GeometryError::Pack(PackError::Corrupt(what)));
    };
    let (schema, version) = (text(header, "schema"), text(header, "version"));
    if !ACCEPTED_VERSIONS.contains(&(schema.as_str(), version.as_str())) {
        return Err(GeometryError::UnsupportedSchema { schema, version });
    }
    let facts = match header.get("design_facts") {
        Some(facts) => DesignFacts::deserialize(facts).map_err(header_error)?,
        None => DesignFacts::default(),
    };
    let (decoded_schema, decoded_version) = ACCEPTED_VERSIONS[0];
    let relabel = schema != decoded_schema;
    if relabel {
        header.insert("schema".into(), decoded_schema.into());
        header.insert("version".into(), decoded_version.into());
    }
    let stripped = strip_unknown::<MaterializationDocumentA0>(&mut value).map_err(header_error)?;
    let bytes = if relabel || stripped {
        let json = serde_json::to_vec(&value).map_err(header_error)?;
        Some(with_header(pack, &json)?)
    } else {
        None
    };
    Ok(Projection {
        bytes,
        footprint_pads: facts.footprint_pads,
    })
}
