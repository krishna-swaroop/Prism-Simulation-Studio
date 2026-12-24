//! Framing of an inflated `prism.sim.quantity-pack`: the 8-byte magic, a
//! little-endian uint32 header length, the JSON header, zero padding to a
//! multiple of 8, then the data (`result.tsp`).
//!
//! Version a0 has no axis. Version a1 adds an optional [`Axis`]: with `n`
//! axis values each raster block holds `n` planes of `nx * ny` float32 and
//! the items value block `n` runs of `count` float32. Writers use a0 for a
//! pack without an axis, so a0 readers keep reading it; readers reject
//! any other version.

use crate::{Axis, QuantityPack};
use std::fmt;

/// Leading bytes of an inflated pack.
pub const MAGIC: &[u8; 8] = b"PRSQPK01";
/// Schema id of the header.
pub const SCHEMA: &str = "prism.sim.quantity-pack";
/// Header version without an axis.
pub const VERSION_A0: &str = "a0";
/// Header version with an optional axis.
pub const VERSION_A1: &str = "a1";

/// A pack that cannot be written or read.
#[derive(Debug)]
pub enum PackError {
    /// The bytes do not start with [`MAGIC`] or end inside the header.
    Framing(&'static str),
    /// The header is not valid JSON of the right shape.
    Header(serde_json::Error),
    /// The schema id is not [`SCHEMA`].
    Schema(String),
    /// A version this reader does not know.
    UnknownVersion(String),
    /// An axis in an a0 header, or an axis without values.
    Axis(&'static str),
    /// A block runs past the end of the data or is not 8-aligned.
    Block(String),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Framing(what) => write!(f, "quantity pack framing: {what}"),
            Self::Header(error) => write!(f, "quantity pack header: {error}"),
            Self::Schema(schema) => write!(f, "quantity pack schema `{schema}` is not {SCHEMA}"),
            Self::UnknownVersion(version) => {
                write!(f, "quantity pack version `{version}` is not a0 or a1")
            }
            Self::Axis(what) => write!(f, "quantity pack axis: {what}"),
            Self::Block(what) => write!(f, "quantity pack block: {what}"),
        }
    }
}

impl std::error::Error for PackError {}

/// The version a writer uses for a pack with this axis.
#[must_use]
pub fn version_for(axis: Option<&Axis>) -> &'static str {
    if axis.is_some() {
        VERSION_A1
    } else {
        VERSION_A0
    }
}

/// Number of values per raster cell and per item: the axis length, or 1.
#[must_use]
pub fn planes(header: &QuantityPack) -> usize {
    header.axis.as_ref().map_or(1, |axis| axis.values.len())
}

fn check_header(header: &QuantityPack) -> Result<(), PackError> {
    if header.schema != SCHEMA {
        return Err(PackError::Schema(header.schema.clone()));
    }
    match header.version.as_str() {
        VERSION_A0 if header.axis.is_some() => Err(PackError::Axis("a0 has no axis")),
        VERSION_A0 | VERSION_A1 => match &header.axis {
            Some(axis) if axis.values.is_empty() => Err(PackError::Axis("no values")),
            _ => Ok(()),
        },
        other => Err(PackError::UnknownVersion(other.to_owned())),
    }
}

fn block(data_len: usize, offset: u64, bytes: u64, what: &str) -> Result<(), PackError> {
    let end = offset.checked_add(bytes);
    if !offset.is_multiple_of(8) || end.is_none_or(|end| end > data_len as u64) {
        return Err(PackError::Block(format!(
            "{what} at {offset} of {bytes} bytes in {data_len}"
        )));
    }
    Ok(())
}

fn check_blocks(header: &QuantityPack, data_len: usize) -> Result<(), PackError> {
    let planes = planes(header) as u64;
    for net in header.grid.iter().flat_map(|grid| &grid.nets) {
        for raster in &net.rasters {
            let cells = u64::try_from(i64::from(raster.nx) * i64::from(raster.ny))
                .map_err(|_| PackError::Block(format!("raster on {}", raster.slice_key)))?;
            block(data_len, raster.offset, 4 * cells * planes, "raster")?;
        }
    }
    if let Some(items) = &header.items {
        block(
            data_len,
            items.indices_offset,
            4 * items.count,
            "item indices",
        )?;
        block(
            data_len,
            items.values_offset,
            4 * items.count * planes,
            "item values",
        )?;
        if let Some(spans) = &items.spans {
            block(data_len, spans.offset, 2 * items.count, "spans")?;
        }
    }
    Ok(())
}

/// The inflated bytes of a pack: magic, header length, header, padding,
/// data. `header.version` must match its axis ([`version_for`]).
///
/// # Errors
/// When the header is inconsistent or does not serialize.
pub fn encode(header: &QuantityPack, data: &[u8]) -> Result<Vec<u8>, PackError> {
    check_header(header)?;
    if header.version != version_for(header.axis.as_ref()) {
        return Err(PackError::Axis(
            "writers use a1 exactly when there is an axis",
        ));
    }
    check_blocks(header, data.len())?;
    let json = serde_json::to_vec(header).map_err(PackError::Header)?;
    let length =
        u32::try_from(json.len()).map_err(|_| PackError::Framing("header exceeds 4 GiB"))?;
    let mut out = Vec::with_capacity(16 + json.len() + data.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(&json);
    out.resize(out.len().next_multiple_of(8), 0);
    out.extend_from_slice(data);
    Ok(out)
}

/// Reads an inflated pack: its checked header and its data.
///
/// # Errors
/// On bad framing, an unknown schema or version, an axis in a0, or a
/// block outside the data.
pub fn decode(bytes: &[u8]) -> Result<(QuantityPack, &[u8]), PackError> {
    let rest = bytes
        .strip_prefix(MAGIC.as_slice())
        .ok_or(PackError::Framing("missing magic"))?;
    let (length, rest) = rest
        .split_first_chunk::<4>()
        .ok_or(PackError::Framing("missing header length"))?;
    let length = u32::from_le_bytes(*length) as usize;
    let json = rest
        .get(..length)
        .ok_or(PackError::Framing("header runs past the end"))?;
    let header: QuantityPack = serde_json::from_slice(json).map_err(PackError::Header)?;
    check_header(&header)?;
    let start = (12 + length).next_multiple_of(8);
    let padding = bytes
        .get(12 + length..start)
        .ok_or(PackError::Framing("padding runs past the end"))?;
    if padding.iter().any(|&b| b != 0) {
        return Err(PackError::Framing("padding is not zero"));
    }
    let data = bytes.get(start..).unwrap_or_default();
    check_blocks(&header, data.len())?;
    Ok((header, data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GeometryKey, PackItems, Quantity};

    fn header(version: &str, axis: Option<Axis>) -> QuantityPack {
        QuantityPack {
            schema: SCHEMA.into(),
            version: version.into(),
            geometry: GeometryKey {
                bundle_sha256: "a".repeat(64),
                board_id: "main".into(),
                materialization_schema: "kicad_monkey.materialization.a0".into(),
            },
            quantity: Quantity {
                name: "voltage_v".into(),
                unit: "V".into(),
            },
            value_range: None,
            grid: None,
            items: Some(PackItems {
                count: 2,
                indices_offset: 0,
                values_offset: 8,
                value_range: None,
                spans: None,
            }),
            axis,
        }
    }

    fn frequency(n: usize) -> Axis {
        Axis {
            name: "frequency".into(),
            unit: "Hz".into(),
            values: (0..n).map(|k| 1e6 * (k + 1) as f64).collect(),
        }
    }

    /// Indices 3 and 7, then `planes` runs of two float32 values.
    fn data(planes: usize) -> Vec<u8> {
        let mut out: Vec<u8> = [3_u32, 7].iter().flat_map(|i| i.to_le_bytes()).collect();
        for k in 0..planes {
            let v = k as f32;
            out.extend([v, v + 0.5].iter().flat_map(|x| x.to_le_bytes()));
        }
        out
    }

    #[test]
    fn a_pack_with_an_axis_round_trips_as_a1() {
        let original = header(VERSION_A1, Some(frequency(3)));
        let bytes = encode(&original, &data(3)).expect("encode");
        let (read, data_read) = decode(&bytes).expect("decode");
        assert_eq!(read, original);
        assert_eq!(planes(&read), 3);
        assert_eq!(data_read, data(3).as_slice());
    }

    #[test]
    fn a_pack_without_an_axis_is_written_and_read_as_a0() {
        let original = header(VERSION_A0, None);
        let bytes = encode(&original, &data(1)).expect("encode");
        let (read, _) = decode(&bytes).expect("decode");
        assert_eq!(read.version, "a0");
        assert_eq!(read, original);
    }

    #[test]
    fn a0_bytes_written_before_the_axis_existed_still_read() {
        // The a0 framing as the earlier writer produced it, header by hand.
        let json = br#"{"schema":"prism.sim.quantity-pack","version":"a0","geometry":{"bundle_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","board_id":"main","materialization_schema":"kicad_monkey.materialization.a0"},"quantity":{"name":"voltage_v","unit":"V"},"items":{"count":2,"indices_offset":0,"values_offset":8}}"#;
        let mut bytes = MAGIC.to_vec();
        bytes.extend(u32::try_from(json.len()).expect("len").to_le_bytes());
        bytes.extend_from_slice(json);
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        bytes.extend(data(1));
        let (read, _) = decode(&bytes).expect("decode");
        assert_eq!(read, header(VERSION_A0, None));
    }

    #[test]
    fn an_unknown_version_is_refused() {
        let mut unknown = header(VERSION_A1, None);
        unknown.version = "a2".into();
        // Framed by hand: encode refuses it too.
        assert!(matches!(
            encode(&unknown, &data(1)),
            Err(PackError::UnknownVersion(_))
        ));
        let json = serde_json::to_vec(&unknown).expect("json");
        let mut bytes = MAGIC.to_vec();
        bytes.extend(u32::try_from(json.len()).expect("len").to_le_bytes());
        bytes.extend_from_slice(&json);
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        bytes.extend(data(1));
        assert!(matches!(decode(&bytes), Err(PackError::UnknownVersion(v)) if v == "a2"));
    }

    #[test]
    fn an_axis_in_a0_and_a_wrong_version_for_the_axis_are_refused() {
        assert!(matches!(
            encode(&header(VERSION_A0, Some(frequency(2))), &data(2)),
            Err(PackError::Axis(_))
        ));
        assert!(matches!(
            encode(&header(VERSION_A1, None), &data(1)),
            Err(PackError::Axis(_))
        ));
        assert!(matches!(
            encode(&header(VERSION_A1, Some(frequency(0))), &data(1)),
            Err(PackError::Axis(_))
        ));
    }

    #[test]
    fn values_short_of_the_axis_planes_are_refused() {
        let bytes = encode(&header(VERSION_A0, None), &data(1)).expect("encode");
        assert!(decode(&bytes).is_ok());
        assert!(matches!(
            encode(&header(VERSION_A1, Some(frequency(3))), &data(2)),
            Err(PackError::Block(_))
        ));
    }

    #[test]
    fn bad_framing_is_refused() {
        assert!(matches!(decode(b"PRSQPK02"), Err(PackError::Framing(_))));
        let mut bytes = MAGIC.to_vec();
        bytes.extend(1000_u32.to_le_bytes());
        assert!(matches!(decode(&bytes), Err(PackError::Framing(_))));
    }
}
