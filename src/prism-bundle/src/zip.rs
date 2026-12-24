//! Deterministic zip archives.
//!
//! A `.prism` bundle is a plain zip so any tool can list and extract it.
//! The writer gives every member a CRC-32, a fixed DOS timestamp
//! (1980-01-01 00:00:00), UTF-8 names and no extra fields, and deflates
//! it (method 8) with one pinned compressor at one level, or stores it when
//! deflate would not shrink it. Identical members in
//! identical order therefore always give identical bytes. The reader accepts
//! exactly that subset: stored and deflated members, no zip64, no
//! encryption, no data descriptors.

use crate::error::BundleError;
use std::borrow::Cow;

const LOCAL_SIGNATURE: u32 = 0x0403_4b50;
const CENTRAL_SIGNATURE: u32 = 0x0201_4b50;
const END_SIGNATURE: u32 = 0x0605_4b50;
const LOCAL_HEADER_BYTES: usize = 30;
const CENTRAL_HEADER_BYTES: usize = 46;
const END_RECORD_BYTES: usize = 22;
/// Zip 2.0: the lowest version that knows stored and deflated members.
const VERSION: u16 = 20;
const METHOD_STORED: u16 = 0;
const METHOD_DEFLATED: u16 = 8;
/// miniz_oxide's level: 6 trades ratio and speed evenly on bundle members.
const DEFLATE_LEVEL: u8 = 6;
/// General-purpose flag bit 11: names are UTF-8.
const UTF8_NAMES: u16 = 0x0800;
/// DOS date for 1980-01-01 (year offset 0, month 1, day 1).
const FIXED_DATE: u16 = (1 << 5) | 1;
/// DOS time 00:00:00.
const FIXED_TIME: u16 = 0;

const CRC_TABLE: [u32; 256] = crc_table();

const fn crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut index = 0;
    while index < 256 {
        let mut value = index as u32;
        let mut bit = 0;
        while bit < 8 {
            value = if value & 1 == 1 {
                0xEDB8_8320 ^ (value >> 1)
            } else {
                value >> 1
            };
            bit += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
}

/// CRC-32 (IEEE 802.3, as zip uses it) of `bytes`.
#[must_use]
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for byte in bytes {
        let slot = usize::from((crc as u8) ^ byte);
        crc = CRC_TABLE[slot] ^ (crc >> 8);
    }
    !crc
}

/// One archive member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZipMember<'a> {
    /// Archive path, `/`-separated, relative.
    pub name: &'a str,
    /// Member bytes.
    pub data: &'a [u8],
}

/// A member as read back: borrowed when stored, owned once inflated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadMember<'a> {
    /// Archive path, `/`-separated, relative.
    pub name: &'a str,
    /// Member bytes, uncompressed.
    pub data: Cow<'a, [u8]>,
}

fn u16_of(value: usize, what: &'static str) -> Result<u16, BundleError> {
    u16::try_from(value).map_err(|_| BundleError::TooLarge(what))
}

fn u32_of(value: usize, what: &'static str) -> Result<u32, BundleError> {
    u32::try_from(value).map_err(|_| BundleError::TooLarge(what))
}

/// Check that `name` is a safe relative archive path.
pub(crate) fn check_member_name(name: &str) -> Result<(), BundleError> {
    let bad = name.is_empty()
        || name.starts_with('/')
        || name.contains('\\')
        || name.contains(':')
        || name
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..");
    if bad {
        return Err(BundleError::Archive(format!(
            "member name {name:?} is not a relative path"
        )));
    }
    Ok(())
}

struct Header {
    method: u16,
    crc: u32,
    compressed: u32,
    size: u32,
    name_length: u16,
}

fn put_common(out: &mut Vec<u8>, header: &Header) {
    for value in [VERSION, UTF8_NAMES, header.method, FIXED_TIME, FIXED_DATE] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in [header.crc, header.compressed, header.size] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&header.name_length.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
}

/// The bytes a member is written as, and its zip method.
fn encode(data: &[u8]) -> (u16, Cow<'_, [u8]>) {
    let deflated = miniz_oxide::deflate::compress_to_vec(data, DEFLATE_LEVEL);
    if deflated.len() < data.len() {
        (METHOD_DEFLATED, Cow::Owned(deflated))
    } else {
        (METHOD_STORED, Cow::Borrowed(data))
    }
}

/// Write `members`, in the given order, as a zip archive.
pub fn write_zip(members: &[ZipMember<'_>]) -> Result<Vec<u8>, BundleError> {
    let mut out = Vec::new();
    let mut central = Vec::with_capacity(members.len() * (CENTRAL_HEADER_BYTES + 32));
    for member in members {
        check_member_name(member.name)?;
        let (method, body) = encode(member.data);
        let header = Header {
            method,
            crc: crc32(member.data),
            compressed: u32_of(body.len(), "archive member")?,
            size: u32_of(member.data.len(), "archive member")?,
            name_length: u16_of(member.name.len(), "member name")?,
        };
        let offset = u32_of(out.len(), "archive")?;
        out.extend_from_slice(&LOCAL_SIGNATURE.to_le_bytes());
        put_common(&mut out, &header);
        out.extend_from_slice(member.name.as_bytes());
        out.extend_from_slice(&body);

        central.extend_from_slice(&CENTRAL_SIGNATURE.to_le_bytes());
        central.extend_from_slice(&VERSION.to_le_bytes());
        put_common(&mut central, &header);
        // Comment length, disk number, internal and external attributes.
        central.extend_from_slice(&[0; 10]);
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(member.name.as_bytes());
    }
    let count = u16_of(members.len(), "member count")?;
    let central_offset = u32_of(out.len(), "archive")?;
    let central_size = u32_of(central.len(), "central directory")?;
    out.extend_from_slice(&central);
    out.extend_from_slice(&END_SIGNATURE.to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&central_size.to_le_bytes());
    out.extend_from_slice(&central_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    u32_of(out.len(), "archive")?;
    Ok(out)
}

fn malformed(message: &str) -> BundleError {
    BundleError::Archive(message.to_owned())
}

fn read_u16(bytes: &[u8], at: usize) -> Result<u16, BundleError> {
    bytes
        .get(at..at + 2)
        .map(|field| u16::from_le_bytes([field[0], field[1]]))
        .ok_or_else(|| malformed("truncated archive"))
}

fn read_u32(bytes: &[u8], at: usize) -> Result<u32, BundleError> {
    bytes
        .get(at..at + 4)
        .map(|field| u32::from_le_bytes([field[0], field[1], field[2], field[3]]))
        .ok_or_else(|| malformed("truncated archive"))
}

fn read_usize(bytes: &[u8], at: usize) -> Result<usize, BundleError> {
    usize::try_from(read_u32(bytes, at)?).map_err(|_| BundleError::TooLarge("archive field"))
}

fn find_end_record(bytes: &[u8]) -> Result<usize, BundleError> {
    let last = bytes
        .len()
        .checked_sub(END_RECORD_BYTES)
        .ok_or_else(|| malformed("archive is shorter than an end record"))?;
    let first = last.saturating_sub(usize::from(u16::MAX));
    (first..=last)
        .rev()
        .find(|&at| read_u32(bytes, at).ok() == Some(END_SIGNATURE))
        .ok_or_else(|| malformed("no end-of-central-directory record"))
}

/// A central-directory entry's fields, checked as far as they go alone.
struct CentralEntry {
    method: u16,
    crc: u32,
    compressed: usize,
    size: usize,
    name_length: usize,
    skip: usize,
    local: usize,
}

fn central_entry(bytes: &[u8], central: usize) -> Result<CentralEntry, BundleError> {
    if read_u32(bytes, central)? != CENTRAL_SIGNATURE {
        return Err(malformed("bad central directory entry"));
    }
    let flags = read_u16(bytes, central + 8)?;
    let method = read_u16(bytes, central + 10)?;
    if !(method == METHOD_STORED || method == METHOD_DEFLATED) || flags & !UTF8_NAMES != 0 {
        return Err(malformed(
            "only stored or deflated members without flags are supported",
        ));
    }
    let entry = CentralEntry {
        method,
        crc: read_u32(bytes, central + 16)?,
        compressed: read_usize(bytes, central + 20)?,
        size: read_usize(bytes, central + 24)?,
        name_length: usize::from(read_u16(bytes, central + 28)?),
        skip: usize::from(read_u16(bytes, central + 30)?)
            + usize::from(read_u16(bytes, central + 32)?),
        local: read_usize(bytes, central + 42)?,
    };
    if method == METHOD_STORED && entry.compressed != entry.size {
        return Err(malformed("stored member sizes differ"));
    }
    Ok(entry)
}

/// The member's bytes from its stored `body`, inflated if need be and checked against its CRC.
fn member_data<'a>(
    name: &str,
    entry: &CentralEntry,
    body: &'a [u8],
) -> Result<Cow<'a, [u8]>, BundleError> {
    let data = if entry.method == METHOD_DEFLATED {
        let inflated = miniz_oxide::inflate::decompress_to_vec_with_limit(body, entry.size)
            .map_err(|_| BundleError::Archive(format!("{name} does not inflate")))?;
        if inflated.len() != entry.size {
            return Err(BundleError::Archive(format!(
                "{name} inflates to the wrong size"
            )));
        }
        Cow::Owned(inflated)
    } else {
        Cow::Borrowed(body)
    };
    if crc32(&data) != entry.crc {
        return Err(BundleError::Archive(format!("CRC mismatch in {name}")));
    }
    Ok(data)
}

fn read_member<'a>(
    bytes: &'a [u8],
    central: usize,
) -> Result<(ReadMember<'a>, usize), BundleError> {
    let entry = central_entry(bytes, central)?;
    let name_at = central + CENTRAL_HEADER_BYTES;
    let name = bytes
        .get(name_at..name_at + entry.name_length)
        .and_then(|raw| std::str::from_utf8(raw).ok())
        .ok_or_else(|| malformed("member name is not UTF-8"))?;
    check_member_name(name)?;
    let local = entry.local;
    if read_u32(bytes, local)? != LOCAL_SIGNATURE {
        return Err(malformed("bad local header"));
    }
    let data_at = local
        + LOCAL_HEADER_BYTES
        + usize::from(read_u16(bytes, local + 26)?)
        + usize::from(read_u16(bytes, local + 28)?);
    let body = bytes
        .get(data_at..data_at + entry.compressed)
        .ok_or_else(|| malformed("member data is truncated"))?;
    let data = member_data(name, &entry, body)?;
    let next = name_at + entry.name_length + entry.skip;
    Ok((ReadMember { name, data }, next))
}

/// Read every member of a zip archive, in central-directory order, inflating
/// deflated ones and verifying each CRC. Duplicate names are rejected.
pub fn read_zip(bytes: &[u8]) -> Result<Vec<ReadMember<'_>>, BundleError> {
    let end = find_end_record(bytes)?;
    let count = usize::from(read_u16(bytes, end + 10)?);
    let mut central = read_usize(bytes, end + 16)?;
    let mut members: Vec<ReadMember<'_>> = Vec::with_capacity(count);
    for _ in 0..count {
        let (member, next) = read_member(bytes, central)?;
        if members.iter().any(|seen| seen.name == member.name) {
            return Err(BundleError::Archive(format!(
                "duplicate member {}",
                member.name
            )));
        }
        members.push(member);
        central = next;
    }
    Ok(members)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn round_trips_members_in_order() {
        let members = [
            ZipMember {
                name: "bundle.json",
                data: b"{}",
            },
            ZipMember {
                name: "sources/a.kicad_sch",
                data: b"(kicad_sch)",
            },
            ZipMember {
                name: "empty.bin",
                data: b"",
            },
        ];
        let bytes = write_zip(&members).unwrap();
        let read = read_zip(&bytes).unwrap();
        assert_eq!(read.len(), members.len());
        for (back, member) in read.iter().zip(&members) {
            assert_eq!((back.name, back.data.as_ref()), (member.name, member.data));
        }
    }

    #[test]
    fn deflates_what_shrinks_and_stores_the_rest() {
        let text = "(kicad_pcb (net 1 \"GND\"))\n".repeat(2000);
        let members = [
            ZipMember {
                name: "board.kicad_pcb",
                data: text.as_bytes(),
            },
            ZipMember {
                name: "tiny",
                data: b"x",
            },
        ];
        let bytes = write_zip(&members).unwrap();
        assert!(bytes.len() < text.len() / 4, "{} bytes", bytes.len());
        assert_eq!(read_u16(&bytes, 8).unwrap(), METHOD_DEFLATED);
        assert_eq!(bytes, write_zip(&members).unwrap(), "deterministic");
        let read = read_zip(&bytes).unwrap();
        assert!(matches!(read[0].data, Cow::Owned(_)) && matches!(read[1].data, Cow::Borrowed(_)));
        assert_eq!(read[0].data.as_ref(), text.as_bytes());
    }

    #[test]
    fn output_is_deterministic_and_fixed_time() {
        let members = [ZipMember {
            name: "a.txt",
            data: b"hello",
        }];
        let first = write_zip(&members).unwrap();
        assert_eq!(first, write_zip(&members).unwrap());
        assert_eq!(read_u16(&first, 10).unwrap(), FIXED_TIME);
        assert_eq!(read_u16(&first, 12).unwrap(), FIXED_DATE);
        assert_eq!(read_u32(&first, 14).unwrap(), crc32(b"hello"));
    }

    #[test]
    fn detects_corruption_and_bad_names() {
        let members = [ZipMember {
            name: "a.txt",
            data: b"hello",
        }];
        let mut bytes = write_zip(&members).unwrap();
        let at = LOCAL_HEADER_BYTES + "a.txt".len();
        bytes[at] ^= 0xFF;
        assert!(matches!(read_zip(&bytes), Err(BundleError::Archive(m)) if m.contains("CRC")));
        for name in ["../x", "/abs", "a//b", "c:\\x", ""] {
            let bad = [ZipMember { name, data: b"" }];
            assert!(write_zip(&bad).is_err(), "{name}");
        }
        assert!(read_zip(b"PK").is_err());
    }

    #[test]
    fn rejects_duplicate_members() {
        let members = [
            ZipMember {
                name: "a",
                data: b"1",
            },
            ZipMember {
                name: "a",
                data: b"2",
            },
        ];
        let bytes = write_zip(&members).unwrap();
        assert!(read_zip(&bytes).is_err());
    }
}
