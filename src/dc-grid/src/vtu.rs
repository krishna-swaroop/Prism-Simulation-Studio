//! VTK XML unstructured grid (`.vtu`) of the solved discretization: one
//! polygon cell per fragment, in metres, at the depth of its slice
//! (Z up, so Z is minus the depth). Arrays are inline base64 binary with
//! UInt32 byte-count headers. A fragment with holes is written as one
//! polygon joined to each hole by a zero-width cut.

use crate::cutcell::NM_PER_M;
use crate::mesh::Mesh;
use board_model::model::BoardModel;
use board_model::poly::{Polygon, Pt, Ring};
use std::fmt::Write;

/// A named per-fragment array.
pub struct CellArray<'a> {
    pub name: &'a str,
    pub values: &'a [f64],
}

const VTK_POLYGON: u8 = 7;

fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(char::from(TABLE[((n >> (18 - 6 * k)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Inline binary payload: a UInt32 byte count, then the data, base64 encoded.
fn payload(data: &[u8]) -> String {
    let mut bytes = u32::try_from(data.len())
        .unwrap_or(u32::MAX)
        .to_le_bytes()
        .to_vec();
    bytes.extend_from_slice(data);
    base64(&bytes)
}

fn array(out: &mut String, kind: &str, name: &str, components: usize, data: &[u8]) {
    let _ = writeln!(
        out,
        r#"<DataArray type="{kind}" Name="{name}" NumberOfComponents="{components}" format="binary">{}</DataArray>"#,
        payload(data)
    );
}

fn le<T: Copy, const N: usize>(values: &[T], bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&v| bytes(v)).collect()
}

/// The outline as one ring, holes spliced in through their nearest vertices.
fn keyhole(polygon: &Polygon) -> Ring {
    let mut rings = polygon.iter();
    let mut ring: Ring = rings.next().cloned().unwrap_or_default();
    for hole in rings {
        let mut best = (0usize, 0usize, f64::INFINITY);
        for (i, a) in ring.iter().enumerate() {
            for (j, b) in hole.iter().enumerate() {
                let d = (a[0] - b[0]).hypot(a[1] - b[1]);
                if d < best.2 {
                    best = (i, j, d);
                }
            }
        }
        let (i, j, _) = best;
        let mut spliced: Vec<Pt> = ring[..=i].to_vec();
        spliced.extend(hole[j..].iter().chain(&hole[..=j]));
        spliced.extend_from_slice(&ring[i..]);
        ring = spliced;
    }
    ring
}

/// Writes the mesh with `arrays` (one value per fragment) as `.vtu` text.
#[must_use]
pub fn write(model: &BoardModel, mesh: &Mesh, arrays: &[CellArray<'_>]) -> String {
    let mut points: Vec<f64> = Vec::new();
    let mut connectivity: Vec<i64> = Vec::new();
    let mut offsets: Vec<i64> = Vec::new();
    for fragment in &mesh.fragments {
        let plane = &model.planes[fragment.plane as usize];
        let z = -model
            .conductor(&plane.slice_key)
            .map_or(0.0, |c| c.mid_depth_m);
        for p in keyhole(&fragment.outline_nm(&mesh.grid)) {
            connectivity.push(i64::try_from(points.len() / 3).unwrap_or(i64::MAX));
            points.extend([p[0] / NM_PER_M, p[1] / NM_PER_M, z]);
        }
        offsets.push(i64::try_from(connectivity.len()).unwrap_or(i64::MAX));
    }
    let cells = mesh.fragments.len();
    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt32\">\n<UnstructuredGrid>\n");
    let _ = writeln!(
        out,
        r#"<Piece NumberOfPoints="{}" NumberOfCells="{cells}">"#,
        points.len() / 3
    );
    out.push_str("<Points>\n");
    array(
        &mut out,
        "Float64",
        "Points",
        3,
        &le(&points, f64::to_le_bytes),
    );
    out.push_str("</Points>\n<Cells>\n");
    array(
        &mut out,
        "Int64",
        "connectivity",
        1,
        &le(&connectivity, i64::to_le_bytes),
    );
    array(
        &mut out,
        "Int64",
        "offsets",
        1,
        &le(&offsets, i64::to_le_bytes),
    );
    array(&mut out, "UInt8", "types", 1, &vec![VTK_POLYGON; cells]);
    out.push_str("</Cells>\n<CellData>\n");
    let operation: Vec<i64> = mesh
        .operation_of
        .iter()
        .map(|o| o.map_or(-1, i64::from))
        .collect();
    array(
        &mut out,
        "Int64",
        "operation_index",
        1,
        &le(&operation, i64::to_le_bytes),
    );
    let unknown: Vec<i64> = mesh.unknown_of.iter().map(|&u| i64::from(u)).collect();
    array(
        &mut out,
        "Int64",
        "unknown",
        1,
        &le(&unknown, i64::to_le_bytes),
    );
    let plane: Vec<i32> = mesh
        .fragments
        .iter()
        .map(|f| i32::try_from(f.plane).unwrap_or(-1))
        .collect();
    array(&mut out, "Int32", "plane", 1, &le(&plane, i32::to_le_bytes));
    for a in arrays {
        array(
            &mut out,
            "Float64",
            a.name,
            1,
            &le(a.values, f64::to_le_bytes),
        );
    }
    out.push_str("</CellData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_known_vectors() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn keyhole_visits_every_hole_vertex() {
        let outer = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let hole = vec![[4.0, 4.0], [4.0, 6.0], [6.0, 6.0], [6.0, 4.0]];
        let ring = keyhole(&vec![outer, hole.clone()]);
        assert_eq!(ring.len(), 4 + 4 + 2);
        assert!(hole.iter().all(|v| ring.contains(v)));
    }
}
