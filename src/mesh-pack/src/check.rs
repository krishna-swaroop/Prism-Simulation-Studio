//! Reads a pack back and checks it, for the tests of the engines that write
//! packs.

use crate::{MAGIC, SCHEMA, VERSION, area2};
use serde_json::{Value, json};

/// Relative tolerance of piece area against `exact_area_nm2` for packs whose
/// pieces are cut from exact copper (`background`, `quadtree`).
const AREA_TOL: f64 = 1e-6;
/// A piece vertex may lie this far outside its element (nm): rounding to
/// whole nanometres.
const OUTSIDE_TOL_NM: f64 = 2.0;

/// Header and data of inflated pack bytes.
///
/// # Errors
/// On bad framing or a header that is not JSON.
fn decode(bytes: &[u8]) -> Result<(Value, &[u8]), String> {
    let rest = bytes
        .strip_prefix(MAGIC.as_slice())
        .ok_or("missing magic")?;
    let (len, rest) = rest
        .split_first_chunk::<4>()
        .ok_or("missing header length")?;
    let len = u32::from_le_bytes(*len) as usize;
    let json = rest.get(..len).ok_or("header runs past the end")?;
    let header: Value = serde_json::from_slice(json).map_err(|e| e.to_string())?;
    let start = (12 + len).next_multiple_of(8);
    let pad = bytes
        .get(12 + len..start)
        .ok_or("padding runs past the end")?;
    if pad.iter().any(|&b| b != 0) {
        return Err("padding is not zero".into());
    }
    Ok((header, bytes.get(start..).unwrap_or_default()))
}

/// Inflates a pack file.
///
/// # Errors
/// When the bytes are not zlib.
pub fn inflate(z: &[u8]) -> Result<Vec<u8>, String> {
    miniz_oxide::inflate::decompress_to_vec_zlib(z).map_err(|e| format!("inflate: {e:?}"))
}

fn arr<'a>(
    data: &'a [u8],
    off: &Value,
    count: usize,
    width: usize,
    what: &str,
) -> Result<&'a [u8], String> {
    let o = off.as_u64().ok_or(format!("{what}: no offset"))? as usize;
    if !o.is_multiple_of(8) {
        return Err(format!("{what}: offset {o} not 8-aligned"));
    }
    data.get(o..o + 4 * count * width).ok_or(format!(
        "{what}: {count}×{width} at {o} past {}",
        data.len()
    ))
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

fn u32s(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l2 = d[0] * d[0] + d[1] * d[1];
    let t = if l2 > 0.0 {
        (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p[0] - a[0] - t * d[0]).hypot(p[1] - a[1] - t * d[1])
}

/// Distance from `p` to a convex polygon (either orientation), 0 inside.
fn poly_dist(c: &[[f64; 2]], p: [f64; 2]) -> f64 {
    let n = c.len();
    let side = |k: usize| {
        let (a, b) = (c[k], c[(k + 1) % n]);
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    };
    let s: Vec<f64> = (0..n).map(side).collect();
    if s.iter().all(|&v| v >= 0.0) || s.iter().all(|&v| v <= 0.0) {
        return 0.0;
    }
    (0..n)
        .map(|k| seg_dist(p, c[k], c[(k + 1) % n]))
        .fold(f64::INFINITY, f64::min)
}

fn count(v: &Value, what: &str) -> Result<usize, String> {
    v["count"]
        .as_u64()
        .map(|c| c as usize)
        .ok_or(format!("{what}.count"))
}

/// The area of the piece triangles `pt` (three indices each into the
/// points `v`, x and y in turn), and the farthest any corner lies outside
/// its element `el`. An error at the first triangle without positive area.
fn measure_pieces(
    v: &[i32],
    pt: &[u32],
    el: &[u32],
    elements: &[Vec<[f64; 2]>],
) -> Result<(f64, f64), String> {
    let mut area = 0.0f64;
    let mut outside = 0.0f64;
    for (p, &e) in el.iter().enumerate() {
        let c = [0, 1, 2].map(|j| {
            let k = pt[3 * p + j] as usize;
            [v[2 * k], v[2 * k + 1]]
        });
        let a2 = area2(c);
        if a2 <= 0 {
            return Err(format!("piece triangle {p} has area2 {a2}"));
        }
        area += a2 as f64 / 2.0;
        for q in c {
            outside = outside.max(poly_dist(&elements[e as usize], q.map(f64::from)));
        }
    }
    Ok((area, outside))
}

/// Checks one `piece_*` entry; its report.
fn check_pieces(
    data: &[u8],
    l: &Value,
    elements: &[Vec<[f64; 2]>],
    strict_area: bool,
    used: &mut [bool],
) -> Result<Value, String> {
    let name = l["slice_key"].as_str().unwrap_or("domain").to_string();
    let nv = count(&l["piece_vertices"], "piece_vertices")?;
    let np = count(&l["piece_triangles"], "piece_triangles")?;
    let v = i32s(arr(
        data,
        &l["piece_vertices"]["offset"],
        nv,
        2,
        "piece_vertices",
    )?);
    let pt = u32s(arr(
        data,
        &l["piece_triangles"]["offset"],
        np,
        3,
        "piece_triangles",
    )?);
    let el = u32s(arr(
        data,
        &l["piece_element"]["offset"],
        np,
        1,
        "piece_element",
    )?);
    arr(data, &l["piece_id"]["offset"], np, 1, "piece_id")?;
    for &e in &el {
        if let Some(u) = used.get_mut(e as usize) {
            *u = true;
        }
    }
    if let Some(bad) = pt.iter().find(|&&k| k as usize >= nv) {
        return Err(format!("{name}: piece vertex {bad} of {nv}"));
    }
    if let Some(bad) = el.iter().find(|&&k| k as usize >= elements.len()) {
        return Err(format!("{name}: piece element {bad} of {}", elements.len()));
    }
    let (area, outside) =
        measure_pieces(&v, &pt, &el, elements).map_err(|e| format!("{name}: {e}"))?;
    if outside > OUTSIDE_TOL_NM {
        return Err(format!(
            "{name}: a piece vertex is {outside} nm outside its element"
        ));
    }
    let rel = l["exact_area_nm2"].as_f64().map(|x| area / x - 1.0);
    if strict_area && rel.is_some_and(|r| r.abs() > AREA_TOL) {
        return Err(format!("{name}: piece area off by {rel:?} relative"));
    }
    Ok(
        json!({"slice_key": l["slice_key"], "net_key": l["net_key"], "piece_triangles": np,
        "piece_vertices": nv, "area_nm2": area, "area_rel_err": rel, "max_vertex_outside_nm": outside}),
    )
}

/// Every marker inside the mesh's box.
fn check_markers(markers: &[Value], lo: [f64; 2], hi: [f64; 2]) -> Result<(), String> {
    for m in markers {
        let (x, y) = (
            m["x"].as_f64().ok_or("marker x")?,
            m["y"].as_f64().ok_or("marker y")?,
        );
        if x < lo[0] || x > hi[0] || y < lo[1] || y > hi[1] {
            return Err(format!(
                "marker {} {} outside the mesh box",
                m["kind"], m["id"]
            ));
        }
    }
    Ok(())
}

/// Checks the header's schema, version, kind and group; the kind.
fn check_header(h: &Value) -> Result<&str, String> {
    if h["schema"] != SCHEMA || h["version"] != VERSION {
        return Err(format!("schema {} version {}", h["schema"], h["version"]));
    }
    let kind = h["kind"].as_str().unwrap_or_default();
    if !["background", "conforming", "quadtree"].contains(&kind) {
        return Err(format!("kind {kind}"));
    }
    if !h["group"].is_null() && !h["group"].is_string() {
        return Err("group is not a string".into());
    }
    Ok(kind)
}

/// The corners of every element: the triangles, then the quads.
fn read_elements(h: &Value, data: &[u8], nodes: &[[f64; 2]]) -> Result<Vec<Vec<[f64; 2]>>, String> {
    let n = nodes.len();
    let mut elements = Vec::new();
    for (key, width) in [("triangles", 3usize), ("quads", 4)] {
        if h[key].is_null() {
            continue;
        }
        let t = count(&h[key], key)?;
        let idx = u32s(arr(data, &h[key]["offset"], t, width, key)?);
        if let Some(bad) = idx.iter().find(|&&v| v as usize >= n) {
            return Err(format!("{key}: node {bad} of {n}"));
        }
        elements.extend(
            idx.chunks(width)
                .map(|e| e.iter().map(|&k| nodes[k as usize]).collect()),
        );
    }
    Ok(elements)
}

/// The polygon `c` has no area.
fn is_degenerate(c: &[[f64; 2]]) -> bool {
    let m = c.len();
    let a: f64 = (0..m)
        .map(|k| c[k][0] * c[(k + 1) % m][1] - c[(k + 1) % m][0] * c[k][1])
        .sum();
    a == 0.0
}

/// Smallest and largest corner of the box around `points`.
fn bounds(points: &[[f64; 2]]) -> ([f64; 2], [f64; 2]) {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in points {
        lo = [lo[0].min(p[0]), lo[1].min(p[1])];
        hi = [hi[0].max(p[0]), hi[1].max(p[1])];
    }
    (lo, hi)
}

/// Checks that each per-element array of `list` (`width` values for each
/// of `ne` elements) lies in the data; their count.
fn check_fields(
    data: &[u8],
    list: &Value,
    ne: usize,
    width: usize,
    what: &str,
) -> Result<usize, String> {
    let list = list.as_array().map_or(&[][..], Vec::as_slice);
    for f in list {
        let name = format!("{what} {}", f["name"]);
        arr(data, &f["offset"], ne, width, &name)?;
    }
    Ok(list.len())
}

/// Reads a pack file back and checks it: framing, schema and version,
/// 8-aligned offsets inside the data, node and piece indices in range,
/// elements non-degenerate, piece triangles of positive area and inside
/// their element, piece area against `exact_area_nm2` (to `AREA_TOL` for
/// `background` and `quadtree` packs, reported for `conforming`), field and
/// vector arrays in range, markers inside the mesh's box. The report, or
/// the first error.
///
/// # Errors
/// The first check that fails.
pub fn check(z: &[u8]) -> Result<Value, String> {
    let bytes = inflate(z)?;
    let (h, data) = decode(&bytes)?;
    let kind = check_header(&h)?;
    let n = count(&h["nodes"], "nodes")?;
    let nodes: Vec<[f64; 2]> = i32s(arr(data, &h["nodes"]["offset"], n, 2, "nodes")?)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| p.map(f64::from))
        .collect();
    let elements = read_elements(&h, data, &nodes)?;
    let ne = elements.len();
    let degenerate = elements.iter().filter(|c| is_degenerate(c)).count();
    if degenerate > 0 {
        return Err(format!("{degenerate} degenerate elements"));
    }
    let strict = kind != "conforming";
    let mut layers = Vec::new();
    let mut used = vec![false; ne];
    for l in h["layers"].as_array().ok_or("layers")? {
        let mut r = check_pieces(data, l, &elements, strict, &mut used)?;
        let fields = check_fields(data, &l["element_fields"], ne, 1, "layer field")?;
        let vectors = check_fields(data, &l["element_vectors"], ne, 2, "layer vector")?;
        r["element_fields"] = json!(fields);
        r["element_vectors"] = json!(vectors);
        layers.push(r);
    }
    let domain = if h["domain"].is_null() {
        Value::Null
    } else {
        check_pieces(data, &h["domain"], &elements, strict, &mut vec![false; ne])?
    };
    let empty = used.iter().filter(|u| !**u).count();
    if h["empty_elements"] != true && empty > 0 {
        return Err(format!(
            "{empty} elements hold no piece of any layer (empty_elements is not set)"
        ));
    }
    let nfields = check_fields(data, &h["element_fields"], ne, 1, "field")?;
    let markers = h["markers"].as_array().cloned().unwrap_or_default();
    let (lo, hi) = bounds(&nodes);
    check_markers(&markers, lo, hi)?;
    Ok(
        json!({"kind": kind, "group": h["group"], "nodes": n, "elements": ne,
        "triangles": h["triangles"]["count"], "quads": h["quads"]["count"],
        "layers": layers, "domain": domain, "markers": markers.len(), "fields": nfields,
        "empty_elements": empty}),
    )
}
