//! `prism.sim.mesh-pack` a0: one mesh of
//! triangles and/or quads, the copper of each layer inside its elements as
//! triangles, optional per-element fields (of the mesh, and per layer) and
//! vectors, and markers. Shared by the engines that write packs and by the
//! checker.
//!
//! Framing as the quantity pack (`sim_contracts::quantity_pack`): inflated,
//! the 8 bytes [`MAGIC`], a little-endian u32 header length, the UTF-8 JSON
//! header, zero padding to a multiple of 8, then the data; every array sits
//! at an 8-aligned offset from the start of the data. The file is zlib
//! (RFC 1950) over the whole. Lengths are integer nanometres in the bundle's
//! frame.
//!
//! The header is plain JSON ([`serde_json::Value`]): the format is a0 and
//! still moving, and readers ignore keys they do not know.

mod check;

pub use check::{check, inflate};

use serde_json::{Value, json};
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};
use std::collections::HashMap;

/// Leading bytes of an inflated pack.
pub const MAGIC: &[u8; 8] = b"PRSMSH01";
/// Schema id of the header.
pub const SCHEMA: &str = "prism.sim.mesh-pack";
/// Header version.
pub const VERSION: &str = "a0";
/// Largest sagitta of one tessellated arc step, metres.
pub const SAGITTA_M: f64 = 1e-6;
/// Largest arc step, radians (10°).
pub const MAX_STEP: f64 = 0.1745;

/// A point in integer nanometres.
pub type Nm = [i32; 2];

/// Rounds a point given in nanometres.
#[must_use]
pub fn nm(p: [f64; 2]) -> Nm {
    [p[0].round() as i32, p[1].round() as i32]
}

/// The data area: every array at an 8-aligned offset.
#[derive(Default)]
pub struct Data {
    pub bytes: Vec<u8>,
}

impl Data {
    fn put(&mut self, b: impl Iterator<Item = u8>) -> usize {
        self.bytes.resize(self.bytes.len().next_multiple_of(8), 0);
        let at = self.bytes.len();
        self.bytes.extend(b);
        at
    }

    /// int32 x, y per point; returns the offset.
    pub fn pts(&mut self, v: &[Nm]) -> usize {
        self.put(v.iter().flatten().flat_map(|x| x.to_le_bytes()))
    }

    pub fn u32s(&mut self, v: &[u32]) -> usize {
        self.put(v.iter().flat_map(|x| x.to_le_bytes()))
    }

    pub fn f32s(&mut self, v: &[f32]) -> usize {
        self.put(v.iter().flat_map(|x| x.to_le_bytes()))
    }

    /// An `element_fields` entry.
    pub fn field(&mut self, name: &str, unit: &str, v: &[f32]) -> Value {
        json!({"name": name, "unit": unit, "dtype": "f32", "offset": self.f32s(v)})
    }
}

/// Inflated pack bytes.
#[must_use]
pub fn encode(header: &Value, data: &[u8]) -> Vec<u8> {
    let json = serde_json::to_vec(header).unwrap_or_default();
    let mut out = MAGIC.to_vec();
    out.extend((json.len() as u32).to_le_bytes());
    out.extend(&json);
    out.resize(out.len().next_multiple_of(8), 0);
    out.extend(data);
    out
}

/// zlib (RFC 1950) of inflated pack bytes.
#[must_use]
pub fn deflate(inflated: &[u8]) -> Vec<u8> {
    miniz_oxide::deflate::compress_to_vec_zlib(inflated, 6)
}

/// The pack file of a header and its data.
#[must_use]
pub fn pack(header: &Value, data: &[u8]) -> Vec<u8> {
    deflate(&encode(header, data))
}

/// Points of an arc from `a` (included) to `b` (excluded), in the caller's
/// length unit (`unit_m` metres per unit): every arc point exact and, between
/// each two, one point that gives the polygon the arc's area; each step has a
/// sagitta of at most [`SAGITTA_M`], so every point is within it of the arc.
#[must_use]
pub fn arc_points(
    centre: [f64; 2],
    r: f64,
    (t0, sweep): (f64, f64),
    (a, b): ([f64; 2], [f64; 2]),
    unit_m: f64,
) -> Vec<[f64; 2]> {
    let sag = SAGITTA_M / unit_m;
    let step = if r > sag {
        (2.0 * (1.0 - sag / r).acos()).min(MAX_STEP)
    } else {
        MAX_STEP
    };
    let n = ((sweep.abs() / step).ceil() as usize).clamp(1, 4096);
    let phi = sweep.abs() / n as f64;
    let seg = 0.5 * r * r * (phi - phi.sin());
    let on = |s: f64| {
        let t = t0 + sweep * s;
        [centre[0] + r * t.cos(), centre[1] + r * t.sin()]
    };
    let at = |k: usize| match k {
        0 => a,
        k if k == n => b,
        k => on(k as f64 / n as f64),
    };
    let mut out = Vec::with_capacity(2 * n);
    for k in 0..n {
        let (p, q) = (at(k), at(k + 1));
        out.push(p);
        let l = (q[0] - p[0]).hypot(q[1] - p[1]);
        let mid = [(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0];
        let top = on((k as f64 + 0.5) / n as f64);
        let h = (top[0] - mid[0]).hypot(top[1] - mid[1]);
        if l > 0.0 && h > 0.0 {
            let t = (2.0 * seg / l) / h;
            out.push([
                mid[0] + t * (top[0] - mid[0]),
                mid[1] + t * (top[1] - mid[1]),
            ]);
        }
    }
    out
}

/// Twice the signed area of an integer triangle.
#[must_use]
pub fn area2(t: [Nm; 3]) -> i64 {
    let d = |k: usize, j: usize| i64::from(t[k][j]) - i64::from(t[0][j]);
    d(1, 0) * d(2, 1) - d(1, 1) * d(2, 0)
}

fn inside(loops: &[Vec<[f64; 2]>], p: [f64; 2]) -> bool {
    let mut odd = false;
    for lp in loops {
        for k in 0..lp.len() {
            let (a, b) = (lp[k], lp[(k + 1) % lp.len()]);
            if (a[1] > p[1]) != (b[1] > p[1]) {
                let x = a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
                if x > p[0] {
                    odd = !odd;
                }
            }
        }
    }
    odd
}

/// A loop rounded to whole nanometres, without repeated points.
fn rounded(lp: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut v: Vec<[f64; 2]> = Vec::with_capacity(lp.len());
    for p in lp {
        let f = nm(*p).map(f64::from);
        if v.last() != Some(&f) {
            v.push(f);
        }
    }
    while v.len() > 1 && v.first() == v.last() {
        v.pop();
    }
    v
}

/// The Delaunay triangulation with every edge of the loops in it, but for one
/// that crosses an earlier one. Loops are simple before rounding, so such an
/// edge is a rounding step out of place.
fn constrained(loops: &[Vec<[f64; 2]>]) -> ConstrainedDelaunayTriangulation<Point2<f64>> {
    let mut cdt = ConstrainedDelaunayTriangulation::<Point2<f64>>::new();
    for lp in loops {
        let hs: Vec<_> = lp
            .iter()
            .filter_map(|p| cdt.insert(Point2::new(p[0], p[1])).ok())
            .collect();
        for k in 0..hs.len() {
            let (h0, h1) = (hs[k], hs[(k + 1) % hs.len()]);
            if h0 != h1 {
                cdt.try_add_constraint(h0, h1);
            }
        }
    }
    cdt
}

/// Triangles (integer nm corners, counter-clockwise, positive area) of the
/// even-odd interior of `loops` (nanometres), by a constrained Delaunay
/// triangulation; and the count of triangles dropped as degenerate after
/// rounding.
#[must_use]
pub fn triangulate(loops: &[Vec<[f64; 2]>]) -> (Vec<[Nm; 3]>, usize) {
    let q: Vec<Vec<[f64; 2]>> = loops
        .iter()
        .map(|lp| rounded(lp))
        .filter(|v| v.len() >= 3)
        .collect();
    let mut out = Vec::new();
    let mut dropped = 0;
    for f in constrained(&q).inner_faces() {
        let v = f.vertices().map(|h| {
            let p = h.position();
            [p.x, p.y]
        });
        let c = [
            (v[0][0] + v[1][0] + v[2][0]) / 3.0,
            (v[0][1] + v[1][1] + v[2][1]) / 3.0,
        ];
        if !inside(&q, c) {
            continue;
        }
        let t = v.map(nm);
        if area2(t) > 0 {
            out.push(t);
        } else {
            dropped += 1;
        }
    }
    (out, dropped)
}

/// The `piece_*` arrays of one layer (or of the `domain` entry) as they
/// are built: shared vertices, triangles, owning element, piece id.
#[derive(Default)]
pub struct Pieces {
    pub verts: Vec<Nm>,
    index: HashMap<Nm, u32>,
    pub tris: Vec<u32>,
    pub elem: Vec<u32>,
    pub pid: Vec<u32>,
    /// Pieces or triangles dropped as degenerate after rounding.
    pub dropped: usize,
}

impl Pieces {
    fn vert(&mut self, p: Nm) -> u32 {
        let n = self.verts.len() as u32;
        *self.index.entry(p).or_insert_with(|| {
            self.verts.push(p);
            n
        })
    }

    /// Adds one triangle; reorders a clockwise one, drops a degenerate one.
    pub fn tri(&mut self, t: [Nm; 3], elem: usize, pid: usize) {
        let t = match area2(t) {
            a if a > 0 => t,
            a if a < 0 => [t[0], t[2], t[1]],
            _ => {
                self.dropped += 1;
                return;
            }
        };
        for p in t {
            let k = self.vert(p);
            self.tris.push(k);
        }
        self.elem.push(elem as u32);
        self.pid.push(pid as u32);
    }

    /// Adds the triangulated interior of `loops` (nanometres).
    pub fn polygon(&mut self, loops: &[Vec<[f64; 2]>], elem: usize, pid: usize) {
        let (ts, dropped) = triangulate(loops);
        if ts.is_empty() {
            self.dropped += 1;
        }
        self.dropped += dropped;
        for t in ts {
            self.tri(t, elem, pid);
        }
    }

    /// Writes the arrays; returns the header entry (with `extra` merged in).
    pub fn write(&self, d: &mut Data, extra: Value) -> Value {
        let mut v = json!({
            "piece_vertices": {"count": self.verts.len(), "offset": d.pts(&self.verts)},
            "piece_triangles": {"count": self.elem.len(), "offset": d.u32s(&self.tris)},
            "piece_element": {"offset": d.u32s(&self.elem)},
            "piece_id": {"offset": d.u32s(&self.pid)},
            "dropped_degenerate": self.dropped,
        });
        if let (Some(o), Value::Object(e)) = (v.as_object_mut(), extra) {
            o.extend(e);
        }
        v
    }
}
