//! The conductance of a half-cell's copper between its two contacts, by a
//! boundary-element solve: constant panels, collocation at their
//! midpoints, `G = −ln r / 2π`. Copper covering the whole half-cell needs
//! no solve (`full`).
//!
//! A half-cell is the part of a cell between its centre line and one side.
//! Its copper is meshed piece by piece (an outer contour and its holes):
//! every contour edge is classed by its two end points against the half
//! box (`edge_class`); edges on the outer side form contact group 0,
//! edges on the centre line group 1. A piece is meshed only when it has
//! both groups; the kept pieces are solved together. Each edge is cut into
//! `⌈l / (r d)⌉` equal panels (`r` = [`BEM_PANEL`], `d` the half box's
//! smaller side), panels shorter than `ε d` dropped with their ends joined,
//! and the conductance is the current into group 0 held at 1 with group 1
//! at 0 (every other edge carries none), in sheet units.

use crate::policy::{BEM_CLEANUP, BEM_OUTLINE, BEM_PANEL};
use board_model::poly::{Pt, Rect, Region};
use std::collections::HashMap;
use std::f64::consts::{LN_2, TAU};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{LazyLock, Mutex};

/// Identity hasher for already-avalanched 128-bit `Digest` keys.
#[derive(Default)]
struct DigestHasher(u64);

impl Hasher for DigestHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(*b);
        }
    }
    fn write_u128(&mut self, i: u128) {
        self.0 = i as u64 ^ (i >> 64) as u64;
    }
}

type DigestMap = HashMap<u128, f64, BuildHasherDefault<DigestHasher>>;
const CACHE_SHARDS: usize = 64;

/// Which way a half-cell carries current: along x or along y.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
}

/// The class of the edge `p → q` against the box `b` (compared exactly):
/// 0 when both ends are at or past its high x, 1 its high y, 2 its low x,
/// 3 its low y, a later test taking over from an earlier one; `None`
/// otherwise. An edge along a side wall takes that wall's class.
fn edge_class(p: Pt, q: Pt, b: &Rect) -> Option<usize> {
    let mut class = None;
    if p[0] >= b.max_x && q[0] >= b.max_x {
        class = Some(0);
    }
    if p[1] >= b.max_y && q[1] >= b.max_y {
        class = Some(1);
    }
    if p[0] <= b.min_x && q[0] <= b.min_x {
        class = Some(2);
    }
    if p[1] <= b.min_y && q[1] <= b.min_y {
        class = Some(3);
    }
    class
}

/// The half-cell mesh: vertices (m) and edges (vertex indices) with their
/// contact group.
#[derive(Default)]
struct Mesh {
    v: Vec<Pt>,
    e: Vec<(usize, usize, Option<u8>)>,
}

/// The signed area of an open ring.
fn signed_area(ring: &[Pt]) -> f64 {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let (p, q) = (ring[i], ring[(i + 1) % n]);
            p[0] * q[1] - q[0] * p[1]
        })
        .sum::<f64>()
        / 2.0
}

/// Reverses `ring` in place when its orientation differs from `ccw`,
/// keeping its first point.
fn turn_in_place(ring: &mut [Pt], ccw: bool) {
    if !ring.is_empty() && (signed_area(ring) > 0.0) != ccw {
        ring[1..].reverse();
    }
}

/// The contact group of the edge `p → q` in the half box `b` toward
/// `side`: 0 on the outer side, 1 on the centre line, `None` elsewhere.
fn contact_group(p: Pt, q: Pt, b: &Rect, side: usize) -> Option<u8> {
    let class = edge_class(p, q, b)?;
    if class == side {
        Some(0)
    } else {
        (class == (side + 2) % 4).then_some(1)
    }
}

/// Whether `edges` hold both contact groups.
fn touches_both(edges: &[(usize, usize, Option<u8>)]) -> bool {
    let (mut has0, mut has1) = (false, false);
    for e in edges {
        match e.2 {
            Some(0) => has0 = true,
            Some(1) => has1 = true,
            _ => {}
        }
        if has0 && has1 {
            return true;
        }
    }
    false
}

/// Whether an outer ring reaches both contact lines of `b` along `side`.
fn outer_spans_contacts(ring: &[Pt], b: &Rect, side: usize) -> bool {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    if side.is_multiple_of(2) {
        for p in ring {
            lo = lo.min(p[0]);
            hi = hi.max(p[0]);
        }
        lo <= b.min_x && hi >= b.max_x
    } else {
        for p in ring {
            lo = lo.min(p[1]);
            hi = hi.max(p[1]);
        }
        lo <= b.min_y && hi >= b.max_y
    }
}

/// Adds the contour `ring` (nm): its points with the closing one (in
/// metres) and its edges in their contact groups.
fn add_contour(m: &mut Mesh, ring: &[Pt], b: &Rect, side: usize) {
    let n = ring.len();
    if n == 0 {
        return;
    }
    let base = m.v.len();
    m.v.reserve(n + 1);
    for p in ring {
        m.v.push([p[0] * 1e-9, p[1] * 1e-9]);
    }
    m.v.push([ring[0][0] * 1e-9, ring[0][1] * 1e-9]);
    m.e.reserve(n);
    for i in 0..n {
        let p = ring[i];
        let q = ring[(i + 1) % n];
        m.e.push((base + i, base + i + 1, contact_group(p, q, b, side)));
    }
}

/// The mesh of `region` (nm) in the half box `b` (whole nm) toward `side`:
/// per piece, each contour whose area is above `floor` (nm²), outer ones
/// counter-clockwise and holes clockwise, its stored points with the
/// closing one (in metres) and its edges; the piece kept only when it has
/// edges of both groups. `None` when no piece is kept.
fn mesh(region: &Region, b: &Rect, side: usize, (floor, tol): (f64, f64)) -> Option<Mesh> {
    let mut m = Mesh::default();
    for poly in region {
        let Some(outer) = poly.first() else {
            continue;
        };
        if outer.is_empty()
            || signed_area(outer).abs() <= floor
            || !outer_spans_contacts(outer, b, side)
        {
            continue;
        }
        let (nv, ne) = (m.v.len(), m.e.len());
        for (k, ring) in poly.iter().enumerate() {
            if ring.is_empty() || (k > 0 && signed_area(ring).abs() <= floor) {
                continue;
            }
            let mut simp = crate::tidy::simplify(ring, b, tol);
            turn_in_place(&mut simp, k == 0);
            add_contour(&mut m, &simp, b, side);
        }
        if !touches_both(&m.e[ne..]) {
            m.v.truncate(nv);
            m.e.truncate(ne);
        }
    }
    touches_both(&m.e).then_some(m)
}

fn len(a: Pt, b: Pt) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

/// Each edge of length `l` cut into `⌈l / sp⌉` equal edges in its group,
/// the new vertices appended.
fn refine(m: Mesh, sp: f64) -> Mesh {
    let mut v = m.v;
    let mut e = Vec::with_capacity(m.e.len());
    for &(i, j, g) in &m.e {
        let (a, b) = (v[i], v[j]);
        // an edge a whole number of panels long takes that number
        let k = (len(a, b) / sp - 1e-6).ceil() as usize;
        let mut prev = i;
        for t in 1..k.max(1) {
            let f = t as f64 / k as f64;
            v.push([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]);
            e.push((prev, v.len() - 1, g));
            prev = v.len() - 1;
        }
        e.push((prev, j, g));
    }
    Mesh { v, e }
}

/// Edges shorter than `eps` (strict) dropped, their ends joined: every
/// vertex of a joined set becomes the set's lowest-numbered one.
fn drop_short(m: Mesh, eps: f64) -> Mesh {
    let eps2 = eps * eps;
    let has_short = m.e.iter().any(|&(i, j, _)| {
        let dx = m.v[j][0] - m.v[i][0];
        let dy = m.v[j][1] - m.v[i][1];
        dx * dx + dy * dy < eps2
    });
    if !has_short {
        return m;
    }
    let mut parent: Vec<usize> = (0..m.v.len()).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut keep = Vec::with_capacity(m.e.len());
    for &(i, j, g) in &m.e {
        if len(m.v[i], m.v[j]) < eps {
            let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
            if ri != rj {
                parent[ri.max(rj)] = ri.min(rj);
            }
        } else {
            keep.push((i, j, g));
        }
    }
    if keep.len() == m.e.len() {
        return m;
    }
    let e = keep
        .into_iter()
        .map(|(i, j, g)| (find(&mut parent, i), find(&mut parent, j), g))
        .collect();
    Mesh { v: m.v, e }
}

/// Precomputed per-panel geometry hoisted outside the `O(n²)` collocation loop.
struct Panel {
    a: Pt,
    t: Pt,
    l: f64,
    inv_l: f64,
    inv_l2: f64,
    ln_l2_l: f64,
    group: Option<u8>,
}

/// Double-layer integral `−∫ ∂G/∂n` of `panel` at `x` (free panels need no `ln`).
#[inline]
fn double_layer(x: Pt, p: &Panel) -> f64 {
    let rx = p.a[0] - x[0];
    let ry = p.a[1] - x[1];
    let h = rx * p.t[1] - ry * p.t[0];
    if h == 0.0 {
        return 0.0;
    }
    let s = rx * p.t[0] + ry * p.t[1];
    let ah = h.abs();
    let at = (p.l * ah).atan2(ah * ah + s * (s + p.l));
    -at * h.signum() / TAU
}

/// Double-layer and single-layer integrals `(−∫ ∂G/∂n, ∫ G)` of `panel` at `x`.
#[inline]
fn both_layers(x: Pt, p: &Panel) -> (f64, f64) {
    let rx = p.a[0] - x[0];
    let ry = p.a[1] - x[1];
    let h = rx * p.t[1] - ry * p.t[0];
    let s = rx * p.t[0] + ry * p.t[1];
    let ah = h.abs();
    let at = if h == 0.0 {
        0.0
    } else {
        (p.l * ah).atan2(ah * ah + s * (s + p.l))
    };
    let double = if h == 0.0 {
        0.0
    } else {
        -at * h.signum() / TAU
    };
    let rho = (rx * rx + ry * ry) * p.inv_l2;
    let at_term = if h == 0.0 { 0.0 } else { at * 2.0 * ah };
    let start = if s == 0.0 { 0.0 } else { rho.ln() * s };
    let single = -(at_term
        + (((2.0 * s * p.inv_l + 1.0 + rho).ln() * (s + p.l) - start) - 2.0 * p.l)
        + p.ln_l2_l)
        / (2.0 * TAU);
    (double, single)
}

/// Fills row `i` of the BEM collocation matrix and returns `rhs[i]`.
fn fill_collocation_row(i: usize, x: Pt, panels: &[Panel], row: &mut [f64]) -> f64 {
    let mut r = if panels[i].group == Some(0) { 0.5 } else { 0.0 };
    for (j, p) in panels.iter().enumerate() {
        if i == j {
            row[j] = if p.group.is_some() {
                p.l * (LN_2 + 1.0 - p.l.ln()) / TAU
            } else {
                -0.5
            };
        } else if let Some(g) = p.group {
            let (double, single) = both_layers(x, p);
            row[j] = single;
            if g == 0 {
                r += double;
            }
        } else {
            row[j] = -double_layer(x, p);
        }
    }
    r
}

/// The current into contact group 0 at potential 1, group 1 at 0, of the
/// mesh's panels: unknown the potential on free panels and the flux on
/// contact panels; `None` when the system is singular.
fn admittance(m: &Mesh) -> Option<f64> {
    let n = m.e.len();
    let mut mid = Vec::with_capacity(n);
    let mut panels = Vec::with_capacity(n);
    for &(i, j, group) in &m.e {
        let (a, b) = (m.v[i], m.v[j]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dy);
        let inv_l = 1.0 / l;
        mid.push([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]);
        panels.push(Panel {
            a,
            t: [dx * inv_l, dy * inv_l],
            l,
            inv_l,
            inv_l2: inv_l * inv_l,
            ln_l2_l: (l * l).ln() * l,
            group,
        });
    }
    let mut a = vec![0.0; n * n];
    let mut rhs = vec![0.0; n];
    for (i, &x) in mid.iter().enumerate() {
        rhs[i] = fill_collocation_row(i, x, &panels, &mut a[i * n..(i + 1) * n]);
    }
    let x = solve(a, rhs, n)?;
    let y: f64 = panels
        .iter()
        .zip(&x)
        .filter(|(p, _)| p.group == Some(0))
        .map(|(p, &v)| p.l * v)
        .sum();
    y.is_finite().then_some(y)
}

/// Systems above this many panels go to the blocked LU ([`solve_lu`]).
const LU_FROM: usize = 128;

/// `A x = b` by faer's partial-pivoting LU (`a` row-major).
fn solve_lu(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    use faer::linalg::solvers::Solve;
    // views of the caller's storage: the factorisation takes its own copy
    let m = faer::MatRef::from_row_major_slice(a, n, n);
    let r = faer::MatRef::from_column_major_slice(b, n, 1);
    let x = m.partial_piv_lu().solve(r);
    let out: Vec<f64> = (0..n).map(|i| x[(i, 0)]).collect();
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// `A x = b` by Gaussian elimination with partial pivoting (`a` row-major).
fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    if n > LU_FROM {
        return solve_lu(&a, &b, n);
    }
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))?;
        if a[p * n + k] == 0.0 {
            return None;
        }
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
            b.swap(k, p);
        }
        for i in k + 1..n {
            let f = a[i * n + k] / a[k * n + k];
            if f == 0.0 {
                continue;
            }
            for j in k..n {
                a[i * n + j] -= f * a[k * n + j];
            }
            b[i] -= f * b[k];
        }
    }
    for k in (0..n).rev() {
        let s: f64 = (k + 1..n).map(|j| a[k * n + j] * b[j]).sum();
        b[k] = (b[k] - s) / a[k * n + k];
    }
    Some(b)
}

/// The signed area of an open ring shifted by `(x0, y0)`.
fn signed_area_shifted(ring: &[Pt], x0: f64, y0: f64) -> f64 {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let (p, q) = (ring[i], ring[(i + 1) % n]);
            (p[0] - x0) * (q[1] - y0) - (q[0] - x0) * (p[1] - y0)
        })
        .sum::<f64>()
        / 2.0
}

/// The conductance of a half-cell its copper covers whole: width over
/// length, exactly; `None` when it does not.
fn full(region: &Region, (x0, y0): (f64, f64), b: &Rect, side: usize) -> Option<f64> {
    let [poly] = region.as_slice() else {
        return None;
    };
    let [ring] = poly.as_slice() else {
        return None;
    };
    if signed_area_shifted(ring, x0, y0).abs() < b.area() {
        return None;
    }
    let (w, h) = (b.max_x - b.min_x, b.max_y - b.min_y);
    Some(if side.is_multiple_of(2) { h / w } else { w / h })
}

/// The half-cell solve of `region` (nm) in the half box `half` (whole nm)
/// toward `side` (`0..4`: `+x, +y, −x, −y`), contours of area up to
/// `floor` (nm²) left out: the sheet conductance between the two contacts,
/// or `None` when no piece has both (`mesh`; the caller's area default
/// then applies).
#[must_use]
pub fn half_cell(region: &Region, half: &Rect, side: usize, floor: f64) -> Option<f64> {
    // solved in the half box's own frame (whole nanometres: exact), so the
    // same outline anywhere on the board, or on another layer, solves once
    let (x0, y0) = (half.min_x, half.min_y);
    let box_ = Rect {
        min_x: 0.0,
        min_y: 0.0,
        max_x: half.max_x - x0,
        max_y: half.max_y - y0,
    };
    if let Some(g) = full(region, (x0, y0), &box_, side) {
        return Some(g);
    }
    let key = cache_key(region, (x0, y0), &box_, (side, floor));
    let shard = &CACHE[(key as usize) & (CACHE_SHARDS - 1)];
    if let Some(v) = shard.lock().ok().and_then(|c| c.get(&key).copied()) {
        return (!v.is_nan()).then_some(v);
    }
    let local: Region = region
        .iter()
        .map(|poly| {
            poly.iter()
                .map(|ring| ring.iter().map(|p| [p[0] - x0, p[1] - y0]).collect())
                .collect()
        })
        .collect();
    let d = box_.max_x.min(box_.max_y);
    let g = mesh(&local, &box_, side, (floor, BEM_OUTLINE * d)).and_then(|m| {
        let d = d * 1e-9;
        let m = refine(m, BEM_PANEL * d);
        let m = drop_short(m, (0.1 * BEM_PANEL).min(BEM_CLEANUP) * d);
        admittance(&m)
    });
    if let Ok(mut c) = shard.lock() {
        c.insert(key, g.unwrap_or(f64::NAN));
    }
    g
}

/// Solved half-cells ([`half_cell`]) sharded across 64 locks (`NaN` = `None`).
static CACHE: LazyLock<[Mutex<DigestMap>; CACHE_SHARDS]> =
    LazyLock::new(|| std::array::from_fn(|_| Mutex::new(DigestMap::default())));

/// Empties the half-cell cache: each run starts with its own.
pub(crate) fn clear_cache() {
    for shard in CACHE.iter() {
        let mut c = shard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *c = DigestMap::default();
    }
}

/// [`CACHE`]'s key: a 128-bit digest ([`Digest`]) of the options, the box,
/// then each polygon's rings shifted by `(x0, y0)` without allocating.
fn cache_key(
    region: &Region,
    (x0, y0): (f64, f64),
    box_: &Rect,
    (side, floor): (usize, f64),
) -> u128 {
    let mut w = Digest::default();
    for x in [
        side as u64,
        floor.to_bits(),
        box_.max_x.to_bits(),
        box_.max_y.to_bits(),
    ] {
        w.add(x);
    }
    for poly in region {
        w.add(u64::MAX);
        for ring in poly {
            w.add(ring.len() as u64);
            for p in ring {
                w.add((p[0] - x0).to_bits());
                w.add((p[1] - y0).to_bits());
            }
        }
    }
    w.finish()
}

/// A 128-bit digest of a word sequence: two independent 64-bit
/// multiply-rotate lanes, each word mixed into both, finished with a
/// full avalanche. Two half-cells collide only by a 2⁻¹²⁸ chance.
struct Digest {
    a: u64,
    b: u64,
    len: u64,
}

impl Default for Digest {
    fn default() -> Self {
        Self {
            a: 0x243f_6a88_85a3_08d3,
            b: 0x1319_8a2e_0370_7344,
            len: 0,
        }
    }
}

impl Digest {
    fn add(&mut self, w: u64) {
        self.a = (self.a ^ w)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(31);
        self.b = (self.b ^ w.rotate_left(17))
            .wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
            .rotate_left(29);
        self.len += 1;
    }

    fn finish(self) -> u128 {
        let mix = |mut z: u64| {
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let a = mix(self.a ^ self.len);
        let b = mix(self.b ^ a);
        u128::from(a) << 64 | u128::from(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use board_model::poly;

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Pt> {
        vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    const HALF: Rect = Rect {
        min_x: 0.0,
        min_y: 0.0,
        max_x: 750_000.0,
        max_y: 1_500_000.0,
    };

    /// Toward `+x` (side 0) in [`HALF`].
    fn g(r: &Region) -> Option<f64> {
        half_cell(r, &HALF, 0, 0.0)
    }

    #[test]
    fn a_full_half_cell_is_exact_and_strips_are_close() {
        let whole = rect(0.0, 0.0, 750_000.0, 1_500_000.0);
        assert_eq!(g(&vec![vec![whole]]), Some(2.0));
        // a strip conducts as its width over its length; five panels per
        // smaller side read high by a few percent
        for (w, tol) in [(1_200_000.0, 0.02), (300_000.0, 0.04)] {
            let strip = g(&vec![vec![rect(0.0, 100_000.0, 750_000.0, 100_000.0 + w)]]).unwrap();
            let exact = w / 750_000.0;
            assert!(
                strip > exact && strip < exact * (1.0 + tol),
                "{strip} {exact}"
            );
        }
    }

    #[test]
    fn an_edge_of_whole_panels_takes_that_many() {
        let m = Mesh {
            v: vec![[0.0, 0.0], [7.5e-4, 0.0], [7.5e-4, 3.1e-4]],
            e: vec![(0, 1, None), (1, 2, None)],
        };
        let r = refine(m, BEM_PANEL * 7.5e-4);
        assert_eq!(r.e.len(), 5 + 3);
    }

    #[test]
    fn a_piece_missing_either_contact_is_dropped_with_its_copper() {
        // touches only the outer side: no mesh (the caller's default)
        assert_eq!(
            g(&vec![vec![rect(300_000.0, 0.0, 750_000.0, 1_500_000.0)]]),
            None
        );
        // a floating island beside a conducting strip changes nothing
        let strip = vec![rect(0.0, 0.0, 750_000.0, 500_000.0)];
        let island = vec![rect(100_000.0, 800_000.0, 600_000.0, 1_200_000.0)];
        let (a, b) = (
            g(&vec![strip.clone()]).unwrap(),
            g(&vec![strip, island]).unwrap(),
        );
        assert!((a - b).abs() < 1e-12 * a, "{a} {b}");
    }

    #[test]
    fn edges_on_a_side_wall_take_the_wall_and_later_tests_win() {
        let b = HALF;
        // along the low y wall, touching the high x line at one end: S
        assert_eq!(edge_class([0.0, 0.0], [750_000.0, 0.0], &b), Some(3));
        // on the high x line, both ends also on the low y line: S wins
        assert_eq!(edge_class([750_000.0, 0.0], [750_000.0, 0.0], &b), Some(3));
        assert_eq!(
            edge_class([750_000.0, 10.0], [750_000.0, 20.0], &b),
            Some(0)
        );
        assert_eq!(edge_class([10.0, 10.0], [20.0, 20.0], &b), None);
    }

    #[test]
    fn a_hole_lowers_the_conductance() {
        let full = vec![vec![rect(0.0, 0.0, 750_000.0, 1_500_000.0)]];
        let holed = poly::difference(
            &full,
            &vec![vec![rect(250_000.0, 500_000.0, 500_000.0, 1_000_000.0)]],
        )
        .unwrap();
        let (f, h) = (g(&full).unwrap(), g(&holed).unwrap());
        assert!(h < f && h > f * (1.0 - 1.0 / 3.0), "{h} {f}");
    }
}
