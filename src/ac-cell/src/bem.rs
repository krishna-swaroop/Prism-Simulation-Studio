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
use std::sync::{LazyLock, Mutex};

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

/// `ring` running counter-clockwise when `ccw`, else clockwise; a
/// reversed ring keeps its first point.
fn turned(ring: &[Pt], ccw: bool) -> Vec<Pt> {
    if (signed_area(ring) > 0.0) == ccw || ring.is_empty() {
        ring.to_vec()
    } else {
        std::iter::once(ring[0])
            .chain(ring[1..].iter().rev().copied())
            .collect()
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
    [0, 1].iter().all(|&g| edges.iter().any(|e| e.2 == Some(g)))
}

/// Adds the contour `ring` (nm): its points with the closing one (in
/// metres) and its edges in their contact groups.
fn add_contour(m: &mut Mesh, ring: &[Pt], b: &Rect, side: usize) {
    let base = m.v.len();
    let closed: Vec<Pt> = ring.iter().chain(ring.first()).copied().collect();
    m.v.extend(closed.iter().map(|q| [q[0] * 1e-9, q[1] * 1e-9]));
    for (i, w) in closed.windows(2).enumerate() {
        let group = contact_group(w[0], w[1], b, side);
        m.e.push((base + i, base + i + 1, group));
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
        let (nv, ne) = (m.v.len(), m.e.len());
        for (k, ring) in poly.iter().enumerate() {
            if ring.is_empty() || signed_area(ring).abs() <= floor {
                continue;
            }
            add_contour(
                &mut m,
                &turned(&crate::tidy::simplify(ring, b, tol), k == 0),
                b,
                side,
            );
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

/// The double-layer and single-layer integrals of the panel `a → b` at
/// `x`, `−∫ ∂G/∂n` and `∫ G` with `G = −ln r / 2π`, exactly over the
/// straight panel.
fn layers(x: Pt, a: Pt, b: Pt) -> (f64, f64) {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l = d[0].hypot(d[1]);
    let t = [d[0] / l, d[1] / l];
    let r = [a[0] - x[0], a[1] - x[1]];
    let h = r[0] * t[1] - r[1] * t[0];
    let s = r[0] * t[0] + r[1] * t[1];
    let ah = h.abs();
    let at = if h == 0.0 {
        0.0
    } else {
        ((s + l) / ah).atan() - (s / ah).atan()
    };
    let double = if h == 0.0 {
        0.0
    } else {
        -at * h.signum() / TAU
    };
    let rho = (r[0] * r[0] + r[1] * r[1]) / (l * l);
    let at_term = if h == 0.0 { 0.0 } else { at * 2.0 * ah };
    let start = if s == 0.0 { 0.0 } else { rho.ln() * s };
    let single = -(at_term
        + (((2.0 * s / l + 1.0 + rho).ln() * (s + l) - start) - 2.0 * l)
        + (l * l).ln() * l)
        / (2.0 * TAU);
    (double, single)
}

/// The current into contact group 0 at potential 1, group 1 at 0, of the
/// mesh's panels: unknown the potential on free panels and the flux on
/// contact panels; `None` when the system is singular.
fn admittance(m: &Mesh) -> Option<f64> {
    let n = m.e.len();
    let ends: Vec<(Pt, Pt)> = m.e.iter().map(|&(i, j, _)| (m.v[i], m.v[j])).collect();
    let mid: Vec<Pt> = ends
        .iter()
        .map(|(a, b)| [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0])
        .collect();
    let lens: Vec<f64> = ends.iter().map(|&(a, b)| len(a, b)).collect();
    let mut a = vec![0.0; n * n];
    let mut rhs = vec![0.0; n];
    for (i, &x) in mid.iter().enumerate() {
        for (j, &(p, q)) in ends.iter().enumerate() {
            let group = m.e[j].2;
            if i == j {
                a[i * n + i] = if group.is_some() {
                    lens[i] * (LN_2 + 1.0 - lens[i].ln()) / TAU
                } else {
                    -0.5
                };
                continue;
            }
            let (double, single) = layers(x, p, q);
            a[i * n + j] = if group.is_some() { single } else { -double };
            if group == Some(0) {
                rhs[i] += double;
            }
        }
        if m.e[i].2 == Some(0) {
            rhs[i] += 0.5;
        }
    }
    let x = solve(a, rhs, n)?;
    let y: f64 = (0..n)
        .filter(|&e| m.e[e].2 == Some(0))
        .map(|e| lens[e] * x[e])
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

/// The conductance of a half-cell its copper covers whole: width over
/// length, exactly; `None` when it does not.
fn full(region: &Region, b: &Rect, side: usize) -> Option<f64> {
    let [poly] = region.as_slice() else {
        return None;
    };
    let [ring] = poly.as_slice() else {
        return None;
    };
    if signed_area(ring).abs() < b.area() {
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
    let local: Region = region
        .iter()
        .map(|poly| {
            poly.iter()
                .map(|ring| ring.iter().map(|p| [p[0] - x0, p[1] - y0]).collect())
                .collect()
        })
        .collect();
    let box_ = Rect {
        min_x: 0.0,
        min_y: 0.0,
        max_x: half.max_x - x0,
        max_y: half.max_y - y0,
    };
    let d = box_.max_x.min(box_.max_y);
    if let Some(g) = full(&local, &box_, side) {
        return Some(g);
    }
    let key = cache_key(&local, &box_, (side, floor));
    if let Some(g) = CACHE.lock().ok().and_then(|c| c.get(&key).copied()) {
        return g;
    }
    let g = mesh(&local, &box_, side, (floor, BEM_OUTLINE * d)).and_then(|m| {
        let d = d * 1e-9;
        let m = refine(m, BEM_PANEL * d);
        let m = drop_short(m, (0.1 * BEM_PANEL).min(BEM_CLEANUP) * d);
        admittance(&m)
    });
    if let Ok(mut c) = CACHE.lock() {
        c.insert(key, g);
    }
    g
}

/// Solved half-cells ([`half_cell`]) by their outline in the half box's
/// frame, with the box and the solve's options.
static CACHE: LazyLock<Mutex<HashMap<u128, Option<f64>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Empties the half-cell cache: each run starts with its own.
pub(crate) fn clear_cache() {
    CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}

/// [`CACHE`]'s key: a 128-bit digest ([`Digest`]) of the options, the box,
/// then each polygon's rings as their lengths and exact coordinates.
fn cache_key(region: &Region, half: &Rect, (side, floor): (usize, f64)) -> u128 {
    let mut w = Digest::default();
    for x in [
        side as u64,
        floor.to_bits(),
        half.max_x.to_bits(),
        half.max_y.to_bits(),
    ] {
        w.add(x);
    }
    for poly in region {
        w.add(u64::MAX);
        for ring in poly {
            w.add(ring.len() as u64);
            for p in ring {
                w.add(p[0].to_bits());
                w.add(p[1].to_bits());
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
