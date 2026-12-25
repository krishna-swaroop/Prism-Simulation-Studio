//! Edge fields at a plane edge that lies between two other planes.
//!
//! The gap model takes the field between two conductors as uniform up to the
//! edge of a conductor that ends between them. Near the edge of a plane `E`
//! (thickness `T`) between `U` above (gap `a`) and `D` below (gap `b`), part
//! of the field from `U` and `D` ends on `E`'s edge instead: per unit length
//! of edge, the `U`–`D` capacitance through the opening loses `ε δ_ud / H`
//! (`H = a + T + b`) and the `U`–`E` and `E`–`D` capacitances gain
//! `ε δ_ue / a` and `ε δ_ed / b`. The `δ` are lengths from the exact
//! conformal map of that cross-section (a plate of thickness `T` ending
//! between two parallel plates); for `T = 0` all three are
//! `((a+b) ln(a+b) − a ln a − b ln b) / π`.
//!
//! The terms go in as line masses `δ ∫ N_i N_j ds` along the gap regions'
//! boundaries, so they scale with each gap's own shunt coefficient. The
//! series (magnetic) term moves by the same `δ`: in a uniform cross-section
//! the inverse inductance per length scales as the capacitance, so the
//! stiffness takes `δ ∫ ∇N_i · ∇N_j ds` (to first order, the region's edge
//! moved by `δ`). Where an
//! opening is too small for the straight-edge result (an antipad), the terms
//! on its outline are scaled down until none exceeds its area: no coupling
//! through it and no more fringe than its area.

use crate::assembly::{Core, Gap, GapPiece, Regions};
use crate::kernel::curve::{BoxGrid, Curve, Pt, bbox_grow, dist, dot, intersect, sub};
use crate::kernel::mesh::BgMesh;
use crate::kernel::poly::{basis_at, gauss01};
use crate::kernel::shape::Conductor;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Distance across a boundary at which presence is sampled, metres.
const SIDE: f64 = 1e-7;

/// Below this fraction of `H` a plate is thin (closed form).
const THIN: f64 = 1e-6;

fn rule() -> &'static (Vec<f64>, Vec<f64>) {
    static G: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    G.get_or_init(|| gauss01(24))
}

/// `∫_lo^hi f` by Gauss–Legendre on `n` equal parts.
fn integrate(f: &dyn Fn(f64) -> f64, lo: f64, hi: f64, n: usize) -> f64 {
    let (x, w) = rule();
    let h = (hi - lo) / n as f64;
    (0..n)
        .map(|k| {
            let a = lo + h * k as f64;
            x.iter()
                .zip(w)
                .map(|(&t, &wt)| wt * f(a + h * t))
                .sum::<f64>()
                * h
        })
        .sum()
}

/// `[δ_ud, δ_ue, δ_ed]` for a plate of thickness `t` ending between plates
/// `a` above and `b` below it (any length unit; the result is in it).
#[must_use]
pub fn deltas(a: f64, b: f64, t: f64) -> [f64; 3] {
    let h = a + t + b;
    if t <= THIN * h {
        let d = ((a + b) * (a + b).ln() - a * a.ln() - b * b.ln()) / PI;
        return [d; 3];
    }
    // dz/dw = C √((w−p)(w−q)) / (w (w+1)): the a channel at w = 0, the
    // opening at w = −1, the b channel at ∞, the end face from p to q.
    let c = b / PI;
    let pq = (a / b) * (a / b);
    let sum = (h / b) * (h / b) - 1.0 - pq;
    let root = (sum * sum - 4.0 * pq).max(0.0).sqrt();
    let (p, q) = (2.0 * pq / (sum + root), 0.5 * (sum + root));
    let s = |x: f64| ((p - x) * (q - x)).abs().sqrt();
    let (s0, s1) = (pq.sqrt(), ((1.0 + p) * (1.0 + q)).sqrt());
    // Each constant is the far-field offset of a channel from the end face.
    let c0 = c
        * (integrate(
            &|v| {
                let x = p - v * v;
                (s(x) / (x + 1.0) - s0) / x * 2.0 * v
            },
            0.0,
            p.sqrt(),
            16,
        ) + s0 * p.ln());
    let cinf = c
        * (integrate(
            &|u| {
                let v = u / (1.0 - u);
                let x = q + v * v;
                (s(x) / (x * (x + 1.0)) - 1.0 / (x + 1.0)) * 2.0 * v / ((1.0 - u) * (1.0 - u))
            },
            0.0,
            1.0,
            64,
        ) - (1.0 + q).ln());
    let cm1 = c
        * (integrate(
            &|v| {
                let x = p - v * v;
                ((s(x) - s0) / x - (s(x) - s1) / (x + 1.0)) * 2.0 * v
            },
            0.0,
            (p + 1.0).sqrt(),
            32,
        ) + s0 * p.ln()
            - s1 * (1.0 + p).ln());
    [-cm1, -c0, -cinf]
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct EdgeStats {
    /// Edge length per kind, metres: opening (`U`–`D` loss), upper and lower
    /// fringe (`U`–`E`, `E`–`D` gain).
    pub opening_m: f64,
    pub upper_m: f64,
    pub lower_m: f64,
    /// Boundary length left without a term (outlines, posts, stacked edges).
    pub other_m: f64,
    /// Outlines whose terms were scaled down to their area.
    pub clamped: usize,
}

/// Height of the gap between conductors `u < l`.
fn height(gaps: &[Gap], u: usize, l: usize) -> Option<f64> {
    gaps.iter()
        .find(|g| g.upper == u && g.lower == l)
        .map(|g| g.stack.h)
}

/// Midpoint of `c` and the unit normal to its right (out of the region).
fn mid_out(c: &Curve) -> (Pt, Pt) {
    let (x, t) = (c.at(0.5), c.tangent(0.5));
    let l = t[0].hypot(t[1]).max(f64::MIN_POSITIVE);
    (x, [t[1] / l, -t[0] / l])
}

/// The signed `δ` of a boundary curve of gap `(u, l)` (negative: loss), and
/// its kind (0 opening, 1 upper, 2 lower), or `None`.
fn classify(
    cs: &[Conductor],
    gaps: &[Gap],
    (u, l): (usize, usize),
    c: &Curve,
) -> Option<(f64, usize)> {
    let (x, n) = mid_out(c);
    let at = |s: f64| [x[0] + s * n[0], x[1] + s * n[1]];
    let (out, inn) = (at(SIDE), at(-SIDE));
    let here = |k: usize, p: Pt| cs[k].contains(p);
    let mid =
        |p: Pt, lo: usize, hi: usize| (lo + 1..hi).filter(|&k| here(k, p)).collect::<Vec<_>>();
    let h = |i, j| height(gaps, i, j);
    match (here(u, out), here(l, out)) {
        (true, true) => {
            let [e] = mid(out, u, l)[..] else { return None };
            let (a, b, ht) = (h(u, e)?, h(e, l)?, h(u, l)?);
            Some((-deltas(a, b, ht - a - b)[0], 0))
        }
        (true, false) if mid(out, u, l).is_empty() => {
            let d = (l + 1..cs.len()).find(|&k| here(k, out))?;
            if !here(d, inn) || !mid(out, l, d).is_empty() || !mid(inn, l, d).is_empty() {
                return None;
            }
            let (a, b, ht) = (h(u, l)?, h(l, d)?, h(u, d)?);
            Some((deltas(a, b, ht - a - b)[1], 1))
        }
        (false, true) if mid(out, u, l).is_empty() => {
            let up = (0..u).rev().find(|&k| here(k, out))?;
            if !here(up, inn) || !mid(out, up, u).is_empty() || !mid(inn, up, u).is_empty() {
                return None;
            }
            let (a, b, ht) = (h(up, u)?, h(u, l)?, h(up, l)?);
            Some((deltas(a, b, ht - a - b)[2], 2))
        }
        _ => None,
    }
}

/// Closed loops of a region's boundary (curves share end points exactly).
fn loops(curves: &[Curve]) -> Vec<Vec<usize>> {
    let key = |p: Pt| (p[0].to_bits(), p[1].to_bits());
    let mut from: BTreeMap<(u64, u64), Vec<usize>> = BTreeMap::new();
    for (i, c) in curves.iter().enumerate() {
        from.entry(key(c.start())).or_default().push(i);
    }
    let mut used = vec![false; curves.len()];
    let mut out = Vec::new();
    for s in 0..curves.len() {
        if used[s] {
            continue;
        }
        let mut lp = vec![s];
        used[s] = true;
        let mut cur = s;
        while let Some(&n) = from
            .get(&key(curves[cur].end()))
            .and_then(|v| v.iter().find(|&&j| !used[j]))
        {
            used[n] = true;
            lp.push(n);
            cur = n;
        }
        out.push(lp);
    }
    out
}

/// Distance from `x` to curve `c`.
fn dist_to(c: &Curve, x: Pt) -> f64 {
    match *c {
        Curve::Line { a, b } => {
            let (d, e) = (sub(b, a), sub(x, a));
            let t = (dot(d, e) / dot(d, d).max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
            dist(x, [a[0] + t * d[0], a[1] + t * d[1]])
        }
        Curve::Arc { c: o, r, .. } => (dist(x, o) - r).abs(),
    }
}

/// `curves` split wherever an edge of `cs` crosses them, so each part lies
/// on one side of every conductor and takes one kind. A gap region is noded
/// with its own conductors only; the kinds depend on all of them.
fn split_at_edges(curves: &[Curve], (edges, grid): (&[Curve], &BoxGrid), tol: f64) -> Vec<Curve> {
    let mut out = Vec::with_capacity(curves.len());
    for c in curves {
        let mut ts: Vec<(f64, Pt)> = vec![(0.0, c.start()), (1.0, c.end())];
        for j in grid.overlapping(&bbox_grow(c.bbox(), tol)) {
            ts.extend(
                intersect(c, &edges[j], tol)
                    .into_iter()
                    .filter(|x| x.s > 0.0 && x.s < 1.0)
                    .map(|x| (x.s, x.p)),
            );
        }
        ts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let len = c.length();
        let mut kept: Vec<(f64, Pt)> = Vec::with_capacity(ts.len());
        for (t, p) in ts {
            match kept.last_mut() {
                Some(last) if (t - last.0) * len <= 4.0 * tol => {
                    if t == 1.0 {
                        *last = (t, p);
                    }
                }
                _ => kept.push((t, p)),
            }
        }
        if let Some(last) = kept.last_mut() {
            *last = (1.0, c.end());
        }
        if kept.len() <= 2 {
            out.push(*c);
            continue;
        }
        out.extend(
            kept.windows(2)
                .map(|w| c.part(w[0].0, w[1].0, w[0].1, w[1].1)),
        );
    }
    out
}

/// Every conductor edge of `cs`, located (boxes grown by `tol`).
fn conductor_edges(cs: &[Conductor], tol: f64) -> (Vec<Curve>, BoxGrid) {
    let edges: Vec<Curve> = cs
        .iter()
        .flat_map(Conductor::curves)
        .filter(|c| c.length() > 0.0)
        .copied()
        .collect();
    let grid = BoxGrid::new(edges.iter().map(|c| bbox_grow(c.bbox(), tol)).collect());
    (edges, grid)
}

/// One gap region's boundary split at every conductor edge, with the
/// signed `δ` of each part after clamping.
struct GapEdges {
    parts: Vec<Curve>,
    grid: BoxGrid,
    coef: Vec<f64>,
}

/// Per gap region: its boundary parts and their terms.
fn region_terms(
    regions: &Regions,
    gaps: &[Gap],
    cs: &[Conductor],
    stats: &mut EdgeStats,
) -> BTreeMap<usize, GapEdges> {
    let mut out = BTreeMap::new();
    let tol = crate::kernel::region::COINCIDE * regions.scale;
    let (edges, grid) = conductor_edges(cs, tol);
    for (g, region) in &regions.gaps {
        let gap = &gaps[*g];
        let parts = split_at_edges(&region.curves, (&edges, &grid), tol);
        let cls: Vec<Option<(f64, usize)>> = parts
            .iter()
            .map(|c| classify(cs, gaps, (gap.upper, gap.lower), c))
            .collect();
        let mut coef: Vec<f64> = cls.iter().map(|c| c.map_or(0.0, |v| v.0)).collect();
        for lp in loops(&parts) {
            // An opening is an outer loop of the U–D region (area > 0) or a
            // hole loop of the U–E or E–D region (area < 0); either way no
            // edge term on it may exceed its area.
            let area: f64 = lp.iter().map(|&i| parts[i].x_dy()).sum::<f64>().abs();
            let terms: f64 = lp.iter().map(|&i| coef[i].abs() * parts[i].length()).sum();
            if terms > area {
                stats.clamped += 1;
                let s = area / terms;
                for &i in &lp {
                    coef[i] *= s;
                }
            }
        }
        for (c, k) in parts.iter().zip(&cls) {
            let l = c.length();
            match k.map(|v| v.1) {
                Some(0) => stats.opening_m += l,
                Some(1) => stats.upper_m += l,
                Some(2) => stats.lower_m += l,
                _ => stats.other_m += l,
            }
        }
        let grid = BoxGrid::new(parts.iter().map(Curve::bbox).collect());
        out.insert(*g, GapEdges { parts, grid, coef });
    }
    out
}

/// Gradients of the P2 basis at reference point `r` (central differences,
/// exact for quadratics), in physical coordinates.
fn grads(r: Pt, jinv: &[[f64; 2]; 2]) -> [Pt; 6] {
    let e = 1e-3;
    let (xp, xm) = (basis_at(r[0] + e, r[1]), basis_at(r[0] - e, r[1]));
    let (yp, ym) = (basis_at(r[0], r[1] + e), basis_at(r[0], r[1] - e));
    std::array::from_fn(|i| {
        let g = [(xp[i] - xm[i]) / (2.0 * e), (yp[i] - ym[i]) / (2.0 * e)];
        [
            jinv[0][0] * g[0] + jinv[1][0] * g[1],
            jinv[0][1] * g[0] + jinv[1][1] * g[1],
        ]
    })
}

/// Adds `coef ∫_c N_i N_j ds` to the piece's mass and `coef ∫_c ∇N_i · ∇N_j
/// ds` to its stiffness.
fn line_mass(mesh: &BgMesh, gp: &mut GapPiece, c: &Curve, coef: f64) {
    let aff = &mesh.affine[gp.elem as usize];
    let (t, w) = crate::kernel::poly::gauss12();
    let nsub = match *c {
        Curve::Arc { sweep, .. } => {
            (sweep.abs() / std::f64::consts::FRAC_PI_4).ceil().max(1.0) as usize
        }
        Curve::Line { .. } => 1,
    };
    let h = 1.0 / nsub as f64;
    for k in 0..nsub {
        for (&tt, &wt) in t.iter().zip(w) {
            let s = h * (k as f64 + tt);
            let d = c.tangent(s);
            let ds = wt * h * d[0].hypot(d[1]);
            let r = aff.to_ref(c.at(s));
            let phi = basis_at(r[0], r[1]);
            let gr = grads(r, &aff.jinv);
            for i in 0..6 {
                for j in 0..6 {
                    gp.m[i][j] += coef * phi[i] * phi[j] * ds;
                    gp.k[i][j] += coef * dot(gr[i], gr[j]) * ds;
                }
            }
        }
    }
}

/// Adds the edge terms to the gap pieces of `core`.
pub fn apply(core: &mut Core, regions: &Regions, gaps: &[Gap], cs: &[Conductor]) -> EdgeStats {
    let mut stats = EdgeStats::default();
    let terms = region_terms(regions, gaps, cs, &mut stats);
    let mesh = core.mesh;
    let tol = crate::kernel::region::COINCIDE * regions.scale;
    let (edges, edge_grid) = conductor_edges(cs, tol);
    for gp in &mut core.pieces {
        let g = gp.gap as usize;
        let Some(GapEdges { parts, grid, coef }) = terms.get(&g) else {
            continue;
        };
        let bnd = std::mem::take(&mut gp.bnd);
        // each piece of the element's boundary takes the term of the region
        // part it lies on, split where that part's kind may change
        for c in bnd
            .iter()
            .flat_map(|c| split_at_edges(&[*c], (&edges, &edge_grid), tol))
        {
            let x = c.at(0.5);
            let b = crate::kernel::curve::bbox_grow(c.bbox(), 1e-9);
            let Some(i) = grid
                .overlapping(&b)
                .into_iter()
                .min_by(|&i, &j| dist_to(&parts[i], x).total_cmp(&dist_to(&parts[j], x)))
            else {
                continue;
            };
            if coef[i] != 0.0 {
                line_mass(mesh, gp, &c, coef[i]);
            }
        }
        gp.bnd = bnd;
    }
    stats
}

/// The pieces of the gaps' boundaries where every plane ends: nothing but
/// air beside them. `(gap piece, curve)`.
#[must_use]
pub fn ends_together(
    core: &Core,
    (regions, gaps, cs): (&Regions, &[Gap], &[Conductor]),
) -> Vec<(usize, Curve)> {
    let tol = crate::kernel::region::COINCIDE * regions.scale;
    let (edges, grid) = conductor_edges(cs, tol);
    let mut out = Vec::new();
    for (i, gp) in core.pieces.iter().enumerate() {
        let g = &gaps[gp.gap as usize];
        for c in split_at_edges(&gp.bnd, (&edges, &grid), tol) {
            let (x, n) = mid_out(&c);
            let at = |s: f64| [x[0] + s * n[0], x[1] + s * n[1]];
            // a gap with a plane inside it is no cavity
            let inside = (g.upper + 1..g.lower).any(|k| cs[k].contains(at(-SIDE)));
            if !inside && !cs.iter().any(|k| k.contains(at(SIDE))) {
                out.push((i, c));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::deltas;

    #[test]
    fn thin_limit_and_thick_values() {
        let thin = deltas(0.2, 1.035, 0.0);
        let near = deltas(0.2, 1.035, 1e-5);
        assert!((thin[0] - 0.174_10).abs() < 1e-4, "{thin:?}");
        for k in 0..3 {
            assert!((near[k] - thin[k]).abs() < 2e-3, "{near:?} {thin:?}");
        }
        // finite differences of the same cross-section: 0.2147, 0.1947, 0.2126
        let d = deltas(0.2, 1.035, 0.035);
        for (v, r) in d.iter().zip([0.2145, 0.1945, 0.2124]) {
            assert!((v - r).abs() < 5e-4, "{d:?}");
        }
        // symmetric in a and b
        let (x, y) = (deltas(0.3, 0.7, 0.05), deltas(0.7, 0.3, 0.05));
        assert!(
            (x[0] - y[0]).abs() < 1e-9 && (x[1] - y[2]).abs() < 1e-9,
            "{x:?} {y:?}"
        );
    }
}
