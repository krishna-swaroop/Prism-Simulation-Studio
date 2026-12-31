//! Fill holes: which island a zone-fill hole belongs to, and the
//! small-hole filter.

use super::*;
use std::collections::HashMap;

fn is_fill(p: &Piece, role: pieces::Role) -> bool {
    p.class == GeometryClass::ZoneFill && p.role == role && p.net.is_some()
}

fn find_island_owner(h: &Piece, islands: &[(usize, Shape, f64)]) -> Option<usize> {
    let v = h.shape.outer.edges.first()?.from;
    let pt = [v[0] * NM, v[1] * NM];
    islands
        .iter()
        .filter(|(_, s, _)| {
            pt[0] >= s.bbox[0][0]
                && pt[0] <= s.bbox[1][0]
                && pt[1] >= s.bbox[0][1]
                && pt[1] <= s.bbox[1][1]
                && s.contains(pt)
        })
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(k, _, _)| *k)
}

/// Per piece: for a zone-fill hole (a netted fill `Cut`), the index of the
/// island it belongs to, the innermost netted fill `Add` of the same fill
/// operation whose outline holds the hole's first vertex. `None` for every
/// other piece and for a hole no island holds (that one cuts as before).
pub(crate) fn island_of_holes(pieces: &[&Piece]) -> Vec<Option<usize>> {
    if !pieces.iter().any(|p| is_fill(p, pieces::Role::Cut)) {
        return vec![None; pieces.len()];
    }
    let mut by_op: HashMap<Option<u32>, Vec<(usize, Shape, f64)>> = HashMap::new();
    for (k, p) in pieces.iter().enumerate() {
        if is_fill(p, pieces::Role::Add) {
            by_op.entry(p.operation).or_default().push((
                k,
                Shape::new(vec![to_curves(&p.shape.outer)]),
                p.shape.outer.signed_area().abs(),
            ));
        }
    }
    pieces
        .iter()
        .map(|h| {
            is_fill(h, pieces::Role::Cut)
                .then(|| {
                    by_op
                        .get(&h.operation)
                        .and_then(|is| find_island_owner(h, is))
                })
                .flatten()
        })
        .collect()
}

/// Fast zero-alloc x-span check: returns `Some(is_small)` unless the exact
/// extent sits within `2 * tol` of `min`, in which case the caller falls back
/// to exact `l.sample(tol)`.
fn fast_small_x(l: &board_model::curve::Loop, min_nm: f64, tol: f64) -> Option<bool> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut has_arc = false;
    for e in &l.edges {
        lo = lo.min(e.from[0]).min(e.to[0]);
        hi = hi.max(e.from[0]).max(e.to[0]);
        if let EdgeKind::Arc { centre, radius, .. } = e.kind {
            has_arc = true;
            lo = lo.min(centre[0] - radius);
            hi = hi.max(centre[0] + radius);
        }
    }
    let span = hi - lo;
    if !has_arc {
        return Some(span < min_nm);
    }
    if span < min_nm {
        return Some(true);
    }
    if span > min_nm + 2.0 * tol {
        // Check vertices-only lower bound: sampled ring includes all edge endpoints.
        let (mut vlo, mut vhi) = (f64::INFINITY, f64::NEG_INFINITY);
        for e in &l.edges {
            vlo = vlo.min(e.from[0]).min(e.to[0]);
            vhi = vhi.max(e.from[0]).max(e.to[0]);
        }
        if vhi - vlo >= min_nm {
            return Some(false);
        }
    }
    None
}

/// The small-hole filter: a void of the net
/// metal whose x-extent is strictly below `min` (m) is not collected, so
/// the fill is solid there. Its voids are the fills' stored holes (netted
/// zone-fill cuts) and the inner loops of copper; no barrel exception.
pub(crate) fn ignore_small_holes(input: &mut Pieces, min: f64) {
    let min_nm = min / NM;
    let tol = 0.001 * min_nm;
    let small = |l: &board_model::curve::Loop| {
        if let Some(ans) = fast_small_x(l, min_nm, tol) {
            return ans;
        }
        let ring = l.sample(tol);
        let (lo, hi) = ring
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p[0]), hi.max(p[0]))
            });
        (hi - lo) * NM < min
    };
    input.pieces.retain(|p| {
        !(p.role == pieces::Role::Cut
            && p.class == GeometryClass::ZoneFill
            && p.net.is_some()
            && small(&p.shape.outer))
    });
    for p in input
        .pieces
        .iter_mut()
        .filter(|p| p.role == pieces::Role::Add)
    {
        p.shape.holes.retain(|l| !small(l));
    }
}
