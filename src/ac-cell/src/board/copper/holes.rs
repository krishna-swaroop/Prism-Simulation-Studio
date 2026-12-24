//! Fill holes: which island a zone-fill hole belongs to, and the
//! small-hole filter.

use super::*;

/// Per piece: for a zone-fill hole (a netted fill `Cut`), the index of the
/// island it belongs to, the innermost netted fill `Add` of the same fill
/// operation whose outline holds the hole's first vertex. `None` for every
/// other piece and for a hole no island holds (that one cuts as before).
pub(crate) fn island_of_holes(pieces: &[&Piece]) -> Vec<Option<usize>> {
    let fill = |p: &Piece, role: pieces::Role| {
        p.class == GeometryClass::ZoneFill && p.role == role && p.net.is_some()
    };
    let islands: Vec<(usize, Shape, f64)> = pieces
        .iter()
        .enumerate()
        .filter(|(_, p)| fill(p, pieces::Role::Add))
        .map(|(k, p)| {
            (
                k,
                Shape::new(vec![to_curves(&p.shape.outer)]),
                p.shape.outer.signed_area().abs(),
            )
        })
        .collect();
    pieces
        .iter()
        .map(|h| {
            if !fill(h, pieces::Role::Cut) {
                return None;
            }
            let v = h.shape.outer.edges.first()?.from;
            let pt = [v[0] * NM, v[1] * NM];
            islands
                .iter()
                .filter(|(k, s, _)| {
                    pieces[*k].operation == h.operation
                        && pt[0] >= s.bbox[0][0]
                        && pt[0] <= s.bbox[1][0]
                        && pt[1] >= s.bbox[0][1]
                        && pt[1] <= s.bbox[1][1]
                        && s.contains(pt)
                })
                .min_by(|a, b| a.2.total_cmp(&b.2))
                .map(|(k, _, _)| *k)
        })
        .collect()
}

/// The small-hole filter: a void of the net
/// metal whose x-extent is strictly below `min` (m) is not collected, so
/// the fill is solid there. Its voids are the fills' stored holes (netted
/// zone-fill cuts) and the inner loops of copper; no barrel exception.
pub(crate) fn ignore_small_holes(input: &mut Pieces, min: f64) {
    let tol = 0.001 * min / NM;
    let small = |l: &board_model::curve::Loop| {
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
