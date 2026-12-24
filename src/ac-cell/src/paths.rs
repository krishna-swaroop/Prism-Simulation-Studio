//! The port search's lengths: per half-cell its length with a
//! copper-cover penalty and a net-order tie-break.

use crate::cells::Cell;
use crate::structure::half_box;

/// The port search's cover penalty on a half-cell's length.
const PATH_PENALTY: f64 = 0.1;

/// The port search's tie-break per net order.
const PATH_ORDER: f64 = 1e-4;

/// The port search's length (m) from `c`'s centre to its side `side` on
/// `layer`: half the cell along the
/// side's normal, times `1 + 0.1 (1 − cover) + 1e-4 order` with `cover`
/// the layer's copper share of the half-cell and `order` its net's
/// (`crate::pathgraph`'s order).
pub(crate) fn half(c: &Cell, side: usize, (layer, order): (usize, &[f64])) -> f64 {
    let (h, _) = c.half(side);
    let cover = c
        .area
        .get(layer)
        .map_or(0.0, |a| (a[side] / h.area()).clamp(0.0, 1.0));
    let rank = order.get(layer).copied().unwrap_or(0.0);
    half_box(c, side).0 * (1.0 + PATH_PENALTY * (1.0 - cover) + PATH_ORDER * rank)
}
