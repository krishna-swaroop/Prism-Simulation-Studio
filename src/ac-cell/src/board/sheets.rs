//! The dielectric between two slices: its sheets from the stack, composed
//! into one dielectric or kept as the sub-layers of a gap.

use prism_geometry::Geometry;
use prism_geometry::model::SliceRole;

const NM: f64 = 1e-9;

/// A dielectric whose permittivity and loss the stack leaves unset.
pub(crate) const UNSTATED: (f64, f64) = (4.3, 0.02);

/// The fill under copper: a copper slot between two walls counts in the
/// cavity as this dielectric, `(er, tand)`. Empirical, and near a prepreg's
/// (the resin that fills the slot beside the copper).
pub(crate) const COPPER_FILL: (f64, f64) = (3.8, 0.02);

/// The slots strictly between slices `a` and `b` as a cavity's stack: each
/// dielectric, and each copper slot as [`COPPER_FILL`] of its thickness.
pub(crate) fn cavity_layers(geometry: &Geometry<'_>, a: &str, b: &str) -> Vec<(f64, f64, f64)> {
    let slices = &geometry.stack().slices;
    let order = |k: &str| slices.iter().find(|s| s.key == k).map_or(0, |s| s.order);
    let (lo, hi) = (order(a).min(order(b)), order(a).max(order(b)));
    let mut inner: Vec<_> = slices
        .iter()
        .filter(|s| s.order > lo && s.order < hi)
        .filter(|s| matches!(s.role, SliceRole::Dielectric | SliceRole::Conductor))
        .collect();
    inner.sort_by_key(|s| s.order);
    inner
        .into_iter()
        .map(|s| {
            let h = s.thickness_nm.as_ref().map_or(0.0, |t| **t as f64);
            if s.role == SliceRole::Conductor {
                (h, COPPER_FILL.0, COPPER_FILL.1)
            } else {
                (
                    h,
                    s.relative_permittivity.unwrap_or(UNSTATED.0),
                    s.loss_tangent.unwrap_or(UNSTATED.1),
                )
            }
        })
        .collect()
}

/// Sub-layers of a gap for [`crate::material::Stack::layers`]: empty for one
/// layer (the composed values are exact then), constant models (the
/// causal fit replaces them per layer).
#[must_use]
pub fn sub_layers(layers: &[(f64, f64, f64)]) -> Vec<crate::material::SubLayer> {
    if layers.len() < 2 {
        return Vec::new();
    }
    layers
        .iter()
        .map(|&(h, er, tand)| crate::material::SubLayer {
            h: h * NM,
            er,
            tand,
            dielectric: crate::material::Dielectric::Constant,
            copper: (er, tand) == COPPER_FILL,
        })
        .collect()
}

/// Sub-layers `(h, er, tand)` in series as one dielectric: the
/// capacitance per area is `ε₀ / Σ hᵢ/εᵢ`, so `er = H / Σ hᵢ/erᵢ`, and the
/// loss tangent is the same harmonic weighting of the `tandᵢ` (to first
/// order in the loss). `None` without thickness.
#[must_use]
pub fn compose(layers: &[(f64, f64, f64)]) -> Option<(f64, f64)> {
    let h: f64 = layers.iter().map(|l| l.0).sum();
    let he: f64 = layers.iter().map(|l| l.0 / l.1).sum();
    let loss: f64 = layers.iter().map(|l| l.0 / l.1 * l.2).sum();
    (he > 0.0).then(|| (h / he, loss / he))
}

#[cfg(test)]
mod tests;
