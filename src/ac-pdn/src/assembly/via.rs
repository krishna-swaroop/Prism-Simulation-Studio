//! Barrels in the multilayer model.
//!
//! A barrel connected to conductors `A` and `B` and to none of the analysis
//! between them crosses exactly the gap `(A, B)` at its circle (the
//! conductors between have antipads there). The span's equation
//! `mean_{r=r0}(u) = Z_barrel I` and its source (the transpose) eliminate to
//! `A + (1 / Z_barrel) b bᵀ`, with `b` the post vector of the span
//! ([`crate::assembly::post_vectors`]). Small, real `Z_barrel` against the gap's
//! `1 / (jωμ₀h)` per square keeps this well scaled.
//!
//! The barrel wall is a tube of plating thickness `t`:
//! `Z_barrel = L / (2π r) · Z_s(ω; t)` with `Z_s` the plate surface
//! impedance of thickness `t` (`ρ / t` at low frequency, `(1 + j) ρ / δ` at
//! high), the wall term of the reference tool's barrel rod. Spans of one
//! plating thickness share one frequency function: one term
//! `Σ (2π r / L) b bᵀ` weighted by `1 / Z_s(ω; t)` per thickness. The rod's
//! inductance and the coupling between barrels are not added: inside the
//! gap they are the gap field around the post. That holds only
//! where the mesh resolves the field between two posts, so
//! [`close_pairs`] puts a finer size between posts of one gap that are
//! closer than [`CLOSE_FACTOR`] times the size at barrels, and reports them.

use crate::assembly::MlPost;
use crate::terms::{Term, TermBuilder};
use sim_numerics::Complex64;
use sim_numerics::sparse::SparseError;
use std::sync::Arc;

use crate::policy::CLOSE_ELEMENTS;
pub use crate::policy::CLOSE_FACTOR;

/// Close post pairs of one gap and the sizes that resolve them.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct ClosePairs {
    /// Pairs closer than `CLOSE_FACTOR · h_near` (centre distance less both radii).
    pub pairs: usize,
    /// The smallest clear distance between two posts of one gap, m.
    pub min_clearance_m: Option<f64>,
    /// Size sources `(centre, size)`: the clear distance over
    /// `CLOSE_ELEMENTS`, at both posts of each close pair.
    #[serde(skip)]
    pub sizes: Vec<([f64; 2], f64)>,
}

/// Posts of the same gap whose clear distance is under `CLOSE_FACTOR ·
/// h_near` (posts at one centre are one barrel's chain, not a pair).
#[must_use]
pub fn close_pairs(posts: &[MlPost], h_near: f64) -> ClosePairs {
    let mut out = ClosePairs::default();
    let mut by_gap: std::collections::BTreeMap<(usize, usize), Vec<&MlPost>> =
        std::collections::BTreeMap::new();
    for p in posts {
        by_gap.entry((p.upper, p.lower)).or_default().push(p);
    }
    for list in by_gap.values() {
        for (i, a) in list.iter().enumerate() {
            for b in &list[i + 1..] {
                let d = crate::kernel::curve::dist(a.centre, b.centre);
                if d < 1e-9 {
                    continue;
                }
                let clear = (d - a.r - b.r).max(0.0);
                out.min_clearance_m =
                    Some(out.min_clearance_m.map_or(clear, |m: f64| m.min(clear)));
                if clear < CLOSE_FACTOR * h_near {
                    out.pairs += 1;
                    let size = (clear / CLOSE_ELEMENTS).max(1e-5).min(h_near);
                    out.sizes.push((a.centre, size));
                    out.sizes.push((b.centre, size));
                }
            }
        }
    }
    out
}

/// One barrel span: the post through its gap and the span length (m).
#[derive(Clone, Debug)]
pub struct Stitch {
    pub post: MlPost,
    /// Planes between its ends that carry copper round it, their holes
    /// bridged: the barrel crosses them cavity by cavity.
    pub through: Vec<usize>,
    pub length: f64,
    /// Plating thickness, m.
    pub plating: f64,
}

impl Stitch {
    /// Its posts, one per cavity, top first.
    #[must_use]
    pub fn posts(&self) -> Vec<MlPost> {
        let mut at = vec![self.post.upper];
        at.extend(&self.through);
        at.push(self.post.lower);
        at.windows(2)
            .map(|w| MlPost {
                upper: w[0],
                lower: w[1],
                ..self.post
            })
            .collect()
    }
}

pub use crate::material::wall_impedance;

/// What one barrel term's weight is: `1 / Z_wall`, the plating's wall
/// impedance per square.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarrelKind {
    pub plating: f64,
}

/// Per barrel kind, `Σ (2π r / L) b bᵀ` over its spans, on `pattern`
/// (which must hold every `b bᵀ` entry, see [`crate::assembly::assemble_with`]).
///
/// # Errors
/// An entry outside the pattern.
pub fn stitch_matrices(
    pattern: &Arc<sim_numerics::sparse::SymPattern>,
    cols: &[Vec<(usize, Complex64)>],
    stitches: &[Stitch],
) -> Result<Vec<(Term, BarrelKind)>, SparseError> {
    let kind = |k: usize| BarrelKind {
        plating: stitches[k].plating,
    };
    let mut kinds: Vec<BarrelKind> = (0..stitches.len()).map(kind).collect();
    kinds.sort_by(|a, b| a.plating.total_cmp(&b.plating));
    kinds.dedup();
    kinds
        .into_iter()
        .map(|kd| {
            let (c, s): (Vec<_>, Vec<_>) = cols
                .iter()
                .zip(stitches)
                .enumerate()
                .filter(|(k, _)| kind(*k) == kd)
                .map(|(_, (c, s))| (c.clone(), s.clone()))
                .unzip();
            stitch_matrix(pattern, &c, &s).map(|m| (m, kd))
        })
        .collect()
}

fn stitch_matrix(
    pattern: &Arc<sim_numerics::sparse::SymPattern>,
    cols: &[Vec<(usize, Complex64)>],
    stitches: &[Stitch],
) -> Result<Term, SparseError> {
    let mut s = TermBuilder::new(Arc::clone(pattern));
    for (b, st) in cols.iter().zip(stitches) {
        let g = std::f64::consts::TAU * st.post.r / st.length;
        for &(i, bi) in b {
            for &(j, bj) in b.iter().filter(|(j, _)| i <= *j) {
                // post vectors are real, so is the barrel term
                let v = bi * bj * g;
                debug_assert!(v.im == 0.0, "a barrel term is real");
                s.add(i, j, v.re)?;
            }
        }
    }
    Ok(s.finish())
}

#[cfg(test)]
mod tests {
    #[test]
    fn close_posts_of_one_gap_get_a_finer_size() {
        let post = |x: f64, upper: usize| MlPost {
            upper,
            lower: upper + 1,
            centre: [x, 0.0],
            r: 0.1e-3,
        };
        // 0.5 mm apart (0.3 mm clear) in gap 0; the same spot in gap 1 is
        // another barrel's chain; 3 mm away is far.
        let posts = [post(0.0, 0), post(0.5e-3, 0), post(0.0, 1), post(3.0e-3, 0)];
        let c = super::close_pairs(&posts, 0.35e-3);
        assert_eq!(c.pairs, 1, "{c:?}");
        assert!((c.min_clearance_m.unwrap_or(0.0) - 0.3e-3).abs() < 1e-12);
        assert_eq!(c.sizes.len(), 2);
        assert!((c.sizes[0].1 - 0.1e-3).abs() < 1e-12);
    }

    use super::*;

    #[test]
    fn wall_impedance_goes_from_dc_to_skin() {
        use crate::policy::MU0;
        let (t, sigma) = (25e-6, 5.8e7);
        let dc = wall_impedance(t, sigma, 2.0 * std::f64::consts::PI * 1e3);
        assert!((dc.re - 1.0 / (sigma * t)).abs() < 1e-3 / (sigma * t));
        let w = 2.0 * std::f64::consts::PI * 10e9;
        let hf = wall_impedance(t, sigma, w);
        let delta = (2.0 / (w * MU0 * sigma)).sqrt();
        assert!((hf.re * sigma * delta - 1.0).abs() < 0.05);
    }
}
