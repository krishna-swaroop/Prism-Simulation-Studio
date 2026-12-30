//! The port adapters of the section network ([`crate::network`]): one per
//! cavity section (a cavity in a cell) that a via barrel crosses, between
//! `r1`, the largest port radius of the cavity's two nets in the cell
//! (`port_radius`; none there: no adapter), and `r2`, half the smaller
//! side of the cavity's copper overlap in that cell: the field between the
//! barrel's radius and the section, `Z_sq (ln(r2/r1)/2π − 1/8)` less the
//! eighth of a square the section already carries. It is inserted only
//! where the bracket clears its floor; ports carry none of their own.

use crate::cells::Cell;
use crate::copper::Layer;
use crate::solve::Post;
use std::collections::HashMap;

/// A barrel section for the adapters' `r1`: its centre (m), radius (m),
/// net and the two layers it joins (pad layers of its padstack).
pub type Barrel = ([f64; 2], f64, String, [usize; 2]);

/// Spatial index over barrels and non-barrel pads, grouped by layer and
/// sorted by `x` (nm), so [`PortIndex::fill_cell`] answers all cavities in a
/// cell in `O(log N + k)` instead of scanning every barrel and pad per cavity.
pub(crate) struct PortIndex {
    /// Per layer, `(x_nm, y_nm, radius_m)` sorted by `x_nm`.
    by_layer: Vec<Vec<(f64, f64, f64)>>,
}

fn barrel_bucket(c: [f64; 2]) -> (i64, i64) {
    ((c[0] * 1e-3).floor() as i64, (c[1] * 1e-3).floor() as i64)
}

fn near_barrel(grid: &HashMap<(i64, i64), Vec<[f64; 2]>>, c: [f64; 2]) -> bool {
    let (gx, gy) = barrel_bucket(c);
    (-1..=1).any(|dx| {
        (-1..=1).any(|dy| {
            grid.get(&(gx + dx, gy + dy))
                .is_some_and(|pts| pts.iter().any(|p| (p[0] - c[0]).hypot(p[1] - c[1]) < 1e3))
        })
    })
}

impl PortIndex {
    pub(crate) fn new(layers: &[Layer], barrels: &[Barrel]) -> Self {
        let mut grid: HashMap<(i64, i64), Vec<[f64; 2]>> = HashMap::new();
        let mut by_layer: Vec<Vec<(f64, f64, f64)>> = vec![Vec::new(); layers.len()];
        for (c, r, net, on) in barrels {
            let p_nm = [c[0] * 1e9, c[1] * 1e9];
            grid.entry(barrel_bucket(p_nm)).or_default().push(p_nm);
            for &w in on {
                if layers.get(w).is_some_and(|l| l.net == *net) {
                    by_layer[w].push((p_nm[0], p_nm[1], *r));
                }
            }
        }
        for (w, l) in layers.iter().enumerate() {
            for p in &l.pads {
                if !near_barrel(&grid, p.centre) {
                    by_layer[w].push((p.centre[0], p.centre[1], 1e-9 * p.r));
                }
            }
        }
        for pts in &mut by_layer {
            pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        }
        Self { by_layer }
    }

    /// Computes per-layer maximum port radius (m) inside `cell` into `out`
    /// (length `layers.len()`).
    pub(crate) fn fill_cell(&self, cell: &Cell, out: &mut [f64]) {
        let r = &cell.rect;
        for (slot, pts) in out.iter_mut().zip(&self.by_layer) {
            let start = pts.partition_point(|&(x, _, _)| x < r.min_x);
            let mut best = 0.0f64;
            for &(x, y, rad) in &pts[start..] {
                if x >= r.max_x {
                    break;
                }
                if y > r.min_y && y <= r.max_y {
                    best = best.max(rad);
                }
            }
            *slot = best;
        }
    }
}

/// The barrels of `posts` (each with its upper layer's net and its two
/// layers).
#[must_use]
pub fn barrels_of(layers: &[Layer], posts: &[Post]) -> Vec<Barrel> {
    posts
        .iter()
        .filter_map(|p| {
            layers
                .get(p.layers[0])
                .map(|l| (p.centre, p.r, l.net.clone(), p.layers))
        })
        .collect()
}
