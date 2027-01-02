//! Cells of flux in the open, seen from some way off as boxes of them.
//!
//! What a cell drives on a face that has nothing over it falls as a power of
//! the distance and is followed for millimetres, where there are thousands of
//! cells. A box of cells stands for all in it by flux at a few Chebyshev
//! points.

use super::{Cell, Pt};
use faer::Mat;

/// Points of a box along each way.
const POINTS: usize = 4;
pub(super) const ALL: usize = POINTS * POINTS;
/// Cells of a box that is not split further.
const LEAF: usize = 16;
/// Radii from its middle past which a box stands for its cells: the error is
/// about this to the power of minus [`POINTS`], a few thousandths.
const OFF: f64 = 2.5;

struct Box {
    /// Places in [`Boxes::order`].
    cells: (usize, usize),
    centre: Pt,
    radius: f64,
    /// The largest of its cells.
    size: f64,
    at: [Pt; ALL],
    parts: Option<[usize; 2]>,
}

pub(super) struct Boxes {
    all: Vec<Box>,
    order: Vec<usize>,
    /// Flux at each box's points, per pattern.
    flux: Mat<f64>,
}

/// Each point's share of something at `x` between `lo` and `hi`.
fn shares(x: f64, ways: &[f64; POINTS]) -> [f64; POINTS] {
    let mut out = [1.0; POINTS];
    for (i, out) in out.iter_mut().enumerate() {
        for (j, w) in ways.iter().enumerate() {
            if i != j {
                *out *= (x - w) / (ways[i] - w);
            }
        }
    }
    out
}

fn ways(centre: f64, half: f64) -> [f64; POINTS] {
    // no box is a line
    let half = half.max(1e-6);
    std::array::from_fn(|i| {
        let angle = (2 * i + 1) as f64 * std::f64::consts::PI / (2 * POINTS) as f64;
        centre + half * angle.cos()
    })
}

impl Boxes {
    /// Of the cells `which`, with `flux` through each (row) by pattern.
    pub(super) fn new(which: &[usize], cells: &[Cell], flux: &Mat<f64>) -> Self {
        let mut out = Self {
            all: Vec::new(),
            order: (0..which.len()).collect(),
            flux: Mat::zeros(0, 0),
        };
        if which.is_empty() {
            return out;
        }
        let at = |k: usize| cells[which[k]].points();
        let size = |k: usize| cells[which[k]].size;
        let mut order = std::mem::take(&mut out.order);
        out.split(&mut order, 0, (&at, &size));
        out.order = order;
        let m = flux.ncols();
        out.flux = Mat::zeros(ALL * out.all.len(), m);
        // parts come after their box
        for b in (0..out.all.len()).rev() {
            let own = &out.all[b];
            let on = |k: usize| -> [f64; POINTS] {
                std::array::from_fn(|i| own.at[if k == 0 { i * POINTS } else { i }][k])
            };
            let (wx, wy) = (on(0), on(1));
            let from: Vec<(Pt, Option<f64>, usize)> = match own.parts {
                Some(parts) => parts
                    .iter()
                    .flat_map(|&p| {
                        let points = out.all[p].at.iter().enumerate();
                        points.map(move |(i, x)| (*x, None, ALL * p + i))
                    })
                    .collect(),
                None => out.order[own.cells.0..own.cells.1]
                    .iter()
                    .flat_map(|&k| at(k).iter().map(move |x| (*x, Some(1.0 / 3.0), k)))
                    .collect(),
            };
            let mut sum = Mat::<f64>::zeros(ALL, m);
            for (x, share, row) in from {
                let (sx, sy) = (shares(x[0], &wx), shares(x[1], &wy));
                for j in 0..m {
                    let v = share.map_or_else(|| out.flux[(row, j)], |s| s * flux[(row, j)]);
                    for (i, to) in sum.col_mut(j).iter_mut().enumerate() {
                        *to += sx[i / POINTS] * sy[i % POINTS] * v;
                    }
                }
            }
            out.flux.subrows_mut(ALL * b, ALL).copy_from(&sum);
        }
        out
    }

    fn split<'a>(
        &mut self,
        order: &mut [usize],
        from: usize,
        (at, size): (&dyn Fn(usize) -> &'a [Pt; 3], &dyn Fn(usize) -> f64),
    ) -> usize {
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        let mut largest: f64 = 0.0;
        for &k in order.iter() {
            for (x, d) in at(k).iter().flat_map(|x| [(x, 0), (x, 1)]) {
                (lo[d], hi[d]) = (lo[d].min(x[d]), hi[d].max(x[d]));
            }
            largest = largest.max(size(k));
        }
        let centre = [0, 1].map(|d| 0.5 * (lo[d] + hi[d]));
        let half = [0, 1].map(|d| 0.5 * (hi[d] - lo[d]));
        let (x, y) = (ways(centre[0], half[0]), ways(centre[1], half[1]));
        let me = self.all.len();
        self.all.push(Box {
            cells: (from, from + order.len()),
            centre,
            radius: half[0].hypot(half[1]),
            size: largest,
            at: std::array::from_fn(|i| [x[i / POINTS], y[i % POINTS]]),
            parts: None,
        });
        if order.len() > LEAF {
            let d = usize::from(half[1] > half[0]);
            let middle = order.len() / 2;
            order.select_nth_unstable_by(middle, |&a, &b| at(a)[0][d].total_cmp(&at(b)[0][d]));
            let (one, two) = order.split_at_mut(middle);
            let one = self.split(one, from, (at, size));
            let two = self.split(two, from + middle, (at, size));
            self.all[me].parts = Some([one, two]);
        }
        me
    }

    /// What points between `lo` and `hi` see within `reach`: cells one by one,
    /// by their place in the list, and boxes. A cell is its
    /// few points from `far` of its sizes on.
    pub(super) fn seen(
        &self,
        (lo, hi): (Pt, Pt),
        (reach, far): (f64, f64),
    ) -> (Vec<usize>, Vec<usize>) {
        let (mut near, mut boxes) = (Vec::new(), Vec::new());
        let mut left: Vec<usize> = (!self.all.is_empty()).then_some(0).into_iter().collect();
        while let Some(k) = left.pop() {
            let b = &self.all[k];
            let off = |d: usize| (lo[d] - b.centre[d]).max(b.centre[d] - hi[d]).max(0.0);
            let d = off(0).hypot(off(1));
            if d > reach + b.radius + b.size {
                continue;
            }
            let few = b.cells.1 - b.cells.0 <= ALL;
            if !few && d > OFF * b.radius && d > b.radius + far * b.size {
                boxes.push(k);
            } else if let Some(parts) = b.parts {
                left.extend(parts);
            } else {
                near.extend(&self.order[b.cells.0..b.cells.1]);
            }
        }
        near.sort_unstable();
        (near, boxes)
    }

    /// A box's points, and their flux by pattern as rows from the second on.
    pub(super) fn points(&self, k: usize) -> (&[Pt; ALL], usize) {
        (&self.all[k].at, ALL * k)
    }

    pub(super) fn flux(&self) -> &Mat<f64> {
        &self.flux
    }
}

/// Things per heap of [`heaps`].
const HEAP: usize = 32;

/// Cuts a list into heaps of things that lie close together.
pub(super) fn heaps<T>(all: &mut [T], at: &dyn Fn(&T) -> Pt) -> Vec<(usize, usize)> {
    fn cut<T>(all: &mut [T], from: usize, at: &dyn Fn(&T) -> Pt, out: &mut Vec<(usize, usize)>) {
        if all.len() <= HEAP {
            out.push((from, from + all.len()));
            return;
        }
        let wide = |d: usize| {
            let x = all.iter().map(|t| at(t)[d]);
            let lo = x.clone().fold(f64::INFINITY, f64::min);
            x.fold(f64::NEG_INFINITY, f64::max) - lo
        };
        let d = usize::from(wide(1) > wide(0));
        let middle = all.len() / 2;
        all.select_nth_unstable_by(middle, |a, b| at(a)[d].total_cmp(&at(b)[d]));
        let (one, two) = all.split_at_mut(middle);
        cut(one, from, at, out);
        cut(two, from + middle, at, out);
    }
    let mut out = Vec::new();
    cut(all, 0, at, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_pull_as_their_cells_do() {
        // 40 x 40 pairs of triangles of 0.1 mm, two patterns of flux
        let d = 0.1e-3;
        let mut cells = Vec::new();
        let mut rows = Vec::new();
        for k in 0..1600 {
            let (x, y) = (f64::from(k % 40) * d, f64::from(k / 40) * d);
            cells.push(Cell::new([[x, y], [x + d, y], [x, y + d]]));
            cells.push(Cell::new([[x + d, y + d], [x, y + d], [x + d, y]]));
            rows.extend([[1.0, x], [1.0, (4e3 * y).sin() * d]]);
        }
        let flux = Mat::from_fn(cells.len(), 2, |i, j| rows[i][j]);
        let which: Vec<usize> = (0..cells.len()).collect();
        let boxes = Boxes::new(&which, &cells, &flux);
        let pull = |x: Pt, from: Pt| {
            let r = [x[0] - from[0], x[1] - from[1]];
            let d = r[0].hypot(r[1]);
            r.map(|v| -v / (d * d * d))
        };
        for x in [[4.1e-3, 2e-3], [6e-3, 5e-3], [-0.2e-3, -0.3e-3]] {
            let (near, far) = boxes.seen((x, x), (1.0, 1.5));
            assert!(near.len() + ALL * far.len() < cells.len() / 2);
            for j in 0..2 {
                let (mut sum, mut all) = ([0.0; 2], [0.0; 2]);
                let add = |to: &mut [f64; 2], from: Pt, v: f64| {
                    let p = pull(x, from);
                    (to[0], to[1]) = (to[0] + v * p[0], to[1] + v * p[1]);
                };
                for &k in &near {
                    for p in cells[k].points() {
                        add(&mut sum, *p, flux[(k, j)] / 3.0);
                    }
                }
                for &b in &far {
                    let (at, row) = boxes.points(b);
                    for (i, p) in at.iter().enumerate() {
                        add(&mut sum, *p, boxes.flux()[(row + i, j)]);
                    }
                }
                for (k, c) in cells.iter().enumerate() {
                    for p in c.points() {
                        add(&mut all, *p, flux[(k, j)] / 3.0);
                    }
                }
                let off = (sum[0] - all[0]).hypot(sum[1] - all[1]) / all[0].hypot(all[1]);
                assert!(off < 3e-3, "{x:?} {j}: {off:e}");
            }
        }
    }
}
