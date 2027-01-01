//! What the currents on a foil's two faces have in common beside openings.
//!
//! Each face has the even current of its cavity, if there is one, and that of
//! the openings' own field. While the foil is no thicker than a skin depth or
//! two the two share its copper, and its loss is `Z (K₁² + K₂²) + 2 Z_tr K₁ K₂`
//! ([`through_impedance`]). [`super::System::through`] has the part of the two
//! even currents, this the rest: without it a track thinner than a skin depth
//! loses less than it would at direct current.

use super::{
    Cell, Group, Loss, Mat, OUTER, On, PATCH, Pt, Row, Rows, Side, State, System, by_shape,
    par_map_items, through,
};
use std::collections::{BTreeMap, HashMap};

/// On one layer's copper between the same neighbours; above, then below.
pub(super) struct Joint {
    pub layer: usize,
    /// The cavity on each side, as [`super::Weight::Face`] has it.
    pub sides: [Option<usize>; 2],
    /// A shape's own current above (row) with another's below.
    pub own: Mat<f64>,
    /// A shape's own current (row) on one side with the even one of another on
    /// the other side.
    pub meet: [Mat<f64>; 2],
    /// The same with the even one of a voltage.
    pub met: [Rows; 2],
}

/// Spatial grid indexing opening cells by their centre for `O(1)` local
/// range queries in [`super::System::faces`] and [`super::System::joint`].
pub(super) struct CellGrid {
    reach: f64,
    bin: f64,
    grid: HashMap<(i64, i64), Vec<usize>>,
}

impl CellGrid {
    pub(super) fn new(reach: f64, mine: &[(usize, bool, f64)], cells: &[Cell]) -> Self {
        let max_size = mine.iter().map(|m| cells[m.0].size).fold(0.0, f64::max);
        let bin = (reach + max_size).max(1e-6);
        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for (idx, m) in mine.iter().enumerate() {
            let c = cells[m.0].centre;
            let key = ((c[0] / bin).floor() as i64, (c[1] / bin).floor() as i64);
            grid.entry(key).or_default().push(idx);
        }
        Self { reach, bin, grid }
    }

    pub(super) fn any_near(&self, pt: Pt, mine: &[(usize, bool, f64)], cells: &[Cell]) -> bool {
        if mine.is_empty() {
            return false;
        }
        let ix = (pt[0] / self.bin).floor() as i64;
        let iy = (pt[1] / self.bin).floor() as i64;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(list) = self.grid.get(&(ix + dx, iy + dy)) {
                    for &idx in list {
                        let cell = &cells[mine[idx].0];
                        let d0 = cell.centre[0] - pt[0];
                        let d1 = cell.centre[1] - pt[1];
                        let lim = self.reach + cell.size;
                        if d0 * d0 + d1 * d1 < lim * lim {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    pub(super) fn near_box(
        &self,
        lo: Pt,
        hi: Pt,
        mine: &[(usize, bool, f64)],
        cells: &[Cell],
    ) -> Vec<usize> {
        if mine.is_empty() {
            return Vec::new();
        }
        let ix0 = ((lo[0] - self.bin) / self.bin).floor() as i64;
        let iy0 = ((lo[1] - self.bin) / self.bin).floor() as i64;
        let ix1 = ((hi[0] + self.bin) / self.bin).floor() as i64;
        let iy1 = ((hi[1] + self.bin) / self.bin).floor() as i64;
        let mut out = Vec::new();
        for ix in ix0..=ix1 {
            for iy in iy0..=iy1 {
                if let Some(list) = self.grid.get(&(ix, iy)) {
                    for &idx in list {
                        let cell = &cells[mine[idx].0];
                        let ax = (lo[0] - cell.centre[0])
                            .max(cell.centre[0] - hi[0])
                            .max(0.0);
                        let ay = (lo[1] - cell.centre[1])
                            .max(cell.centre[1] - hi[1])
                            .max(0.0);
                        let lim = self.reach + cell.size;
                        if ax * ax + ay * ay < lim * lim {
                            out.push(idx);
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }
}

/// A shape's own current on one side: which cells are felt, whether across the
/// cavity, and in which sense, indexed by a spatial grid for fast lookup.
struct Felt {
    side: Side,
    cells: Vec<(usize, bool, f64)>,
    flux: Mat<f64>,
    grid: CellGrid,
}

impl System<'_> {
    pub(super) fn joint(
        &self,
        g: &Group,
        (cells, turns, shapes, name): (
            &[Cell],
            &[Vec<(usize, f64)>],
            &Mat<f64>,
            &HashMap<On, usize>,
        ),
        threads: usize,
    ) -> Vec<Joint> {
        let (r, nl) = (shapes.ncols(), self.layers.len());
        let flux = through(turns, shapes);
        // copper by what lies over and under it: the next layer and the height
        type Next = Option<(usize, f64)>;
        let mut places: BTreeMap<(usize, [Option<usize>; 2]), ([Next; 2], Vec<usize>)> =
            BTreeMap::new();
        for &t in &self.round(cells) {
            for l in (0..nl).filter(|&l| self.state[l][t] == State::Copper) {
                let next = [false, true].map(|below| {
                    let c = self.beside(l, t, below).filter(|c| !c.straight)?;
                    Some((if below { c.lower } else { c.upper }, c.h))
                });
                let key = (l, next.map(|n| n.map(|n| n.0)));
                places.entry(key).or_insert((next, Vec::new())).1.push(t);
            }
        }
        let mut out = Vec::new();
        for ((l, _), (next, places)) in places {
            let felt = [false, true].map(|below| {
                let sense = if below { 1.0 } else { -1.0 };
                let (side, from) = match next[usize::from(below)] {
                    None => {
                        let outer = if below { nl - 1 } else { 0 };
                        (Side::Open { reach: OUTER }, vec![(outer, false, sense)])
                    }
                    Some((k, h)) => (
                        Side::Cavity { h },
                        vec![(l, false, sense), (k, true, -sense)],
                    ),
                };
                let here = |m: usize| {
                    let at = g.cells[m].0;
                    let mine = from.iter().filter(move |f| f.0 == at);
                    mine.map(move |f| (m, f.1, f.2))
                };
                let felt_cells: Vec<_> = (0..cells.len()).flat_map(here).collect();
                let flux = Mat::from_fn(felt_cells.len(), r, |m, i| {
                    felt_cells[m].2 / std::f64::consts::TAU * flux[felt_cells[m].0][i]
                });
                Felt::new(side, felt_cells, flux, cells)
            });
            if felt.iter().all(|f| f.cells.is_empty()) {
                continue;
            }
            let mut around: Vec<(usize, Cell)> = places
                .into_iter()
                .map(|t| (t, Cell::new(self.plan.corners(t))))
                .filter(|(_, c)| felt.iter().any(|f| f.any_near(c, cells)))
                .collect();
            around.sort_by_key(|(_, c)| c.centre.map(|x| (x / PATCH).floor() as i64));
            let one =
                |some: &&[(usize, Cell)]| self.some((l, next), some, &felt, (cells, shapes, name));
            let mut sum: Option<([Mat<f64>; 3], [Rows; 2])> = None;
            let chunks: Vec<&[(usize, Cell)]> = around.chunks(64).collect();
            // a part is as large as the sum: few at a time
            for few in chunks.chunks(2 * threads.max(1)) {
                for (all, rows) in par_map_items(few, threads, &one) {
                    let Some((to, to_rows)) = &mut sum else {
                        sum = Some((all, rows));
                        continue;
                    };
                    to.iter_mut().zip(all).for_each(|(a, b)| *a += b);
                    for (to, rows) in to_rows.iter_mut().zip(rows) {
                        for (f, v) in rows {
                            let to = to.entry(f).or_insert_with(|| vec![0.0; r]);
                            to.iter_mut().zip(v).for_each(|(a, b)| *a += b);
                        }
                    }
                }
            }
            let Some(([own, up, down], met)) = sum else {
                continue;
            };
            let cavity = |below: usize| next[below].map(|_| (l + below).max(1) - 1);
            out.push(Joint {
                layer: l,
                sides: [cavity(0), cavity(1)].map(|c| c.map(|c| c.min(nl - 2))),
                own,
                meet: [up, down],
                met,
            });
        }
        // right at the copper edges the two currents are alike, and run the
        // same way: on the flat faces of [`Self::walls`]' plate `C² [ln(D/t) +
        // ln 4π]` each, so twice that in common
        let mut on: Vec<usize> = g.cells.iter().map(|c| c.0).collect();
        on.dedup();
        for l in on {
            let mut both = Mat::<f64>::zeros(r, r);
            self.rims(
                (g, l),
                &flux,
                2.0 * (4.0 * std::f64::consts::PI).ln(),
                &mut both,
            );
            out.push(Joint {
                layer: l,
                sides: [None; 2],
                own: both * faer::Scale(-0.5),
                meet: [(); 2].map(|()| Mat::zeros(r, r)),
                met: Default::default(),
            });
        }
        out
    }

    /// On some triangles of a layer: own above with own below, own with the even
    /// one across, by shape and by voltage.
    fn some(
        &self,
        (l, next): (usize, [Option<(usize, f64)>; 2]),
        some: &[(usize, Cell)],
        felt: &[Felt; 2],
        (cells, shapes, name): (&[Cell], &Mat<f64>, &HashMap<On, usize>),
    ) -> ([Mat<f64>; 3], [Rows; 2]) {
        let r = shapes.ncols();
        let mut rows: [Vec<Row>; 2] = [Vec::new(), Vec::new()];
        for (t, here) in some {
            let w = self.plan.area[*t] / 3.0;
            for (k, rows) in rows.iter_mut().enumerate() {
                let even = next[k].and_then(|_| self.beside(l, *t, k == 1));
                let even = even.map(|c| self.even(c, *t, shapes, name));
                let at = |x: &_| (w, even.as_ref().map(|e| super::at_point(e, here, *x)));
                rows.extend(here.points().iter().map(at));
            }
        }
        let own = felt.each_ref().map(|f| {
            let near = f.near_chunk(some, cells);
            let mut own = Mat::<f64>::zeros(2 * rows[0].len(), r);
            if near.is_empty() {
                return own;
            }
            let n = near.len();
            let reach = f.side.reach();
            let mut turned = Mat::<f64>::zeros(own.nrows(), n);
            let mut hits = Vec::new();
            for (t_idx, (_, c)) in some.iter().enumerate() {
                hits.clear();
                for (pos, &m_idx) in near.iter().enumerate() {
                    let cell = &cells[f.cells[m_idx].0];
                    let d0 = cell.centre[0] - c.centre[0];
                    let d1 = cell.centre[1] - c.centre[1];
                    let lim = reach + cell.size;
                    if d0 * d0 + d1 * d1 < lim * lim {
                        hits.push(pos);
                    }
                }
                if hits.is_empty() {
                    continue;
                }
                for (p_idx, x) in c.points().iter().enumerate() {
                    let r0 = 2 * (3 * t_idx + p_idx);
                    for &pos in &hits {
                        let (m, over, _) = f.cells[near[pos]];
                        let s = cells[m].slope(*x, f.side, over);
                        turned[(r0, pos)] = s[1];
                        turned[(r0 + 1, pos)] = -s[0];
                    }
                }
            }
            let flux = Mat::from_fn(n, r, |m, i| f.flux[(near[m], i)]);
            super::add_product(&mut own, &turned, &flux);
            own
        });
        let mut both = Mat::zeros(r, r);
        let weighed = Mat::from_fn(own[1].nrows(), r, |i, j| rows[1][i / 2].0 * own[1][(i, j)]);
        super::add(&mut both, &own[0], &weighed, 1.0);
        let mut met: [Rows; 2] = Default::default();
        let meet = [0, 1].map(|k| {
            let (own, even) = (&own[k], &rows[1 - k]);
            let mut meet = Mat::zeros(r, r);
            if even
                .iter()
                .any(|e| e.1.as_ref().is_some_and(|e| !e.1.is_empty()))
            {
                super::add(&mut meet, own, &by_shape(even, r, |w| w), 1.0);
            }
            Loss::mix(&mut met[k], even, own, 1.0);
            meet
        });
        let [up, down] = meet;
        ([both, up, down], met)
    }
}

impl Felt {
    fn new(
        side: Side,
        felt_cells: Vec<(usize, bool, f64)>,
        flux: Mat<f64>,
        cells: &[Cell],
    ) -> Self {
        let grid = CellGrid::new(side.reach(), &felt_cells, cells);
        Self {
            side,
            cells: felt_cells,
            flux,
            grid,
        }
    }

    fn any_near(&self, here: &Cell, cells: &[Cell]) -> bool {
        self.grid.any_near(here.centre, &self.cells, cells)
    }

    fn near_chunk(&self, some: &[(usize, Cell)], cells: &[Cell]) -> Vec<usize> {
        if self.cells.is_empty() || some.is_empty() {
            return Vec::new();
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for (_, c) in some {
            for k in 0..2 {
                lo[k] = lo[k].min(c.centre[k]);
                hi[k] = hi[k].max(c.centre[k]);
            }
        }
        self.grid.near_box(lo, hi, &self.cells, cells)
    }
}
