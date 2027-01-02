//! Flux along the board in the thickness of a foil where there is none.
//!
//! Openings have the same flux through the planes of a foil's two faces. What
//! lies between them is air, and flux runs in it along the board too: `μ₀ T H`
//! per width, `H` the mean of the fields on the two planes, less close to the
//! edge ([`rim::along`]). To the first order in the thickness it is as if each
//! opening had half of `jωμ₀ T` on each face, where copper has its wall
//! impedance. The change of the system's matrix is `−jωμ₀ ∫ σ T H²`.

use super::boxes::heaps;
use super::joint::Felt;
use super::{
    Cell, Group, Loss, Mat, On, Rim, Row, Rows, State, System, Weight, add, at_point, by_shape,
    par_map_items,
};
use std::collections::{BTreeMap, HashMap};

/// A symmetric form on a group's shapes and the voltages round it.
pub(super) struct Form {
    pub own: Mat<f64>,
    /// A shape with a voltage.
    pub mixed: Rows,
    /// By voltages, the lower first.
    pub volts: HashMap<(u32, u32), f64>,
}

impl Form {
    fn new(r: usize) -> Self {
        Self {
            own: Mat::zeros(r, r),
            mixed: HashMap::new(),
            volts: HashMap::new(),
        }
    }

    fn add(&mut self, more: Self) {
        self.own += more.own;
        for (f, v) in more.mixed {
            let to = self.mixed.entry(f).or_insert_with(|| vec![0.0; v.len()]);
            to.iter_mut().zip(v).for_each(|(a, b)| *a += b);
        }
        for (k, v) in more.volts {
            *self.volts.entry(k).or_default() += v;
        }
    }

    /// Two even fields with each other, `same` if they are one.
    fn even(&mut self, a: &[Row], b: &[Row], same: bool) {
        let r = self.own.ncols();
        let (x, y) = (by_shape(a, r, |_| 1.0), by_shape(b, r, |w| w));
        let mut both = Mat::zeros(r, r);
        add(&mut both, &x, &y, 1.0);
        Loss::mix(&mut self.mixed, b, &x, 1.0);
        if same {
            self.own += both;
        } else {
            self.own += &both + both.transpose();
            let y = by_shape(b, r, |_| 1.0);
            Loss::mix(&mut self.mixed, a, &y, 1.0);
        }
        for ((w, a), (_, b)) in a.iter().zip(b) {
            let (Some(a), Some(b)) = (a, b) else { continue };
            for (f, v) in &a.0 {
                for (e, u) in b.0.iter().filter(|x| !same || f <= &x.0) {
                    let twice = if !same && f == e { 2.0 } else { 1.0 };
                    *self.volts.entry((*f.min(e), *f.max(e))).or_default() +=
                        twice * w * (v[0] * u[0] + v[1] * u[1]);
                }
            }
        }
    }
}

/// The cavities whose even fields a part has: [`Weight::Along`]'s.
type Key = [Option<(usize, usize)>; 2];

impl System<'_> {
    /// What the flux along a group's openings changes.
    pub(super) fn along_openings(
        &self,
        g: &Group,
        (cells, flux, shapes, name): (&[Cell], &[Vec<f64>], &Mat<f64>, &HashMap<On, usize>),
        threads: usize,
    ) -> Vec<(Weight, Form)> {
        // by layer and what lies over and under, as far as a field is known
        type Next = [Option<(usize, f64)>; 2];
        let mut places: BTreeMap<(usize, [Option<usize>; 2]), (Next, Vec<usize>)> = BTreeMap::new();
        for (m, &(l, t)) in g.cells.iter().enumerate() {
            let t = t as usize;
            if self.state[l][t] != State::Near {
                continue;
            }
            let sides = [false, true].map(|below| self.beside(l, t, below));
            if sides.iter().all(|c| c.is_some_and(|c| c.straight)) {
                continue;
            }
            let next = [0, 1].map(|k| {
                let c = sides[k].filter(|c| !c.straight)?;
                Some((if k == 1 { c.lower } else { c.upper }, c.h))
            });
            let key = (l, next.map(|n| n.map(|n| n.0)));
            places.entry(key).or_insert((next, Vec::new())).1.push(m);
        }
        let mut out: BTreeMap<Key, Form> = BTreeMap::new();
        for ((l, _), (next, mut places)) in places {
            let heaps = heaps(&mut places, &|&m| cells[m].centre);
            let felt = self.felt(g, (cells, flux, shapes.ncols()), (l, next));
            let one =
                |some: &&[usize]| self.along_some((l, next), some, &felt, (g, cells, shapes, name));
            let chunks: Vec<&[usize]> = heaps.iter().map(|&(a, b)| &places[a..b]).collect();
            for few in chunks.chunks(2 * threads.max(1)) {
                for part in par_map_items(few, threads, &one) {
                    for (k, form) in part {
                        match out.entry(k) {
                            std::collections::btree_map::Entry::Vacant(e) => drop(e.insert(form)),
                            std::collections::btree_map::Entry::Occupied(mut e) => {
                                e.get_mut().add(form);
                            }
                        }
                    }
                }
            }
        }
        out.into_iter()
            .map(|([a, b], form)| (Weight::Along(a, b), form))
            .collect()
    }

    fn along_some(
        &self,
        (l, next): (usize, [Option<(usize, f64)>; 2]),
        some: &[usize],
        felt: &[Felt; 2],
        (g, cells, shapes, name): (&Group, &[Cell], &Mat<f64>, &HashMap<On, usize>),
    ) -> Vec<(Key, Form)> {
        let r = shapes.ncols();
        let here: Vec<(usize, Cell)> = some
            .iter()
            .map(|&m| g.cells[m].1 as usize)
            .map(|t| (t, Cell::new(self.plan.corners(t))))
            .collect();
        let thick = self.layers.thickness[l];
        // half of each side's field, squared
        let weight = |t: usize, k: usize| {
            let share = self
                .rims
                .get(&(l, t as u32))
                .map_or(1.0, |r: &Rim| r.along[k]);
            0.25 * thick * share * self.plan.area[t] / 3.0
        };
        let mut all: Vec<(Option<(usize, usize)>, Vec<Row>)> = Vec::new();
        for (k, n) in next.iter().enumerate() {
            let Some((other, _)) = *n else { continue };
            let mut rows: Vec<Row> = Vec::new();
            for (t, c) in &here {
                let even = self.beside(l, *t, k == 1);
                let even = even.map(|v| (self.even(v, *t, shapes, name), self.bends_at(v, *t)));
                for (i, x) in c.points().iter().enumerate() {
                    rows.push((
                        weight(*t, i),
                        even.as_ref().map(|(e, b)| at_point(e, c, (*x, b[i]))),
                    ));
                }
            }
            all.push((Some((l.min(other), l.max(other))), rows));
        }
        let mut own = Mat::<f64>::zeros(6 * here.len(), r);
        for f in felt {
            if let Some(more) = f.own(&here, cells) {
                own += more;
            }
        }
        let mut out = Vec::new();
        let mut form = Form::new(r);
        let weighed = Mat::from_fn(own.nrows(), r, |i, j| {
            weight(here[i / 6].0, i / 2 % 3) * own[(i, j)]
        });
        add(&mut form.own, &own, &weighed, 1.0);
        out.push(([None, None], form));
        for (i, (c, rows)) in all.iter().enumerate() {
            let mut form = Form::new(r);
            let mut meet = Mat::zeros(r, r);
            add(&mut meet, &own, &by_shape(rows, r, |w| w), 1.0);
            form.own = &meet + meet.transpose();
            Loss::mix(&mut form.mixed, rows, &own, 1.0);
            out.push(([None, *c], form));
            for (j, (d, others)) in all.iter().enumerate().skip(i) {
                let mut form = Form::new(r);
                form.even(rows, others, i == j);
                out.push(([*c, *d], form));
            }
        }
        out
    }
}
