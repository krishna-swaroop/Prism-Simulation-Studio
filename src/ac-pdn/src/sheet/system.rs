//! The unknowns, their equations and the sweep.

use super::field::{Cell, Side, across, same};
use super::layers::Layers;
use super::plan::{NONE, Plan};
use crate::kernel::curve::{Pt, cross, sub};
use crate::kernel::cut::par_map_items;
use crate::material::{Series, wall_impedance};
use crate::policy::{COPPER_SIGMA, MU0};
use crate::terms::{Term, TermBuilder};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::{Mat, Par, Side as Triangle, Spec};
use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;
use sim_numerics::sparse::{
    Factorization, SparseColumns, SymMatrix, SymPattern, SymbolicAnalysis,
};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::sync::Arc;

/// A sparse column: `(unknown, value)`.
pub type Column = Vec<(usize, f64)>;

/// Edge unknowns one group of openings may have to be solved on its own, all
/// with all; larger ones go into the sparse system.
const ALONE: usize = 6000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Weight {
    /// `1 / Z_ser` of a cavity.
    Series(usize),
    /// `jωε / h` between two layers that have copper, none between.
    Shunt(usize, usize),
    /// `1 / jωμ₀`.
    Flux,
    /// `−Z_wall (h / Z_ser)²`: what the loss on a layer's face differs from
    /// that of the even current of a cavity between closed planes.
    Face(usize, usize),
    /// `1 / Z_wall` of a barrel, by its plating in nm.
    Barrel(u32),
}

/// A field's unknown: `(layer, edge)`.
type On = (usize, u32);

/// Openings that touch each other, on one layer or through a cavity.
struct Group {
    /// `(layer, triangle)`.
    cells: Vec<(usize, u32)>,
    /// `(layer, edge)`.
    edges: Vec<(usize, u32)>,
}

/// Current across a layer's gap, `width` wide.
pub struct Strip {
    pub layer: usize,
    pub ends: (Pt, Pt),
    pub width: f64,
}

/// A group by the few shapes its field takes: its own unknowns are how much
/// of each there is.
struct Few {
    count: usize,
    /// `(weight, shape, shape, value)`, the upper triangle.
    own: Vec<(Weight, u32, u32, f64)>,
    /// `(weight, shape, voltage unknown, value)`.
    drives: Vec<(Weight, u32, u32, f64)>,
    /// `(port, shape, value)`.
    ports: Vec<(usize, u32, f64)>,
    /// `(weight, voltage unknown, voltage unknown, value)`.
    voltages: Vec<(Weight, u32, u32, f64)>,
}

pub struct System<'a> {
    plan: &'a Plan,
    layers: &'a Layers,
    /// Per layer, whether a triangle lacks copper.
    missing: &'a [Vec<bool>],
    /// Per cavity and vertex, the voltage's unknown.
    voltage: Vec<Vec<u32>>,
    groups: Vec<Group>,
    /// Edges whose field in the top layer is taken as zero: where no layer
    /// has copper, one potential in all of them does nothing, so a tree of
    /// edges from the copper to each such vertex carries none.
    idle: Vec<bool>,
    /// Triangles without copper on any layer and wider than the cavities let
    /// a field vary in: flux runs straight through the stack there.
    through: Vec<bool>,
    /// Unknowns of the edges that are in the sparse system.
    edge: HashMap<(usize, u32), u32>,
    n: usize,
    /// How far open space is felt (m).
    reach: f64,
    threads: usize,
}

/// `∫ N_i · N_k` of a triangle's three edge functions, each along its edge.
fn mass(p: [Pt; 3]) -> [[f64; 3]; 3] {
    let two = cross(sub(p[1], p[0]), sub(p[2], p[0]));
    let grad = [0, 1, 2].map(|i: usize| {
        let d = sub(p[(i + 2) % 3], p[(i + 1) % 3]);
        [-d[1] / two, d[0] / two]
    });
    let g = |a: usize, b: usize| grad[a][0] * grad[b][0] + grad[a][1] * grad[b][1];
    let m = |a: usize, b: usize| two / 24.0 * if a == b { 2.0 } else { 1.0 };
    let mut out = [[0.0; 3]; 3];
    for (e, row) in out.iter_mut().enumerate() {
        for (f, v) in row.iter_mut().enumerate() {
            let (i, j, k, l) = (e, (e + 1) % 3, f, (f + 1) % 3);
            *v = m(i, k) * g(j, l) - m(i, l) * g(j, k) - m(j, k) * g(i, l) + m(j, l) * g(i, k);
        }
    }
    out
}

fn find(up: &mut [u32], mut x: u32) -> u32 {
    while up[x as usize] != x {
        up[x as usize] = up[up[x as usize] as usize];
        x = up[x as usize];
    }
    x
}

impl<'a> System<'a> {
    #[must_use]
    pub fn new(
        (plan, layers, missing): (&'a Plan, &'a Layers, &'a [Vec<bool>]),
        (reach, threads): (f64, usize),
    ) -> Self {
        let (nl, nt, nv) = (layers.len(), plan.t.len(), plan.p.len());
        let mut copper = vec![vec![false; nv]; nl];
        for l in 0..nl {
            for t in (0..nt).filter(|&t| !missing[l][t]) {
                for v in plan.t[t] {
                    copper[l][v as usize] = true;
                }
            }
        }
        // between two layers that have copper lie one or more cavities: the
        // voltage across all of them is the first one's
        let mut voltage = vec![vec![NONE; nv]; nl.saturating_sub(1)];
        let mut n = 0;
        for v in 0..nv {
            let mut last = None;
            for l in (0..nl).filter(|&l| copper[l][v]) {
                if let Some(c) = last.replace(l) {
                    let c: usize = c;
                    voltage[c][v] = n;
                    n += 1;
                }
            }
        }
        let mut out = Self {
            plan,
            layers,
            missing,
            voltage,
            groups: Vec::new(),
            idle: vec![false; plan.edges.len()],
            through: Vec::new(),
            edge: HashMap::new(),
            n: n as usize,
            reach,
            threads,
        };
        let bare: Vec<bool> = (0..nv).map(|v| (0..nl).all(|l| !copper[l][v])).collect();
        // one that touches copper has the voltages between the layers on it
        out.through = (0..nt)
            .map(|t| {
                plan.t[t].iter().all(|&v| bare[v as usize])
                    && layers.is_through((plan, missing), t)
            })
            .collect();
        out.idle = out.tree(&bare);
        out.group();
        out
    }

    /// The edges by which the vertices `bare` are reached from the others.
    fn tree(&self, bare: &[bool]) -> Vec<bool> {
        let edges = &self.plan.edges;
        let mut at: Vec<Vec<u32>> = vec![Vec::new(); bare.len()];
        let mut rim: Vec<u32> = Vec::new();
        for (e, ends) in edges.iter().enumerate() {
            if self.inner(0, e) {
                ends.iter().for_each(|&v| at[v as usize].push(e as u32));
            } else if self.plan.e2t[e][1] == NONE {
                rim.extend(ends);
            }
        }
        let mut idle = vec![false; edges.len()];
        let mut seen: Vec<bool> = bare.iter().map(|b| !b).collect();
        let mut queue: std::collections::VecDeque<u32> =
            (0..bare.len() as u32).filter(|&v| !bare[v as usize]).collect();
        while let Some(v) = queue.pop_front() {
            for &e in &at[v as usize] {
                let [a, b] = edges[e as usize];
                let o = if a == v { b } else { a };
                if seen[o as usize] {
                    continue;
                }
                idle[e as usize] = true;
                seen[o as usize] = true;
                queue.push_back(o);
                // the box's outline is one conductor
                if rim.contains(&o) {
                    for r in std::mem::take(&mut rim) {
                        if !std::mem::replace(&mut seen[r as usize], true) {
                            queue.push_back(r);
                        }
                    }
                }
            }
        }
        idle
    }

    fn inner(&self, l: usize, e: usize) -> bool {
        let s = self.plan.e2t[e];
        s[1] != NONE
            && !(self.idle[e] && (l == 0 || self.one(e)))
            && s.iter().all(|&t| self.missing[l][t as usize])
    }

    /// Whether all layers have one field on edge `e`.
    fn one(&self, e: usize) -> bool {
        let s = self.plan.e2t[e];
        s[1] != NONE && s.iter().all(|&t| *self.through.get(t as usize).unwrap_or(&false))
    }

    /// The layer whose field layer `l` has on edge `e`.
    fn owner(&self, l: usize, e: usize) -> usize {
        if self.one(e) { 0 } else { l }
    }

    fn group(&mut self) {
        let (nl, nt) = (self.layers.len(), self.plan.t.len());
        let id = |l: usize, t: u32| (l * nt) as u32 + t;
        let mut up: Vec<u32> = (0..(nl * nt) as u32).collect();
        let mut join = |a: u32, b: u32| {
            let (a, b) = (find(&mut up, a), find(&mut up, b));
            up[a.max(b) as usize] = a.min(b);
        };
        for l in 0..nl {
            for e in (0..self.plan.edges.len()).filter(|&e| self.inner(l, e)) {
                let [a, b] = self.plan.e2t[e];
                join(id(l, a), id(l, b));
            }
            for t in 0..nt {
                if l + 1 < nl && self.missing[l][t] && self.missing[l + 1][t] {
                    join(id(l, t as u32), id(l + 1, t as u32));
                }
            }
        }
        let mut named: BTreeMap<u32, Group> = BTreeMap::new();
        let empty = || Group {
            cells: Vec::new(),
            edges: Vec::new(),
        };
        for l in 0..nl {
            for t in (0..nt).filter(|&t| self.missing[l][t]) {
                let g = named
                    .entry(find(&mut up, id(l, t as u32)))
                    .or_insert_with(empty);
                g.cells.push((l, t as u32));
            }
            for e in (0..self.plan.edges.len()).filter(|&e| self.inner(l, e)) {
                if self.owner(l, e) != l {
                    continue;
                }
                let root = find(&mut up, id(l, self.plan.e2t[e][0]));
                named.entry(root).or_insert_with(empty).edges.push((l, e as u32));
            }
        }
        for g in named.into_values() {
            if g.edges.is_empty() {
                continue;
            }
            if g.edges.len() > ALONE {
                for &x in &g.edges {
                    self.edge.insert(x, self.n as u32);
                    self.n += 1;
                }
            }
            self.groups.push(g);
        }
    }

    fn sparse(&self, g: &Group) -> bool {
        self.edge.contains_key(&g.edges[0])
    }

    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// The largest groups' edge unknowns and how many are in the sparse
    /// system.
    #[must_use]
    pub fn sizes(&self) -> (usize, usize, usize) {
        let alone = self.groups.iter().filter(|g| !self.sparse(g));
        let most = alone.map(|g| g.edges.len()).max().unwrap_or(0);
        (self.groups.len(), most, self.edge.len())
    }

    /// The voltage between two layers at the circle `ring`, upper less lower.
    #[must_use]
    pub fn on_ring(&self, ring: usize, (upper, lower): (usize, usize), sign: f64) -> Column {
        let v = &self.plan.rings[ring];
        let w = sign / v.len() as f64;
        (upper..lower)
            .flat_map(|c| v.iter().map(move |&v| self.voltage[c][v as usize]))
            .filter(|&f| f != NONE)
            .map(|f| (f as usize, w))
            .collect()
    }

    /// The voltage from `a` to `b` in layer `l`, the mean over a strip
    /// `width` wide.
    fn along(&self, &Strip { layer: l, ends: (a, b), width }: &Strip) -> Vec<(On, f64)> {
        let d = sub(b, a);
        let long = d[0].hypot(d[1]);
        let e = [d[0] / long, d[1] / long];
        let mut sum: BTreeMap<On, f64> = BTreeMap::new();
        for t in (0..self.plan.t.len()).filter(|&t| self.missing[l][t]) {
            let p = self.plan.corners(t);
            let two = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            let mine = clip(&p, (a, b), width);
            for i in 1..mine.len().saturating_sub(1) {
                let (x, y, z) = (mine[0], mine[i], mine[i + 1]);
                let area = 0.5 * cross(sub(y, x), sub(z, x)).abs();
                let c = [0, 1].map(|k| (x[k] + y[k] + z[k]) / 3.0);
                for (k, f, sign) in self.fields(l, t) {
                    // an edge's function turns round the corner across from it
                    let r = sub(c, p[(k + 2) % 3]);
                    let along = (-r[1] * e[0] + r[0] * e[1]) / two;
                    *sum.entry(f).or_default() -= sign * area * along / width;
                }
            }
        }
        sum.into_iter().collect()
    }

    /// A triangle's part of a cavity's field: the voltage's unknowns by their
    /// rise along each of the triangle's edges, and the layers' own fields.
    fn local(&self, c: usize, t: usize) -> ([[f64; 3]; 3], [(u32, u32); 3]) {
        let v = self.plan.t[t].map(|v| self.voltage[c][v as usize]);
        let ends = [0, 1, 2].map(|k: usize| (v[k], v[(k + 1) % 3]));
        (mass(self.plan.corners(t)), ends)
    }

    /// The edges of `t` that layer `l` has a field on: which of the three,
    /// its number and its sense.
    fn fields(&self, l: usize, t: usize) -> impl Iterator<Item = (usize, On, f64)> + '_ {
        let open = self.missing[l][t];
        (0..3)
            .filter(move |_| open)
            .map(move |k| (k, self.plan.t2e[t][k]))
            .filter(move |&(_, e)| self.inner(l, e as usize))
            .map(move |(k, e)| (k, (self.owner(l, e as usize), e), self.plan.sign(t, k)))
    }

    /// The potential on triangle `t` of layer `l` of flux through `s` of
    /// layer `k`, out of the cavity between them.
    fn pair(&self, (l, t, x): (usize, u32, &Cell), (k, s, y): (usize, u32, &Cell), reach: f64) -> f64 {
        let straight = self.through[t as usize] && self.through[s as usize];
        if k != l {
            return if straight {
                0.0
            } else {
                -across(x, y, self.layers.cavities[k.min(l)].h)
            };
        }
        let mut sides = self.sides(l, reach);
        let mut own = self.layers.thickness[l];
        if straight {
            for d in &mut sides {
                if let Side::Cavity { h } = *d {
                    own += 0.5 * h;
                    *d = Side::Straight;
                }
            }
        }
        let own = if s == t { own / self.plan.area[t as usize] } else { 0.0 };
        same(x, y, &sides) + own
    }

    fn sides(&self, l: usize, reach: f64) -> [Side; 2] {
        let cavity = |c: Option<usize>| {
            c.and_then(|c| self.layers.cavities.get(c))
                .map_or(Side::Open { reach }, |s| Side::Cavity { h: s.h })
        };
        [cavity(l.checked_sub(1)), cavity(Some(l))]
    }

    /// The system's terms.
    ///
    /// # Errors
    /// An opening whose matrix is not positive definite.
    pub fn operator(
        &self,
        barrels: &[(Column, f64, f64)],
        (mut ports, strips): (Vec<Column>, &BTreeMap<usize, Strip>),
    ) -> Result<Operator<'a>, String> {
        let strips: BTreeMap<usize, (usize, Vec<(On, f64)>)> = strips
            .iter()
            .map(|(&p, s)| (p, (s.layer, self.along(s))))
            .collect();
        for (&p, (_, on)) in &strips {
            for &(e, v) in on {
                if let Some(&f) = self.edge.get(&e) {
                    ports[p].push((f as usize, v));
                }
            }
        }
        let mut raw: BTreeMap<Weight, Vec<(u32, u32, f64)>> = BTreeMap::new();
        let nl = self.layers.len();
        for c in 0..nl.saturating_sub(1) {
            let mut mine = Vec::new();
            for t in 0..self.plan.t.len() {
                let (m, ends) = self.local(c, t);
                // each edge's rise of the voltage, less the upper layer's
                // field, plus the lower's
                let mut x: Vec<(usize, u32, f64)> = Vec::new();
                for (k, (a, b)) in ends.into_iter().enumerate() {
                    if a != NONE {
                        x.push((k, a, -1.0));
                    }
                    if b != NONE {
                        x.push((k, b, 1.0));
                    }
                }
                for (l, s) in [(c, -1.0), (c + 1, 1.0)] {
                    for (k, e, sign) in self.fields(l, t) {
                        if let Some(&f) = self.edge.get(&e) {
                            x.push((k, f, s * sign));
                        }
                    }
                }
                for &(k, f, u) in &x {
                    for &(q, g, w) in &x {
                        if f <= g {
                            mine.push((f, g, u * w * m[k][q]));
                        }
                    }
                }
            }
            raw.insert(Weight::Series(c), mine);
        }
        self.capacitance(&mut raw);
        let own: Vec<&Group> = self.groups.iter().filter(|g| self.sparse(g)).collect();
        let mut flux = Vec::new();
        for g in own {
            self.flux(g, &mut flux);
        }
        raw.insert(Weight::Flux, flux);
        let alone: Vec<&Group> = self.groups.iter().filter(|g| !self.sparse(g)).collect();
        // the few large ones on every thread, the many small ones side by side
        let (large, small): (Vec<&Group>, Vec<&Group>) =
            alone.into_iter().partition(|g| g.edges.len() > 1000);
        let mut parts = par_map_items(&small, self.threads, &|g| self.alone(g, &strips, 1));
        parts.extend(large.iter().map(|g| self.alone(g, &strips, self.threads)));
        let mut n = self.n;
        for part in parts {
            let part = part?;
            let at = |k: u32| n as u32 + k;
            for &(w, i, j, v) in &part.own {
                raw.entry(w).or_default().push((at(i), at(j), v));
            }
            for &(w, i, f, v) in &part.drives {
                raw.entry(w).or_default().push((f, at(i), v));
            }
            for &(w, f, e, v) in &part.voltages {
                raw.entry(w).or_default().push((f, e, v));
            }
            for &(p, i, v) in &part.ports {
                ports[p].push((at(i) as usize, v));
            }
            n += part.count;
        }
        for (column, squares, plating) in barrels {
            let mine = raw
                .entry(Weight::Barrel((plating * 1e9).round() as u32))
                .or_default();
            for &(i, a) in column {
                for &(j, b) in column.iter().filter(|x| i <= x.0) {
                    mine.push((i as u32, j as u32, a * b / squares));
                }
            }
        }
        let places = raw
            .values()
            .flatten()
            .map(|&(i, j, _)| (i as usize, j as usize));
        let pattern = Arc::new(SymPattern::from_entries(n, places).map_err(text)?);
        let mut terms = Vec::new();
        for (w, v) in raw {
            let mut t = TermBuilder::new(Arc::clone(&pattern));
            for (i, j, x) in v {
                t.add(i as usize, j as usize, x).map_err(text)?;
            }
            terms.push((w, t.finish()));
        }
        Ok(Operator {
            layers: self.layers,
            pattern,
            terms,
            ports,
            threads: self.threads,
        })
    }

    fn capacitance(&self, raw: &mut BTreeMap<Weight, Vec<(u32, u32, f64)>>) {
        let nl = self.layers.len();
        for t in 0..self.plan.t.len() {
            let mut last = None;
            for l in (0..nl).filter(|&l| !self.missing[l][t]) {
                let Some(up) = last.replace(l) else { continue };
                let up: usize = up;
                let mine = raw.entry(Weight::Shunt(up, l)).or_default();
                let mut x: Vec<(usize, u32)> = Vec::new();
                for (k, v) in self.plan.t[t].iter().enumerate() {
                    let all = (up..l).map(|c| self.voltage[c][*v as usize]);
                    x.extend(all.filter(|&f| f != NONE).map(|f| (k, f)));
                }
                for &(k, f) in &x {
                    for &(q, g) in x.iter().filter(|y| f <= y.1) {
                        let w = if k == q { 2.0 } else { 1.0 };
                        mine.push((f, g, self.plan.area[t] / 12.0 * w));
                    }
                }
            }
        }
    }

    /// `Cᵀ G C` of a large group, `G` as far as it is felt.
    fn flux(&self, g: &Group, out: &mut Vec<(u32, u32, f64)>) {
        let mut by_layer: BTreeMap<usize, Vec<(u32, Cell)>> = BTreeMap::new();
        for &(l, t) in &g.cells {
            let cell = Cell::new(self.plan.corners(t as usize));
            by_layer.entry(l).or_default().push((t, cell));
        }
        let turns = |l: usize, t: u32| -> Vec<(u32, f64)> {
            self.fields(l, t as usize)
                .map(|(_, e, s)| (self.edge[&e], s))
                .collect()
        };
        for (&l, cells) in &by_layer {
            let own = self.sides(l, self.reach);
            for (q, h) in [
                (l, None),
                (l + 1, self.layers.cavities.get(l).map(|c| c.h)),
            ] {
                let Some(others) = by_layer.get(&q) else {
                    continue;
                };
                let reach = match h {
                    None => own.iter().map(|s| s.reach()).fold(0.0, f64::max),
                    Some(h) => Side::Cavity { h }.reach(),
                };
                let mut bins: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
                let key = |p: Pt| {
                    (
                        (p[0] / reach).floor() as i64,
                        (p[1] / reach).floor() as i64,
                    )
                };
                for (k, (_, x)) in others.iter().enumerate() {
                    bins.entry(key(x.centre)).or_default().push(k as u32);
                }
                let one = |(t, x): &(u32, Cell)| {
                    let mut found: HashMap<(u32, u32), f64> = HashMap::new();
                    let mine = turns(l, *t);
                    let (i, j) = key(x.centre);
                    let near = (-1..=1).flat_map(|a| (-1..=1).map(move |b| (i + a, j + b)));
                    for &k in near.filter_map(|b| bins.get(&b)).flatten() {
                        let (s, y) = &others[k as usize];
                        let d = crate::kernel::curve::dist(x.centre, y.centre);
                        if d > reach.max(1.5 * x.size.max(y.size)) || (h.is_none() && s < t) {
                            continue;
                        }
                        let v = self.pair((l, *t, x), (q, *s, y), self.reach);
                        let theirs = turns(q, *s);
                        // the pair and its mirror
                        let twice = h.is_some() || s != t;
                        for &(f, a) in &mine {
                            for &(e, b) in &theirs {
                                let v = v * a * b;
                                if twice {
                                    let v = if f == e { 2.0 * v } else { v };
                                    *found.entry((f.min(e), f.max(e))).or_default() += v;
                                } else if f <= e {
                                    *found.entry((f, e)).or_default() += v;
                                }
                            }
                        }
                    }
                    found
                };
                let mut sum: HashMap<(u32, u32), f64> = HashMap::new();
                for part in par_map_items(cells, self.threads, &one) {
                    for (k, v) in part {
                        *sum.entry(k).or_default() += v;
                    }
                }
                let mut sum: Vec<_> = sum.into_iter().map(|((i, j), v)| (i, j, v)).collect();
                sum.sort_unstable_by_key(|x| (x.0, x.1));
                out.extend(sum);
            }
        }
    }

    /// The shapes a small group's field takes: those that answer the voltages
    /// round it and its ports in copper without loss. With loss the field
    /// differs a little; as a mix of the same shapes its power is right to
    /// the second order, at every frequency.
    fn alone(
        &self,
        g: &Group,
        strips: &BTreeMap<usize, (usize, Vec<(On, f64)>)>,
        threads: usize,
    ) -> Result<Few, String> {
        let ne = g.edges.len();
        let name: HashMap<(usize, u32), usize> =
            g.edges.iter().enumerate().map(|(i, &x)| (x, i)).collect();
        let cells: Vec<Cell> = g
            .cells
            .iter()
            .map(|&(_, t)| Cell::new(self.plan.corners(t as usize)))
            .collect();
        let turns: Vec<Vec<(usize, f64)>> = g
            .cells
            .iter()
            .map(|&(l, t)| {
                let own = self.fields(l, t as usize);
                own.map(|(_, e, s)| (name[&e], s)).collect()
            })
            .collect();
        // the flux: G C, then Cᵀ (G C)
        let mut q = Mat::<f64>::zeros(ne, ne);
        let rows: Vec<usize> = (0..g.cells.len()).collect();
        let one = |&m: &usize| {
            let (l, t) = g.cells[m];
            let mut row = vec![0.0; ne];
            for (n, &(k, s)) in g.cells.iter().enumerate() {
                if k.abs_diff(l) > 1 {
                    continue;
                }
                let v = self.pair((l, t, &cells[m]), (k, s, &cells[n]), 1.0);
                for &(e, turn) in &turns[n] {
                    row[e] += v * turn;
                }
            }
            row
        };
        for some in rows.chunks(256) {
            for (&m, row) in some.iter().zip(par_map_items(some, threads, &one)) {
                for &(e, turn) in &turns[m] {
                    for k in 0..ne {
                        q[(k, e)] += turn * row[k];
                    }
                }
            }
        }
        // the cavities
        let mut plan: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for &(l, t) in &g.cells {
            for c in [l.checked_sub(1), Some(l)].into_iter().flatten() {
                if c + 1 < self.layers.len() {
                    plan.entry(c).or_default().push(t);
                }
            }
        }
        let mut drives = Vec::new();
        for (c, mut cells) in plan {
            cells.sort_unstable();
            cells.dedup();
            let h = self.layers.cavities[c].h;
            let mut columns: BTreeMap<u32, usize> = BTreeMap::new();
            let mut drive: Vec<(usize, usize, f64)> = Vec::new();
            let mut series = Mat::<f64>::zeros(ne, ne);
            for &t in &cells {
                let t = t as usize;
                let (m, ends) = self.local(c, t);
                let mut e: Vec<(usize, usize, f64)> = Vec::new();
                for (l, s) in [(c, -1.0), (c + 1, 1.0)] {
                    let own = self.fields(l, t);
                    e.extend(own.map(|(k, x, sign)| (k, name[&x], s * sign)));
                }
                for &(k, x, u) in &e {
                    for &(r, y, w) in &e {
                        series[(x, y)] += u * w * m[k][r] / h;
                    }
                    for (r, (a, b)) in ends.into_iter().enumerate() {
                        for (f, w) in [(a, -1.0), (b, 1.0)] {
                            if f != NONE {
                                let n = columns.len();
                                let f = *columns.entry(f).or_insert(n);
                                drive.push((x, f, u * w * m[k][r] / h));
                            }
                        }
                    }
                }
            }
            let mut names = vec![0; columns.len()];
            columns.iter().for_each(|(&f, &k)| names[k] = f);
            let mut x = Mat::<f64>::zeros(ne, names.len());
            drive.iter().for_each(|&(i, j, v)| x[(i, j)] += v);
            drives.push((c, names, x, series));
        }
        let field = q.clone();
        for d in &drives {
            q += &d.3;
        }
        lower(&mut q).map_err(|e| {
            let p = self.plan.centre(g.cells[0].1 as usize).map(|x| x * 1e3);
            format!("an opening at {p:?} mm: {e}")
        })?;
        // what drives it: the voltages of each cavity and the ports
        let wide: usize = drives.iter().map(|d| d.1.len()).sum();
        let mut loads: Vec<(usize, Vec<(usize, f64)>)> = Vec::new();
        for (&p, (_, on)) in strips {
            let here = on.iter().filter_map(|&(e, v)| Some((*name.get(&e)?, v)));
            let here: Vec<_> = here.collect();
            if !here.is_empty() {
                loads.push((p, here));
            }
        }
        let mut x = Mat::<f64>::zeros(ne, wide + loads.len());
        let mut from = 0;
        for d in &drives {
            x.subcols_mut(from, d.1.len()).copy_from(&d.2);
            from += d.1.len();
        }
        for (k, (_, on)) in loads.iter().enumerate() {
            on.iter().for_each(|&(i, v)| x[(i, wide + k)] += v);
        }
        let shapes = shapes(&q, &x)?;
        let r = shapes.ncols();
        let mut out = Few {
            count: r,
            own: Vec::new(),
            drives: Vec::new(),
            ports: Vec::new(),
            voltages: Vec::new(),
        };
        let mut own = |w: Weight, m: &Mat<f64>, k: f64| {
            let v = shapes.transpose() * (m * &shapes);
            for i in 0..r {
                for j in i..r {
                    let v = 0.5 * k * (v[(i, j)] + v[(j, i)]);
                    out.own.push((w, i as u32, j as u32, v));
                }
            }
        };
        own(Weight::Flux, &field, 1.0);
        for (c, _, _, series) in &drives {
            own(Weight::Series(*c), series, self.layers.cavities[*c].h);
        }
        let to = shapes.transpose() * &x;
        let mut from = 0;
        for (c, names, ..) in &drives {
            let h = self.layers.cavities[*c].h;
            for (k, &f) in names.iter().enumerate() {
                let one = (0..r).map(|i| (Weight::Series(*c), i as u32, f, h * to[(i, from + k)]));
                out.drives.extend(one);
            }
            from += names.len();
        }
        for (k, (p, _)) in loads.iter().enumerate() {
            let one = (0..r).map(|i| (*p, i as u32, to[(i, wide + k)]));
            out.ports.extend(one);
        }
        self.faces(g, (&cells, &turns, &shapes, &name), threads, &mut out);
        Ok(out)
    }

    /// What a group changes in the loss on every face of the copper: the
    /// current there is the cavity's even one and the group's own field, and
    /// there is none where a layer is missing.
    fn faces(
        &self,
        g: &Group,
        (cells, turns, shapes, name): (
            &[Cell],
            &[Vec<(usize, f64)>],
            &Mat<f64>,
            &HashMap<On, usize>,
        ),
        threads: usize,
        out: &mut Few,
    ) {
        let r = shapes.ncols();
        let nl = self.layers.len();
        // each shape's flux through each cell
        let flux: Vec<Vec<f64>> = turns
            .iter()
            .map(|t| {
                let sum = |k: usize| t.iter().map(|&(e, s)| s * shapes[(e, k)]).sum();
                (0..r).map(sum).collect()
            })
            .collect();
        self.walls(g, &flux, out);
        let box_of = |some: &[usize], by: f64| {
            let mut b = [[f64::INFINITY; 2], [f64::NEG_INFINITY; 2]];
            for &m in some {
                for k in 0..2 {
                    b[0][k] = b[0][k].min(cells[m].centre[k] - by);
                    b[1][k] = b[1][k].max(cells[m].centre[k] + by);
                }
            }
            b
        };
        for l in 0..nl {
            for (c, side) in [l.checked_sub(1), Some(l)].into_iter().zip(self.sides(l, OUTER)) {
                let cavity = c.filter(|&c| c + 1 < nl);
                // the layers whose flux is felt here, and its sense
                let mut from = vec![(l, false, 1.0)];
                if let Some(c) = cavity {
                    from.push((if c == l { l + 1 } else { c }, true, -1.0));
                }
                // the even current turns the other way seen from below
                let sense = if cavity == Some(l) { 1.0 } else { -1.0 };
                let mine: Vec<(usize, bool, f64)> = (0..cells.len())
                    .flat_map(|m| {
                        let at = g.cells[m].0;
                        let here = from.iter().filter(move |f| f.0 == at);
                        here.map(move |f| (m, f.1, f.2 * sense))
                    })
                    .collect();
                if mine.is_empty() {
                    continue;
                }
                let reach = side.reach();
                let near: Vec<usize> = mine.iter().map(|m| m.0).collect();
                let b = box_of(&near, reach);
                let around: Vec<usize> = (0..self.plan.t.len())
                    .filter(|&t| {
                        let p = self.plan.centre(t);
                        (0..2).all(|k| b[0][k] < p[k] && p[k] < b[1][k])
                    })
                    .collect();
                let weight = Weight::Face(l, c.unwrap_or(0).min(nl - 2));
                // each shape's flux through the cells felt here
                let felt = Mat::from_fn(mine.len(), r, |m, i| {
                    mine[m].2 / std::f64::consts::TAU * flux[mine[m].0][i]
                });
                let one = |some: &&[usize]| {
                    let mut part = Loss::new(r);
                    let mut rows: Vec<Row> = Vec::new();
                    let (mut taken, mut slopes) = (Vec::new(), Vec::new());
                    for &t in *some {
                        let missing = self.missing[l][t];
                        if missing && cavity.is_none() {
                            continue;
                        }
                        let here = Cell::new(self.plan.corners(t));
                        let even = cavity.map(|c| self.even(c, t, shapes, name));
                        let w = self.plan.area[t] / 3.0;
                        if missing {
                            // unless it is another group's opening
                            if even.as_ref().is_some_and(|e| !e.1.is_empty()) {
                                let points = here.points().iter();
                                let at = |x: &Pt| (w, even.as_ref().map(|e| at_point(e, &here, *x)));
                                taken.extend(points.map(at));
                            }
                            continue;
                        }
                        let d = |m: &(usize, bool, f64)| {
                            crate::kernel::curve::dist(cells[m.0].centre, here.centre)
                        };
                        if !mine.iter().any(|m| d(m) < reach + cells[m.0].size) {
                            continue;
                        }
                        for x in here.points() {
                            slopes.extend(mine.iter().map(|m| {
                                if d(m) < reach + cells[m.0].size {
                                    cells[m.0].slope(*x, side, m.1)
                                } else {
                                    [0.0; 2]
                                }
                            }));
                            rows.push((w, even.as_ref().map(|e| at_point(e, &here, *x))));
                        }
                    }
                    let n = mine.len();
                    let turned = Mat::from_fn(2 * rows.len(), n, |i, m| {
                        let s = slopes[i / 2 * n + m];
                        if i % 2 == 0 { s[1] } else { -s[0] }
                    });
                    part.copper(&rows, &(turned * &felt));
                    part.missing(&taken);
                    part
                };
                let chunks: Vec<&[usize]> = around.chunks(64).collect();
                let mut own = vec![0.0; r * r];
                for part in par_map_items(&chunks, threads, &one) {
                    for i in 0..r {
                        for j in i..r {
                            own[i * r + j] += part.shapes[(i, j)];
                        }
                    }
                    let mixed = part.mixed.into_iter();
                    out.drives.extend(mixed.map(|((i, f), v)| (weight, i, f, v)));
                    let volts = part.voltages.into_iter();
                    out.voltages
                        .extend(volts.map(|((f, e), v)| (weight, f, e, v)));
                }
                for i in 0..r {
                    for j in i..r {
                        out.own.push((weight, i as u32, j as u32, own[i * r + j]));
                    }
                }
            }
        }
    }

    /// The loss right at the copper edges. There the current on both faces
    /// grows as `C / √d` and so does the flux beside the edge, down to the
    /// foil's thickness `t`; round the edge of a thick plate (the map `dz/dw =
    /// (2t/π) √(w² − 1)`) it adds up to `C² [2 ln(D/t) + 2π + 2 ln 4π]` as
    /// far as `D`. [`Self::faces`] sees less of it on the triangle at the edge:
    /// [`at_edge`].
    fn walls(&self, g: &Group, flux: &[Vec<f64>], out: &mut Few) {
        let r = out.count;
        let mut sum: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        for (&(l, t), flux) in g.cells.iter().zip(flux) {
            for e in self.plan.t2e[t as usize].map(|e| e as usize) {
                let [a, b] = self.plan.e2t[e];
                let o = if a == t { b } else { a };
                if o == NONE || self.missing[l][o as usize] {
                    continue;
                }
                let [p, q] = self.plan.edges[e].map(|v| self.plan.p[v as usize]);
                let long = crate::kernel::curve::dist(p, q);
                let (open, copper) = (self.plan.area[t as usize], self.plan.area[o as usize]);
                let log = (2.0 * copper / long / self.layers.thickness[l]).ln();
                let (_, seen) = at_edge(log);
                let more = 2.0 * (log + PI + (4.0 * PI).ln() - 1.0 - seen);
                // C² of unit flux
                let high = 2.0 * open / long;
                let (mean, _) = at_edge((high / self.layers.thickness[l]).ln());
                let c2 = high / (mean * mean) / (open * open);
                let sum = sum.entry(l).or_insert_with(|| vec![0.0; r * r]);
                for i in 0..r {
                    for j in i..r {
                        sum[i * r + j] += long * more.max(0.0) * c2 * flux[i] * flux[j];
                    }
                }
            }
        }
        for (l, sum) in sum {
            let weight = Weight::Face(l, l.min(self.layers.len() - 2));
            for i in 0..r {
                for j in i..r {
                    out.own.push((weight, i as u32, j as u32, sum[i * r + j]));
                }
            }
        }
    }

    /// The even current of cavity `c` on triangle `t`, `−e / h` along its
    /// three edges: by voltage unknowns, and by shape.
    fn even(&self, c: usize, t: usize, shapes: &Mat<f64>, name: &HashMap<On, usize>) -> Even {
        let h = self.layers.cavities[c].h;
        let (_, ends) = self.local(c, t);
        let mut volts: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
        for (k, (a, b)) in ends.into_iter().enumerate() {
            for (f, s) in [(a, 1.0), (b, -1.0)] {
                if f != NONE {
                    volts.entry(f).or_default()[k] += s / h;
                }
            }
        }
        let mut own = Vec::new();
        for (l, s) in [(c, 1.0), (c + 1, -1.0)] {
            for (k, e, sign) in self.fields(l, t) {
                if let Some(&row) = name.get(&e) {
                    own.resize(shapes.ncols(), [0.0; 3]);
                    for (i, o) in own.iter_mut().enumerate() {
                        o[k] += s * sign / h * shapes[(row, i)];
                    }
                }
            }
        }
        (volts.into_iter().collect(), own)
    }
}

/// Near the edge of a foil of thickness `t`, where the current far from it is
/// `C / √d` and flux runs straight through the foil: for a triangle on the
/// edge, `H` high, by `ln(H/t)`, the mean flux in it over `C / √H`, and what
/// [`Loss`] sees of a face's loss, over `C²`. From a fine solution of a long
/// slot, 100 to 1 against its edge's own size.
fn at_edge(log: f64) -> (f64, f64) {
    const TABLE: [(f64, f64); 9] = [
        (1.107, 0.657),
        (1.396, 0.821),
        (1.700, 0.980),
        (1.983, 1.114),
        (2.215, 1.209),
        (2.385, 1.270),
        (2.498, 1.305),
        (2.570, 1.323),
        (2.612, 1.333),
    ];
    // H/t from 1/4 by doubling
    let x = (log / std::f64::consts::LN_2 + 2.0).clamp(0.0, 8.0);
    let k = (x as usize).min(7);
    let f = x - k as f64;
    let mix = |a: f64, b: f64| a * (1.0 - f) + b * f;
    let (a, b) = (TABLE[k], TABLE[k + 1]);
    (mix(a.0, b.0), mix(a.1, b.1))
}

/// How far the current on an outer face is followed (m).
const OUTER: f64 = 4e-3;

/// Along a triangle's edges: per voltage unknown, per shape.
type Even = (Vec<(u32, [f64; 3])>, Vec<[f64; 3]>);

/// The same at a point, as vectors.
fn at_point(e: &Even, t: &Cell, x: Pt) -> (Vec<(u32, Pt)>, Vec<Pt>) {
    let n = t.edge_functions(x);
    let at = |v: &[f64; 3]| [0, 1].map(|k| (0..3).map(|i| v[i] * n[i][k]).sum());
    (
        e.0.iter().map(|(f, v)| (*f, at(v))).collect(),
        e.1.iter().map(at).collect(),
    )
}

/// `∫ |H|²` over some faces, less the even current's where that is counted
/// already.
struct Loss {
    /// The upper triangle counts.
    shapes: Mat<f64>,
    mixed: HashMap<(u32, u32), f64>,
    voltages: HashMap<(u32, u32), f64>,
}

/// A point's weight and the even current there.
type Row = (f64, Option<(Vec<(u32, Pt)>, Vec<Pt>)>);

/// The even current of each shape at each point, `x` and `y` below each
/// other, times `f` of the point's weight.
fn by_shape(rows: &[Row], r: usize, f: impl Fn(f64) -> f64) -> Mat<f64> {
    Mat::from_fn(2 * rows.len(), r, |i, j| {
        let (w, even) = &rows[i / 2];
        let v = even.as_ref().and_then(|e| e.1.get(j));
        v.map_or(0.0, |v| f(*w) * v[i % 2])
    })
}

impl Loss {
    fn new(r: usize) -> Self {
        Self {
            shapes: Mat::zeros(r, r),
            mixed: HashMap::new(),
            voltages: HashMap::new(),
        }
    }

    fn mix(&mut self, rows: &[Row], of: &Mat<f64>) {
        for (n, (w, even)) in rows.iter().enumerate() {
            for (f, v) in even.iter().flat_map(|e| &e.0) {
                for i in 0..of.ncols() {
                    let x = of[(2 * n, i)] * v[0] + of[(2 * n + 1, i)] * v[1];
                    *self.mixed.entry((i as u32, *f)).or_default() += w * x;
                }
            }
        }
    }

    /// On copper: the shapes' own current, and it with the even one.
    fn copper(&mut self, rows: &[Row], own: &Mat<f64>) {
        let r = self.shapes.ncols();
        let mut scaled = own.clone();
        for (n, (w, _)) in rows.iter().enumerate() {
            for i in 0..r {
                scaled[(2 * n, i)] *= w;
                scaled[(2 * n + 1, i)] *= w;
            }
        }
        let cross = by_shape(rows, r, |_| 1.0).transpose() * &scaled;
        self.shapes += own.transpose() * &scaled + &cross + cross.transpose();
        self.mix(rows, own);
    }

    /// No copper: the even current's loss is taken back.
    fn missing(&mut self, rows: &[Row]) {
        let r = self.shapes.ncols();
        let even = by_shape(rows, r, |_| 1.0);
        self.shapes -= even.transpose() * by_shape(rows, r, |w| w);
        self.mix(rows, &(faer::Scale(-1.0) * &even));
        for (w, even) in rows {
            let volts = even.iter().flat_map(|e| &e.0);
            for (f, v) in volts.clone() {
                for (e, u) in volts.clone().filter(|x| f <= &x.0) {
                    *self.voltages.entry((*f, *e)).or_default() -= w * (v[0] * u[0] + v[1] * u[1]);
                }
            }
        }
    }
}

/// Share of the strongest answer below which a shape is left out.
const WEAK: f64 = 1e-6;

/// An orthonormal basis of `Q⁻¹ X`, `Q = L Lᵀ`, without its weak directions.
fn shapes(l: &Mat<f64>, x: &Mat<f64>) -> Result<Mat<f64>, String> {
    let mut y = x.clone();
    solve_lower_triangular_in_place(l.as_ref(), y.as_mut(), Par::Seq);
    // each column alike: a voltage and an ampere have no common measure
    for c in y.col_iter_mut() {
        let n = c.norm_l2();
        if n > 0.0 {
            c.iter_mut().for_each(|v| *v /= n);
        }
    }
    let g = y.transpose() * &y;
    let e = g
        .self_adjoint_eigen(Triangle::Lower)
        .map_err(|e| format!("{e:?}"))?;
    let (s, u) = (e.S(), e.U());
    let n = g.nrows();
    let top = (0..n).map(|i| s[i]).fold(0.0, f64::max);
    let kept: Vec<usize> = (0..n).filter(|&i| s[i] > WEAK * top).collect();
    let basis = Mat::from_fn(n, kept.len(), |i, j| u[(i, kept[j])] / s[kept[j]].sqrt());
    let mut out = &y * &basis;
    solve_upper_triangular_in_place(l.transpose(), out.as_mut(), Par::Seq);
    Ok(out)
}

/// The Cholesky factor in place of a symmetric matrix.
fn lower(q: &mut Mat<f64>) -> Result<(), String> {
    let par = Par::Seq;
    use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
    let size = cholesky_in_place_scratch::<f64>(q.nrows(), par, Spec::default());
    let mut memory = MemBuffer::new(size);
    let regular = LltRegularization::default();
    cholesky_in_place(
        q.as_mut(),
        regular,
        par,
        MemStack::new(&mut memory),
        Spec::default(),
    )
    .map(|_| ())
    .map_err(|e| format!("{e:?}"))
}

/// The part of a triangle in the strip from `a` to `b`.
fn clip(p: &[Pt; 3], (a, b): (Pt, Pt), width: f64) -> Vec<Pt> {
    let d = sub(b, a);
    let long = d[0].hypot(d[1]);
    let e = [d[0] / long, d[1] / long];
    let along = |x: Pt| (x[0] - a[0]) * e[0] + (x[1] - a[1]) * e[1];
    let off = |x: Pt| (x[1] - a[1]) * e[0] - (x[0] - a[0]) * e[1];
    let half = 0.5 * width;
    let sides: [&dyn Fn(Pt) -> f64; 4] = [
        &|x| along(x),
        &|x| long - along(x),
        &|x| half - off(x),
        &|x| half + off(x),
    ];
    let mut p = p.to_vec();
    for f in sides {
        let mut out = Vec::with_capacity(p.len() + 1);
        for (i, &x) in p.iter().enumerate() {
            let y = p[(i + 1) % p.len()];
            let (u, v) = (f(x), f(y));
            if u >= 0.0 {
                out.push(x);
            }
            if (u >= 0.0) != (v >= 0.0) {
                let t = u / (u - v);
                out.push([x[0] + t * (y[0] - x[0]), x[1] + t * (y[1] - x[1])]);
            }
        }
        p = out;
        if p.is_empty() {
            break;
        }
    }
    p
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// `A(ω) = Σ θ(ω) A_t`.
pub struct Operator<'a> {
    layers: &'a Layers,
    pub pattern: Arc<SymPattern>,
    terms: Vec<(Weight, Term)>,
    ports: Vec<Column>,
    threads: usize,
}

impl Operator<'_> {
    fn weight(&self, k: Weight, w: f64) -> Complex64 {
        let y = |c: usize| self.layers.cavities[c].series(w).inv();
        match k {
            Weight::Series(c) => y(c),
            Weight::Shunt(u, l) => (u..l)
                .map(|c| self.layers.cavities[c].shunt(w).inv())
                .sum::<Complex64>()
                .inv(),
            Weight::Flux => Complex64::new(0.0, w * MU0).inv(),
            Weight::Face(l, c) => {
                let q = y(c) * self.layers.cavities[c].h;
                -wall_impedance(self.layers.thickness[l], COPPER_SIGMA, w) * q * q
            }
            Weight::Barrel(t) => wall_impedance(f64::from(t) * 1e-9, COPPER_SIGMA, w).inv(),
        }
    }

    /// The port matrix at each of `freqs`.
    ///
    /// # Errors
    /// A frequency whose system does not factor.
    pub fn sweep(&self, freqs: &[f64]) -> Result<Vec<CMatrix>, String> {
        let symbolic = SymbolicAnalysis::new(Arc::clone(&self.pattern), &[]).map_err(text)?;
        let complex = |c: &Column| {
            let mut sum: BTreeMap<usize, f64> = BTreeMap::new();
            for &(i, v) in c {
                *sum.entry(i).or_default() += v;
            }
            let all = sum.into_iter();
            all.map(|(i, v)| (i, Complex64::new(v, 0.0))).collect()
        };
        let ports: Vec<Vec<(usize, Complex64)>> = self.ports.iter().map(complex).collect();
        let b = SparseColumns::new(self.pattern.n(), &ports).map_err(text)?;
        let n = ports.len();
        let one = |f: &f64| -> Result<CMatrix, String> {
            let w = std::f64::consts::TAU * f;
            let mut a = SymMatrix::zeros(Arc::clone(&self.pattern));
            let values = a.values_mut();
            for (k, t) in &self.terms {
                let theta = self.weight(*k, w);
                for (slot, _, _, v) in t.entries() {
                    values[slot] += theta * v;
                }
            }
            let z = Factorization::new(&symbolic, &a)
                .and_then(|f| f.port_matrix(&b))
                .map_err(text)?;
            Ok(CMatrix::from_fn(n, |i, j| z[i * n + j]))
        };
        par_map_items(freqs, self.threads, &one).into_iter().collect()
    }
}
