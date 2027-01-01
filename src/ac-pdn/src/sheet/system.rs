//! The unknowns, their equations and the sweep.

mod joint;

use super::dense::{add, eigen, lower, par, product, times};
use super::field::{Cell, Side, across, same};
use super::layers::{Layers, WIDE};
use super::plan::{NONE, Plan};
use super::reduced;
use crate::kernel::curve::{Pt, cross, sub};
use crate::kernel::cut::par_map_items;
use crate::material::{Series, through_impedance, wall_impedance};
use crate::policy::{COPPER_SIGMA, MU0};
use crate::terms::{Term, TermBuilder};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Mat, Par};
use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;
use sim_numerics::sparse::{Factorization, Pool, SymMatrix, SymPattern, SymbolicAnalysis};
use std::collections::{BTreeMap, HashMap, hash_map::Entry};
use std::f64::consts::PI;
use std::sync::Arc;

/// A sparse column: `(unknown, value)`.
pub type Column = Vec<(usize, f64)>;

/// Squares of plating between ports that are tied: next to nothing, for the
/// factorization to stand on.
const TIE: f64 = 0.01;

/// Edge unknowns one group of openings may have to be solved on its own, all
/// with all; larger ones go into the sparse system.
const ALONE: usize = 3000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Weight {
    /// `1 / Z_ser` of all cavities between two layers.
    Series(usize, usize),
    /// `jωε / h` between two layers that have copper, none between.
    Shunt(usize, usize),
    /// `1 / jωμ₀`.
    Flux,
    /// `−Z_wall (h / Z_ser)²`: what the loss on a layer's face differs from
    /// that of the even current of a cavity between closed planes.
    Face(usize, usize),
    /// `1 / (jωμ₀ + 2^(n/8) Z_wall)`: a shape's field energy and the loss of
    /// the currents its own flux drives, `2^(n/8) / m` of it, on foil as
    /// thick as a layer.
    Crowd(usize, i32, i32),
    /// [`Self::Face`] where a shape's own current meets the even one: less by
    /// as [`Self::Crowd`] is less than `1 / jωμ₀`.
    Meet(usize, usize, i32),
    /// Between the cavities above and below a layer: `(above, layer, below)`,
    /// the layers that bound them. The current on one face of its foil has a
    /// field on the other.
    Through(usize, usize, usize),
    /// What that changes in the cavity above (`true`) or below alone.
    Back(usize, usize, usize, bool),
    /// Between the two faces of a layer's foil, of the openings' own currents,
    /// each as by [`Self::Crowd`] of its number ([`joint`]).
    Both(usize, i32, i32),
    /// The same of an own current on one face and a cavity's even one on the
    /// other.
    Across(usize, usize, i32),
    /// A barrel's voltage and current.
    One,
    /// `−Z_wall` of a barrel, by its plating in nm.
    Barrel(u32),
    /// `−jωμ₀`: a barrel thinner or thicker than its vertex stands for.
    Thin,
}

/// What a layer is at a triangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Copper,
    /// None, but near some: it has a field of its own.
    Near,
    /// None far and wide, nor beyond it: flux runs straight on to the next
    /// layer (`true`: below), whose field it has.
    Follows(bool),
    /// None far and wide, between two layers that have copper or a field: the
    /// two cavities are one.
    Gone,
}

/// A field's unknown: `(layer, edge)`.
type On = (usize, u32);

/// A cavity between two layers at a triangle.
#[derive(Clone, Copy, Debug)]
struct Cavity {
    upper: usize,
    lower: usize,
    h: f64,
    /// Its two sides have one field: flux runs straight through.
    straight: bool,
}

/// Openings that touch each other, on one layer or through a cavity.
struct Group {
    /// `(layer, triangle)`.
    cells: Vec<(usize, u32)>,
    edges: Vec<On>,
}

/// A barrel that joins two layers.
pub struct Barrel {
    pub voltage: Column,
    /// Squares of its wall.
    pub squares: f64,
    pub plating: f64,
    /// Its field besides its vertex's, `∫ B / μ₀` per ampere (m).
    pub more: f64,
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
    /// The field on the group's edges (row) of each shape.
    shapes: Mat<f64>,
}

/// Edges whose field is that of a few shapes: the edges' places beyond the
/// unknowns, the shapes' among them.
pub(super) struct Told {
    pub edges: usize,
    pub shapes: usize,
    pub of: Mat<f64>,
}

pub struct System<'a> {
    plan: &'a Plan,
    layers: &'a Layers,
    /// Per layer, whether a triangle lacks copper.
    missing: &'a [Vec<bool>],
    /// Per cavity and vertex, the voltage's unknown.
    voltage: Vec<Vec<u32>>,
    groups: Vec<Group>,
    /// Edges whose field in the top layer is taken as zero ([`Self::tree`]).
    idle: Vec<bool>,
    /// Per layer and triangle.
    state: Vec<Vec<State>>,
    /// Unknowns of the edges that are in the sparse system.
    edge: HashMap<(usize, u32), u32>,
    n: usize,
    /// How far open space is felt from each triangle (m).
    reach: Vec<f64>,
    /// The triangles by the square their centre is in, [`SQUARE`] wide.
    squares: HashMap<(i64, i64), Vec<u32>>,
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
        (reach, threads): (Vec<f64>, usize),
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
            state: Vec::new(),
            voltage,
            groups: Vec::new(),
            idle: vec![false; plan.edges.len()],
            edge: HashMap::new(),
            n: n as usize,
            reach,
            squares: HashMap::new(),
            threads,
        };
        for t in 0..nt {
            let c = plan.centre(t).map(|x| (x / SQUARE).floor() as i64);
            out.squares.entry((c[0], c[1])).or_default().push(t as u32);
        }
        out.state = out.states(&copper);
        out.idle = out.tree();
        out.group();
        out
    }

    fn states(&self, copper: &[Vec<bool>]) -> Vec<Vec<State>> {
        let (nl, nt) = (self.layers.len(), self.plan.t.len());
        // how far a field on layer `l` spreads at a triangle: by the way to
        // the nearest copper over or under it
        let spread = |l: usize, t: usize| -> f64 {
            let above = (0..l).rev().find(|&k| !self.missing[k][t]);
            let below = (l + 1..nl).find(|&k| !self.missing[k][t]);
            let up = above.map(|k| self.layers.height(k, l));
            let down = below.map(|k| self.layers.height(l, k));
            let nearest = up.into_iter().chain(down).reduce(f64::min);
            nearest.map_or_else(|| self.layers.widest(l), |h| WIDE * h)
        };
        let far: Vec<Vec<bool>> = (0..nl)
            .map(|l| {
                let widest: Vec<f64> = (0..nt).map(|t| spread(l, t)).collect();
                let open = (0..nt).filter(|&t| self.missing[l][t]);
                let most = open.map(|t| widest[t]).fold(0.0, f64::max);
                let away = self.copper_distance(&copper[l], 1.5 * most);
                let one = |t: usize| {
                    let v = self.plan.t[t].map(|v| v as usize);
                    self.missing[l][t]
                        && !v.iter().any(|&v| copper[l][v])
                        && (v.iter().all(|&v| away[v] > widest[t])
                            || self.plan.area[t] > 0.43 * widest[t] * widest[t])
                };
                (0..nt).map(one).collect()
            })
            .collect();
        let mut out = vec![vec![State::Copper; nt]; nl];
        for t in 0..nt {
            let first = (0..nl).find(|&l| !self.missing[l][t]);
            let last = (0..nl).rfind(|&l| !self.missing[l][t]);
            for l in (0..nl).filter(|&l| self.missing[l][t]) {
                out[l][t] = match (first, last) {
                    _ if !far[l][t] => State::Near,
                    (Some(a), _) if l < a => State::Follows(true),
                    (_, Some(z)) if l > z => State::Follows(false),
                    (Some(_), _) => State::Gone,
                    // open all the way: one field, the last layer's
                    _ if l + 1 < nl && (0..nl).all(|l| far[l][t]) => State::Follows(true),
                    _ => State::Near,
                };
            }
        }
        // where a layer goes with the copper above beside where it goes with
        // that below, it would join the two; and a corner with copper below
        // it has that one's potential
        for (l, state) in out.iter_mut().enumerate() {
            let mut below = vec![false; self.plan.p.len()];
            for t in 0..nt {
                let down = state[t] == State::Follows(true);
                for v in self.plan.t[t].map(|v| v as usize) {
                    below[v] |= down || (l + 1..nl).any(|k| copper[k][v]);
                }
            }
            for t in 0..nt {
                let any = || self.plan.t[t].iter().any(|&v| below[v as usize]);
                if state[t] == State::Follows(false) && any() {
                    state[t] = State::Near;
                }
            }
        }
        // a layer with a field farther out does not end at this one, which
        // would hold it back like copper: it is not there at all
        for t in 0..nt {
            for down in [true, false] {
                let mut beyond = false;
                for k in 0..nl {
                    let state = &mut out[if down { k } else { nl - 1 - k }][t];
                    beyond |= *state == State::Near;
                    if beyond && *state == State::Follows(down) {
                        *state = State::Gone;
                    }
                }
            }
        }
        out
    }

    /// Each vertex's distance to a layer's copper along edges, up to `most`.
    fn copper_distance(&self, copper: &[bool], most: f64) -> Vec<f64> {
        let mut d: Vec<f64> = copper
            .iter()
            .map(|&c| if c { 0.0 } else { f64::INFINITY })
            .collect();
        loop {
            let mut moved = false;
            for e in &self.plan.edges {
                let [a, b] = e.map(|v| v as usize);
                let l = crate::kernel::curve::dist(self.plan.p[a], self.plan.p[b]);
                for (a, b) in [(a, b), (b, a)] {
                    if d[a] + l < d[b] && d[a] < most {
                        d[b] = d[a] + l;
                        moved = true;
                    }
                }
            }
            if !moved {
                return d;
            }
        }
    }

    /// Edges that join all the pieces copper falls into, and each vertex
    /// without any, with no edge to spare: the potential of such a piece, the
    /// same in all layers, does nothing by itself.
    fn tree(&self) -> Vec<bool> {
        let edges = &self.plan.edges;
        let nl = self.layers.len();
        // one potential where some layer has no field along the edge
        let mut up: Vec<u32> = (0..self.plan.p.len() as u32).collect();
        let mut idle = vec![false; edges.len()];
        for all in [false, true] {
            for (e, &[a, b]) in edges.iter().enumerate() {
                if (0..nl).all(|l| self.owner(l, e).is_some()) != all {
                    continue;
                }
                let (a, b) = (find(&mut up, a), find(&mut up, b));
                if a != b {
                    up[a.max(b) as usize] = a.min(b);
                    idle[e] = all;
                }
            }
        }
        idle
    }

    /// The unknown of layer `l`'s field on edge `e`; `None`: it is zero, or
    /// the layer is gone there.
    fn owner(&self, l: usize, e: usize) -> Option<On> {
        let s = self.plan.e2t[e];
        if s[1] == NONE {
            return None;
        }
        let s = s.map(|t| self.state[l][t as usize]);
        if s.contains(&State::Copper) || s == [State::Gone; 2] {
            return None;
        }
        for x in s {
            match x {
                State::Follows(true) => return self.owner(l + 1, e),
                State::Follows(false) => return self.owner(l - 1, e),
                _ => {}
            }
        }
        Some((l, e as u32))
    }

    /// The unknown, unless the tree has it.
    fn field(&self, l: usize, e: usize) -> Option<On> {
        let on = self.owner(l, e)?;
        (!self.idle[e] || self.owner(0, e) != Some(on)).then_some(on)
    }

    /// The cavity next to layer `l` at triangle `t`, above or below.
    fn beside(&self, l: usize, t: usize, below: bool) -> Option<Cavity> {
        let mut k = l;
        loop {
            k = if below {
                (k + 1 < self.layers.len()).then_some(k + 1)?
            } else {
                k.checked_sub(1)?
            };
            if self.state[k][t] != State::Gone {
                break;
            }
        }
        let (upper, lower) = (l.min(k), l.max(k));
        let straight = self.state[upper][t] == State::Follows(true)
            || self.state[lower][t] == State::Follows(false);
        Some(Cavity {
            upper,
            lower,
            h: self.layers.height(upper, lower),
            straight,
        })
    }

    /// The cavities of a triangle that take a voltage or a field.
    fn cavities(&self, t: usize) -> impl Iterator<Item = Cavity> + '_ {
        let next = move |l: usize| {
            let there = self.state[l][t] != State::Gone;
            there.then(|| self.beside(l, t, true)).flatten()
        };
        (0..self.layers.len())
            .filter_map(next)
            .filter(|c| !c.straight)
    }

    fn group(&mut self) {
        let (nl, nt) = (self.layers.len(), self.plan.t.len());
        // the fields on every triangle
        let mut names: HashMap<On, u32> = HashMap::new();
        let mut all: Vec<On> = Vec::new();
        let mut cells: Vec<(usize, u32, [u32; 3])> = Vec::new();
        for l in 0..nl {
            for t in 0..nt {
                if matches!(self.state[l][t], State::Copper | State::Gone) {
                    continue;
                }
                let mut mine = [NONE; 3];
                for (k, m) in mine.iter_mut().enumerate() {
                    if let Some(on) = self.field(l, self.plan.t2e[t][k] as usize) {
                        *m = *names.entry(on).or_insert_with(|| {
                            all.push(on);
                            all.len() as u32 - 1
                        });
                    }
                }
                if mine != [NONE; 3] {
                    cells.push((l, t as u32, mine));
                }
            }
        }
        let mut up: Vec<u32> = (0..all.len() as u32).collect();
        let mut join = |a: u32, b: u32| {
            let (a, b) = (find(&mut up, a), find(&mut up, b));
            up[a.max(b) as usize] = a.min(b);
        };
        // openings meet on a layer, or through a cavity
        let mut above: HashMap<u32, (usize, u32)> = HashMap::new();
        for (l, t, mine) in &cells {
            let mut own = mine.iter().copied().filter(|&m| m != NONE);
            let first = own.next().unwrap_or(0);
            own.for_each(|m| join(first, m));
            if let Some((k, other)) = above.insert(*t, (*l, first)) {
                let met = self.beside(*l, *t as usize, false);
                if met.is_some_and(|c| c.upper == k) {
                    join(first, other);
                }
            }
        }
        let mut named: BTreeMap<u32, Group> = BTreeMap::new();
        for (l, t, mine) in &cells {
            let first = mine.iter().copied().find(|&m| m != NONE).unwrap_or(0);
            let g = named.entry(find(&mut up, first)).or_insert_with(|| Group {
                cells: Vec::new(),
                edges: Vec::new(),
            });
            g.cells.push((*l, *t));
        }
        for (k, on) in all.iter().enumerate() {
            if let Some(g) = named.get_mut(&find(&mut up, k as u32)) {
                g.edges.push(*on);
            }
        }
        for g in named.into_values() {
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

    /// Whether `ring` lies on copper of layer `l`.
    #[must_use]
    pub fn lands(&self, ring: usize, l: usize) -> bool {
        let v = &self.plan.rings[ring];
        (0..self.plan.t.len())
            .filter(|&t| self.plan.t[t].iter().any(|x| v.contains(x)))
            .all(|t| !self.missing[l][t])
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

    /// What a barrel of radius `r` at `ring` has besides, if one vertex stands
    /// for it ([`Barrel::more`]).
    #[must_use]
    pub fn besides(
        &self,
        (ring, r): (usize, f64),
        (upper, lower): (usize, usize),
        radii: &[f64],
    ) -> f64 {
        let v = &self.plan.rings[ring];
        if v.len() > 1 {
            return 0.0;
        }
        self.layers.height(upper, lower) / std::f64::consts::TAU * (radii[v[0] as usize] / r).ln()
    }

    /// The voltage from `a` to `b` in layer `l`, the mean over a strip
    /// `width` wide.
    fn along(
        &self,
        &Strip {
            layer: l,
            ends: (a, b),
            width,
        }: &Strip,
    ) -> Vec<(On, f64)> {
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

    /// The rise along a triangle's edges of the voltage across a cavity.
    fn rises(&self, c: Cavity, t: usize) -> Vec<(usize, u32, f64)> {
        let mut out = Vec::new();
        for c in c.upper..c.lower {
            let v = self.plan.t[t].map(|v| self.voltage[c][v as usize]);
            for k in 0..3 {
                for (f, s) in [(v[k], -1.0), (v[(k + 1) % 3], 1.0)] {
                    if f != NONE {
                        out.push((k, f, s));
                    }
                }
            }
        }
        out
    }

    /// The edges of `t` that layer `l` has a field on: which of the three,
    /// its unknown and its sense.
    fn fields(&self, l: usize, t: usize) -> impl Iterator<Item = (usize, On, f64)> + '_ {
        let open = !matches!(self.state[l][t], State::Copper | State::Gone);
        (0..3).filter(move |_| open).filter_map(move |k| {
            let on = self.field(l, self.plan.t2e[t][k] as usize)?;
            Some((k, on, self.plan.sign(t, k)))
        })
    }

    /// The fields of a cavity's two layers as they add to the rise.
    fn turns(&self, c: Cavity, t: usize) -> impl Iterator<Item = (usize, On, f64)> + '_ {
        let of =
            move |l: usize, s: f64| self.fields(l, t).map(move |(k, e, sign)| (k, e, s * sign));
        of(c.upper, -1.0).chain(of(c.lower, 1.0))
    }

    /// The way through the foil of flux through triangle `t` of layer `l`'s
    /// opening (m). It is the foil's thickness but at copper's edge, which
    /// flux goes round: a plate of thickness `T` is as one without that ends
    /// `T/2π [1 + ln(4πD/T)]` further out, `D` how far the edge's own field
    /// reaches, `h/2π` over a plane `h` away. That moves the energy of `C / √d`
    /// by `T C² [1 + ln(4πD/T)]`, and straight flux in the edge's triangle
    /// and in the one between it and the next would have `32/9` and `8/9`.
    fn across_foil(&self, l: usize, t: usize) -> f64 {
        let thick = self.layers.thickness[l];
        let at_copper = self.plan.t2e[t].into_iter().filter(|&e| {
            let beside = self.plan.e2t[e as usize];
            beside
                .iter()
                .any(|&o| o != NONE && !self.missing[l][o as usize])
        });
        let long = |e: u32| {
            let [a, b] = self.plan.edges[e as usize].map(|v| self.plan.p[v as usize]);
            crate::kernel::curve::dist(a, b)
        };
        let Some(long) = at_copper.map(long).reduce(f64::max) else {
            return thick;
        };
        let high = 2.0 * self.plan.area[t] / long;
        let near = [false, true].iter().filter_map(|&b| self.beside(l, t, b));
        let reach = near
            .map(|c| c.h / std::f64::consts::TAU)
            .fold(high.max(thick), f64::min);
        let round = ((4.0 * PI * reach / thick).ln() + 1.0 / 9.0) * 9.0 / 32.0;
        // closer to the edge than its thickness flux does run straight
        let far = (high / thick).min(1.0);
        thick * (far * round.max(0.0) + 1.0 - far)
    }

    /// The potential on triangle `t` of layer `l` of flux through `s` of
    /// layer `k`, out of the cavity between them.
    fn pair(
        &self,
        (l, t, x): (usize, u32, &Cell),
        (k, s, y): (usize, u32, &Cell),
        reach: f64,
    ) -> f64 {
        let (t, s) = (t as usize, s as usize);
        if k != l {
            // the cavity as either of the two has it
            let below = k > l;
            let has = |c: &Cavity| (c.upper, c.lower) == (k.min(l), k.max(l));
            let one = self.beside(l, t, below).filter(has);
            let two = self.beside(k, s, !below).filter(has);
            return match (one, two) {
                (Some(a), Some(b)) if !(a.straight && b.straight) => -across(x, y, a.h),
                _ => 0.0,
            };
        }
        let mut own = if s == t { self.across_foil(l, t) } else { 0.0 };
        let sides = [false, true].map(|below| {
            let (a, b) = (self.beside(l, t, below), self.beside(l, s, below));
            match (a, b) {
                (Some(a), Some(b)) if a.straight && b.straight => {
                    own += 0.5 * a.h;
                    Side::Straight
                }
                (Some(a), Some(b)) => Side::Cavity { h: a.h.min(b.h) },
                _ => Side::Open { reach },
            }
        });
        let own = if s == t { own / self.plan.area[t] } else { 0.0 };
        same(x, y, &sides) + own
    }

    /// The system's terms.
    ///
    /// # Errors
    /// An opening whose matrix is not positive definite.
    pub fn operator<'b>(
        &'b self,
        barrels: &[Barrel],
        (mut ports, strips, ties): (Vec<Column>, &BTreeMap<usize, Strip>, &[Vec<usize>]),
    ) -> Result<Operator<'b>, String> {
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
        let t0 = std::time::Instant::now();
        let show = std::env::var_os("OPENINGS").is_some();
        let tell = |what: &str| {
            if show {
                eprintln!("  part {:.2} {what}", t0.elapsed().as_secs_f64());
            }
        };
        let mut raw: BTreeMap<Weight, Vec<(u32, u32, f64)>> = BTreeMap::new();
        for t in 0..self.plan.t.len() {
            let m = mass(self.plan.corners(t));
            for c in self.cavities(t) {
                let mut x = self.rises(c, t);
                x.extend(
                    self.turns(c, t)
                        .filter_map(|(k, e, s)| Some((k, *self.edge.get(&e)?, s))),
                );
                let mine = raw.entry(Weight::Series(c.upper, c.lower)).or_default();
                for &(k, f, u) in &x {
                    for &(q, g, w) in &x {
                        if f <= g {
                            mine.push((f, g, u * w * m[k][q]));
                        }
                    }
                }
            }
        }
        tell("series");
        self.capacitance(&mut raw);
        tell("shunt");
        let mut flux = [Vec::new(), Vec::new()];
        for g in self.groups.iter().filter(|g| self.sparse(g)) {
            self.flux(g, &mut flux);
        }
        let [flux, far] = flux;
        raw.insert(Weight::Flux, flux);
        tell("flux");
        let alone: Vec<&Group> = self.groups.iter().filter(|g| !self.sparse(g)).collect();
        // the few large ones on every thread, the many small ones side by side
        let (large, small): (Vec<&Group>, Vec<&Group>) =
            alone.into_iter().partition(|g| g.edges.len() > 1000);
        let mut parts = par_map_items(&small, self.threads, &|g| self.alone(g, &strips, 1));
        parts.extend(large.iter().map(|g| self.alone(g, &strips, self.threads)));
        tell("openings");
        let mut n = self.n;
        let mut told: Vec<Told> = Vec::new();
        let mut beyond: HashMap<On, u32> = HashMap::new();
        for (part, g) in parts.into_iter().zip(small.iter().chain(&large)) {
            let part = part?;
            told.push(Told {
                edges: beyond.len(),
                shapes: n,
                of: part.shapes,
            });
            for &on in &g.edges {
                beyond.insert(on, beyond.len() as u32);
            }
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
        let first_barrel = n;
        for b in barrels {
            let i = n as u32;
            n += 1;
            let mut add = |w: Weight, f: u32, v: f64| raw.entry(w).or_default().push((f, i, v));
            for &(f, v) in &b.voltage {
                add(Weight::One, f as u32, v);
            }
            add(
                Weight::Barrel((b.plating * 1e9).round() as u32),
                i,
                b.squares,
            );
            add(Weight::Thin, i, b.more);
        }
        // ports at one voltage: the first is left, and how much of its current
        // each other takes is an unknown
        let mut gone = vec![false; ports.len()];
        for tie in ties {
            let Some((&first, others)) = tie.split_first() else {
                continue;
            };
            for &k in others {
                gone[k] = true;
                let i = n as u32;
                n += 1;
                let own = ports[k].iter().copied();
                let less = ports[first].iter().map(|&(f, v)| (f, -v));
                for (f, v) in own.chain(less) {
                    raw.entry(Weight::One).or_default().push((f as u32, i, v));
                }
                let little = Weight::Barrel((crate::policy::PLATING_M * 1e9).round() as u32);
                raw.entry(little).or_default().push((i, i, TIE));
            }
        }
        let mut gone = gone.into_iter();
        ports.retain(|_| !gone.next().unwrap_or(false));
        tell("together");
        let raw: Vec<(Weight, Vec<(u32, u32, f64)>)> = raw.into_iter().collect();
        let places: Vec<&[(u32, u32, f64)]> = raw.iter().map(|r| &r.1[..]).collect();
        let pattern = SymPattern::from_lists(n, &places, self.threads).map_err(text)?;
        let pattern = Arc::new(pattern);
        tell("pattern");
        let one = |(w, v): &(Weight, Vec<(u32, u32, f64)>)| {
            let mut t = TermBuilder::new(Arc::clone(&pattern));
            for &(i, j, x) in v {
                t.add(i as usize, j as usize, x).map_err(text)?;
            }
            Ok((*w, t.finish()))
        };
        let terms = par_map_items(&raw, self.threads, &one);
        let terms = terms.into_iter().collect::<Result<Vec<_>, String>>()?;
        drop(raw);
        let main = terms.len();
        let mut terms = terms;
        beyond.values_mut().for_each(|e| *e += n as u32);
        told.iter_mut().for_each(|t| t.edges += n);
        terms.extend(self.through(n + beyond.len(), &beyond)?);
        if !far.is_empty() {
            terms.push((Weight::Flux, term(n, &far, self.threads)?));
        }
        tell("terms");
        Ok(Operator {
            system: self,
            layers: self.layers,
            pattern,
            main,
            told,
            terms,
            ports,
            kinds: vec![0, self.n - self.edge.len(), first_barrel],
            threads: self.threads,
        })
    }

    /// What the currents on a foil's two faces have in common, on the unknowns
    /// and, beyond them, the edges the shapes tell.
    fn through(&self, n: usize, beyond: &HashMap<On, u32>) -> Result<Vec<(Weight, Term)>, String> {
        let mut raw: BTreeMap<Weight, HashMap<(u32, u32), f64>> = BTreeMap::new();
        for t in 0..self.plan.t.len() {
            let m = mass(self.plan.corners(t));
            let rise = |c: Cavity| {
                let mut x = self.rises(c, t);
                x.extend(self.turns(c, t).filter_map(|(k, e, s)| {
                    let at = self.edge.get(&e).or_else(|| beyond.get(&e))?;
                    Some((k, *at, s))
                }));
                x
            };
            for l in (0..self.layers.len()).filter(|&l| self.state[l][t] == State::Copper) {
                let sides = (self.beside(l, t, false), self.beside(l, t, true));
                let (Some(a), Some(b)) = sides else { continue };
                if a.straight || b.straight {
                    continue;
                }
                let (x, y) = (rise(a), rise(b));
                let at = (a.upper, l, b.lower);
                let both = raw.entry(Weight::Through(at.0, at.1, at.2)).or_default();
                for &(k, f, u) in &x {
                    for &(q, g, v) in &y {
                        // the pair stands for its mirror too
                        let twice = if f == g { 2.0 } else { 1.0 };
                        *both.entry((f.min(g), f.max(g))).or_default() += twice * u * v * m[k][q];
                    }
                }
                for (x, above) in [(x, true), (y, false)] {
                    let own = raw
                        .entry(Weight::Back(at.0, at.1, at.2, above))
                        .or_default();
                    for &(k, f, u) in &x {
                        for &(q, g, v) in x.iter().filter(|y| f <= y.1) {
                            *own.entry((f, g)).or_default() += u * v * m[k][q];
                        }
                    }
                }
            }
        }
        let raw: Vec<(Weight, Vec<(u32, u32, f64)>)> = raw
            .into_iter()
            .map(|(w, all)| (w, all.into_iter().map(|((i, j), v)| (i, j, v)).collect()))
            .collect();
        let one = |(w, v): &(Weight, Vec<(u32, u32, f64)>)| Ok((*w, term(n, v, 1)?));
        par_map_items(&raw, self.threads, &one)
            .into_iter()
            .collect()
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

    /// `Cᵀ G C` of a large group, `G` as far as it is felt: what is close, to be
    /// factored, and the rest. The first is `G` times a function that goes to
    /// nothing within a few cells ([`taper`]), which leaves it positive.
    fn flux(&self, g: &Group, out: &mut [Vec<(u32, u32, f64)>; 2]) {
        let turns: Vec<Vec<(u32, f64)>> = g
            .cells
            .iter()
            .map(|&(l, t)| {
                let own = self.fields(l, t as usize);
                own.map(|(_, e, s)| (self.edge[&e], s)).collect()
            })
            .collect();
        let cells: Vec<Cell> = g
            .cells
            .iter()
            .map(|&(_, t)| Cell::new(self.plan.corners(t as usize)))
            .collect();
        // by place, one grid for what is felt far and one for the rest
        let is_open = |m: usize| {
            let (l, t) = g.cells[m];
            [false, true]
                .iter()
                .any(|&b| self.beside(l, t as usize, b).is_none())
        };
        // through a cavity each is felt over a few of its heights
        let within: Vec<f64> = g
            .cells
            .iter()
            .zip(&cells)
            .map(|(&(l, t), c)| {
                let beside = [false, true].into_iter();
                let h = beside.filter_map(|b| self.beside(l, t as usize, b).map(|c| c.h));
                (2.5 * h.fold(0.0, f64::max)).max(c.size)
            })
            .collect();
        let short = within.iter().copied().fold(0.0, f64::max);
        let key = |p: Pt, by: f64| ((p[0] / by).floor() as i64, (p[1] / by).floor() as i64);
        let longest = self.reach.iter().copied().fold(0.0, f64::max);
        let mut near: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
        let mut open: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
        for (m, c) in cells.iter().enumerate() {
            near.entry(key(c.centre, short)).or_default().push(m as u32);
            if is_open(m) {
                open.entry(key(c.centre, longest))
                    .or_default()
                    .push(m as u32);
            }
        }
        let around = |grid: &HashMap<(i64, i64), Vec<u32>>, p: Pt, by: f64| -> Vec<u32> {
            let (i, j) = key(p, by);
            let near = (-1..=1).flat_map(|a| (-1..=1).map(move |b| (i + a, j + b)));
            near.filter_map(|k| grid.get(&k))
                .flatten()
                .copied()
                .collect()
        };
        let all: Vec<usize> = (0..cells.len()).collect();
        let one = |some: &&[usize]| {
            let mut found: [HashMap<(u32, u32), f64>; 2] = Default::default();
            for &m in *some {
                let (l, t) = g.cells[m];
                let mut others = around(&near, cells[m].centre, short);
                if is_open(m) {
                    others.extend(around(&open, cells[m].centre, longest));
                    others.sort_unstable();
                    others.dedup();
                }
                for n in others.into_iter().map(|n| n as usize).filter(|&n| n >= m) {
                    let (k, s) = g.cells[n];
                    let reach = self.reach[t as usize].min(self.reach[s as usize]);
                    let d = crate::kernel::curve::dist(cells[m].centre, cells[n].centre);
                    let near = within[m].max(within[n]);
                    let far = if is_open(m) && is_open(n) { reach } else { 0.0 };
                    if d > far.max(near) {
                        continue;
                    }
                    let v = self.pair((l, t, &cells[m]), (k, s, &cells[n]), reach);
                    if v == 0.0 {
                        continue;
                    }
                    let close = taper(d / (CELLS * cells[m].size.max(cells[n].size)));
                    for (found, part) in found.iter_mut().zip([close, 1.0 - close]) {
                        if part == 0.0 {
                            continue;
                        }
                        for &(f, a) in &turns[m] {
                            for &(e, b) in &turns[n] {
                                let v = part * v * a * b;
                                // the pair and its mirror
                                if m != n {
                                    let v = if f == e { 2.0 * v } else { v };
                                    *found.entry((f.min(e), f.max(e))).or_default() += v;
                                } else if f <= e {
                                    *found.entry((f, e)).or_default() += v;
                                }
                            }
                        }
                    }
                }
            }
            found.map(|found| {
                let all = found.into_iter().map(|((i, j), v)| (i, j, v));
                all.collect::<Vec<_>>()
            })
        };
        let chunks: Vec<&[usize]> = all.chunks(256).collect();
        for [close, far] in par_map_items(&chunks, self.threads, &one) {
            out[0].extend(close);
            out[1].extend(far);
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
        let t0 = std::time::Instant::now();
        let show = ne > 500 && std::env::var_os("OPENINGS").is_some();
        let tell = |what: &str| {
            if show {
                eprintln!("  step {:.3} {what}", t0.elapsed().as_secs_f64());
            }
        };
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
        // the potential of each cell's flux on each cell
        let nc = g.cells.len();
        let mut potential = columns(nc, nc, threads, &|n, to: &mut [f64]| {
            let (k, s) = g.cells[n];
            for (m, to) in to.iter_mut().enumerate().skip(n) {
                let (l, t) = g.cells[m];
                let there = self.pair((l, t, &cells[m]), (k, s, &cells[n]), 1.0);
                let back = self.pair((k, s, &cells[n]), (l, t, &cells[m]), 1.0);
                *to = 0.5 * (there + back);
            }
        });
        mirror(&mut potential);
        tell("potential");
        // the cells beside each edge
        let mut beside: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ne];
        for (m, turns) in turns.iter().enumerate() {
            turns
                .iter()
                .for_each(|&(e, turn)| beside[e].push((m, turn)));
        }
        // Cᵀ G C, the lower triangle
        let of_edges = |potential: &Mat<f64>| {
            columns(ne, ne, threads, &|k, to: &mut [f64]| {
                let mut from = vec![0.0; nc];
                for &(n, turn) in &beside[k] {
                    let column = potential.col(n).iter();
                    from.iter_mut()
                        .zip(column)
                        .for_each(|(a, v)| *a += turn * v);
                }
                for (e, to) in to.iter_mut().enumerate().skip(k) {
                    *to = beside[e].iter().map(|&(m, turn)| turn * from[m]).sum();
                }
            })
        };
        // the cavities
        let mut under: Vec<u32> = g.cells.iter().map(|x| x.1).collect();
        under.sort_unstable();
        under.dedup();
        let mut by: BTreeMap<(usize, usize), Vec<(Cavity, usize)>> = BTreeMap::new();
        for t in under.into_iter().map(|t| t as usize) {
            for c in self.cavities(t) {
                // not one between openings of another group
                if self
                    .turns(c, t)
                    .next()
                    .is_some_and(|x| name.contains_key(&x.1))
                {
                    by.entry((c.upper, c.lower)).or_default().push((c, t));
                }
            }
        }
        let mut drives = Vec::new();
        for (between, cells) in by {
            let h = cells[0].0.h;
            let mut columns: BTreeMap<u32, usize> = BTreeMap::new();
            let mut drive: Vec<(usize, usize, f64)> = Vec::new();
            let mut series: BTreeMap<(usize, usize), f64> = BTreeMap::new();
            for (c, t) in cells {
                let m = mass(self.plan.corners(t));
                let e: Vec<(usize, usize, f64)> =
                    self.turns(c, t).map(|(k, x, s)| (k, name[&x], s)).collect();
                let rises = self.rises(c, t);
                for &(k, x, u) in &e {
                    for &(r, y, w) in &e {
                        *series.entry((x, y)).or_default() += u * w * m[k][r] / h;
                    }
                    for &(r, f, w) in &rises {
                        let n = columns.len();
                        let f = *columns.entry(f).or_insert(n);
                        drive.push((x, f, u * w * m[k][r] / h));
                    }
                }
            }
            let mut names = vec![0; columns.len()];
            columns.iter().for_each(|(&f, &k)| names[k] = f);
            let mut x = Mat::<f64>::zeros(ne, names.len());
            drive.iter().for_each(|&(i, j, v)| x[(i, j)] += v);
            drives.push(((between, h), names, x, series));
        }
        let whole = |potential: &Mat<f64>| {
            let mut q = of_edges(potential);
            for (&(i, j), &v) in drives.iter().flat_map(|d| &d.3) {
                if i >= j {
                    q[(i, j)] += v;
                }
            }
            q
        };
        let mut q = whole(&potential);
        tell("edges");
        if lower(&mut q, threads).is_err() {
            potential = positive(&potential, threads)?;
            q = whole(&potential);
            lower(&mut q, threads).map_err(|e| {
                let p = self.plan.centre(g.cells[0].1 as usize).map(|x| x * 1e3);
                format!("an opening at {p:?} mm: {e}")
            })?;
        }
        tell("factor");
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
        let shapes = shapes(&q, &x, threads)?;
        tell("shapes");
        // by how their own flux crowds the current
        let mut faces = self.faces(g, (&cells, &turns, &shapes, &name), threads);
        let mut loss = Mat::<f64>::zeros(shapes.ncols(), shapes.ncols());
        faces.iter().for_each(|f| loss += &f.1.own);
        self.walls(g, &through(&turns, &shapes), &mut loss);
        tell("faces");
        let flux = Mat::from_fn(g.cells.len(), shapes.ncols(), |m, k| {
            turns[m].iter().map(|&(e, s)| s * shapes[(e, k)]).sum()
        });
        let (mix, modes) = crowding((&flux, &potential), &loss, threads)?;
        let shapes = product(&shapes, &mix, threads);
        faces.iter_mut().for_each(|f| f.1.turn(&mix, threads));
        tell("crowding");
        let r = shapes.ncols();
        if std::env::var_os("OPENINGS").is_some() {
            eprintln!(
                "group {ne} edges {} cells {wide} voltages {r} shapes",
                g.cells.len()
            );
        }
        let mut out = Few {
            count: r,
            own: Vec::new(),
            drives: Vec::new(),
            ports: Vec::new(),
            voltages: Vec::new(),
            shapes: Mat::zeros(0, 0),
        };
        for (c, _, _, series) in &drives {
            let ((a, b), h) = *c;
            let mut through = Mat::<f64>::zeros(ne, r);
            for k in 0..r {
                for (&(i, j), &v) in series {
                    through[(i, k)] += v * shapes[(j, k)];
                }
            }
            let v = times(&shapes, &through, threads);
            for i in 0..r {
                for j in i..r {
                    let v = 0.5 * h * (v[(i, j)] + v[(j, i)]);
                    out.own.push((Weight::Series(a, b), i as u32, j as u32, v));
                }
            }
        }
        let to = times(&shapes, &x, threads);
        let mut from = 0;
        for (c, names, ..) in &drives {
            let ((a, b), h) = *c;
            for (k, &f) in names.iter().enumerate() {
                let one =
                    (0..r).map(|i| (Weight::Series(a, b), i as u32, f, h * to[(i, from + k)]));
                out.drives.extend(one);
            }
            from += names.len();
        }
        for (k, (p, _)) in loads.iter().enumerate() {
            let one = (0..r).map(|i| (*p, i as u32, to[(i, wide + k)]));
            out.ports.extend(one);
        }
        tell("own");
        let layer = g.cells[0].0;
        // a shape without loss of its own is far below any other
        let bins: Vec<i32> = modes
            .iter()
            .map(|v| (8.0 * v.max(1e-3).log2()).round() as i32)
            .collect();
        let joints = self.joint(g, (&cells, &turns, &shapes, &name), threads);
        let t = self.layers.thickness[layer];
        let alike = |j: &joint::Joint| (self.layers.thickness[j.layer] / t - 1.0).abs() < 1e-3;
        for i in (0..r).filter(|&i| modes[i] >= 0.0) {
            // their field energies are one
            let k = i as u32;
            let same = joints.iter().filter(|j| alike(j));
            let shared: f64 = same.map(|j| -2.0 * j.own[(i, i)]).sum();
            let share = (8.0 * (shared / modes[i].max(1e-3)).clamp(-1.0, 1.0)).round() as i32;
            out.own
                .push((Weight::Crowd(layer, bins[i], share), k, k, 1.0));
        }
        for ((a, b), part) in faces {
            let weight = Weight::Face(a, b);
            for i in 0..r {
                let meet = Weight::Meet(a, b, bins[i]);
                for j in 0..r {
                    let (p, q) = (i.min(j) as u32, i.max(j) as u32);
                    if i <= j {
                        out.own.push((weight, p, q, part.even[(i, j)]));
                    }
                    // once for each of the two mirrored entries
                    let v = part.meet[(i, j)] * if i == j { 2.0 } else { 1.0 };
                    if v != 0.0 {
                        out.own.push((meet, p, q, v));
                    }
                }
            }
            for (f, v) in part.met {
                let one = v.iter().enumerate();
                let one = one.map(|(i, &v)| (Weight::Meet(a, b, bins[i]), i as u32, f, v));
                out.drives.extend(one);
            }
            for (f, v) in part.mixed {
                let one = v.iter().enumerate();
                out.drives
                    .extend(one.map(|(i, &v)| (weight, i as u32, f, v)));
            }
            let volts = part.voltages.into_iter();
            out.voltages
                .extend(volts.map(|((f, e), v)| (weight, f, e, v)));
        }
        // few kinds of crowding are enough for what is small itself
        let bin = |i: usize| bins[i].div_euclid(4) * 4;
        for j in joints {
            let within = alike(&j);
            for i in 0..r {
                for k in 0..r {
                    let (p, q) = (i.min(k) as u32, i.max(k) as u32);
                    let twice = if i == k { 2.0 } else { 1.0 };
                    let (n, m) = (bin(i).min(bin(k)), bin(i).max(bin(k)));
                    let own = Weight::Both(j.layer, n, m);
                    if i != k || !within {
                        out.own.push((own, p, q, twice * j.own[(i, k)]));
                    }
                    for (side, meet) in j.meet.iter().enumerate() {
                        if let Some(c) = j.sides[1 - side].filter(|_| meet[(i, k)] != 0.0) {
                            let w = Weight::Across(j.layer, c, bin(i));
                            out.own.push((w, p, q, twice * meet[(i, k)]));
                        }
                    }
                }
            }
            for (side, met) in j.met.into_iter().enumerate() {
                let Some(c) = j.sides[1 - side] else { continue };
                for (f, v) in met {
                    let one = v.iter().enumerate();
                    let one =
                        one.map(|(i, &v)| (Weight::Across(j.layer, c, bin(i)), i as u32, f, v));
                    out.drives.extend(one);
                }
            }
        }
        out.shapes = shapes;
        tell("rest");
        Ok(out)
    }

    /// The triangles near a group's cells: no side is felt further.
    fn round(&self, cells: &[Cell]) -> Vec<usize> {
        let most = self
            .layers
            .cavities
            .iter()
            .map(|c| Side::Cavity { h: c.h }.reach());
        let most = most.fold(OUTER, f64::max) * self.layers.cavities.len().max(1) as f64;
        let b = box_of(cells.iter(), most).map(|p| p.map(|x| (x / SQUARE).floor() as i64));
        let mut round: Vec<usize> = Vec::new();
        for i in b[0][0]..=b[1][0] {
            for j in b[0][1]..=b[1][1] {
                let here = self.squares.get(&(i, j)).into_iter().flatten();
                round.extend(here.map(|&t| t as usize));
            }
        }
        round.sort_unstable();
        round
    }

    /// What a group changes in the loss on every face of the copper: the
    /// current there is the cavity's even one and the group's own field, and
    /// there is none where a layer is missing. By layer and cavity of
    /// [`Weight::Face`].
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
    ) -> Vec<((usize, usize), Loss)> {
        let mut out = Vec::new();
        let r = shapes.ncols();
        let nl = self.layers.len();
        // each shape's flux through each cell
        let flux = through(turns, shapes);
        let round = self.round(cells);
        for (l, below) in (0..nl).flat_map(|l| [(l, false), (l, true)]) {
            // the triangles by what lies on this side of the layer
            let mut open: Vec<usize> = Vec::new();
            let mut within: BTreeMap<usize, (f64, Vec<usize>)> = BTreeMap::new();
            for &t in round.iter().filter(|&&t| self.state[l][t] != State::Gone) {
                match self.beside(l, t, below) {
                    None => open.push(t),
                    // the copper under a layer that is far off faces the air
                    Some(c) if c.straight && !self.missing[l][t] => open.push(t),
                    Some(c) if c.straight => {}
                    Some(c) => {
                        let other = if below { c.lower } else { c.upper };
                        within.entry(other).or_insert((c.h, Vec::new())).1.push(t);
                    }
                }
            }
            let outer = if below { nl - 1 } else { 0 };
            let mut sides = vec![(None, Side::Open { reach: OUTER }, open)];
            sides.extend(
                within
                    .into_iter()
                    .map(|(k, (h, t))| (Some((k, h)), Side::Cavity { h }, t)),
            );
            for (cavity, side, places) in sides {
                // the layers whose flux is felt here, and its sense
                let from = match cavity {
                    None => vec![(outer, false, 1.0)],
                    Some((k, _)) => {
                        // the even current turns the other way seen from below
                        let sense = if below { 1.0 } else { -1.0 };
                        vec![(l, false, sense), (k, true, -sense)]
                    }
                };
                let mine: Vec<(usize, bool, f64)> = (0..cells.len())
                    .flat_map(|m| {
                        let at = g.cells[m].0;
                        let here = from.iter().filter(move |f| f.0 == at);
                        here.map(move |f| (m, f.1, f.2))
                    })
                    .collect();
                if mine.is_empty() {
                    continue;
                }
                let reach = side.reach();
                let near: Vec<usize> = mine.iter().map(|m| m.0).collect();
                let b = box_of(near.iter().map(|&m| &cells[m]), reach);
                let mut around: Vec<usize> = places
                    .into_iter()
                    .filter(|&t| {
                        let p = self.plan.centre(t);
                        (0..2).all(|k| b[0][k] < p[k] && p[k] < b[1][k])
                    })
                    .collect();
                // neighbours together: a run of them then feels few cells
                around.sort_by_key(|&t| {
                    let p = self.plan.centre(t);
                    [0, 1].map(|k| ((p[k] - b[0][k]) / PATCH) as i64)
                });
                let own = if below { l } else { l.max(1) - 1 };
                let weight = (l, own.min(nl - 2));
                // each shape's flux through the cells felt here
                let felt = Mat::from_fn(mine.len(), r, |m, i| {
                    mine[m].2 / std::f64::consts::TAU * flux[mine[m].0][i]
                });
                let one = |some: &&[usize]| {
                    let mut part = Loss::new(r);
                    let mut rows: Vec<Row> = Vec::new();
                    let (mut taken, mut slopes) = (Vec::new(), Vec::new());
                    // the cells any of them feels
                    let mut seen = [[f64::INFINITY; 2], [f64::NEG_INFINITY; 2]];
                    for &t in *some {
                        let p = self.plan.centre(t);
                        for k in 0..2 {
                            seen[0][k] = seen[0][k].min(p[k]);
                            seen[1][k] = seen[1][k].max(p[k]);
                        }
                    }
                    let near: Vec<usize> = (0..mine.len())
                        .filter(|&m| {
                            let c = &cells[mine[m].0];
                            let away = [0, 1].map(|k| {
                                (seen[0][k] - c.centre[k])
                                    .max(c.centre[k] - seen[1][k])
                                    .max(0.0)
                            });
                            away[0].hypot(away[1]) < reach + c.size
                        })
                        .collect();
                    for &t in *some {
                        let missing = self.missing[l][t];
                        if missing && cavity.is_none() {
                            continue;
                        }
                        let here = Cell::new(self.plan.corners(t));
                        let even = self
                            .beside(l, t, below)
                            .filter(|_| cavity.is_some())
                            .map(|c| self.even(c, t, shapes, name));
                        let w = self.plan.area[t] / 3.0;
                        if missing {
                            // unless it is another group's opening
                            if even.as_ref().is_some_and(|e| !e.1.is_empty()) {
                                let points = here.points().iter();
                                let at =
                                    |x: &Pt| (w, even.as_ref().map(|e| at_point(e, &here, *x)));
                                taken.extend(points.map(at));
                            }
                            continue;
                        }
                        let d = |m: &(usize, bool, f64)| {
                            crate::kernel::curve::dist(cells[m.0].centre, here.centre)
                        };
                        if !near
                            .iter()
                            .any(|&m| d(&mine[m]) < reach + cells[mine[m].0].size)
                        {
                            continue;
                        }
                        for x in here.points() {
                            slopes.extend(near.iter().map(|&m| {
                                let m = &mine[m];
                                if d(m) < reach + cells[m.0].size {
                                    cells[m.0].slope(*x, side, m.1)
                                } else {
                                    [0.0; 2]
                                }
                            }));
                            rows.push((w, even.as_ref().map(|e| at_point(e, &here, *x))));
                        }
                    }
                    let n = near.len();
                    let turned = Mat::from_fn(2 * rows.len(), n, |i, m| {
                        let s = slopes[i / 2 * n + m];
                        if i % 2 == 0 { s[1] } else { -s[0] }
                    });
                    let felt = Mat::from_fn(n, r, |m, i| felt[(near[m], i)]);
                    let mut own = Mat::zeros(2 * rows.len(), r);
                    let (to, one) = (faer::Accum::Replace, 1.0);
                    faer::linalg::matmul::matmul(own.as_mut(), to, &turned, &felt, one, Par::Seq);
                    part.copper(&rows, &own);
                    part.missing(&taken);
                    part
                };
                let chunks: Vec<&[usize]> = around.chunks(64).collect();
                let mut sum = Loss::new(r);
                // a part is as large as the sum: few at a time
                for few in chunks.chunks(2 * threads.max(1)) {
                    for part in par_map_items(few, threads, &one) {
                        sum.add(part);
                    }
                }
                out.push((weight, sum));
            }
        }
        out
    }

    /// What crowding costs in the groups too large to be solved on their own,
    /// for `m` patterns of all unknowns: `row` has an unknown's part in those
    /// from some on. What the even current's loss changes by, by weight, and
    /// per group the loss of its field's own current and what the two faces
    /// have in common.
    pub(super) fn crowded<'r>(
        &self,
        m: usize,
        row: &dyn Fn(usize) -> (usize, &'r [f64]),
    ) -> (Vec<(Weight, Mat<f64>)>, Vec<(Mat<f64>, Common)>) {
        let (mut out, mut owns) = (Vec::new(), Vec::new());
        for g in self.groups.iter().filter(|g| self.sparse(g)) {
            let name: HashMap<On, usize> =
                g.edges.iter().enumerate().map(|(i, &x)| (x, i)).collect();
            let mut shapes = Mat::<f64>::zeros(g.edges.len(), m);
            for (i, e) in g.edges.iter().enumerate() {
                let (from, all) = row(self.edge[e] as usize);
                (from..).zip(all).for_each(|(j, &v)| shapes[(i, j)] = v);
            }
            let corners = |c: &(usize, u32)| Cell::new(self.plan.corners(c.1 as usize));
            let cells: Vec<Cell> = g.cells.iter().map(corners).collect();
            let turns: Vec<Vec<(usize, f64)>> = g
                .cells
                .iter()
                .map(|&(l, t)| {
                    let own = self.fields(l, t as usize);
                    own.map(|(_, e, s)| (name[&e], s)).collect()
                })
                .collect();
            let mut own = Mat::<f64>::zeros(m, m);
            self.walls(g, &through(&turns, &shapes), &mut own);
            for ((l, c), part) in self.faces(g, (&cells, &turns, &shapes, &name), self.threads) {
                own += &part.own;
                let mut all = &part.even + &part.meet + part.meet.transpose();
                let mut both = |v: &[f64], f: u32| {
                    let (from, r) = row(f as usize);
                    for (j, &b) in (from..).zip(r).filter(|x| *x.1 != 0.0) {
                        for (i, &a) in v.iter().enumerate() {
                            all[(i, j)] += a * b;
                            all[(j, i)] += a * b;
                        }
                    }
                };
                for (&f, v) in part.met.iter().chain(&part.mixed) {
                    both(v, f);
                }
                // the voltages among themselves, by the first of each pair
                let mut by: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
                for (&(f, e), &v) in &part.voltages {
                    let to = by.entry(f).or_insert_with(|| vec![0.0; m]);
                    let v = if f == e { 0.5 * v } else { v };
                    let (from, r) = row(e as usize);
                    to[from..].iter_mut().zip(r).for_each(|(a, b)| *a += v * b);
                }
                by.iter().for_each(|(&f, v)| both(v, f));
                out.push((Weight::Face(l, c), all));
            }
            let mut common = Common::default();
            let zero = || Mat::<f64>::zeros(m, m);
            for j in self.joint(g, (&cells, &turns, &shapes, &name), self.threads) {
                *common.own.entry(j.layer).or_insert_with(zero) += &j.own + j.own.transpose();
                for (side, (meet, met)) in j.meet.into_iter().zip(j.met).enumerate() {
                    let Some(c) = j.sides[1 - side] else { continue };
                    let to = common.across.entry((j.layer, c)).or_insert_with(zero);
                    *to += meet;
                    for (f, v) in met {
                        let (from, r) = row(f as usize);
                        for (k, &b) in (from..).zip(r).filter(|x| *x.1 != 0.0) {
                            v.iter().enumerate().for_each(|(i, &a)| to[(i, k)] += a * b);
                        }
                    }
                }
            }
            owns.push((own, common));
        }
        (out, owns)
    }

    /// The loss right at the copper edges. There the current on both faces
    /// grows as `C / √d` and so does the flux beside the edge, down to the
    /// foil's thickness `t`; round the edge of a thick plate (the map `dz/dw =
    /// (2t/π) √(w² − 1)`) it adds up to `C² [2 ln(D/t) + 2π + 2 ln 4π]` as
    /// far as `D`. [`Self::faces`] sees less of it on the triangle at the edge:
    /// [`at_edge`].
    fn walls(&self, g: &Group, flux: &[Vec<f64>], out: &mut Mat<f64>) {
        let whole = 2.0 * (PI + (4.0 * PI).ln());
        for l in 0..self.layers.len() {
            self.rims((g, l), flux, whole, out);
        }
    }

    /// What [`Self::walls`] adds on layer `l`, with `known` in place of its
    /// `2π + 2 ln 4π`.
    fn rims(&self, (g, on): (&Group, usize), flux: &[Vec<f64>], known: f64, out: &mut Mat<f64>) {
        let r = out.ncols();
        for (&(l, t), flux) in g.cells.iter().zip(flux).filter(|x| x.0.0 == on) {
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
                let more = 2.0 * (log - 1.0 - seen) + known;
                // C² of unit flux
                let high = 2.0 * open / long;
                let (mean, _) = at_edge((high / self.layers.thickness[l]).ln());
                let c2 = high / (mean * mean) / (open * open);
                let k = long * more.max(0.0) * c2;
                for i in 0..r {
                    for j in 0..r {
                        out[(i, j)] += k * flux[i] * flux[j];
                    }
                }
            }
        }
    }

    /// The even current of cavity `c` on triangle `t`, `−e / h` along its
    /// three edges: by voltage unknowns, and by shape.
    fn even(&self, c: Cavity, t: usize, shapes: &Mat<f64>, name: &HashMap<On, usize>) -> Even {
        // a field of another group's is not known here, and without it the
        // rise says nothing
        if self.turns(c, t).any(|(_, e, _)| !name.contains_key(&e)) {
            return (Vec::new(), Vec::new());
        }
        let mut volts: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
        for (k, f, s) in self.rises(c, t) {
            volts.entry(f).or_default()[k] -= s / c.h;
        }
        let mut own = Vec::new();
        for (k, e, s) in self.turns(c, t) {
            if let Some(&row) = name.get(&e) {
                own.resize(shapes.ncols(), [0.0; 3]);
                for (i, o) in own.iter_mut().enumerate() {
                    o[k] -= s / c.h * shapes[(row, i)];
                }
            }
        }
        (volts.into_iter().collect(), own)
    }
}

/// What the two faces of a group's copper have in common ([`joint`]), for
/// patterns of all unknowns.
#[derive(Default)]
pub(super) struct Common {
    /// By layer, of the group's own field, as by [`Weight::Both`].
    own: BTreeMap<usize, Mat<f64>>,
    /// By layer and cavity, of its own field (row) with the even current, as by
    /// [`Weight::Across`].
    across: BTreeMap<(usize, usize), Mat<f64>>,
}

/// A term on a pattern of its own.
fn term(n: usize, all: &[(u32, u32, f64)], threads: usize) -> Result<Term, String> {
    let pattern = SymPattern::from_lists(n, &[all], threads).map_err(text)?;
    let mut t = TermBuilder::new(Arc::new(pattern));
    for &(i, j, x) in all {
        t.add(i as usize, j as usize, x).map_err(text)?;
    }
    Ok(t.finish())
}

/// How many cells' sizes around a cell its field is factored with others': the
/// rest is small and smooth, and a few steps of iteration add it.
const CELLS: f64 = 2.0;

/// From one at no distance to nothing at one, a positive function in the plane
/// (Wendland): a positive kernel times it stays positive.
fn taper(d: f64) -> f64 {
    let left = (1.0 - d).max(0.0);
    left.powi(4) * (4.0 * d + 1.0)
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

/// Side of the squares by which triangles are put in order (m).
const PATCH: f64 = 1e-3;

/// Side of [`System::squares`] (m).
const SQUARE: f64 = 2e-3;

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

/// A row of numbers, one per shape, for each voltage.
type Rows = HashMap<u32, Vec<f64>>;

/// Loss integrals on some of the copper.
struct Loss {
    /// The shapes' own current with itself.
    own: Mat<f64>,
    /// The even current with itself where it is taken back.
    even: Mat<f64>,
    /// A shape's own current (row) with the even one of another.
    meet: Mat<f64>,
    /// A shape's own current with the even one of a voltage.
    met: Rows,
    mixed: Rows,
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
            own: Mat::zeros(r, r),
            even: Mat::zeros(r, r),
            meet: Mat::zeros(r, r),
            met: HashMap::new(),
            mixed: HashMap::new(),
            voltages: HashMap::new(),
        }
    }

    fn add(&mut self, more: Self) {
        self.own += more.own;
        self.even += more.even;
        self.meet += more.meet;
        for (to, from) in [(&mut self.met, more.met), (&mut self.mixed, more.mixed)] {
            for (f, v) in from {
                match to.entry(f) {
                    Entry::Vacant(e) => drop(e.insert(v)),
                    Entry::Occupied(mut e) => {
                        e.get_mut().iter_mut().zip(v).for_each(|(a, b)| *a += b);
                    }
                }
            }
        }
        for (k, v) in more.voltages {
            *self.voltages.entry(k).or_default() += v;
        }
    }

    /// The same for the shapes mixed by `by`.
    fn turn(&mut self, by: &Mat<f64>, threads: usize) {
        for m in [&mut self.own, &mut self.even, &mut self.meet] {
            *m = times(by, &product(m, by, threads), threads);
        }
        for rows in [&mut self.met, &mut self.mixed] {
            let (names, from): (Vec<u32>, Vec<Vec<f64>>) = rows.drain().unzip();
            let from = Mat::from_fn(by.nrows(), from.len(), |i, k| from[k][i]);
            let to = times(by, &from, threads);
            let to = to.col_iter().map(|c| c.iter().copied().collect());
            rows.extend(names.into_iter().zip(to));
        }
    }

    fn mix(to: &mut Rows, rows: &[Row], of: &Mat<f64>, k: f64) {
        for (n, (w, even)) in rows.iter().enumerate() {
            for (f, v) in even.iter().flat_map(|e| &e.0) {
                let to = to.entry(*f).or_insert_with(|| vec![0.0; of.ncols()]);
                for (i, to) in to.iter_mut().enumerate() {
                    let x = of[(2 * n, i)] * v[0] + of[(2 * n + 1, i)] * v[1];
                    *to += k * w * x;
                }
            }
        }
    }

    /// On copper: the shapes' own current, and it with the even one.
    fn copper(&mut self, rows: &[Row], own: &Mat<f64>) {
        let r = own.ncols();
        let mut scaled = own.clone();
        for c in scaled.col_iter_mut() {
            c.iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v *= rows[i / 2].0);
        }
        add(&mut self.own, own, &scaled, 1.0);
        if rows
            .iter()
            .any(|r| r.1.as_ref().is_some_and(|e| !e.1.is_empty()))
        {
            add(&mut self.meet, &scaled, &by_shape(rows, r, |_| 1.0), 1.0);
        }
        Self::mix(&mut self.met, rows, own, 1.0);
    }

    /// No copper: the even current's loss is taken back.
    fn missing(&mut self, rows: &[Row]) {
        if rows.is_empty() {
            return;
        }
        let r = self.even.ncols();
        let even = by_shape(rows, r, |_| 1.0);
        add(&mut self.even, &even, &by_shape(rows, r, |w| w), -1.0);
        Self::mix(&mut self.mixed, rows, &even, -1.0);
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

/// The box round some cells' centres and `by` more.
fn box_of<'a>(some: impl Iterator<Item = &'a Cell>, by: f64) -> [Pt; 2] {
    let mut b = [[f64::INFINITY; 2], [f64::NEG_INFINITY; 2]];
    for c in some {
        for k in 0..2 {
            b[0][k] = b[0][k].min(c.centre[k] - by);
            b[1][k] = b[1][k].max(c.centre[k] + by);
        }
    }
    b
}

/// `to = a b`, on one thread.
fn add_product(to: &mut Mat<f64>, a: &Mat<f64>, b: &Mat<f64>) {
    faer::linalg::matmul::matmul(to.as_mut(), faer::Accum::Replace, a, b, 1.0, Par::Seq);
}

/// Each shape's flux through each cell.
fn through(turns: &[Vec<(usize, f64)>], shapes: &Mat<f64>) -> Vec<Vec<f64>> {
    let one = |t: &Vec<(usize, f64)>| {
        let sum = |k: usize| t.iter().map(|&(e, s)| s * shapes[(e, k)]).sum();
        (0..shapes.ncols()).map(sum).collect()
    };
    turns.iter().map(one).collect()
}

/// The nearest matrix without negative energies: far from the parts cells may
/// be wide against a cavity's height, and the rules then a little off.
fn positive(m: &Mat<f64>, threads: usize) -> Result<Mat<f64>, String> {
    let (s, u) = eigen(m, threads)?;
    let n = m.nrows();
    let least = 1e-6 * s.iter().copied().fold(0.0, f64::max);
    let scaled = Mat::from_fn(n, n, |i, j| u[(i, j)] * s[j].max(least).sqrt());
    let turned = scaled.transpose().to_owned();
    Ok(times(&turned, &turned, threads))
}

/// The share of a shape's energy in its flux below which it has none.
const STILL: f64 = 1e-6;

/// How to mix the shapes so that both their flux's energy and the loss
/// of their own currents are diagonal; per shape, loss over energy, less than
/// nothing for one without flux.
fn crowding(
    (flux, potential): (&Mat<f64>, &Mat<f64>),
    loss: &Mat<f64>,
    threads: usize,
) -> Result<(Mat<f64>, Vec<f64>), String> {
    let n = loss.ncols();
    let energy = times(flux, &product(potential, flux, threads), threads);
    let (s, u) = eigen(&energy, threads)?;
    // of a shape's whole energy, one: those with hardly any in their flux
    // count as without it
    let still: Vec<usize> = (0..n).filter(|&i| s[i] <= STILL).collect();
    let moving: Vec<usize> = (0..n).filter(|&i| s[i] > STILL).collect();
    let basis = Mat::from_fn(n, moving.len(), |i, j| {
        u[(i, moving[j])] / s[moving[j]].sqrt()
    });
    let own = times(&basis, &product(loss, &basis, threads), threads);
    let (own, turn) = eigen(&own, threads)?;
    let moved = product(&basis, &turn, threads);
    let mix = Mat::from_fn(n, n, |i, j| match j.checked_sub(moving.len()) {
        None => moved[(i, j)],
        Some(j) => u[(i, still[j])],
    });
    let mut ratio: Vec<f64> = own.iter().map(|v| v.max(0.0)).collect();
    ratio.resize(n, -1.0);
    Ok((mix, ratio))
}

/// What the factors of the frequencies solved at once may take (bytes).
const MOST_BYTES: u64 = 6_000_000_000;
/// Memory one frequency alone may take; past it the rail is refused.
const TOO_MANY: u64 = 2 * MOST_BYTES;

/// Frequencies solved at once: more take memory and are no faster.
const AT_ONCE: usize = 2;

/// Loss over energy (1/m) below which a field counts as without loss.
const FREE: f64 = 1024.0;

/// Share of the strongest answer below which a shape is left out.
const WEAK: f64 = 1e-13;

/// An orthonormal basis of `Q⁻¹ X`, `Q = L Lᵀ`, without its weak directions.
fn shapes(l: &Mat<f64>, x: &Mat<f64>, threads: usize) -> Result<Mat<f64>, String> {
    let mut y = x.clone();
    solve_lower_triangular_in_place(l.as_ref(), y.as_mut(), par(threads));
    // each column alike: a voltage and an ampere have no common measure
    for c in y.col_iter_mut() {
        let n = c.norm_l2();
        if n > 0.0 {
            c.iter_mut().for_each(|v| *v /= n);
        }
    }
    let g = times(&y, &y, threads);
    let (s, u) = eigen(&g, threads)?;
    let n = g.nrows();
    let top = s.iter().copied().fold(0.0, f64::max);
    let kept: Vec<usize> = (0..n).filter(|&i| s[i] > WEAK * top).collect();
    let basis = Mat::from_fn(n, kept.len(), |i, j| u[(i, kept[j])] / s[kept[j]].sqrt());
    let mut out = product(&y, &basis, threads);
    solve_upper_triangular_in_place(l.transpose(), out.as_mut(), par(threads));
    Ok(out)
}

/// A matrix whose columns `f` fills, several at once.
fn columns(
    rows: usize,
    n: usize,
    threads: usize,
    f: &(dyn Fn(usize, &mut [f64]) + Sync),
) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(rows, n);
    let cells: Vec<std::sync::Mutex<(usize, faer::ColMut<'_, f64>)>> = out
        .col_iter_mut()
        .enumerate()
        .map(std::sync::Mutex::new)
        .collect();
    par_map_items(&cells, threads, &|c| {
        // each is taken once
        if let Ok(mut c) = c.lock() {
            let k = c.0;
            if let Some(to) = c.1.as_mut().try_as_col_major_mut() {
                f(k, to.as_slice_mut());
            }
        }
    });
    drop(cells);
    out
}

/// The upper triangle from the lower one.
fn mirror(m: &mut Mat<f64>) {
    for j in 0..m.ncols() {
        for i in 0..j {
            m[(i, j)] = m[(j, i)];
        }
    }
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
    system: &'a System<'a>,
    layers: &'a Layers,
    pub pattern: Arc<SymPattern>,
    /// The first `main` are factored; the others, small beside them, are on
    /// patterns of their own that reach the edges of `told`.
    terms: Vec<(Weight, Term)>,
    main: usize,
    told: Vec<Told>,
    ports: Vec<Column>,
    /// First unknown of each kind: voltages, fields, barrel currents.
    kinds: Vec<usize>,
    threads: usize,
}

impl Operator<'_> {
    /// Unknowns.
    #[must_use]
    pub fn n(&self) -> usize {
        self.pattern.n()
    }

    fn weight(&self, k: Weight, w: f64) -> Complex64 {
        let z = |a: usize, b: usize| self.layers.series(a, b, w);
        match k {
            Weight::Series(a, b) => z(a, b).inv(),
            Weight::Shunt(u, l) => (u..l)
                .map(|c| self.layers.cavities[c].shunt(w).inv())
                .sum::<Complex64>()
                .inv(),
            Weight::Flux => Complex64::new(0.0, w * MU0).inv(),
            Weight::Face(l, c) => {
                let q = self.layers.cavities[c].h / z(c, c + 1);
                -wall_impedance(self.layers.thickness[l], COPPER_SIGMA, w) * q * q
            }
            Weight::Crowd(l, n, share) => {
                let t = self.layers.thickness[l];
                let both = through_impedance(t, COPPER_SIGMA, w) * (f64::from(share) / 8.0);
                let wall = wall_impedance(t, COPPER_SIGMA, w) + both;
                (Complex64::new(0.0, w * MU0) + wall * (f64::from(n) / 8.0).exp2()).inv()
            }
            Weight::Meet(l, c, n) => {
                let more = self.weight(Weight::Crowd(l, n, 0), w) / self.weight(Weight::Flux, w);
                self.weight(Weight::Face(l, c), w) * more
            }
            Weight::Through(a, l, b) | Weight::Back(a, l, b, _) => {
                let (up, down) = (z(a, l), z(l, b));
                let m = through_impedance(self.layers.thickness[l], COPPER_SIGMA, w);
                // two cavities' own series matrix, turned round
                let both = m / (up * down - m * m);
                match k {
                    Weight::Back(_, _, _, true) => both * m / up,
                    Weight::Back(..) => both * m / down,
                    _ => both,
                }
            }
            Weight::Both(l, n, m) => {
                let own = |n| self.weight(Weight::Crowd(l, n, 0), w);
                through_impedance(self.layers.thickness[l], COPPER_SIGMA, w) * own(n) * own(m)
            }
            Weight::Across(l, c, n) => {
                let own = self.weight(Weight::Crowd(l, n, 0), w);
                let even = self.layers.cavities[c].h / z(c, c + 1);
                through_impedance(self.layers.thickness[l], COPPER_SIGMA, w) * own * even
            }
            Weight::One => Complex64::new(1.0, 0.0),
            Weight::Barrel(t) => -wall_impedance(f64::from(t) * 1e-9, COPPER_SIGMA, w),
            Weight::Thin => Complex64::new(0.0, -w * MU0),
        }
    }

    /// The terms that are not factored, times `x` (a column per port).
    fn besides(&self, w: f64, x: &[Complex64], columns: usize) -> Vec<Complex64> {
        let n = self.n();
        let whole = n + self.told.iter().map(|t| t.of.nrows()).sum::<usize>();
        let mut out = vec![Complex64::new(0.0, 0.0); n * columns];
        // what the factor does not have, and what it has too much of
        let factored = self.terms[..self.main].iter();
        let less = factored
            .map(|t| (&t.1, self.weight(t.0, w) * (1.0 - held(t.0, w))))
            .filter(|t| t.1.norm() > 0.0);
        let more = self.terms[self.main..].iter();
        let more = more.map(|t| (&t.1, self.weight(t.0, w)));
        let terms: Vec<(&Term, Complex64)> = less.chain(more).collect();
        for (x, out) in x.chunks(n).zip(out.chunks_mut(n)) {
            let mut from = x.to_vec();
            from.resize(whole, Complex64::new(0.0, 0.0));
            for t in &self.told {
                for (k, c) in t.of.col_iter().enumerate() {
                    let v = x[t.shapes + k];
                    from[t.edges..]
                        .iter_mut()
                        .zip(c.iter())
                        .for_each(|(f, c)| *f += v * c);
                }
            }
            let mut to = vec![Complex64::new(0.0, 0.0); whole];
            for (t, theta) in &terms {
                for (_, i, j, v) in t.entries() {
                    to[i] += theta * from[j] * v;
                    if i != j {
                        to[j] += theta * from[i] * v;
                    }
                }
            }
            out.copy_from_slice(&to[..n]);
            for t in &self.told {
                for (k, c) in t.of.col_iter().enumerate() {
                    let all = c.iter().zip(&to[t.edges..]);
                    out[t.shapes + k] += all.map(|(c, v)| v * c).sum::<Complex64>();
                }
            }
        }
        out
    }

    /// Whether some openings are solved without what crowding costs.
    pub(super) fn is_crowded(&self) -> bool {
        self.system.groups.iter().any(|g| self.system.sparse(g))
    }

    /// [`System::crowded`] on a space of `m` patterns, with its weight at each
    /// of `freqs`. A field's energy and the loss of the currents its own flux
    /// drives are diagonal together, as [`Weight::Crowd`] has it.
    ///
    /// # Errors
    /// A matrix without eigenvalues.
    pub(super) fn crowded<'r>(
        &self,
        (m, freqs): (usize, &[f64]),
        row: &(dyn Fn(usize) -> (usize, &'r [f64]) + Sync),
    ) -> Result<reduced::More, String> {
        let at = |f: &dyn Fn(f64) -> Complex64| -> Vec<Complex64> {
            freqs.iter().map(|x| f(std::f64::consts::TAU * x)).collect()
        };
        let (even, owns) = self.system.crowded(m, row);
        let mut out = reduced::More {
            whole: even
                .into_iter()
                .map(|(k, d)| (at(&|w| self.weight(k, w)), d))
                .collect(),
            shapes: Vec::new(),
        };
        let flux: Vec<&Term> = {
            let all = self.terms.iter().filter(|t| t.0 == Weight::Flux);
            all.map(|t| &t.1).collect()
        };
        let groups = self.system.groups.iter().filter(|g| self.system.sparse(g));
        for (g, (own, common)) in groups.zip(owns) {
            let mine: std::collections::HashSet<usize> = g
                .edges
                .iter()
                .map(|e| self.system.edge[e] as usize)
                .collect();
            // the flux's energy on the space
            let place: HashMap<usize, usize> =
                mine.iter().enumerate().map(|(k, &e)| (e, k)).collect();
            let on = {
                let mut on = Mat::<f64>::zeros(place.len(), m);
                for (&e, &k) in &place {
                    let (from, r) = row(e);
                    (from..).zip(r).for_each(|(j, &v)| on[(k, j)] = v);
                }
                on
            };
            let entries: Vec<(usize, usize, f64)> = flux
                .iter()
                .flat_map(|t| t.entries())
                .filter_map(|(_, i, j, v)| Some((*place.get(&i)?, *place.get(&j)?, v)))
                .collect();
            let far = columns(place.len(), m, self.threads, &|j, to: &mut [f64]| {
                let x: Vec<f64> = on.col(j).iter().copied().collect();
                for &(a, b, v) in &entries {
                    to[a] += v * x[b];
                    if a != b {
                        to[b] += v * x[a];
                    }
                }
            });
            let energy = times(&on, &far, self.threads);
            let (s, u) = eigen(&energy, self.threads)?;
            let least = STILL * s.iter().copied().fold(0.0, f64::max);
            let kept: Vec<usize> = (0..m).filter(|&i| s[i] > least).collect();
            let one = Mat::from_fn(m, kept.len(), |i, k| u[(i, kept[k])] / s[kept[k]].sqrt());
            let lost = times(&one, &product(&own, &one, self.threads), self.threads);
            let (rates, turn) = eigen(&lost, self.threads)?;
            // the space's flux by shapes of energy one
            let shapes = product(&energy, &product(&one, &turn, self.threads), self.threads);
            let patterns = product(&one, &turn, self.threads);
            let t = self.layers.thickness[g.cells[0].0];
            let shared = self.common(
                (common, t),
                (&rates, &patterns, &shapes),
                &at,
                &mut out.whole,
            );
            for (k, rate) in rates.iter().enumerate() {
                let free = |w: f64| Complex64::new(0.0, w * MU0);
                let theta = at(&|w| {
                    let wall = wall_impedance(t, COPPER_SIGMA, w);
                    let both = through_impedance(t, COPPER_SIGMA, w) * shared[k];
                    (free(w) + wall * rate.max(0.0) + both).inv() - free(w).inv()
                });
                out.shapes
                    .push((theta, shapes.col(k).iter().copied().collect()));
            }
        }
        Ok(out)
    }

    /// What the two faces of a group's copper have in common, on its
    /// `patterns` of flux energy one and loss `rates`, whose flux is `shapes`:
    /// each pattern's with itself, over its energy, in foil `t` thick; the rest
    /// goes to `out`.
    fn common(
        &self,
        (common, t): (Common, f64),
        (rates, patterns, shapes): (&[f64], &Mat<f64>, &Mat<f64>),
        at: &dyn Fn(&dyn Fn(f64) -> Complex64) -> Vec<Complex64>,
        out: &mut Vec<(Vec<Complex64>, Mat<f64>)>,
    ) -> Vec<f64> {
        let (m, n) = (patterns.nrows(), rates.len());
        // patterns that lose about the same, together
        let mut by: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (k, rate) in rates.iter().enumerate() {
            let bin = (rate.max(FREE).log2() / 2.0).round() as i32 * 16;
            by.entry(bin).or_default().push(k);
        }
        let flux = |some: &[usize]| Mat::from_fn(m, some.len(), |i, k| shapes[(i, some[k])]);
        let mut add = |weight: Weight, half: Mat<f64>| {
            out.push((at(&|w| self.weight(weight, w)), &half + half.transpose()));
        };
        let mut shared = vec![0.0; n];
        for (l, own) in common.own {
            let mut own = times(
                patterns,
                &product(&own, patterns, self.threads),
                self.threads,
            );
            if (self.layers.thickness[l] / t - 1.0).abs() < 1e-3 {
                for (k, s) in shared.iter_mut().enumerate() {
                    *s -= std::mem::take(&mut own[(k, k)]);
                }
            }
            for (&a, left) in &by {
                for (&b, right) in by.range(a..) {
                    let twice = if a == b { 0.5 } else { 1.0 };
                    let part = Mat::from_fn(left.len(), right.len(), |i, k| {
                        twice * own[(left[i], right[k])]
                    });
                    let half = product(&flux(left), &part, self.threads);
                    let right = flux(right).transpose().to_owned();
                    add(Weight::Both(l, a, b), product(&half, &right, self.threads));
                }
            }
        }
        for ((l, c), meet) in common.across {
            let meet = times(patterns, &meet, self.threads);
            for (&a, left) in &by {
                let part = Mat::from_fn(left.len(), m, |i, k| meet[(left[i], k)]);
                add(
                    Weight::Across(l, c, a),
                    product(&flux(left), &part, self.threads),
                );
            }
        }
        // no more than what each face loses alone
        for (s, rate) in shared.iter_mut().zip(rates) {
            *s = s.clamp(-rate.max(0.0), rate.max(0.0));
        }
        shared
    }

    pub(super) fn told(&self) -> &[Told] {
        &self.told
    }

    pub(super) fn terms(&self) -> &[(Weight, Term)] {
        &self.terms
    }

    /// The terms whose weights differ by a loss's one number only, together.
    pub(super) fn families(&self) -> Vec<Vec<usize>> {
        let mut all: BTreeMap<Weight, Vec<usize>> = BTreeMap::new();
        for (t, (w, _)) in self.terms.iter().enumerate() {
            let family = match *w {
                Weight::Crowd(l, ..) => Weight::Crowd(l, 0, 0),
                Weight::Meet(l, c, _) => Weight::Meet(l, c, 0),
                Weight::Both(l, ..) => Weight::Both(l, 0, 0),
                Weight::Across(l, c, _) => Weight::Across(l, c, 0),
                w => w,
            };
            all.entry(family).or_default().push(t);
        }
        all.into_values().collect()
    }

    pub(super) fn ports(&self) -> &[Column] {
        &self.ports
    }

    pub(super) fn threads(&self) -> usize {
        self.threads
    }

    /// Term `k`'s weight.
    pub(super) fn theta(&self, k: usize, w: f64) -> Complex64 {
        self.weight(self.terms[k].0, w)
    }

    pub(super) fn solver(&self) -> Result<Solver<'_>, String> {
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
        let need = symbolic.bytes(ports.len()).max(1);
        if need > TOO_MANY {
            return Err(format!("one frequency needs {:.0} GB", need as f64 / 1e9));
        }
        let at_once = ((MOST_BYTES / need) as usize).clamp(1, AT_ONCE.min(self.threads));
        // the threads left over help inside each
        let inside = self.threads.div_ceil(at_once);
        let symbolic = if inside > 1 {
            symbolic.on_lent_threads()
        } else {
            symbolic
        };
        let pool = Pool::new(if inside > 1 { self.threads } else { 1 });
        if std::env::var_os("OPENINGS").is_some() {
            eprintln!(
                "         {:.2} GB a frequency, {at_once} at once",
                need as f64 / 1e9
            );
        }
        Ok(Solver {
            op: self,
            symbolic,
            ports,
            at_once,
            pool,
            inside,
        })
    }

    /// The port matrix at each of `freqs`: few in full, the others from them
    /// ([`reduced`]).
    ///
    /// # Errors
    /// A frequency whose system does not factor.
    pub fn sweep(&self, freqs: &[f64]) -> Result<Vec<CMatrix>, String> {
        let show = std::env::var_os("TIMES").is_some();
        if self.is_crowded() || (freqs.len() > FEW && std::env::var_os("FULL").is_none()) {
            return reduced::sweep(self, freqs, &self.kinds, show);
        }
        let all = self.solver()?.fields(freqs);
        all.into_iter().map(|r| r.map(|x| x.0)).collect()
    }
}

/// Change of the port matrix that ends the steps by which a foil's two faces
/// come to feel each other, and the steps at most.
const SETTLED: f64 = 1e-5;
const STEPS: usize = 40;

/// The factor has the charge between the planes as it would weigh at this
/// frequency (rad/s) at least, far below where they resonate.
const CHARGED: f64 = std::f64::consts::TAU * 30e6;

/// How many times its weight a term has in the factor. At low frequency the
/// planes' charge alone holds what two nets have in common, too weakly for the
/// digits there are; the iteration takes the rest back.
fn held(k: Weight, w: f64) -> f64 {
    match k {
        Weight::Shunt(..) => (CHARGED / w).powi(2).max(1.0),
        _ => 1.0,
    }
}

/// Reciprocal condition number below which a system has no answer. What two
/// nets have in common is held by their capacitance alone, far weaker than
/// all else at low frequency; the loops, solved apart from it, do not feel it.
const LEAST: f64 = 1e-15;

/// Frequencies up to which each is solved in full.
const FEW: usize = 6;

/// The operator ready to be factored.
pub(super) struct Solver<'a> {
    op: &'a Operator<'a>,
    symbolic: SymbolicAnalysis,
    ports: Vec<Vec<(usize, Complex64)>>,
    at_once: usize,
    pool: Pool,
    /// Threads for one frequency.
    inside: usize,
}

impl Solver<'_> {
    pub(super) fn at_once(&self) -> usize {
        self.at_once
    }

    /// The port matrix and the unknowns (a column per port) at each of
    /// `freqs`.
    pub(super) fn fields(&self, freqs: &[f64]) -> Vec<Result<(CMatrix, Vec<Complex64>), String>> {
        let (n, ports) = (self.op.n(), self.ports.len());
        let mut b = vec![Complex64::new(0.0, 0.0); n * ports];
        for (p, c) in self.ports.iter().enumerate() {
            c.iter().for_each(|&(i, v)| b[p * n + i] = v);
        }
        let show = std::env::var_os("TIMES").is_some();
        let one = |f: &f64| {
            let t0 = std::time::Instant::now();
            let tell = |what: &str| {
                if show {
                    eprintln!("  {f:.2e} Hz {:.2} s {what}", t0.elapsed().as_secs_f64());
                }
            };
            let w = std::f64::consts::TAU * f;
            let mut a = SymMatrix::zeros(Arc::clone(&self.op.pattern));
            let values = a.values_mut();
            for (k, t) in &self.op.terms[..self.op.main] {
                let theta = self.op.weight(*k, w) * held(*k, w);
                for (slot, _, _, v) in t.entries() {
                    values[slot] += theta * v;
                }
            }
            tell("matrix");
            let factor = Factorization::with_least(&self.symbolic, &a, LEAST).map_err(text)?;
            tell("factor");
            let seen = |x: &[Complex64]| {
                let z = |i: usize, j: usize| -> Complex64 {
                    self.ports[i].iter().map(|&(k, v)| v * x[j * n + k]).sum()
                };
                CMatrix::from_fn(ports, |i, j| 0.5 * (z(i, j) + z(j, i)))
            };
            // each port less the one before it: what they have in common is
            // far larger and would hide the rest
            let mut left = b.clone();
            for j in (1..ports).rev() {
                (0..n).for_each(|i| left[j * n + i] -= b[(j - 1) * n + i]);
            }
            let whole = |y: &[Complex64]| {
                let mut x = y.to_vec();
                for k in n..x.len() {
                    x[k] = x[k] + x[k - n];
                }
                x
            };
            let zero = Complex64::new(0.0, 0.0);
            let dot = |a: &[Complex64], b: &[Complex64], j: usize| -> Complex64 {
                let some = j * n..(j + 1) * n;
                a[some.clone()]
                    .iter()
                    .zip(&b[some])
                    .map(|(a, b)| a * b)
                    .sum()
            };
            // conjugate gradients on the symmetric system, the factor before
            // it: what the factor does not have, a foil's two faces, is not
            // small at the lowest frequencies
            let mut x = factor.solve(&left, ports).map_err(text)?;
            tell("solve");
            let mut of_x = self.op.besides(w, &x, ports);
            tell("faces");
            left = of_x.iter().map(|v| -v).collect();
            let mut z = seen(&whole(&x));
            let mut way = vec![zero; n * ports];
            let mut of_way = vec![zero; n * ports];
            let mut last = vec![zero; ports];
            for step in 0.. {
                let near = factor.solve(&left, ports).map_err(text)?;
                for j in 0..ports {
                    let now = dot(&left, &near, j);
                    let more = if last[j] == zero { zero } else { now / last[j] };
                    last[j] = now;
                    for i in j * n..(j + 1) * n {
                        way[i] = near[i] + more * way[i];
                        of_way[i] = left[i] + more * of_way[i];
                    }
                }
                of_x = self.op.besides(w, &way, ports);
                of_x.iter_mut().zip(&of_way).for_each(|(a, b)| *a += b);
                for (j, &size) in last.iter().enumerate() {
                    let along = dot(&way, &of_x, j);
                    let far = if along == zero { zero } else { size / along };
                    for i in j * n..(j + 1) * n {
                        x[i] += far * way[i];
                        left[i] -= far * of_x[i];
                    }
                }
                let next = seen(&whole(&x));
                let off = reduced::apart(&next, &z, ports);
                z = next;
                if std::env::var_os("OPENINGS").is_some() {
                    eprintln!("  {f:.2e} Hz step {step} moved {off:.1e}");
                }
                if off < SETTLED {
                    break;
                }
                if step == STEPS {
                    return Err(format!("the fields at {f:.1e} Hz do not settle"));
                }
            }
            tell("settled");
            let x = whole(&x);
            Ok((z, x))
        };
        par_map_items(freqs, self.at_once, &|f| {
            self.pool.lend(self.inside, || one(f))
        })
    }
}
