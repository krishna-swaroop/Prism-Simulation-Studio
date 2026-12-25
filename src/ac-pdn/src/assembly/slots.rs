//! Openings that are not round, merged clearances above all, bridged by the
//! field under them.
//!
//! A round hole is a sheet of its own ([`crate::aperture`]); in a longer one
//! the field at one end depends on the other, so the opening is solved on a
//! grid. The planes are closed in the model, and in each opening the closed
//! copper gets a tangential field `E` again:
//!
//! - unknowns: the voltage along every inner edge of the grid (the lowest
//!   edge elements); on the rim and on copper inside, `E = 0`;
//! - each cavity's law becomes `∇u − E_upper + E_lower = −Z_ser J`;
//! - the flux through a cell is the voltage round it, and its field on both
//!   sides, less the part the cavity model has already, is `(1/2π) [1/R + …]`
//!   ([`Side`]); in the plane's thickness the flux runs straight.
//!
//! Eliminating `E` leaves a dense symmetric term on the cavity unknowns under
//! the opening. Losses are not split between the terms: the term takes each
//! cavity's own `Z_ser`, so one real matrix serves every frequency.

use crate::aperture::aperture;
use crate::assembly::{Core, Gap, MlConstraint, local_basis};
use crate::kernel::curve::Pt;
use crate::kernel::cut::par_map_items;
use crate::kernel::poly::{basis, basis_at, deta, dxi, eval};
use crate::material::{Series, crowding};
use crate::perforation::Opening;
use crate::policy::MU0;
use crate::terms::{Term, TermBuilder};
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::{Mat, MatRef, Par, Side as Triangle};
use sim_numerics::Complex64;
use sim_numerics::sparse::{SparseError, SymPattern};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{PI, TAU};
use std::sync::{Arc, OnceLock};

/// Cells across an opening's mean width. The field is singular at the rim, so
/// the opening's part converges slowly: 5, 8 and 14 across read 76, 80 and
/// 84 pH where a 3D field solve has 88 pH, in a loop of 3853 pH.
const ACROSS: f64 = 8.0;
/// Euler's constant.
const EULER: f64 = 0.577_215_664_901_532_9;

/// What a term of the openings weighs: a pair of cavities or one's shunt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Series(usize, usize),
    Shunt(usize),
    /// A cavity's stiffness under the openings, removed.
    Open(usize),
    /// The same under the openings too large to solve, at every frequency.
    Left(usize),
}

/// One dense term: rows are the unknowns of the first cavity, columns of the
/// second.
struct Block {
    part: Part,
    rows: Vec<u32>,
    columns: Vec<u32>,
    values: Mat<f64>,
}

/// The terms of every opening.
#[derive(Default)]
pub struct Slots {
    /// Per group, the unknowns its terms join.
    joined: Vec<Vec<u32>>,
    blocks: Vec<Block>,
    /// Per cavity, the traces of what the openings take from its stiffness
    /// and of that stiffness under them.
    traces: BTreeMap<usize, [f64; 2]>,
    /// Entries of [`Part::Left`], `(cavity, row, column, value)`.
    left: Vec<(usize, u32, u32, f64)>,
    /// Openings left open: their system would be too large.
    pub left_open: usize,
}

/// Unknowns one group of openings may join: their terms are dense.
const MOST_JOINED: usize = 4000;

type Cell = (i32, i32);

/// Openings above each other, on one grid.
struct Group<'a> {
    openings: Vec<&'a Opening>,
    a: f64,
}

impl Slots {
    /// Solves every opening.
    ///
    /// # Errors
    /// An opening whose matrix is not positive definite.
    pub fn new(
        core: &Core,
        c: &MlConstraint,
        openings: &[Opening],
        (gaps, threads): (&[Gap], usize),
    ) -> Result<Self, String> {
        let mut out = Self::default();
        if openings.is_empty() {
            return Ok(out);
        }
        let at = Locator::new(core);
        let all = groups(openings);
        // many small openings side by side, or a few on all threads each
        let (outer, inner) = if all.len() >= threads {
            (threads, 1)
        } else {
            (1, threads)
        };
        let one = |g: &Group| g.solve((core, c, &at), (gaps, inner));
        for x in par_map_items(&all, outer, &one) {
            let x = x?;
            out.joined.extend(x.joined);
            out.blocks.extend(x.blocks);
            out.left.extend(x.left);
            out.left_open += x.left_open;
            for (g, t) in x.traces {
                let sum = out.traces.entry(g).or_default();
                *sum = [sum[0] + t[0], sum[1] + t[1]];
            }
        }
        Ok(out)
    }

    /// Pattern entries of the terms, as [`crate::assembly::transfer::entries`].
    #[must_use]
    pub fn entries(&self) -> Vec<Vec<(usize, Complex64)>> {
        let one = |f: &u32| (*f as usize, Complex64::new(1.0, 0.0));
        self.joined
            .iter()
            .map(|fs| fs.iter().map(one).collect())
            .collect()
    }

    /// The terms on `pattern`, one per part.
    ///
    /// # Errors
    /// An entry outside the pattern.
    pub fn terms(&self, pattern: &Arc<SymPattern>) -> Result<Vec<(Part, Term)>, SparseError> {
        let mut out: BTreeMap<Part, TermBuilder> = BTreeMap::new();
        for b in &self.blocks {
            let t = out
                .entry(b.part)
                .or_insert_with(|| TermBuilder::new(Arc::clone(pattern)));
            let same = !matches!(b.part, Part::Series(i, j) if i != j);
            for (i, &fa) in b.rows.iter().enumerate() {
                for (j, &fb) in b.columns.iter().enumerate() {
                    if same && fa > fb {
                        continue;
                    }
                    let v = b.values[(i, j)];
                    let v = if !same && fa == fb { 2.0 * v } else { v };
                    t.add(fa as usize, fb as usize, v)?;
                }
            }
        }
        for &(g, a, b, v) in &self.left {
            out.entry(Part::Left(g))
                .or_insert_with(|| TermBuilder::new(Arc::clone(pattern)))
                .add(a as usize, b as usize, v)?;
        }
        Ok(out.into_iter().map(|(p, t)| (p, t.finish())).collect())
    }
}

impl Slots {
    /// How far cavity `g`'s openings are bridged at `w`: 1 where the copper's
    /// own voltage is nothing beside the field's, 0 at direct current, where
    /// they are open. As the round holes' sheet ([`super::holes`]): the field
    /// of the flux counts `m²`, `m = jωμ₀h / Z_ser`, against the cavity's own
    /// part, here in one number for all openings of a cavity.
    #[must_use]
    pub fn bridged(&self, g: usize, gaps: &[Gap], w: f64) -> Complex64 {
        let one = Complex64::new(1.0, 0.0);
        let Some(&[taken, open]) = self.traces.get(&g) else {
            return one;
        };
        let s = (taken / open).clamp(1e-3, 1.0 - 1e-3);
        let stack = &gaps[g].stack;
        let m2 = crowding(stack.series(w), w * MU0 * stack.h).inv();
        let now = (one + m2 * ((1.0 - s) / s)).inv();
        (one - now) / (1.0 - s)
    }
}

/// How many unknowns of a chain's cavities lie under some points.
fn joins(
    core: &Core,
    piece: &HashMap<(u32, u32), u32>,
    c: &MlConstraint,
    (chain, points): (&[usize], &[Vec<(u32, Pt, f64)>]),
) -> usize {
    let mut elems: Vec<u32> = points.iter().flatten().map(|p| p.0).collect();
    elems.sort_unstable();
    elems.dedup();
    let one = |&g: &usize| {
        let here = elems.iter().filter_map(|&e| piece.get(&(g as u32, e)));
        let mut fs: Vec<u32> = here
            .flat_map(|&k| local_basis(c, &core.pieces[k as usize]))
            .map(|x| x.0)
            .collect();
        fs.sort_unstable();
        fs.dedup();
        fs.len()
    };
    chain.iter().map(one).sum()
}

/// Of a cavity's stiffness under openings in both its planes, what is taken
/// away at direct current: the rest keeps the system regular.
const KEPT: f64 = 1.0 - 1e-4;

/// Joins openings of different planes that overlap, up to a size: in a
/// hatched pour every opening meets the next through another plane.
fn groups(openings: &[Opening]) -> Vec<Group<'_>> {
    const MOST: f64 = 4800.0;
    let mut left: Vec<&Opening> = openings.iter().collect();
    let mut out = Vec::new();
    while let Some(first) = left.pop() {
        let mut mine = vec![first];
        let (mut area, mut width) = (first.area(), first.width());
        let mut k = 0;
        while k < mine.len() {
            let o = mine[k];
            left.retain(|x| {
                let (all, least) = (area + x.area(), width.min(x.width()));
                let fits = all * (ACROSS / least).powi(2) < MOST;
                let meets = fits && x.plane != o.plane && x.overlaps(o);
                if meets {
                    mine.push(x);
                    (area, width) = (all, least);
                }
                !meets
            });
            k += 1;
        }
        let a = (width / ACROSS).max((area / MOST).sqrt());
        out.push(Group { openings: mine, a });
    }
    out
}

/// The elements under a point.
struct Locator {
    lo: Pt,
    size: f64,
    bins: HashMap<Cell, Vec<u32>>,
    /// `(gap, element)` to its largest piece.
    piece: HashMap<(u32, u32), u32>,
}

impl Locator {
    fn new(core: &Core) -> Self {
        let mesh = core.mesh;
        let n = mesh.t.len().max(1) as f64;
        let size = 2.0 * (mesh.affine.iter().map(|a| 0.5 * a.det).sum::<f64>() / n).sqrt();
        let lo = mesh.p.first().copied().unwrap_or([0.0; 2]);
        let mut out = Self {
            lo,
            size,
            bins: HashMap::new(),
            piece: HashMap::new(),
        };
        for t in 0..mesh.t.len() {
            let b = mesh.tri_bbox(t);
            let (l, h) = (out.bin(b[0]), out.bin(b[1]));
            for i in l.0..=h.0 {
                for j in l.1..=h.1 {
                    out.bins.entry((i, j)).or_default().push(t as u32);
                }
            }
        }
        for (k, p) in core.pieces.iter().enumerate() {
            let e = out.piece.entry((p.gap, p.elem)).or_insert(k as u32);
            if core.pieces[*e as usize].frac < p.frac {
                *e = k as u32;
            }
        }
        out
    }

    fn bin(&self, p: Pt) -> Cell {
        let f = |k: usize| ((p[k] - self.lo[k]) / self.size).floor() as i32;
        (f(0), f(1))
    }

    /// The element at `p` and the point in its reference coordinates.
    fn element(&self, core: &Core, p: Pt) -> Option<(u32, Pt)> {
        self.bins.get(&self.bin(p))?.iter().find_map(|&t| {
            let r = core.mesh.affine[t as usize].to_ref(p);
            (r[0] > -1e-9 && r[1] > -1e-9 && r[0] + r[1] < 1.0 + 1e-9).then_some((t, r))
        })
    }
}

/// The part of the convex outline `p` where `x[k]` is at most (or least) `v`.
fn clip(p: &[Pt], k: usize, v: f64, most: bool) -> Vec<Pt> {
    let inside = |x: &Pt| if most { x[k] <= v } else { x[k] >= v };
    let mut out = Vec::with_capacity(p.len() + 1);
    for (i, a) in p.iter().enumerate() {
        let b = &p[(i + 1) % p.len()];
        if inside(a) {
            out.push(*a);
        }
        if inside(a) != inside(b) {
            let t = (v - a[k]) / (b[k] - a[k]);
            out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
        }
    }
    out
}

impl Locator {
    /// Points and weights over a square, by the elements it meets: exact for
    /// the product of two linear fields. `(element, point, weight)`.
    fn over(&self, core: &Core, lo: Pt, a: f64) -> Vec<(u32, Pt, f64)> {
        let hi = [lo[0] + a, lo[1] + a];
        let (l, h) = (self.bin(lo), self.bin(hi));
        let bins = (l.0..=h.0).flat_map(|i| (l.1..=h.1).map(move |j| (i, j)));
        let mut elems: Vec<u32> = bins
            .filter_map(|b| self.bins.get(&b))
            .flatten()
            .copied()
            .collect();
        elems.sort_unstable();
        elems.dedup();
        let mut out = Vec::new();
        for t in elems {
            let mut p = core.mesh.corners(t as usize).to_vec();
            for k in 0..2 {
                p = clip(&clip(&p, k, hi[k], true), k, lo[k], false);
            }
            for i in 1..p.len().saturating_sub(1) {
                let (x, y, z) = (p[0], p[i], p[i + 1]);
                let area =
                    0.5 * ((y[0] - x[0]) * (z[1] - x[1]) - (z[0] - x[0]) * (y[1] - x[1])).abs();
                if area > 1e-12 * a * a {
                    let mid = |p: Pt, q: Pt| [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
                    let w = area / 3.0;
                    out.extend([mid(x, y), mid(y, z), mid(z, x)].map(|m| (t, m, w)));
                }
            }
        }
        out
    }
}

/// A cavity's voltage at a point: per unknown its gradient and value; and the
/// share of the element the cavity has.
type Sample = (f64, Vec<(u32, [f64; 3])>);

fn sample(
    (core, c, at): (&Core, &MlConstraint, &Locator),
    known: &mut HashMap<u32, Vec<(u32, [f64; 12])>>,
    (gap, elem): (usize, u32),
    p: Pt,
) -> Option<Sample> {
    let &k = at.piece.get(&(gap as u32, elem))?;
    let r = core.mesh.affine[elem as usize].to_ref(p);
    let rows = known
        .entry(k)
        .or_insert_with(|| local_basis(c, &core.pieces[k as usize]));
    let j = core.mesh.affine[elem as usize].jinv;
    let value = basis_at(r[0], r[1]);
    let grad = basis().each_ref().map(|b| {
        let (x, y) = (eval(&dxi(b), r[0], r[1]), eval(&deta(b), r[0], r[1]));
        [j[0][0] * x + j[1][0] * y, j[0][1] * x + j[1][1] * y]
    });
    Some((
        core.pieces[k as usize].frac,
        rows.iter()
            .map(|(f, w)| {
                let mut v = [0.0; 3];
                for i in 0..6 {
                    let d = w[i] - w[6 + i];
                    v[0] += d * grad[i][0];
                    v[1] += d * grad[i][1];
                    v[2] += d * value[i];
                }
                (*f, v)
            })
            .collect(),
    ))
}

impl Group<'_> {
    /// The planes at the opening, top first, and the gaps between them.
    fn chain(&self, core: &Core, at: &Locator, gaps: &[Gap], p: Pt) -> Vec<usize> {
        let Some((elem, _)) = at.element(core, p) else {
            return Vec::new();
        };
        let here: Vec<usize> = (0..gaps.len())
            .filter(|&g| at.piece.contains_key(&(g as u32, elem)))
            .collect();
        // a gap over another present plane is not a cavity
        let mut out: Vec<usize> = here
            .iter()
            .copied()
            .filter(|&g| {
                !here.iter().any(|&o| {
                    let (x, y) = (&gaps[g], &gaps[o]);
                    o != g && y.upper >= x.upper && y.lower <= x.lower
                })
            })
            .collect();
        out.sort_by_key(|&g| gaps[g].upper);
        out
    }

    fn solve(
        &self,
        (core, c, at): (&Core, &MlConstraint, &Locator),
        (gaps, threads): (&[Gap], usize),
    ) -> Result<Slots, String> {
        let mut out = Slots::default();
        let a = self.a;
        let o = self.openings[0].shape.bbox[0];
        let centre = |(i, j): Cell| {
            [
                o[0] + (f64::from(i) + 0.5) * a,
                o[1] + (f64::from(j) + 0.5) * a,
            ]
        };
        // the cells of each plane's opening
        let mut open: BTreeMap<usize, BTreeMap<Cell, usize>> = BTreeMap::new();
        for x in &self.openings {
            let b = x.shape.bbox;
            let index = |p: Pt| {
                (
                    ((p[0] - o[0]) / a).floor() as i32,
                    ((p[1] - o[1]) / a).floor() as i32,
                )
            };
            let (l, h) = (index(b[0]), index(b[1]));
            let mine = open.entry(x.plane).or_default();
            for i in l.0..=h.0 {
                for j in l.1..=h.1 {
                    // where the planes end, so does the opening
                    let here = || {
                        let e = at.element(core, centre((i, j)));
                        e.is_some_and(|(e, _)| {
                            (0..gaps.len()).any(|g| at.piece.contains_key(&(g as u32, e)))
                        })
                    };
                    if x.is_open(centre((i, j))) && here() {
                        mine.insert((i, j), 0);
                    }
                }
            }
        }
        let all: Vec<Cell> = {
            let mut v: Vec<Cell> = open.values().flat_map(|m| m.keys().copied()).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let Some(chain) = all
            .iter()
            .map(|&x| self.chain(core, at, gaps, centre(x)))
            .max_by_key(Vec::len)
            .filter(|x| !x.is_empty())
        else {
            return Ok(out);
        };
        let mut nc = 0;
        for m in open.values_mut() {
            for v in m.values_mut() {
                *v = nc;
                nc += 1;
            }
        }
        // inner edges: `(plane, cell, along x?)` is a cell's lower or left edge
        let mut edges: HashMap<(usize, Cell, bool), usize> = HashMap::new();
        for (&p, cells) in &open {
            for &(i, j) in cells.keys() {
                for (other, along) in [((i, j - 1), true), ((i - 1, j), false)] {
                    if cells.contains_key(&other) {
                        let n = edges.len();
                        edges.insert((p, (i, j), along), n);
                    }
                }
            }
        }
        let ne = edges.len();
        if ne == 0 {
            return Ok(out);
        }
        let around = |p: usize, (i, j): Cell| -> [Option<usize>; 4] {
            // bottom, right, top, left
            [
                edges.get(&(p, (i, j), true)),
                edges.get(&(p, (i + 1, j), false)),
                edges.get(&(p, (i, j + 1), true)),
                edges.get(&(p, (i, j), false)),
            ]
            .map(|x| x.copied())
        };
        let mut q = Mat::<f64>::zeros(ne, ne);
        // the cavities' own part, and what drives it
        let mut cols: Vec<BTreeMap<u32, usize>> = vec![BTreeMap::new(); chain.len()];
        let mut drive: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); chain.len()];
        let mut shunt: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); chain.len()];
        let mut whole: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); chain.len()];
        let mut known = HashMap::new();
        let corner = |(i, j): Cell| [o[0] + f64::from(i) * a, o[1] + f64::from(j) * a];
        let points: Vec<Vec<(u32, Pt, f64)>> =
            all.iter().map(|&x| at.over(core, corner(x), a)).collect();
        let lost = self.lost((&chain, gaps));
        if joins(core, &at.piece, c, (&chain, &points)) > MOST_JOINED {
            for &g in &chain {
                let planes = [gaps[g].upper, gaps[g].lower];
                let mut sum: HashMap<(u32, u32), f64> = HashMap::new();
                for (x, points) in all.iter().zip(&points) {
                    let is_open = |p| open.get(p).is_some_and(|m| m.contains_key(x));
                    if !planes.iter().any(is_open) {
                        continue;
                    }
                    for &(elem, p, area) in points {
                        let found = sample((core, c, at), &mut known, (g, elem), p);
                        let Some((share, u)) = found else { continue };
                        for (f, d) in &u {
                            for (k, w) in u.iter().filter(|(k, _)| f <= k) {
                                *sum.entry((*f, *k)).or_default() -=
                                    KEPT * area * share * (d[0] * w[0] + d[1] * w[1]);
                            }
                        }
                    }
                }
                let mut sum: Vec<_> = sum.into_iter().collect();
                sum.sort_unstable_by_key(|x| x.0);
                out.left
                    .extend(sum.into_iter().map(|((a, b), v)| (g, a, b, v)));
            }
            out.left_open = self.openings.len();
            return Ok(out);
        }
        for (n, &g) in chain.iter().enumerate() {
            let h = gaps[g].stack.h;
            for (&(i, j), points) in all.iter().zip(&points) {
                let mine: Vec<(f64, [Option<usize>; 4])> =
                    [(gaps[g].upper, 1.0), (gaps[g].lower, -1.0)]
                        .into_iter()
                        .filter(|(p, _)| open.get(p).is_some_and(|m| m.contains_key(&(i, j))))
                        .map(|(p, s)| (s, around(p, (i, j))))
                        .collect();
                // planes open here: one alone takes two thirds of the pair
                let taken = [0.0, 2.0 / 3.0, KEPT][mine.len()];
                for &(elem, p, area) in points {
                    let Some((share, u)) = sample((core, c, at), &mut known, (g, elem), p) else {
                        continue;
                    };
                    let area = area * share;
                    let q0 = corner((i, j));
                    let (s, t) = ((p[0] - q0[0]) / a, (p[1] - q0[1]) / a);
                    let u: Vec<(usize, [f64; 3])> = u
                        .into_iter()
                        .map(|(f, v)| {
                            let m = cols[n].len();
                            (*cols[n].entry(f).or_insert(m), v)
                        })
                        .collect();
                    // E of a unit voltage on each edge
                    let e: Vec<(usize, [f64; 2])> = mine
                        .iter()
                        .flat_map(|(sign, r)| {
                            let k = sign / a;
                            [
                                (r[0], [k * (1.0 - t), 0.0]),
                                (r[1], [0.0, k * s]),
                                (r[2], [k * t, 0.0]),
                                (r[3], [0.0, k * (1.0 - s)]),
                            ]
                        })
                        .filter_map(|(x, v)| x.map(|x| (x, v)))
                        .collect();
                    for &(x, v) in &e {
                        for &(y, w) in &e {
                            q[(x, y)] += area / h * (v[0] * w[0] + v[1] * w[1]);
                        }
                        for &(f, d) in &u {
                            drive[n].push((x, f, area / h * (v[0] * d[0] + v[1] * d[1])));
                        }
                    }
                    if taken > 0.0 {
                        for &(f, d) in &u {
                            for &(k, w) in &u {
                                let v = -taken * area * (d[0] * w[0] + d[1] * w[1]);
                                whole[n].push((f, k, v));
                            }
                        }
                    }
                    if lost[n] > 0.0 {
                        for &(f, d) in &u {
                            for &(k, w) in &u {
                                shunt[n].push((f, k, -lost[n] * area * d[2] * w[2]));
                            }
                        }
                    }
                }
            }
        }
        let names: Vec<Vec<u32>> = cols
            .iter()
            .map(|m| {
                let mut v = vec![0; m.len()];
                for (&f, &k) in m {
                    v[k] = f;
                }
                v
            })
            .collect();
        q += self.flux(&open, &around, (&chain, gaps), (nc, ne));
        let dense = |n: usize, m: usize, v: &[(usize, usize, f64)]| {
            let mut x = Mat::<f64>::zeros(n, m);
            for &(i, j, v) in v {
                x[(i, j)] += v;
            }
            x
        };
        // the same curl-free field in two planes neither costs nor does anything
        let top = (0..ne).map(|i| q[(i, i)]).fold(0.0, f64::max);
        for i in 0..ne {
            q[(i, i)] += 1e-9 * top;
        }
        let factor = q
            .llt(Triangle::Lower)
            .map_err(|e| format!("an opening at {:?}: {e:?}", o.map(|x| x * 1e3)))?;
        let x: Vec<Mat<f64>> = (0..chain.len())
            .map(|n| dense(ne, cols[n].len(), &drive[n]))
            .collect();
        // Xᵀ Q⁻¹ X = (L⁻¹ X)ᵀ (L⁻¹ X)
        let y: Vec<Mat<f64>> = x
            .iter()
            .map(|x| half_solve(factor.L(), x, threads))
            .collect();
        let mut joined: Vec<u32> = names.iter().flatten().copied().collect();
        joined.sort_unstable();
        joined.dedup();
        out.joined.push(joined);
        for i in 0..chain.len() {
            for j in i..chain.len() {
                // the cavities' heights go with their series impedances
                let k = (gaps[chain[i]].stack.h * gaps[chain[j]].stack.h).sqrt();
                out.blocks.push(Block {
                    part: Part::Series(chain[i], chain[j]),
                    rows: names[i].clone(),
                    columns: names[j].clone(),
                    values: product(&y[i], &y[j], -k, threads),
                });
            }
            let open = dense(names[i].len(), names[i].len(), &whole[i]);
            let trace = |m: &Mat<f64>| (0..m.nrows()).map(|k| -m[(k, k)]).sum::<f64>();
            let last = out
                .blocks
                .iter()
                .rfind(|b| b.part == Part::Series(chain[i], chain[i]));
            let taken = last.map_or(0.0, |b| trace(&b.values));
            out.traces.insert(chain[i], [taken, trace(&open)]);
            out.blocks.push(Block {
                part: Part::Open(chain[i]),
                rows: names[i].clone(),
                columns: names[i].clone(),
                values: open,
            });
            if lost[i] > 0.0 {
                out.blocks.push(Block {
                    part: Part::Shunt(chain[i]),
                    rows: names[i].clone(),
                    columns: names[i].clone(),
                    values: dense(names[i].len(), names[i].len(), &shunt[i]),
                });
            }
        }
        Ok(out)
    }

    /// Share of the capacitance each cavity loses, as a round hole of the
    /// opening's width would take it.
    fn lost(&self, (chain, gaps): (&[usize], &[Gap])) -> Vec<f64> {
        let mut out = vec![0.0f64; chain.len()];
        for o in &self.openings {
            let above = chain.iter().position(|&g| gaps[g].lower == o.plane);
            let below = chain.iter().position(|&g| gaps[g].upper == o.plane);
            let h = [above, below].map(|x| x.map_or(f64::INFINITY, |n| gaps[chain[n]].stack.h));
            let near = if h[0] < h[1] { above } else { below };
            if let Some(n) = near {
                let x = aperture(0.5 * o.width(), h, o.thickness).lost;
                out[n] = (out[n] + x).min(1.0);
            }
        }
        out
    }

    /// `Cᵀ G C`: the field of the flux through the cells, by edge voltages.
    fn flux(
        &self,
        open: &BTreeMap<usize, BTreeMap<Cell, usize>>,
        around: &dyn Fn(usize, Cell) -> [Option<usize>; 4],
        (chain, gaps): (&[usize], &[Gap]),
        (nc, ne): (usize, usize),
    ) -> Mat<f64> {
        const TURN: [f64; 4] = [1.0, 1.0, -1.0, -1.0];
        let a = self.a;
        let cells: Vec<(usize, Cell, [Option<usize>; 4])> = open
            .iter()
            .flat_map(|(&p, m)| m.keys().map(move |&x| (p, x)))
            .map(|(p, x)| (p, x, around(p, x)))
            .collect();
        let thickness = |p: usize| {
            let mine = self.openings.iter().find(|o| o.plane == p);
            mine.map_or(0.0, |o| o.thickness)
        };
        let mut tables: BTreeMap<(usize, usize), Table> = BTreeMap::new();
        for &p in open.keys() {
            let above = chain.iter().find(|&&g| gaps[g].lower == p);
            let below = chain.iter().find(|&&g| gaps[g].upper == p);
            let sides = [above, below].map(|g| {
                g.map_or(Side::Open, |&g| Side::Cavity {
                    h: gaps[g].stack.h,
                    across: false,
                })
            });
            let mut t = Table::new(a, sides.to_vec());
            t.own += thickness(p) / (a * a);
            tables.insert((p, p), t);
            if let Some(&g) = below.filter(|&&g| open.contains_key(&gaps[g].lower)) {
                let h = gaps[g].stack.h;
                let t = Table::new(a, vec![Side::Cavity { h, across: true }]);
                tables.insert((p, gaps[g].lower), t);
            }
        }
        // G C, then Cᵀ (G C)
        let mut gc = Mat::<f64>::zeros(nc, ne);
        for (m, &(p, x, _)) in cells.iter().enumerate() {
            for &(q, y, r) in &cells {
                let Some(t) = tables.get_mut(&(p.min(q), p.max(q))) else {
                    continue;
                };
                // out of the cavity is up through one plane, down the other
                let s = if p == q { 1.0 } else { -1.0 };
                let v = s * t.at((x.0 - y.0).unsigned_abs(), (x.1 - y.1).unsigned_abs());
                for (e, turn) in r.iter().zip(TURN) {
                    if let Some(e) = e {
                        gc[(m, *e)] += v * turn;
                    }
                }
            }
        }
        let mut out = Mat::<f64>::zeros(ne, ne);
        for (m, &(_, _, r)) in cells.iter().enumerate() {
            for (e, turn) in r.iter().zip(TURN) {
                if let Some(e) = e {
                    for k in 0..ne {
                        out[(*e, k)] += turn * gc[(m, k)];
                    }
                }
            }
        }
        out
    }
}

/// Columns a thread takes at once.
const CHUNK: usize = 48;

fn starts(n: usize) -> Vec<usize> {
    (0..n).step_by(CHUNK).collect()
}

/// `L⁻¹ X`.
fn half_solve(l: MatRef<'_, f64>, x: &Mat<f64>, threads: usize) -> Mat<f64> {
    let n = x.ncols();
    let parts = par_map_items(&starts(n), threads, &|&from| {
        let mut y = x.subcols(from, CHUNK.min(n - from)).to_owned();
        solve_lower_triangular_in_place(l, y.as_mut(), Par::Seq);
        y
    });
    Mat::from_fn(x.nrows(), n, |i, j| parts[j / CHUNK][(i, j % CHUNK)])
}

/// `k Aᵀ B`.
fn product(a: &Mat<f64>, b: &Mat<f64>, k: f64, threads: usize) -> Mat<f64> {
    let n = b.ncols();
    let parts = par_map_items(&starts(n), threads, &|&from| {
        faer::Scale(k) * (a.transpose() * b.subcols(from, CHUNK.min(n - from)))
    });
    Mat::from_fn(a.ncols(), n, |i, j| parts[j / CHUNK][(i, j % CHUNK)])
}

/// What the flux of an opening meets on one side.
#[derive(Clone, Copy, Debug)]
enum Side {
    /// Open space: `1 / 2πR`.
    Open,
    /// A cavity of height `h`, seen on the same plane or `across` it: the
    /// images `(1/2π) Σ 1/√(R² + (2mh)²)` less the field that is even over
    /// the height, `−ln R / 2πh`, which the cavity model carries.
    Cavity { h: f64, across: bool },
}

impl Side {
    /// `2π` times the potential at `r` of unit flux, less `1/r` of its own.
    fn smooth(self, r: f64) -> f64 {
        match self {
            Self::Open => 0.0,
            Self::Cavity { h, across } => cavity(r / h, across) / h,
        }
    }
}

/// [`Side::smooth`] of a cavity of height 1, from a table of what is left
/// without `ln x`.
fn cavity(x: f64, across: bool) -> f64 {
    const STEP: f64 = 0.002;
    const END: usize = 2500;
    static TABLES: OnceLock<[Vec<f64>; 2]> = OnceLock::new();
    let t = &TABLES.get_or_init(|| {
        [false, true].map(|across| {
            let at = |i: usize| (i as f64 * STEP).max(1e-6);
            let one = |i: usize| cavity_series(at(i), across) - at(i).ln();
            (0..=END).map(one).collect()
        })
    })[usize::from(across)];
    let k = (x / STEP).floor() as usize;
    if k >= END {
        // the modes have died out
        return if across { 0.0 } else { -1.0 / x };
    }
    let f = x / STEP - k as f64;
    t[k] * (1.0 - f) + t[k + 1] * f + x.ln()
}

fn cavity_series(x: f64, across: bool) -> f64 {
    if x > 0.3 {
        // the modes over the height
        let mut s = 0.0;
        for n in 1..60 {
            let v = k0(f64::from(n) * PI * x);
            s += if across && n % 2 == 1 { -v } else { v };
            if v < 1e-9 {
                break;
            }
        }
        return 2.0 * s - if across { 0.0 } else { 1.0 / x };
    }
    let images: f64 = (1..=30)
        .map(|m| {
            let even = 2.0 * f64::from(m);
            let z = if across { even - 1.0 } else { even };
            2.0 * (1.0 / x.hypot(z) - 1.0 / even)
        })
        .sum();
    // the images left out: Σ 2 / (2m (2m − 1)) of those across
    let rest = if across { 0.5 / 30.5 } else { 0.0 };
    images + rest + (0.25 * x).ln() + EULER
}

/// `K₀(x) = ∫ exp(−x cosh t) dt`.
fn k0(x: f64) -> f64 {
    let step = 0.1;
    let mut s = 0.5 * (-x).exp();
    for i in 1..200 {
        let v = (-x * (f64::from(i) * step).cosh()).exp();
        s += v;
        if v < 1e-14 {
            break;
        }
    }
    s * step
}

/// The mean potential on a square of the flux of another, by their offset.
struct Table {
    a: f64,
    sides: Vec<Side>,
    own: f64,
    known: HashMap<(u32, u32), f64>,
}

impl Table {
    fn new(a: f64, sides: Vec<Side>) -> Self {
        let mut t = Self {
            a,
            sides,
            own: 0.0,
            known: HashMap::new(),
        };
        t.own = t.mean(0, 0);
        t
    }

    fn at(&mut self, i: u32, j: u32) -> f64 {
        if (i, j) == (0, 0) {
            return self.own;
        }
        let key = (i.max(j), i.min(j));
        if let Some(&v) = self.known.get(&key) {
            return v;
        }
        let v = self.mean(key.0, key.1);
        self.known.insert(key, v);
        v
    }

    fn mean(&self, i: u32, j: u32) -> f64 {
        /// Mean of `1/R` between two points of a unit square.
        const SQUARE: f64 = 2.973_210_4;
        let singular = self
            .sides
            .iter()
            .filter(|s| !matches!(s, Side::Cavity { across: true, .. }))
            .count() as f64;
        let f = |r: f64, with: bool| -> f64 {
            let s: f64 = self.sides.iter().map(|s| s.smooth(r)).sum();
            (s + if with { singular / r } else { 0.0 }) / TAU
        };
        if i > 5 {
            return f(self.a * f64::from(i).hypot(f64::from(j)), true);
        }
        // the distance of two points in a unit interval has a tent's density
        let (x, w) = crate::kernel::poly::gauss01(6);
        let tent: Vec<(f64, f64)> = x
            .iter()
            .zip(&w)
            .flat_map(|(&x, &w)| [(x, w * (1.0 - x)), (-x, w * (1.0 - x))])
            .collect();
        let zero = (i, j) == (0, 0);
        let mut s = 0.0;
        for &(u, wu) in &tent {
            for &(v, wv) in &tent {
                let r = self.a * (f64::from(i) + u).hypot(f64::from(j) + v);
                s += wu * wv * f(r, !zero);
            }
        }
        if zero {
            s += singular * SQUARE / self.a / TAU;
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::{cavity, cavity_series, k0};

    #[test]
    fn the_two_forms_of_the_cavity_field_meet() {
        assert!((k0(1.0) - 0.421_024_438_240_708).abs() < 1e-9);
        for across in [false, true] {
            let (a, b) = (
                cavity_series(0.299_999, across),
                cavity_series(0.300_001, across),
            );
            assert!((a - b).abs() < 2e-3 * a.abs(), "{a} {b}");
            for x in [0.0013, 0.0371, 0.2991, 0.7777, 3.333, 4.9999] {
                let (a, b) = (cavity(x, across), cavity_series(x, across));
                assert!((a - b).abs() < 1e-5 * (1.0 + b.abs()), "{x}: {a} {b}");
            }
        }
    }
}
