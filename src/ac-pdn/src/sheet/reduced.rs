//! A sweep from few full solutions.
//!
//! `A(ω) = Σ θ_t(ω) A_t` with real symmetric `A_t`: the fields of all
//! frequencies lie close to a space that few of them span. The operator taken
//! onto that space once per term gives every other frequency by a small dense
//! solve. The two are the same energy, so an error in the fields is squared in
//! the port matrix.
//!
//! Voltages, fields and barrel currents keep bases of their own: they have no
//! common measure, and a barrel's equation has no energy to hold it. Each full
//! solution is held against what the space gave there before it joined: that
//! is the error reported.

use super::dense::{add_product, product, solve, times};
use super::system::Operator;
use crate::kernel::cut::par_map_items;
use faer::Mat;
use faer::linalg::matmul::matmul;
use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;

/// Largest difference between a full solution and the space's own answer
/// there, over the size of its row and column, that ends the search. The
/// answer returned has these solutions in its space too and is far closer.
const CLOSE: f64 = 1e-3;
/// Full solutions in a row the space must have told before.
const CHECKS: usize = 2;
/// A direction this small beside its field is noise.
const NOISE: f64 = 1e-7;

/// A solution's real or imaginary part this small beside the other is left
/// out: the impedance feels the square of it.
const SMALL: f64 = 1e-3;

/// The space: per kind of unknown its first row and a basis.
struct Space {
    kinds: Vec<(usize, Mat<f64>)>,
}

impl Space {
    fn width(&self) -> usize {
        self.kinds.iter().map(|k| k.1.ncols()).sum()
    }

    /// Takes in the fields `x`, column-major `n × columns`.
    fn add(&mut self, x: &[Complex64], n: usize, threads: usize) {
        let columns = x.len() / n;
        // what all ports have in common is far larger than what differs from
        // one to the next, which is what a loop between two is made of
        let of = |j: usize, i: usize| match j {
            0 => x[i],
            _ => x[j * n + i] - x[(j - 1) * n + i],
        };
        for (first, basis) in &mut self.kinds {
            let rows = basis.nrows();
            // the real and the imaginary part of each
            let mut new = Mat::from_fn(rows, 2 * columns, |i, j| {
                let v = of(j / 2, *first + i);
                if j % 2 == 0 { v.re } else { v.im }
            });
            let mut size: Vec<f64> = (0..2 * columns).map(|j| new.col(j).norm_l2()).collect();
            // without copper's loss one of the two is next to nothing
            for s in size.as_chunks_mut::<2>().0 {
                let most = s[0].max(s[1]);
                s.iter_mut()
                    .filter(|s| **s < SMALL * most)
                    .for_each(|s| *s = 0.0);
            }
            for (j, s) in size.iter().enumerate().filter(|s| *s.1 > 0.0) {
                new.col_mut(j).iter_mut().for_each(|v| *v /= s);
            }
            for _ in 0..2 {
                let along = times(basis, &new, threads);
                new -= product(basis, &along, threads);
            }
            let mut kept: Vec<Vec<f64>> = Vec::new();
            for j in (0..2 * columns).filter(|&j| size[j] > 0.0) {
                let mut v: Vec<f64> = new.col(j).iter().copied().collect();
                for _ in 0..2 {
                    for k in &kept {
                        let d: f64 = k.iter().zip(&v).map(|(a, b)| a * b).sum();
                        v.iter_mut().zip(k).for_each(|(a, b)| *a -= d * b);
                    }
                }
                let s = v.iter().map(|a| a * a).sum::<f64>().sqrt();
                if s > NOISE {
                    v.iter_mut().for_each(|a| *a /= s);
                    kept.push(v);
                }
            }
            let old = basis.ncols();
            *basis = Mat::from_fn(rows, old + kept.len(), |i, j| {
                if j < old {
                    basis[(i, j)]
                } else {
                    kept[j - old][i]
                }
            });
        }
    }

    /// Per unknown its kind and row in it, row-major bases and their places.
    fn rows(&self, op: &Operator) -> Rows {
        let mut at = Vec::new();
        let mut from = 0;
        let bases = self
            .kinds
            .iter()
            .map(|(first, b)| {
                at.push((*first, from, b.ncols()));
                from += b.ncols();
                let mut r = Vec::with_capacity(b.nrows() * b.ncols());
                (0..b.nrows()).for_each(|i| r.extend((0..b.ncols()).map(|j| b[(i, j)])));
                r
            })
            .collect();
        let mut out = Rows {
            at,
            bases,
            n: op.n(),
            told: (0, Vec::new()),
        };
        // what nothing drives has no shapes, and its place may be another kind's
        let mut driven = op.told().iter().filter(|t| t.of.ncols() > 0);
        if let Some(first) = driven.next() {
            let kind = out.of(first.shapes).0;
            let (start, basis) = &self.kinds[kind];
            let mut told = Vec::new();
            for t in op.told() {
                let of = match t.of.ncols() {
                    0 => Mat::zeros(t.of.nrows(), basis.ncols()),
                    shapes => {
                        let some = basis.subrows(t.shapes - start, shapes).to_owned();
                        product(&t.of, &some, op.threads())
                    }
                };
                (0..of.nrows()).for_each(|i| told.extend((0..of.ncols()).map(|j| of[(i, j)])));
            }
            out.told = (kind, told);
        }
        out
    }
}

struct Rows {
    /// First unknown, first place in the space, width.
    at: Vec<(usize, usize, usize)>,
    bases: Vec<Vec<f64>>,
    /// Unknowns; beyond them come the edges that shapes tell, of one kind.
    n: usize,
    told: (usize, Vec<f64>),
}

impl Rows {
    fn of(&self, i: usize) -> (usize, usize, &[f64]) {
        if i >= self.n {
            let (k, all) = &self.told;
            let (_, from, w) = self.at[*k];
            return (*k, from, &all[(i - self.n) * w..(i - self.n + 1) * w]);
        }
        let k = self.at.iter().rposition(|a| a.0 <= i).unwrap_or(0);
        let (first, from, w) = self.at[k];
        (
            k,
            from,
            &self.bases[k][(i - first) * w..(i - first + 1) * w],
        )
    }
}

/// The terms' weights at the sweep's frequencies as sums of few functions:
/// `θ_t(ω) = Σ_q C_tq s_q(ω)`. A loss that differs between openings by one
/// number has many weights, all nearly alike; the operator on the space needs
/// one matrix per function and not one per weight.
struct Weights {
    /// Per term its functions and their shares.
    of: Vec<(std::ops::Range<usize>, Vec<f64>)>,
    /// Per function, the real and the imaginary part at each frequency.
    at: Mat<f64>,
}

/// What is left out of a weight, over its size.
const SAME: f64 = 1e-13;

impl Weights {
    fn new(op: &Operator, freqs: &[f64]) -> Self {
        let mut of = vec![(0..0, Vec::new()); op.terms().len()];
        let mut at: Vec<Vec<f64>> = Vec::new();
        for family in (0..op.terms().len()).map(|t| [t]) {
            // beside the first one's size at each frequency
            let w = |f: f64| std::f64::consts::TAU * f;
            let size: Vec<f64> = freqs
                .iter()
                .map(|&f| op.theta(family[0], w(f)).norm())
                .collect();
            let row = |&t: &usize| -> Vec<f64> {
                let v = freqs.iter().zip(&size);
                v.flat_map(|(&f, s)| {
                    let v = op.theta(t, w(f)) / s;
                    [v.re, v.im]
                })
                .collect()
            };
            let all: Vec<Vec<f64>> = family.iter().map(row).collect();
            let long: Vec<f64> = all.iter().map(|r| dot(r, r).sqrt()).collect();
            // the furthest from the functions so far gives the next one
            let mut left = all.clone();
            let mut q: Vec<Vec<f64>> = Vec::new();
            while q.len() < family.len() {
                let far = left.iter().zip(&long).map(|(r, l)| dot(r, r).sqrt() / l);
                let (i, far) = far
                    .enumerate()
                    .fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
                if far < SAME {
                    break;
                }
                let mut new = left[i].clone();
                for _ in 0..2 {
                    q.iter().for_each(|q| remove(&mut new, q));
                    let l = dot(&new, &new).sqrt();
                    new.iter_mut().for_each(|v| *v /= l);
                }
                left.iter_mut().for_each(|r| remove(r, &new));
                q.push(new);
            }
            let mine = at.len()..at.len() + q.len();
            for (&t, r) in family.iter().zip(&all) {
                of[t] = (mine.clone(), q.iter().map(|q| dot(r, q)).collect());
            }
            at.extend(q.into_iter().map(|mut q| {
                q.iter_mut()
                    .enumerate()
                    .for_each(|(j, v)| *v *= size[j / 2]);
                q
            }));
        }
        Self {
            of,
            at: Mat::from_fn(at.len(), 2 * freqs.len(), |q, j| at[q][j]),
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Takes the part along `q`, of length one, out of `v`.
fn remove(v: &mut [f64], q: &[f64]) {
    let d = dot(v, q);
    v.iter_mut().zip(q).for_each(|(v, q)| *v -= d * q);
}

/// What changes the impedance to first order, in the space's order: matrices
/// with a weight at each frequency. The system does not have them.
#[derive(Default)]
pub(super) struct More {
    pub whole: Vec<(Vec<Complex64>, Mat<f64>)>,
}

impl More {
    /// Adds the sum at frequency `f` to `to`; direction `i` stands at
    /// `came[i]`.
    fn onto(&self, f: usize, came: &[usize], to: &mut Mat<Complex64>) {
        for (theta, d) in &self.whole {
            for (j, d) in came.iter().zip(d.col_iter()) {
                for (i, d) in came.iter().zip(d.iter()) {
                    to[(*i, *j)] += theta[f] * d;
                }
            }
        }
    }
}

/// How much of itself is added to a direction that has no magnetic energy, as
/// a rise all layers have in common, where that is turned round.
const NONE: f64 = 1e-12;

/// `M (M − D)⁻¹ M`: the magnetic part `m` of copper without loss as `loss`
/// changes it. Its inverse is `M⁻¹ − M⁻¹ D M⁻¹`: the impedance is linear in the
/// loss. At a resonance, where the rest of the operator takes `M` away, it is
/// damped as it should be.
fn with_loss(m: &Mat<Complex64>, loss: &Mat<Complex64>) -> Mat<Complex64> {
    let n = m.nrows();
    let size = |i: usize| m[(i, i)].norm();
    let scale: Vec<f64> = (0..n)
        .map(|i| {
            if size(i) > 0.0 {
                size(i).sqrt().recip()
            } else {
                0.0
            }
        })
        .collect();
    let of = |a: &Mat<Complex64>| Mat::from_fn(n, n, |i, j| a[(i, j)] * scale[i] * scale[j]);
    let one = of(m);
    let mut less = &one - of(loss);
    for i in 0..n {
        // along its own, or alone if it is none
        less[(i, i)] += match size(i) > 0.0 {
            true => one[(i, i)] * NONE,
            false => Complex64::new(1.0, 0.0),
        };
    }
    let x = solve(&mut less, &one);
    let mut out = Mat::zeros(n, n);
    let (by, seq) = (Complex64::new(1.0, 0.0), faer::Par::Seq);
    matmul(out.as_mut(), faer::Accum::Replace, &one, &x, by, seq);
    Mat::from_fn(n, n, |i, j| {
        let back = scale[i] * scale[j];
        if back > 0.0 {
            0.5 * (out[(i, j)] + out[(j, i)]) / back
        } else {
            Complex64::new(0.0, 0.0)
        }
    })
}

/// The operator on the space. Its directions are in the order they came, so
/// a wider space adds rows and leaves the ones there are.
struct Small {
    /// Per kind of unknown, where its directions stand.
    place: Vec<Vec<usize>>,
    width: usize,
    /// Per widening, its rows up to the diagonal, one after another; a column
    /// per function of [`Weights`].
    rows: Vec<Mat<f64>>,
    ports: Mat<f64>,
}

/// Where row `i` begins among packed rows that start with row `first`.
fn row_at(i: usize, first: usize) -> usize {
    (i * (i + 1) - first * (first + 1)) / 2
}

/// Entries of a term one thread takes at a time.
const RUN: usize = 100_000;
/// Terms shorter than this are accumulated directly by weight family without
/// per-term dense buffers.
const TINY_TERM: usize = 512;
/// Weight functions processed per GEMM strip in [`add_tiny_family`].
const Q_STRIP: usize = 32;

/// Projects all tiny terms of one weight family (`from..to`) onto the new
/// directions of the space via `R_Kᵀ U`, factoring out the `m` loop.
fn add_tiny_family(
    (op, weights, rows, place, old): (&Operator, &Weights, &Rows, &[Vec<usize>], &[usize]),
    (m, first, fresh, from, to): (usize, usize, usize, usize, usize),
    terms: &[usize],
    new: &mut Mat<f64>,
) {
    let nf = to - from;
    if nf == 0 || fresh == 0 || terms.is_empty() {
        return;
    }
    let mut uid_of: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut unknowns: Vec<usize> = Vec::new();
    let mut adj: Vec<Vec<(usize, usize, f64)>> = Vec::new();
    let intern = |u: usize,
                  uid_of: &mut std::collections::HashMap<usize, usize>,
                  unknowns: &mut Vec<usize>,
                  adj: &mut Vec<Vec<(usize, usize, f64)>>| {
        if let Some(&id) = uid_of.get(&u) {
            return id;
        }
        let id = unknowns.len();
        uid_of.insert(u, id);
        unknowns.push(u);
        adj.push(Vec::new());
        id
    };
    for &t in terms {
        for (_, i, j, v) in op.terms()[t].1.entries() {
            let vs = if i == j { 0.5 * v } else { v };
            let ui = intern(i, &mut uid_of, &mut unknowns, &mut adj);
            let uj = intern(j, &mut uid_of, &mut unknowns, &mut adj);
            adj[uj].push((t, i, vs));
            adj[ui].push((t, j, vs));
        }
    }
    let k_len = unknowns.len();
    if k_len == 0 {
        return;
    }
    let mut r_all = Mat::<f64>::zeros(k_len, m);
    for (uid, &u) in unknowns.iter().enumerate() {
        let (ku, _, ru) = rows.of(u);
        for (&p, &val) in place[ku].iter().zip(ru) {
            r_all[(uid, p)] = val;
        }
    }
    let threads = op.threads();
    let uid_ranges: Vec<(usize, usize)> = (0..k_len)
        .step_by(64)
        .map(|lo| (lo, (lo + 64).min(k_len)))
        .collect();
    let mut q0 = 0;
    while q0 < nf {
        let nq = (nf - q0).min(Q_STRIP);
        let cols = fresh * nq;
        let parts = par_map_items(&uid_ranges, threads, &|&(lo, hi)| {
            let mut block = vec![0.0; (hi - lo) * cols];
            for uid in lo..hi {
                let row = &mut block[(uid - lo) * cols..(uid - lo + 1) * cols];
                for &(t, other, vs) in &adj[uid] {
                    let (ko, _, ro) = rows.of(other);
                    let po_new = &place[ko][old[ko]..];
                    let share = &weights.of[t].1[q0..q0 + nq];
                    for (&pa, &vo) in po_new.iter().zip(&ro[old[ko]..]) {
                        let base = (pa - first) * nq;
                        let sv = vs * vo;
                        for (dst, &sh) in row[base..base + nq].iter_mut().zip(share) {
                            *dst += sv * sh;
                        }
                    }
                }
            }
            (lo, hi, block)
        });
        let mut u_mat = Mat::<f64>::zeros(k_len, cols);
        for (lo, hi, block) in parts {
            for uid in lo..hi {
                let row = &block[(uid - lo) * cols..(uid - lo + 1) * cols];
                for (col, &val) in row.iter().enumerate() {
                    if val != 0.0 {
                        u_mat[(uid, col)] = val;
                    }
                }
            }
        }
        let prod = times(&r_all, &u_mat, threads);
        for c in 0..fresh {
            let pa = first + c;
            let row_off = row_at(pa, first);
            for ql in 0..nq {
                let col = c * nq + ql;
                let dst_q = from + q0 + ql;
                for p in 0..=pa {
                    new[(row_off + p, dst_q)] += prod[(p, col)];
                }
            }
        }
        q0 += nq;
    }
}

impl Small {
    /// `before` is the operator on what the space was: only its new
    /// directions are taken through the terms.
    fn new(op: &Operator, weights: &Weights, space: &Space, before: Option<Self>) -> Self {
        let (rows, m) = (space.rows(op), space.width());
        let old: Vec<usize> = match &before {
            Some(b) => b.place.iter().map(Vec::len).collect(),
            None => vec![0; space.kinds.len()],
        };
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        let mut tiny_by_family: std::collections::BTreeMap<(usize, usize), Vec<usize>> =
            std::collections::BTreeMap::new();
        for (t, term) in op.terms().iter().enumerate() {
            let n = term.1.len();
            if n == 0 {
                continue;
            }
            if n < TINY_TERM {
                let r = &weights.of[t].0;
                if r.start < r.end {
                    tiny_by_family.entry((r.start, r.end)).or_default().push(t);
                }
            } else {
                runs.extend((0..n.div_ceil(RUN)).map(|k| (t, k * RUN, ((k + 1) * RUN).min(n))));
            }
        }
        // columns of the result are the new directions, one after another
        let mut start = Vec::new();
        let mut fresh = 0;
        for (k, a) in rows.at.iter().enumerate() {
            start.push(fresh);
            fresh += a.2 - old[k];
        }
        // for a column `j` of a term: Σᵢ v rᵢ, against the new part of rⱼ, and
        // Σᵢ v (new part of rᵢ) against the whole of rⱼ
        let one = |&(t, from, to): &(usize, usize, usize)| {
            let mut out = vec![0.0; m * fresh];
            let mut whole = vec![0.0; m];
            let mut new = vec![0.0; fresh];
            let mut kinds = vec![false; rows.at.len()];
            let mut open: Option<usize> = None;
            let mut close = |j: usize, whole: &mut [f64], new: &mut [f64], kinds: &mut [bool]| {
                let (kj, aj, rj) = rows.of(j);
                for (k, seen) in kinds.iter_mut().enumerate().filter(|x| *x.1) {
                    let (_, at, w) = rows.at[k];
                    for (c, &v) in rj[old[kj]..].iter().enumerate() {
                        let to = (start[kj] + c) * m + at;
                        out[to..to + w]
                            .iter_mut()
                            .zip(&whole[at..at + w])
                            .for_each(|(o, s)| *o += s * v);
                    }
                    for c in start[k]..start[k] + w - old[k] {
                        let v = new[c];
                        let to = c * m + aj;
                        out[to..to + rj.len()]
                            .iter_mut()
                            .zip(rj)
                            .for_each(|(o, r)| *o += r * v);
                    }
                    whole[at..at + w].fill(0.0);
                    new[start[k]..start[k] + w - old[k]].fill(0.0);
                    *seen = false;
                }
            };
            for (_, i, j, v) in op.terms()[t].1.span(from, to) {
                if open != Some(j) {
                    if let Some(o) = open {
                        close(o, &mut whole, &mut new, &mut kinds);
                    }
                    open = Some(j);
                }
                // the pair and its mirror: half of the diagonal each time
                let v = if i == j { 0.5 * v } else { v };
                let (k, at, r) = rows.of(i);
                kinds[k] = true;
                whole[at..at + r.len()]
                    .iter_mut()
                    .zip(r)
                    .for_each(|(s, r)| *s += v * r);
                let part = &r[old[k]..];
                new[start[k]..start[k] + part.len()]
                    .iter_mut()
                    .zip(part)
                    .for_each(|(s, r)| *s += v * r);
            }
            if let Some(o) = open {
                close(o, &mut whole, &mut new, &mut kinds);
            }
            out
        };
        let (mut place, mut before) = match before {
            Some(b) => (b.place, b.rows),
            None => (vec![Vec::new(); rows.at.len()], Vec::new()),
        };
        let first = m - fresh;
        for (k, a) in rows.at.iter().enumerate() {
            place[k].extend((0..a.2 - old[k]).map(|c| first + start[k] + c));
        }
        // the space's order to the order they came in
        let came: Vec<usize> = place.iter().flatten().copied().collect();
        let long = row_at(m, first);
        let mut new = Mat::<f64>::zeros(long, weights.at.nrows());
        // each run's part is as large as a function's: few at a time
        for runs in runs.chunks(4 * op.threads().max(1)) {
            let parts = par_map_items(runs, op.threads(), &|r| {
                let part = one(r);
                let mut to = vec![0.0; long];
                for c in 0..fresh {
                    let at = row_at(first + c, first);
                    for (&p, v) in came.iter().zip(&part[c * m..(c + 1) * m]) {
                        if p <= first + c {
                            to[at + p] = *v;
                        }
                    }
                }
                to
            });
            let from = runs
                .iter()
                .map(|r| weights.of[r.0].0.start)
                .min()
                .unwrap_or(0);
            let to = runs
                .iter()
                .map(|r| weights.of[r.0].0.end)
                .max()
                .unwrap_or(0);
            let parts = Mat::from_fn(long, runs.len(), |i, r| parts[r][i]);
            let shares = Mat::from_fn(runs.len(), to - from, |r, q| {
                let (mine, share) = &weights.of[runs[r].0];
                let q = q + from;
                if mine.contains(&q) {
                    share[q - mine.start]
                } else {
                    0.0
                }
            });
            add_product(
                new.as_mut().subcols_mut(from, to - from),
                &parts,
                &shares,
                op.threads(),
            );
        }
        // Accumulate tiny terms by factoring through the unique unknowns they touch.
        for ((from, to), terms) in tiny_by_family {
            add_tiny_family(
                (op, weights, &rows, &place, &old),
                (m, first, fresh, from, to),
                &terms,
                &mut new,
            );
        }
        before.push(new);
        let mut ports = Mat::zeros(m, op.ports().len());
        for (p, column) in op.ports().iter().enumerate() {
            for &(i, v) in column {
                let (k, _, r) = rows.of(i);
                let to = place[k].iter().zip(r);
                to.for_each(|(&to, r)| ports[(to, p)] += v * r);
            }
        }
        Self {
            place,
            width: m,
            rows: before,
            ports,
        }
    }

    /// The port matrix at each frequency of `weights`.
    fn at(&self, op: &Operator, weights: &Weights) -> Vec<CMatrix> {
        // few at a time: together they would be larger than the operator
        let every: Vec<usize> = (0..weights.at.ncols() / 2).collect();
        let few = every.chunks(op.threads().max(1));
        few.flat_map(|f| {
            let theta = Mat::from_fn(weights.at.nrows(), 2 * f.len(), |q, j| {
                weights.at[(q, 2 * f[j / 2] + j % 2)]
            });
            let sums = self.sums(op, &theta);
            let every: Vec<usize> = (0..f.len()).collect();
            par_map_items(&every, op.threads(), &|&k| {
                self.solve(&mut self.whole(&sums, k))
            })
        })
        .collect()
    }

    /// The same at `freqs`, with the loss to first order of the currents
    /// without any: what the terms have of it, and `more`, which they do not.
    fn with_loss(
        &self,
        (op, weights, more): (&Operator, &Weights, &More),
        freqs: &[f64],
    ) -> Vec<CMatrix> {
        let came: Vec<usize> = self.place.iter().flatten().copied().collect();
        let every: Vec<usize> = (0..freqs.len()).collect();
        let few = every.chunks(op.threads().max(1));
        few.flat_map(|f| {
            // three to a frequency
            let mut theta = Mat::zeros(weights.at.nrows(), 6 * f.len());
            for (t, (functions, shares)) in weights.of.iter().enumerate() {
                for (q, share) in functions.clone().zip(shares) {
                    for (k, &f) in f.iter().enumerate() {
                        let w = std::f64::consts::TAU * freqs[f];
                        let zero = Complex64::new(0.0, 0.0);
                        let parts = match op.is_field(t) {
                            true => [op.theta(t, w), op.walls(t, w), zero],
                            false => [zero, zero, op.theta(t, w)],
                        };
                        for (p, v) in parts.into_iter().enumerate() {
                            theta[(q, 6 * k + 2 * p)] += v.re / share;
                            theta[(q, 6 * k + 2 * p + 1)] += v.im / share;
                        }
                    }
                }
            }
            let sums = self.sums(op, &theta);
            let every: Vec<usize> = (0..f.len()).collect();
            par_map_items(&every, op.threads(), &|&k| {
                let [field, mut loss, rest] = [0, 1, 2].map(|p| self.whole(&sums, 3 * k + p));
                more.onto(f[k], &came, &mut loss);
                self.solve(&mut (with_loss(&field, &loss) + rest))
            })
        })
        .collect()
    }

    /// Per widening, its rows with each column of `theta` for weights.
    fn sums(&self, op: &Operator, theta: &Mat<f64>) -> Vec<Mat<f64>> {
        let rows = self.rows.iter();
        rows.map(|r| product(r, theta, op.threads())).collect()
    }

    /// The matrix of columns `2k` and `2k + 1` of such sums.
    fn whole(&self, sums: &[Mat<f64>], k: usize) -> Mat<Complex64> {
        let mut a = Mat::zeros(self.width, self.width);
        let mut i = 0;
        for part in sums {
            let (re, im) = (part.col(2 * k), part.col(2 * k + 1));
            let mut at = 0;
            while at < part.nrows() {
                for j in 0..=i {
                    let v = Complex64::new(re[at + j], im[at + j]);
                    a[(i, j)] = v;
                    a[(j, i)] = v;
                }
                at += i + 1;
                i += 1;
            }
        }
        a
    }

    /// The port matrix of the space's operator `a`.
    fn solve(&self, a: &mut Mat<Complex64>) -> CMatrix {
        let (m, n) = (self.ports.nrows(), self.ports.ncols());
        // rows of one size: volts, fields and amperes differ by many decades
        let scale: Vec<f64> = a
            .col_iter()
            .map(|c| {
                let top = c.iter().map(|v| v.norm()).fold(0.0, f64::max);
                if top > 0.0 { top.sqrt().recip() } else { 1.0 }
            })
            .collect();
        for (c, s) in a.col_iter_mut().zip(&scale) {
            c.iter_mut().zip(&scale).for_each(|(v, r)| *v *= s * r);
        }
        let b = Mat::from_fn(m, n, |i, j| {
            Complex64::new(self.ports[(i, j)] * scale[i], 0.0)
        });
        let x = solve(a, &b);
        let z = |i: usize, j: usize| -> Complex64 { (0..m).map(|k| b[(k, i)] * x[(k, j)]).sum() };
        CMatrix::from_fn(n, |i, j| 0.5 * (z(i, j) + z(j, i)))
    }
}

/// The largest difference of two port matrices over the entry's own scale:
/// of the first port, and of what each has besides the one before it.
pub(super) fn apart(a: &CMatrix, b: &CMatrix, n: usize) -> f64 {
    let own = |z: &CMatrix, i: usize, j: usize| {
        let row = |i: usize| match j {
            0 => z.get(i, 0),
            _ => z.get(i, j) - z.get(i, j - 1),
        };
        if i == 0 { row(0) } else { row(i) - row(i - 1) }
    };
    let mut worst: f64 = 0.0;
    for i in 0..n {
        for j in 0..n {
            let scale = (own(a, i, i).norm() * own(a, j, j).norm()).sqrt();
            worst = worst.max((own(a, i, j) - own(b, i, j)).norm() / scale);
        }
    }
    worst
}

/// The port matrix at each of `freqs`, `kinds` the first unknown of each kind.
///
/// # Errors
/// A frequency whose system does not factor.
pub fn sweep(
    op: &Operator,
    freqs: &[f64],
    kinds: &[usize],
    show: bool,
) -> Result<Vec<CMatrix>, String> {
    let n = op.pattern.n();
    let ports = op.ports().len();
    let weights = Weights::new(op, freqs);
    if show {
        eprintln!(
            "         {} weights of {} functions",
            weights.of.len(),
            weights.at.nrows()
        );
    }
    let solver = op.solver()?;
    let batch = solver.at_once().max(1);
    let mut space = Space {
        kinds: (0..kinds.len())
            .map(|k| {
                (
                    kinds[k],
                    Mat::zeros(kinds.get(k + 1).copied().unwrap_or(n) - kinds[k], 0),
                )
            })
            .filter(|k: &(usize, Mat<f64>)| k.1.nrows() > 0)
            .collect(),
    };
    // loss needs more than the currents of one frequency, which hold some of
    // its charge
    if freqs.len() < 3 {
        for r in solver.fields(&[0.5 * freqs[0]]) {
            space.add(&r?.1, n, op.threads());
        }
    }
    let last = freqs.len() - 1;
    let mut done: Vec<Option<CMatrix>> = vec![None; freqs.len()];
    let mut next: Vec<usize> = (0..batch.max(3))
        .map(|k| k * last / (batch.max(3) - 1))
        .collect();
    next.dedup();
    let mut guess: Option<Vec<CMatrix>> = None;
    let mut small: Option<Small> = None;
    let mut checks = 0;
    let mut full = 0;
    loop {
        let t0 = std::time::Instant::now();
        let mut worst: f64 = 0.0;
        let mut joined = 0.0;
        for (&k, r) in next
            .iter()
            .zip(solver.fields(&next.iter().map(|&k| freqs[k]).collect::<Vec<_>>()))
        {
            let (z, x) = r?;
            if let Some(g) = &guess {
                let off = apart(&z, &g[k], ports);
                if show {
                    eprintln!(
                        "         at {:.2e} Hz off by {off:.1e}, Z {:.2e}",
                        freqs[k],
                        z.get(0, 0).norm()
                    );
                }
                worst = worst.max(off);
            }
            let t = std::time::Instant::now();
            space.add(&x, n, op.threads());
            joined += t.elapsed().as_secs_f64();
            done[k] = Some(z);
            full += 1;
        }
        let t1 = std::time::Instant::now();
        let had = guess.take();
        let left: Vec<usize> = (0..freqs.len()).filter(|&k| done[k].is_none()).collect();
        if show {
            eprintln!(
                "         {full} full solutions, off by {worst:.1e}: {:.2} s, joining {joined:.2}",
                (t1 - t0).as_secs_f64()
            );
        }
        checks = if had.is_some() && worst < CLOSE {
            checks + next.len()
        } else {
            0
        };
        let now_small = Small::new(op, &weights, &space, small.take());
        let t2 = t1.elapsed().as_secs_f64();
        let now = now_small.at(op, &weights);
        small = Some(now_small);
        if show {
            eprintln!(
                "         space of {}: onto it {t2:.2}, all {:.2} s",
                space.width(),
                t1.elapsed().as_secs_f64()
            );
        }
        // the full solutions tell of their own frequencies only: nowhere else
        // may the last ones have moved the answer either
        let moved: Vec<f64> = (0..freqs.len())
            .map(|k| had.as_ref().map_or(1.0, |h| apart(&now[k], &h[k], ports)))
            .collect();
        let still = moved.iter().all(|&m| m < CLOSE);
        if show {
            eprintln!(
                "         moved by {:.1e}",
                moved.iter().copied().fold(0.0, f64::max)
            );
        }
        if left.is_empty() || (still && checks >= CHECKS) {
            // the loss that is not in the operator, on the space alone
            let t3 = std::time::Instant::now();
            let rows = space.rows(op);
            let row = |i: usize| {
                let (_, from, r) = rows.of(i);
                (from, r)
            };
            let more = op.crowded((space.width(), freqs), &row);
            if show {
                eprintln!("         loss {:.2} s", t3.elapsed().as_secs_f64());
            }
            let small = small.ok_or("no space")?;
            return Ok(small.with_loss((op, &weights, &more), freqs));
        }
        // where the last step changed the answer most, and far from any
        // full solution, no two next to each other
        let gap = |k: usize| {
            let near = (0..freqs.len()).filter(|&j| done[j].is_some());
            near.map(|j| (freqs[j] / freqs[k]).ln().abs())
                .fold(f64::INFINITY, f64::min)
        };
        let mut rank: Vec<(f64, usize)> = left
            .iter()
            .map(|&k| (moved[k].max(1e-9) * gap(k), k))
            .collect();
        rank.sort_by(|a, b| b.0.total_cmp(&a.0));
        next.clear();
        for (_, k) in rank {
            if next.len() < batch
                && next
                    .iter()
                    .all(|&j| j.abs_diff(k) > freqs.len() / (4 * batch))
            {
                next.push(k);
            }
        }
        guess = Some(now);
    }
}
