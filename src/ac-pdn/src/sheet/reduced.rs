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

use super::system::Operator;
use crate::kernel::cut::par_map_items;
use faer::linalg::solvers::Solve;
use faer::Mat;
use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;

/// Largest difference between a full solution and the space's own answer
/// there, over the largest entry of its row and column, that ends the search.
const CLOSE: f64 = 1e-4;
/// A direction this small beside its field is noise.
const NOISE: f64 = 1e-10;

/// The space: per kind of unknown its first row and a basis.
struct Space {
    kinds: Vec<(usize, Mat<f64>)>,
}

impl Space {
    fn width(&self) -> usize {
        self.kinds.iter().map(|k| k.1.ncols()).sum()
    }

    /// Takes in the fields `x`, column-major `n × columns`.
    fn add(&mut self, x: &[Complex64], n: usize) {
        let columns = x.len() / n;
        for (first, basis) in &mut self.kinds {
            let rows = basis.nrows();
            // the real and the imaginary part of each
            let mut new = Mat::from_fn(rows, 2 * columns, |i, j| {
                let v = x[j / 2 * n + *first + i];
                if j % 2 == 0 { v.re } else { v.im }
            });
            let size: Vec<f64> = (0..2 * columns).map(|j| new.col(j).norm_l2()).collect();
            for (j, s) in size.iter().enumerate().filter(|s| *s.1 > 0.0) {
                new.col_mut(j).iter_mut().for_each(|v| *v /= s);
            }
            for _ in 0..2 {
                let along = basis.transpose() * &new;
                new -= &*basis * along;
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
                if j < old { basis[(i, j)] } else { kept[j - old][i] }
            });
        }
    }

    /// Per unknown its kind and row in it, row-major bases and their places.
    fn rows(&self) -> Rows {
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
        Rows { at, bases }
    }
}

struct Rows {
    /// First unknown, first place in the space, width.
    at: Vec<(usize, usize, usize)>,
    bases: Vec<Vec<f64>>,
}

impl Rows {
    fn of(&self, i: usize) -> (usize, &[f64]) {
        let k = self.at.iter().rposition(|a| a.0 <= i).unwrap_or(0);
        let (first, from, w) = self.at[k];
        (from, &self.bases[k][(i - first) * w..(i - first + 1) * w])
    }
}

/// The operator on the space.
struct Small {
    terms: Vec<Mat<f64>>,
    ports: Mat<f64>,
}

impl Small {
    fn new(op: &Operator, space: &Space) -> Self {
        let (rows, m) = (space.rows(), space.width());
        let all: Vec<usize> = (0..op.terms().len()).collect();
        // every term cut into runs of whole columns
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for &t in &all {
            let n = op.terms()[t].1.len();
            let step = 200_000;
            runs.extend((0..n.div_ceil(step)).map(|k| (t, k * step, ((k + 1) * step).min(n))));
        }
        let one = |&(t, from, to): &(usize, usize, usize)| {
            let mut out = Mat::<f64>::zeros(m, m);
            let mut sum = vec![0.0; m];
            let mut open: Option<usize> = None;
            let mut touched = [usize::MAX, 0];
            let close = |j: usize, sum: &mut [f64], touched: &mut [usize; 2], out: &mut Mat<f64>| {
                let (at, v) = rows.of(j);
                for (b, &v) in v.iter().enumerate().filter(|x| *x.1 != 0.0) {
                    let c = out.col_mut(at + b).try_as_col_major_mut();
                    if let Some(c) = c {
                        let c = c.as_slice_mut();
                        for a in touched[0]..touched[1] {
                            c[a] += sum[a] * v;
                        }
                    }
                }
                if touched[0] < touched[1] {
                    sum[touched[0]..touched[1]].fill(0.0);
                }
                *touched = [usize::MAX, 0];
            };
            for (_, i, j, v) in op.terms()[t].1.span(from, to) {
                if open != Some(j) {
                    if let Some(o) = open {
                        close(o, &mut sum, &mut touched, &mut out);
                    }
                    open = Some(j);
                }
                // the pair and its mirror: half of the diagonal here
                let v = if i == j { 0.5 * v } else { v };
                let (at, r) = rows.of(i);
                touched = [touched[0].min(at), touched[1].max(at + r.len())];
                sum[at..at + r.len()].iter_mut().zip(r).for_each(|(s, r)| *s += v * r);
            }
            if let Some(o) = open {
                close(o, &mut sum, &mut touched, &mut out);
            }
            out
        };
        let mut terms = vec![Mat::<f64>::zeros(m, m); all.len()];
        for (r, part) in runs.iter().zip(par_map_items(&runs, op.threads(), &one)) {
            terms[r.0] += &part;
            terms[r.0] += part.transpose();
        }
        let mut ports = Mat::zeros(m, op.ports().len());
        for (p, column) in op.ports().iter().enumerate() {
            for &(i, v) in column {
                let (at, r) = rows.of(i);
                r.iter().enumerate().for_each(|(k, r)| ports[(at + k, p)] += v * r);
            }
        }
        Self { terms, ports }
    }

    fn at(&self, op: &Operator, f: f64) -> CMatrix {
        let (m, n) = (self.ports.nrows(), self.ports.ncols());
        let w = std::f64::consts::TAU * f;
        let mut a = Mat::<Complex64>::zeros(m, m);
        for (k, t) in self.terms.iter().enumerate() {
            let theta = op.theta(k, w);
            for j in 0..m {
                for i in 0..m {
                    a[(i, j)] += theta * t[(i, j)];
                }
            }
        }
        // rows of one size: volts, fields and amperes differ by many decades
        let scale: Vec<f64> = (0..m)
            .map(|j| {
                let top = (0..m).map(|i| a[(i, j)].norm()).fold(0.0, f64::max);
                if top > 0.0 { top.sqrt().recip() } else { 1.0 }
            })
            .collect();
        let a = Mat::from_fn(m, m, |i, j| a[(i, j)] * scale[i] * scale[j]);
        let b = Mat::from_fn(m, n, |i, j| Complex64::new(self.ports[(i, j)] * scale[i], 0.0));
        let x = a.partial_piv_lu().solve(&b);
        let z: Mat<Complex64> = b.transpose() * &x;
        CMatrix::from_fn(n, |i, j| 0.5 * (z[(i, j)] + z[(j, i)]))
    }
}

/// The largest difference of two port matrices over the entry's own scale.
fn apart(a: &CMatrix, b: &CMatrix, n: usize) -> f64 {
    let mut worst: f64 = 0.0;
    for i in 0..n {
        for j in 0..n {
            let scale = (a.get(i, i).norm() * a.get(j, j).norm()).sqrt();
            worst = worst.max((a.get(i, j) - b.get(i, j)).norm() / scale);
        }
    }
    worst
}

/// The port matrix at each of `freqs`, `kinds` the first unknown of each kind.
///
/// # Errors
/// A frequency whose system does not factor.
pub fn sweep(op: &Operator, freqs: &[f64], kinds: &[usize], show: bool) -> Result<Vec<CMatrix>, String> {
    let n = op.pattern.n();
    let ports = op.ports().len();
    let solver = op.solver()?;
    let batch = solver.at_once().max(1);
    let mut space = Space {
        kinds: (0..kinds.len())
            .map(|k| (kinds[k], Mat::zeros(kinds.get(k + 1).copied().unwrap_or(n) - kinds[k], 0)))
            .filter(|k: &(usize, Mat<f64>)| k.1.nrows() > 0)
            .collect(),
    };
    let last = freqs.len() - 1;
    let mut done: Vec<Option<CMatrix>> = vec![None; freqs.len()];
    let mut next: Vec<usize> = (0..batch.max(3)).map(|k| k * last / (batch.max(3) - 1)).collect();
    next.dedup();
    let mut guess: Option<Vec<CMatrix>> = None;
    let mut calm = 0;
    let mut full = 0;
    loop {
        let t0 = std::time::Instant::now();
        let mut worst: f64 = 0.0;
        for (&k, r) in next.iter().zip(solver.fields(&next.iter().map(|&k| freqs[k]).collect::<Vec<_>>())) {
            let (z, x) = r?;
            if let Some(g) = &guess {
                worst = worst.max(apart(&z, &g[k], ports));
            }
            space.add(&x, n);
            done[k] = Some(z);
            full += 1;
        }
        let t1 = std::time::Instant::now();
        let had = guess.take();
        calm = if had.is_some() && worst < CLOSE { calm + 1 } else { 0 };
        let left: Vec<usize> = (0..freqs.len()).filter(|&k| done[k].is_none()).collect();
        let small = Small::new(op, &space);
        let now = par_map_items(&(0..freqs.len()).collect::<Vec<_>>(), op.threads(), &|&k| small.at(op, freqs[k]));
        if show {
            eprintln!(
                "         {full} full solutions, space of {}, last off by {worst:.1e}: {:.2} s and {:.2} s",
                space.width(), (t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64()
            );
        }
        if calm >= 1 || left.is_empty() {
            return Ok(done.into_iter().zip(now).map(|(d, g)| d.unwrap_or(g)).collect());
        }
        // where the last step changed the answer most, and far from any
        // full solution, no two next to each other
        let gap = |k: usize| {
            let near = (0..freqs.len()).filter(|&j| done[j].is_some());
            near.map(|j| (freqs[j] / freqs[k]).ln().abs()).fold(f64::INFINITY, f64::min)
        };
        let mut rank: Vec<(f64, usize)> = left
            .iter()
            .map(|&k| {
                let moved = had.as_ref().map_or(1.0, |h| apart(&now[k], &h[k], ports));
                (moved.max(1e-9) * gap(k), k)
            })
            .collect();
        rank.sort_by(|a, b| b.0.total_cmp(&a.0));
        next.clear();
        for (_, k) in rank {
            if next.len() < batch && next.iter().all(|&j| j.abs_diff(k) > freqs.len() / (4 * batch)) {
                next.push(k);
            }
        }
        guess = Some(now);
    }
}
