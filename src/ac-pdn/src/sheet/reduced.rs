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

use super::dense::{eigen, product, solve, times};
use super::system::Operator;
use crate::kernel::cut::par_map_items;
use faer::Mat;
use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;

/// Largest difference between a full solution and the space's own answer
/// there, over the size of its row and column, that ends the search. The
/// answer returned has these solutions in its space too and is far closer.
const CLOSE: f64 = 1e-3;
/// Energy of a pattern over the largest one's that is rounding.
const ROUND: f64 = 1e-13;
/// Full solutions in a row the space must have told before.
const CHECKS: usize = 2;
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
    fn add(&mut self, x: &[Complex64], n: usize, threads: usize) {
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
    fn of(&self, i: usize) -> (usize, usize, &[f64]) {
        let k = self.at.iter().rposition(|a| a.0 <= i).unwrap_or(0);
        let (first, from, w) = self.at[k];
        (
            k,
            from,
            &self.bases[k][(i - first) * w..(i - first + 1) * w],
        )
    }
}

/// The operator on the space.
struct Small {
    /// Per kind of unknown how many directions it has.
    widths: Vec<usize>,
    terms: Vec<Mat<f64>>,
    ports: Mat<f64>,
}

/// Entries of a term one thread takes at a time.
const RUN: usize = 100_000;

impl Small {
    /// `before` is the operator on what the space was: only its new
    /// directions are taken through the terms.
    fn new(op: &Operator, space: &Space, before: Option<Self>) -> Self {
        let (rows, m) = (space.rows(), space.width());
        let old: Vec<usize> = match &before {
            Some(b) => b.widths.clone(),
            None => vec![0; space.kinds.len()],
        };
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for (t, term) in op.terms().iter().enumerate() {
            let n = term.1.len();
            runs.extend((0..n.div_ceil(RUN)).map(|k| (t, k * RUN, ((k + 1) * RUN).min(n))));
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
        // where a direction stands: per kind the old ones, then the new
        let place: Vec<usize> = rows
            .at
            .iter()
            .enumerate()
            .flat_map(|(k, a)| (a.1 + old[k])..(a.1 + a.2).max(a.1 + old[k]))
            .collect::<Vec<_>>();
        let was: Vec<usize> = rows
            .at
            .iter()
            .enumerate()
            .flat_map(|(k, a)| a.1..a.1 + old[k])
            .collect();
        let mut terms = match before {
            Some(b) => b
                .terms
                .iter()
                .map(|t| {
                    let mut to = Mat::<f64>::zeros(m, m);
                    for (j, &q) in was.iter().enumerate() {
                        for (i, &p) in was.iter().enumerate() {
                            to[(p, q)] = t[(i, j)];
                        }
                    }
                    to
                })
                .collect(),
            None => vec![Mat::<f64>::zeros(m, m); op.terms().len()],
        };
        let is_new: Vec<bool> = {
            let mut n = vec![false; m];
            place.iter().for_each(|&p| n[p] = true);
            n
        };
        for (r, part) in runs.iter().zip(par_map_items(&runs, op.threads(), &one)) {
            let t = &mut terms[r.0];
            for (c, &q) in place.iter().enumerate() {
                for p in 0..m {
                    let v = part[c * m + p];
                    t[(p, q)] += v;
                    if !is_new[p] {
                        t[(q, p)] += v;
                    }
                }
            }
        }
        let mut ports = Mat::zeros(m, op.ports().len());
        for (p, column) in op.ports().iter().enumerate() {
            for &(i, v) in column {
                let (_, at, r) = rows.of(i);
                r.iter()
                    .enumerate()
                    .for_each(|(k, r)| ports[(at + k, p)] += v * r);
            }
        }
        Self {
            widths: rows.at.iter().map(|a| a.2).collect(),
            terms,
            ports,
        }
    }

    /// The terms with their weights that grow without limit towards direct
    /// current freed of rounding: a pattern of voltages and fields that drives
    /// no current and holds no flux must have no energy at all there, or it
    /// outweighs the planes' charge.
    fn clean(&self, op: &Operator) -> Result<Self, String> {
        let one = |(k, t): (usize, &Mat<f64>)| {
            if !op.stiff(k) {
                return Ok(t.clone());
            }
            let m = t.nrows();
            // each direction by its own size first
            let size: Vec<f64> = (0..m).map(|i| t[(i, i)].max(0.0).sqrt()).collect();
            let top = size.iter().copied().fold(0.0, f64::max);
            let scale: Vec<f64> = size.iter().map(|s| s.max(1e-7 * top)).collect();
            if top == 0.0 {
                return Ok(t.clone());
            }
            let unit = Mat::from_fn(m, m, |i, j| t[(i, j)] / scale[i] / scale[j]);
            let (v, u) = eigen(&unit, op.threads())?;
            let most = v.iter().copied().fold(0.0, f64::max);
            let root = Mat::from_fn(m, m, |i, j| {
                let v = if v[j] > ROUND * most {
                    v[j].sqrt()
                } else {
                    0.0
                };
                scale[i] * u[(i, j)] * v
            });
            let root = root.transpose().to_owned();
            Ok(times(&root, &root, op.threads()))
        };
        Ok(Self {
            widths: self.widths.clone(),
            terms: self
                .terms
                .iter()
                .enumerate()
                .map(one)
                .collect::<Result<_, String>>()?,
            ports: self.ports.clone(),
        })
    }

    /// The port matrix at each of `freqs`.
    fn at(&self, op: &Operator, freqs: &[f64]) -> Vec<CMatrix> {
        let m = self.ports.nrows();
        // the real and the imaginary weights of every term
        let theta = Mat::from_fn(self.terms.len(), 2 * freqs.len(), |k, j| {
            let v = op.theta(k, std::f64::consts::TAU * freqs[j / 2]);
            if j % 2 == 0 { v.re } else { v.im }
        });
        let columns: Vec<usize> = (0..m).collect();
        let columns: Vec<&[usize]> = columns.chunks(8).collect();
        let sums = par_map_items(&columns, op.threads(), &|some| {
            let of = Mat::from_fn(m * some.len(), self.terms.len(), |i, k| {
                self.terms[k][(i % m, some[i / m])]
            });
            product(&of, &theta, 1)
        });
        let every: Vec<usize> = (0..freqs.len()).collect();
        par_map_items(&every, op.threads(), &|&f| {
            let mut a = Mat::from_fn(m, m, |i, j| {
                let (part, i) = (&sums[j / 8], j % 8 * m + i);
                Complex64::new(part[(i, 2 * f)], part[(i, 2 * f + 1)])
            });
            self.solve(&mut a)
        })
    }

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
pub fn sweep(
    op: &Operator,
    freqs: &[f64],
    kinds: &[usize],
    show: bool,
) -> Result<Vec<CMatrix>, String> {
    let n = op.pattern.n();
    let ports = op.ports().len();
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
        let now_small = Small::new(op, &space, small.take());
        let t2 = t1.elapsed().as_secs_f64();
        let clean = now_small.clean(op)?;
        let t3 = t1.elapsed().as_secs_f64();
        let now = clean.at(op, freqs);
        small = Some(now_small);
        if show {
            eprintln!(
                "         space of {}: onto it {t2:.2}, cleaned {t3:.2}, all {:.2} s",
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
            return Ok(done
                .into_iter()
                .zip(now)
                .map(|(d, g)| d.unwrap_or(g))
                .collect());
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
