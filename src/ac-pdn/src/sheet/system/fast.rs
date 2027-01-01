//! Fast batched helpers for [`super::Operator`] and [`super::System`].
//!
//! Keeps hot loops (CG `besides`, `crowded` flux energy, parallel `through`,
//! and fast `Term` assembly) out of `system.rs` to keep diffs small.

use super::{
    CELLS, Cavity, Cell, Group, Mat, On, Operator, Pt, Side, State, System, Told, Weight, across,
    held, mass, par_map_items, same, taper, text,
};
use crate::terms::Term;
use sim_numerics::Complex64;
use sim_numerics::sparse::SymPattern;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Column strip width for multi-RHS symmetric SpMV.
const STRIP: usize = 8;
/// Minimum total entries to parallelize `besides` across threads.
const PAR_MIN: usize = 65_536;
/// Entries per parallel chunk when filtering `flux` in `crowded`.
const FILTER_CHUNK: usize = 100_000;

/// Pre-collected `besides` terms at one frequency `w`, applied to all port
/// columns in parallel strips.
pub(super) struct Besides<'a> {
    n: usize,
    whole: usize,
    told: &'a [Told],
    terms: Vec<(&'a Term, Complex64)>,
    total_entries: usize,
}

impl<'a> Besides<'a> {
    pub(super) fn new(op: &'a Operator<'a>, w: f64) -> Self {
        let n = op.n();
        let whole = n + op.told.iter().map(|t| t.of.nrows()).sum::<usize>();
        let less = op.terms[..op.main]
            .iter()
            .map(|t| (&t.1, op.weight(t.0, w) * (1.0 - held(t.0, w))))
            .filter(|t| t.1.norm() > 0.0);
        let more = op.terms[op.main..]
            .iter()
            .map(|t| (&t.1, op.weight(t.0, w)))
            .filter(|t| t.1.norm() > 0.0);
        let terms: Vec<(&Term, Complex64)> = less.chain(more).collect();
        let total_entries = terms.iter().map(|(t, _)| t.len()).sum();
        Self {
            n,
            whole,
            told: &op.told,
            terms,
            total_entries,
        }
    }

    pub(super) fn apply(&self, x: &[Complex64], columns: usize, threads: usize) -> Vec<Complex64> {
        let zero = Complex64::new(0.0, 0.0);
        let mut out = vec![zero; self.n * columns];
        if self.terms.is_empty() || columns == 0 {
            return out;
        }
        let buckets = self.partition(threads);
        let mut c0 = 0;
        while c0 < columns {
            let bw = (columns - c0).min(STRIP);
            let from = self.expand_strip(x, c0, bw);
            let to = self.spmv_strip(&from, bw, &buckets, threads);
            self.contract_strip(&to, &mut out, c0, bw);
            c0 += bw;
        }
        out
    }

    /// Splits `(term_idx, start, end)` slices into `<= threads` balanced buckets.
    fn partition(&self, threads: usize) -> Vec<Vec<(usize, usize, usize)>> {
        let t_count = threads.max(1);
        if t_count == 1 || self.total_entries < PAR_MIN {
            let all = self
                .terms
                .iter()
                .enumerate()
                .filter(|(_, (t, _))| !t.is_empty())
                .map(|(idx, (t, _))| (idx, 0, t.len()))
                .collect();
            return vec![all];
        }
        let target = self.total_entries.div_ceil(t_count).max(1);
        let mut buckets: Vec<Vec<(usize, usize, usize)>> = Vec::with_capacity(t_count);
        let mut cur = Vec::new();
        let mut cur_len = 0usize;
        for (idx, (t, _)) in self.terms.iter().enumerate() {
            let mut pos = 0;
            let len = t.len();
            while pos < len {
                let room = target.saturating_sub(cur_len);
                let take = (len - pos).min(room.max(1));
                cur.push((idx, pos, pos + take));
                cur_len += take;
                pos += take;
                if cur_len >= target && buckets.len() + 1 < t_count {
                    buckets.push(std::mem::take(&mut cur));
                    cur_len = 0;
                }
            }
        }
        if !cur.is_empty() {
            buckets.push(cur);
        }
        buckets
    }

    /// Packs `x[:, c0..c0+bw]` into row-major `[whole × bw]` and expands `told`.
    fn expand_strip(&self, x: &[Complex64], c0: usize, bw: usize) -> Vec<Complex64> {
        let zero = Complex64::new(0.0, 0.0);
        let mut from = vec![zero; self.whole * bw];
        for c in 0..bw {
            let col = &x[(c0 + c) * self.n..(c0 + c + 1) * self.n];
            for (i, &v) in col.iter().enumerate() {
                from[i * bw + c] = v;
            }
        }
        for t in self.told {
            let rows = t.of.nrows();
            for (k, col) in t.of.col_iter().enumerate() {
                let src = (t.shapes + k) * bw;
                let mut vs = [zero; STRIP];
                vs[..bw].copy_from_slice(&from[src..src + bw]);
                for r in 0..rows {
                    let coef = col[r];
                    if coef != 0.0 {
                        let dst = (t.edges + r) * bw;
                        for c in 0..bw {
                            from[dst + c] += vs[c] * coef;
                        }
                    }
                }
            }
        }
        from
    }

    fn spmv_strip(
        &self,
        from: &[Complex64],
        bw: usize,
        buckets: &[Vec<(usize, usize, usize)>],
        threads: usize,
    ) -> Vec<Complex64> {
        let zero = Complex64::new(0.0, 0.0);
        if buckets.len() <= 1 {
            let mut to = vec![zero; self.whole * bw];
            if let Some(bucket) = buckets.first() {
                self.run_bucket(bucket, from, &mut to, bw);
            }
            return to;
        }
        let mut parts = par_map_items(buckets, threads, &|bucket| {
            let mut local = vec![zero; self.whole * bw];
            self.run_bucket(bucket, from, &mut local, bw);
            local
        });
        let Some(mut first) = parts.pop() else {
            return vec![zero; self.whole * bw];
        };
        if parts.is_empty() {
            return first;
        }
        let chunk = (first.len()).div_ceil(threads.max(1)).max(1);
        std::thread::scope(|s| {
            let parts = &parts;
            for (idx, dst) in first.chunks_mut(chunk).enumerate() {
                let lo = idx * chunk;
                let hi = lo + dst.len();
                s.spawn(move || {
                    for p in parts {
                        dst.iter_mut().zip(&p[lo..hi]).for_each(|(a, &b)| *a += b);
                    }
                });
            }
        });
        first
    }

    fn run_bucket(
        &self,
        bucket: &[(usize, usize, usize)],
        from: &[Complex64],
        to: &mut [Complex64],
        bw: usize,
    ) {
        for &(idx, start, end) in bucket {
            let (term, theta) = self.terms[idx];
            match bw {
                1 => spmv_fixed::<1>(term, theta, start..end, from, to),
                2 => spmv_fixed::<2>(term, theta, start..end, from, to),
                4 => spmv_fixed::<4>(term, theta, start..end, from, to),
                8 => spmv_fixed::<8>(term, theta, start..end, from, to),
                _ => spmv_dyn(term, theta, start..end, from, to, bw),
            }
        }
    }

    fn contract_strip(&self, to: &[Complex64], out: &mut [Complex64], c0: usize, bw: usize) {
        let zero = Complex64::new(0.0, 0.0);
        for c in 0..bw {
            let dst = &mut out[(c0 + c) * self.n..(c0 + c + 1) * self.n];
            for (i, d) in dst.iter_mut().enumerate() {
                *d = to[i * bw + c];
            }
        }
        for t in self.told {
            let rows = t.of.nrows();
            for (k, col) in t.of.col_iter().enumerate() {
                let mut sum = [zero; STRIP];
                for r in 0..rows {
                    let coef = col[r];
                    if coef != 0.0 {
                        let src = (t.edges + r) * bw;
                        for c in 0..bw {
                            sum[c] += to[src + c] * coef;
                        }
                    }
                }
                let row_idx = t.shapes + k;
                for c in 0..bw {
                    out[(c0 + c) * self.n + row_idx] += sum[c];
                }
            }
        }
    }
}

fn spmv_fixed<const W: usize>(
    term: &Term,
    theta: Complex64,
    range: std::ops::Range<usize>,
    from: &[Complex64],
    to: &mut [Complex64],
) {
    let (slot, col, ri, val) = term.raw();
    for k in range {
        let i = ri[slot[k] as usize];
        let j = col[k] as usize;
        let s = theta * val[k];
        let fi = i * W;
        if i == j {
            for c in 0..W {
                to[fi + c] += s * from[fi + c];
            }
        } else {
            let fj = j * W;
            for c in 0..W {
                to[fi + c] += s * from[fj + c];
                to[fj + c] += s * from[fi + c];
            }
        }
    }
}

fn spmv_dyn(
    term: &Term,
    theta: Complex64,
    range: std::ops::Range<usize>,
    from: &[Complex64],
    to: &mut [Complex64],
    bw: usize,
) {
    let (slot, col, ri, val) = term.raw();
    for k in range {
        let i = ri[slot[k] as usize];
        let j = col[k] as usize;
        let s = theta * val[k];
        let fi = i * bw;
        if i == j {
            for c in 0..bw {
                to[fi + c] += s * from[fi + c];
            }
        } else {
            let fj = j * bw;
            for c in 0..bw {
                to[fi + c] += s * from[fj + c];
                to[fj + c] += s * from[fi + c];
            }
        }
    }
}

/// Computes `F * on` for a large group's `edges` in [`super::Operator::crowded`],
/// using a flat lookup array instead of a `BTreeMap` and blocked multi-RHS SpMV.
pub(super) fn crowded_far(
    n: usize,
    edges: &[usize],
    flux: &[&Term],
    on: &Mat<f64>,
    threads: usize,
) -> Mat<f64> {
    let count = edges.len();
    let m = on.ncols();
    let mut place = vec![u32::MAX; n];
    for (k, &e) in edges.iter().enumerate() {
        place[e] = k as u32;
    }
    let mut tasks = Vec::new();
    for (ti, t) in flux.iter().enumerate() {
        let len = t.len();
        for start in (0..len).step_by(FILTER_CHUNK) {
            tasks.push((ti, start, (start + FILTER_CHUNK).min(len)));
        }
    }
    let parts = par_map_items(&tasks, threads, &|&(ti, start, end)| {
        let (slot, col, ri, val) = flux[ti].raw();
        let mut out = Vec::new();
        for k in start..end {
            let a = place[ri[slot[k] as usize]];
            if a == u32::MAX {
                continue;
            }
            let b = place[col[k] as usize];
            if b == u32::MAX {
                continue;
            }
            out.push((a, b, val[k]));
        }
        out
    });
    let total: usize = parts.iter().map(Vec::len).sum();
    let mut entries = Vec::with_capacity(total);
    for p in parts {
        entries.extend_from_slice(&p);
    }
    let strips: Vec<(usize, usize)> = (0..m)
        .step_by(STRIP)
        .map(|c0| (c0, (c0 + STRIP).min(m)))
        .collect();
    let blocks = par_map_items(&strips, threads, &|&(c0, c1)| {
        let bw = c1 - c0;
        let mut x = vec![0.0; count * bw];
        for c in 0..bw {
            for r in 0..count {
                x[r * bw + c] = on[(r, c0 + c)];
            }
        }
        let mut y = vec![0.0; count * bw];
        for &(a, b, v) in &entries {
            let (ia, ib) = (a as usize * bw, b as usize * bw);
            if a == b {
                for c in 0..bw {
                    y[ia + c] += v * x[ia + c];
                }
            } else {
                for c in 0..bw {
                    y[ia + c] += v * x[ib + c];
                    y[ib + c] += v * x[ia + c];
                }
            }
        }
        (c0, bw, y)
    });
    let mut out = Mat::<f64>::zeros(count, m);
    for (c0, bw, y) in blocks {
        for c in 0..bw {
            for r in 0..count {
                out[(r, c0 + c)] = y[r * bw + c];
            }
        }
    }
    out
}

/// Parallel [`super::System::through`] assembly.
pub(super) fn through_terms(
    sys: &System<'_>,
    n: usize,
    beyond: &HashMap<On, u32>,
) -> Result<Vec<(Weight, Term)>, String> {
    let nt = sys.plan.t.len();
    let ranges: Vec<(usize, usize)> = (0..nt)
        .step_by(4096)
        .map(|lo| (lo, (lo + 4096).min(nt)))
        .collect();
    let parts = par_map_items(&ranges, sys.threads, &|&(lo, hi)| {
        let mut raw: BTreeMap<Weight, Vec<(u32, u32, f64)>> = BTreeMap::new();
        for t in lo..hi {
            let m = mass(sys.plan.corners(t));
            let rise = |c| {
                let mut x = sys.rises(c, t);
                x.extend(sys.turns(c, t).filter_map(|(k, e, s)| {
                    let at = sys.edge.get(&e).or_else(|| beyond.get(&e))?;
                    Some((k, *at, s))
                }));
                x
            };
            for l in (0..sys.layers.len()).filter(|&l| sys.state[l][t] == State::Copper) {
                let (Some(a), Some(b)) = (sys.beside(l, t, false), sys.beside(l, t, true)) else {
                    continue;
                };
                if a.straight || b.straight {
                    continue;
                }
                let (x, y) = (rise(a), rise(b));
                let at = (a.upper, l, b.lower);
                let both = raw.entry(Weight::Through(at.0, at.1, at.2)).or_default();
                for &(k, f, u) in &x {
                    for &(q, g, v) in &y {
                        let twice = if f == g { 2.0 } else { 1.0 };
                        both.push((f.min(g), f.max(g), twice * u * v * m[k][q]));
                    }
                }
                for (x, above) in [(x, true), (y, false)] {
                    let own = raw
                        .entry(Weight::Back(at.0, at.1, at.2, above))
                        .or_default();
                    for &(k, f, u) in &x {
                        for &(q, g, v) in x.iter().filter(|y| f <= y.1) {
                            own.push((f, g, u * v * m[k][q]));
                        }
                    }
                }
            }
        }
        raw
    });
    let mut merged: BTreeMap<Weight, Vec<(u32, u32, f64)>> = BTreeMap::new();
    for part in parts {
        for (w, v) in part {
            merged.entry(w).or_default().extend_from_slice(&v);
        }
    }
    let raw: Vec<(Weight, Vec<(u32, u32, f64)>)> = merged.into_iter().collect();
    let one = |(w, v): &(Weight, Vec<(u32, u32, f64)>)| Ok((*w, term_fast(n, v, 1)?));
    par_map_items(&raw, sys.threads, &one).into_iter().collect()
}

/// Builds a [`Term`] on its own [`SymPattern`] in parallel.
pub(super) fn term_fast(n: usize, all: &[(u32, u32, f64)], threads: usize) -> Result<Term, String> {
    let pattern = Arc::new(SymPattern::from_lists(n, &[all], threads).map_err(text)?);
    Term::from_triplets(pattern, all, threads).map_err(text)
}

/// Fast [`super::System::flux`] with precomputed per-cell `beside` cavities,
/// stack-stored turns, and zero-allocation closed-cell neighbor iteration.
pub(super) fn flux_group(sys: &System<'_>, g: &Group, out: &mut [Vec<(u32, u32, f64)>; 2]) {
    let nc = g.cells.len();
    let turns: Vec<([(u32, f64); 3], usize)> = g
        .cells
        .iter()
        .map(|&(l, t)| {
            let mut arr = [(0u32, 0.0); 3];
            let mut len = 0;
            for (_, e, s) in sys.fields(l, t as usize) {
                arr[len] = (sys.edge[&e], s);
                len += 1;
            }
            (arr, len)
        })
        .collect();
    let cells: Vec<Cell> = g
        .cells
        .iter()
        .map(|&(_, t)| Cell::new(sys.plan.corners(t as usize)))
        .collect();
    let beside: Vec<[Option<Cavity>; 2]> = g
        .cells
        .iter()
        .map(|&(l, t)| {
            [
                sys.beside(l, t as usize, false),
                sys.beside(l, t as usize, true),
            ]
        })
        .collect();
    let is_open: Vec<bool> = beside
        .iter()
        .map(|b| b[0].is_none() || b[1].is_none())
        .collect();
    let within: Vec<f64> = beside
        .iter()
        .zip(&cells)
        .map(|(b, c)| {
            let h = b.iter().filter_map(|x| x.map(|c| c.h)).fold(0.0, f64::max);
            (2.5 * h).max(c.size)
        })
        .collect();
    let short = within.iter().copied().fold(0.0, f64::max);
    let key = |p: Pt, by: f64| ((p[0] / by).floor() as i64, (p[1] / by).floor() as i64);
    let longest = sys.reach.iter().copied().fold(0.0, f64::max);
    let mut near: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
    let mut open: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
    for (m, c) in cells.iter().enumerate() {
        near.entry(key(c.centre, short)).or_default().push(m as u32);
        if is_open[m] {
            open.entry(key(c.centre, longest))
                .or_default()
                .push(m as u32);
        }
    }
    let all: Vec<usize> = (0..nc).collect();
    let one = |some: &&[usize]| {
        let mut found: [HashMap<(u32, u32), f64>; 2] = Default::default();
        let mut others: Vec<u32> = Vec::new();
        for &m in *some {
            if is_open[m] {
                others.clear();
                collect_grid(&near, cells[m].centre, short, &mut others);
                collect_grid(&open, cells[m].centre, longest, &mut others);
                others.sort_unstable();
                others.dedup();
                for &n in &others {
                    let n = n as usize;
                    if n >= m {
                        add_flux_pair(
                            sys,
                            g,
                            (m, n),
                            (&cells, &beside, &is_open, &within, &turns),
                            &mut found,
                        );
                    }
                }
            } else {
                let (gi, gj) = key(cells[m].centre, short);
                for a in -1..=1 {
                    for b in -1..=1 {
                        let Some(list) = near.get(&(gi + a, gj + b)) else {
                            continue;
                        };
                        for &n in list {
                            let n = n as usize;
                            if n >= m {
                                add_flux_pair(
                                    sys,
                                    g,
                                    (m, n),
                                    (&cells, &beside, &is_open, &within, &turns),
                                    &mut found,
                                );
                            }
                        }
                    }
                }
            }
        }
        found.map(|found| {
            found
                .into_iter()
                .map(|((i, j), v)| (i, j, v))
                .collect::<Vec<_>>()
        })
    };
    let chunks: Vec<&[usize]> = all.chunks(256).collect();
    for [close, far] in par_map_items(&chunks, sys.threads, &one) {
        out[0].extend(close);
        out[1].extend(far);
    }
}

fn collect_grid(grid: &HashMap<(i64, i64), Vec<u32>>, p: Pt, by: f64, out: &mut Vec<u32>) {
    let (i, j) = ((p[0] / by).floor() as i64, (p[1] / by).floor() as i64);
    for a in -1..=1 {
        for b in -1..=1 {
            if let Some(list) = grid.get(&(i + a, j + b)) {
                out.extend_from_slice(list);
            }
        }
    }
}

type FluxCtx<'a> = (
    &'a [Cell],
    &'a [[Option<Cavity>; 2]],
    &'a [bool],
    &'a [f64],
    &'a [([(u32, f64); 3], usize)],
);

fn add_flux_pair(
    sys: &System<'_>,
    g: &Group,
    (m, n): (usize, usize),
    (cells, beside, is_open, within, turns): FluxCtx<'_>,
    found: &mut [HashMap<(u32, u32), f64>; 2],
) {
    let (l, t) = g.cells[m];
    let (k, s) = g.cells[n];
    let reach = sys.reach[t as usize].min(sys.reach[s as usize]);
    let near = within[m].max(within[n]);
    let far = if is_open[m] && is_open[n] { reach } else { 0.0 };
    let lim = far.max(near);
    let dx = cells[m].centre[0] - cells[n].centre[0];
    let dy = cells[m].centre[1] - cells[n].centre[1];
    let d2 = dx * dx + dy * dy;
    if d2 > lim * lim {
        return;
    }
    let v = pair_fast(
        sys,
        (l, t, &cells[m], beside[m]),
        (k, s, &cells[n], beside[n]),
        reach,
    );
    if v == 0.0 {
        return;
    }
    let d = d2.sqrt();
    let close = taper(d / (CELLS * cells[m].size.max(cells[n].size)));
    let (tm, tm_len) = &turns[m];
    let (tn, tn_len) = &turns[n];
    for (found, part) in found.iter_mut().zip([close, 1.0 - close]) {
        if part == 0.0 {
            continue;
        }
        for &(f, a) in &tm[..*tm_len] {
            for &(e, b) in &tn[..*tn_len] {
                let v = part * v * a * b;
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

fn pair_fast(
    sys: &System<'_>,
    (l, t, x, bm): (usize, u32, &Cell, [Option<Cavity>; 2]),
    (k, s, y, bn): (usize, u32, &Cell, [Option<Cavity>; 2]),
    reach: f64,
) -> f64 {
    let (t, s) = (t as usize, s as usize);
    if k != l {
        let below = usize::from(k > l);
        let has = |c: &Cavity| (c.upper, c.lower) == (k.min(l), k.max(l));
        let one = bm[below].filter(has);
        let two = bn[1 - below].filter(has);
        return match (one, two) {
            (Some(a), Some(b)) if !(a.straight && b.straight) => -across(x, y, a.h),
            _ => 0.0,
        };
    }
    let mut own = if s == t { sys.across_foil(l, t) } else { 0.0 };
    let sides = [0usize, 1].map(|below| match (bm[below], bn[below]) {
        (Some(a), Some(b)) if a.straight && b.straight => {
            own += 0.5 * a.h;
            Side::Straight
        }
        (Some(a), Some(b)) => Side::Cavity { h: a.h.min(b.h) },
        _ => Side::Open { reach },
    });
    let own = if s == t { own / sys.plan.area[t] } else { 0.0 };
    same(x, y, &sides) + own
}
