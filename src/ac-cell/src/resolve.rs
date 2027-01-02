//! Where a sweep needs more points: a plane's resonance is narrower than
//! the step of a sweep over six decades, so its peak falls between two
//! points and is reported too low, or not at all.
//!
//! Around a resonance an impedance is a low-order rational function of
//! frequency, so the solved points beside it tell where it is and how high.
//! In each interval two rational interpolants through [`WINDOW`] exact points,
//! one window a point further than the other, are compared: where they
//! disagree the curve is not known yet and requires a sparse solve. Where
//! every curve's two independent interpolants already agree tightly
//! (`CERT_AGREE`, ~0.0026 dB), passivity holds, and no large unanchored peak
//! sits inside the interval, the bend- and peak-filling points can be
//! evaluated directly from the certified rational interpolant instead of
//! running further sparse factorisations.

use faer::Mat;
use sim_numerics::Complex64;

/// Solved points of an interpolant: a quotient of two cubics.
const WINDOW: usize = 7;
/// Places looked at in each interval.
const PLACES: usize = 9;
/// The interpolants agree within this part of the impedance.
const AGREE: f64 = 0.01;
/// Agreement required across every curve before evaluating shape or skipped
/// points from the rational interpolant (~0.00087 dB, 10× inside the 0.01 dB gate).
const CERT_AGREE: f64 = 1e-4;
/// Peak height above both endpoints (dB) beyond which an exact sparse solve
/// anchors the peak before certified interpolation fills the flanks.
const CERT_MAX_PEAK_DB: f64 = 6.0;
/// Cap on certified interpolated points emitted inside one exact interval.
const MAX_DENSIFY_PER_INTERVAL: usize = 64;
/// The curve is within this of the line drawn between its points, dB.
const DRAWN_DB: f64 = 0.5;
/// A peak is a point when none beside it is higher by this, dB.
const PEAK_DB: f64 = 0.05;
/// Points whose divided differences are this near to a lower rank are those
/// of a simpler function.
const SIMPLER: f64 = 1e-9;
/// Intervals narrower than this part of their frequency are left.
const NARROWEST: f64 = 1e-4;
/// Rounds of added points at most: two to four settle a board's sweep.
pub(crate) const ROUNDS: usize = 12;
/// Transfer-impedance coupling floor relative to `sqrt(|Z_ii| |Z_jj|)`
/// (−120 dB): transfer entries below this are floating-point noise between
/// decoupled ports and must not trigger subdivision.
pub(crate) const TRANSFER_FLOOR: f64 = 1e-6;
/// Maximum total frequencies solved in an adaptive sweep before stopping and
/// reporting the unsettled intervals.
pub(crate) const MAX_RESOLVED_POINTS: usize = 2_000;

/// One entry of the impedance matrix over the solved points.
pub(crate) struct Curve {
    pub z: Vec<Complex64>,
    /// Per-frequency noise floor below which transfer entries are ignored.
    pub floor: Vec<f64>,
    /// A port's own impedance: its peaks and dips are both resolved. Of a
    /// transfer impedance only what stands above the drawn line is.
    pub own: bool,
}

/// Fitted barycentric rational interpolant through an odd window of exact points.
#[derive(Clone)]
enum Bary {
    Const(Complex64),
    Rational(Vec<(f64, Complex64, Complex64)>),
    Invalid,
}

impl Bary {
    /// Fits a barycentric rational interpolant through `(f, z)` (odd length).
    fn fit(f: &[f64], z: &[Complex64]) -> Self {
        let (n, between) = (f.len(), f.len() / 2);
        let split = |i: usize, j: usize| (z[2 * i + 1] - z[2 * j]) / (f[2 * i + 1] - f[2 * j]);
        let mut slopes = Mat::<Complex64>::from_fn(between, n - between, split);
        let size = slopes.norm_max();
        if size == 0.0 {
            return Self::Const(z[0]);
        }
        for j in 0..(n - between) {
            for i in 0..between {
                slopes[(i, j)] /= size;
            }
        }
        let Ok(svd) = slopes.svd() else {
            return Self::Invalid;
        };
        if n > 3 && svd.S()[between - 1].norm() < SIMPLER * svd.S()[0].norm() {
            return Self::fit(&f[1..n - 1], &z[1..n - 1]);
        }
        let nodes = f
            .iter()
            .zip(z)
            .step_by(2)
            .enumerate()
            .map(|(j, (&own, &zv))| (own, zv, svd.V()[(j, between)]))
            .collect();
        Self::Rational(nodes)
    }

    /// Evaluates the interpolant at frequency `x`.
    fn eval(&self, x: f64) -> Complex64 {
        match self {
            Self::Const(v) => *v,
            Self::Invalid => Complex64::new(f64::NAN, 0.0),
            Self::Rational(nodes) => {
                let mut sums = (Complex64::default(), Complex64::default());
                for &(own, z, w) in nodes {
                    if x == own {
                        return z;
                    }
                    let c = w / (x - own);
                    sums = (sums.0 + c * z, sums.1 + c);
                }
                sums.0 / sums.1
            }
        }
    }

    fn eval_many(&self, at: &[f64]) -> Vec<Complex64> {
        at.iter().map(|&x| self.eval(x)).collect()
    }
}

/// The frequencies to solve next with their urgency score (`> 1.0`), rising
/// in frequency, at most one per interval of `freqs`; none when every curve
/// is resolved. Only intervals with a `fresh` point near them are looked at.
#[cfg(test)]
pub(crate) fn wanted(
    (freqs, fresh): (&[f64], &[bool]),
    curves: &[Curve],
    threads: usize,
) -> Vec<(f64, f64)> {
    wanted_inner((freqs, fresh), curves, threads, false)
}

/// Frequencies that require an exact sparse solve: omits intervals where every
/// curve is already certified to [`CERT_AGREE`] (handled afterwards by
/// [`densify`]).
pub(crate) fn wanted_for_solve(
    (freqs, fresh): (&[f64], &[bool]),
    curves: &[Curve],
    threads: usize,
) -> Vec<(f64, f64)> {
    wanted_inner((freqs, fresh), curves, threads, true)
}

fn wanted_inner(
    (freqs, fresh): (&[f64], &[bool]),
    curves: &[Curve],
    threads: usize,
    allow_certify: bool,
) -> Vec<(f64, f64)> {
    let n = freqs.len();
    if n <= WINDOW {
        return Vec::new();
    }
    let open: Vec<usize> = (0..n - 1)
        .filter(|&k| {
            let near = k.saturating_sub(WINDOW)..(k + WINDOW).min(n);
            fresh[near].contains(&true) && freqs[k + 1] > freqs[k] * (1.0 + NARROWEST)
        })
        .collect();
    crate::pool::par_map_items(&open, threads, &|&k| {
        Interval::new(freqs, k).interval_need(freqs, curves, allow_certify)
    })
    .into_iter()
    .flatten()
    .collect()
}

/// Evaluates certified rational-interpolated points `(f_hz, curve_values)` inside
/// intervals of exact solved points `freqs` where every curve's two independent
/// 7-point rational interpolants agree within [`CERT_AGREE`].
pub(crate) fn densify(
    freqs: &[f64],
    curves: &[Curve],
    max_added: usize,
    threads: usize,
) -> Vec<(f64, Vec<Complex64>)> {
    let n = freqs.len();
    if n <= WINDOW || max_added == 0 || curves.is_empty() {
        return Vec::new();
    }
    let open: Vec<usize> = (0..n - 1)
        .filter(|&k| freqs[k + 1] > freqs[k] * (1.0 + NARROWEST))
        .collect();
    let per_interval: Vec<Vec<(f64, Vec<Complex64>)>> =
        crate::pool::par_map_items(&open, threads, &|&k| {
            Interval::new(freqs, k).densify_interval(freqs, curves)
        });
    let mut out: Vec<(f64, Vec<Complex64>)> = per_interval.into_iter().flatten().collect();
    if out.len() > max_added {
        out.truncate(max_added);
    }
    out
}

/// Evaluates `targets` from certified 7-point rational interpolants on exact
/// points `(freqs, curves)`. Returns `Some(values)` per target only when the
/// enclosing exact interval is certified across every curve (`CERT_AGREE`,
/// passivity, peak cap) and the target itself passes `eval_certified_point`;
/// otherwise returns `None` so the caller solves that target directly.
pub(crate) fn eval_certified_at(
    freqs: &[f64],
    curves: &[Curve],
    targets: &[f64],
    threads: usize,
) -> Vec<Option<Vec<Complex64>>> {
    let n = freqs.len();
    if n <= WINDOW || curves.is_empty() || targets.is_empty() {
        return vec![None; targets.len()];
    }
    let mut by_interval: std::collections::BTreeMap<usize, Vec<(usize, f64)>> =
        std::collections::BTreeMap::new();
    for (ti, &fq) in targets.iter().enumerate() {
        let pos = freqs.partition_point(|&x| x < fq);
        if pos > 0 && pos < n {
            by_interval.entry(pos - 1).or_default().push((ti, fq));
        }
    }
    let groups: Vec<(usize, Vec<(usize, f64)>)> = by_interval.into_iter().collect();
    let evaluated: Vec<Vec<(usize, Option<Vec<Complex64>>)>> =
        crate::pool::par_map_items(&groups, threads, &|(k, items)| {
            Interval::new(freqs, *k).eval_targets(freqs, curves, items)
        });
    let mut out = vec![None; targets.len()];
    for group in evaluated {
        for (ti, val) in group {
            out[ti] = val;
        }
    }
    out
}

/// Assessment of one curve inside one interval.
struct CurveAssess {
    unsure: (f64, f64),
    max_rel: (f64, f64),
    shape: Option<(f64, f64)>,
    certified: bool,
}

/// Relative disagreement between two rational evaluations `p` and `q` for
/// certification: self-impedance (`own`) normalizes against the local magnitude
/// so sharp series-resonance dips are certified tightly, while transfer curves
/// keep `min_end` consistent with `resolve`'s peak-only transfer policy.
fn cert_rel_diff(p: Complex64, q: Complex64, min_end: f64, floor: f64, own: bool) -> f64 {
    let diff = (p - q).norm();
    if diff == 0.0 {
        return 0.0;
    }
    let size = if own {
        p.norm().max(q.norm()).max(floor)
    } else {
        p.norm().max(q.norm()).max(min_end).max(floor)
    };
    let e = diff / size;
    if e.is_finite() { e } else { f64::MAX }
}

/// Relative disagreement between two rational evaluations `p` and `q`.
fn rel_diff(p: Complex64, q: Complex64, min_end: f64, floor: f64) -> f64 {
    let diff = (p - q).norm();
    if diff == 0.0 {
        return 0.0;
    }
    let size = p.norm().max(q.norm()).max(min_end).max(floor);
    let e = diff / size;
    if e.is_finite() { e } else { f64::MAX }
}

/// Whether `near` and `other` satisfy passivity and peak-cap certification rules.
fn values_certified(
    near: &[Complex64],
    other: &[Complex64],
    ends: [f64; 2],
    max_rel: f64,
    own: bool,
) -> bool {
    if !max_rel.is_finite() || max_rel > CERT_AGREE {
        return false;
    }
    let peak_cap = ends[0].max(ends[1]) * 10f64.powf(CERT_MAX_PEAK_DB / 20.0);
    for (&p, &q) in near.iter().zip(other) {
        if !p.is_finite() || !q.is_finite() {
            return false;
        }
        if own && (p.re <= 0.0 || q.re <= 0.0 || p.norm().max(q.norm()) > peak_cap) {
            return false;
        }
    }
    true
}

/// The interval above point `k`, the places looked at in it and the first
/// points of its two windows.
struct Interval {
    k: usize,
    at: Vec<f64>,
    windows: [usize; 2],
}

impl Interval {
    fn new(freqs: &[f64], k: usize) -> Self {
        let last = freqs.len() - WINDOW;
        let first = k.saturating_sub(WINDOW / 2).min(last);
        let second = if first < last { first + 1 } else { last - 1 };
        Self {
            k,
            at: interior_places(freqs[k], freqs[k + 1]),
            windows: [first, second],
        }
    }

    fn fit_pair(&self, freqs: &[f64], c: &Curve) -> [Bary; 2] {
        self.windows.map(|first| {
            let on = first..first + WINDOW;
            Bary::fit(&freqs[on.clone()], &c.z[on])
        })
    }

    /// Evaluates agreement, shape need, and certification status for one curve.
    fn assess(&self, freqs: &[f64], c: &Curve) -> Option<CurveAssess> {
        let ends = [c.z[self.k].norm(), c.z[self.k + 1].norm()];
        let floor = c.floor[self.k].max(c.floor[self.k + 1]);
        if !c.own && ends[0].max(ends[1]) <= floor {
            return None;
        }
        let [b_near, b_other] = self.fit_pair(freqs, c);
        let near = b_near.eval_many(&self.at);
        let other = b_other.eval_many(&self.at);
        let min_end = ends[0].min(ends[1]);
        let max_rel = highest(
            &self.at,
            near.iter()
                .zip(&other)
                .map(|(&p, &q)| rel_diff(p, q, min_end, floor)),
        );
        let cert_rel = near
            .iter()
            .zip(&other)
            .map(|(&p, &q)| cert_rel_diff(p, q, min_end, floor, c.own))
            .fold(0.0f64, f64::max);
        let unsure = (max_rel.0 / AGREE, max_rel.1);
        let shape = if unsure.0 > 1.0 {
            None
        } else {
            shape_need(&self.at, &near, ends, floor, c.own)
        };
        let certified = values_certified(&near, &other, ends, cert_rel, c.own);
        Some(CurveAssess {
            unsure,
            max_rel: (cert_rel, max_rel.1),
            shape,
            certified,
        })
    }

    /// Decides whether this interval needs an exact sparse solve across all curves.
    fn interval_need(
        &self,
        freqs: &[f64],
        curves: &[Curve],
        allow_certify: bool,
    ) -> Option<(f64, f64)> {
        let mut worst_unsure = (0.0f64, 0.0f64);
        let mut worst_shape: Option<(f64, f64)> = None;
        let mut worst_uncert = (0.0f64, 0.0f64);
        let mut all_certified = true;
        for c in curves {
            let Some(a) = self.assess(freqs, c) else {
                continue;
            };
            worst_unsure = higher(worst_unsure, a.unsure);
            if let Some(s) = a.shape {
                worst_shape = Some(worst_shape.map_or(s, |cur| higher(cur, s)));
            }
            if !a.certified {
                all_certified = false;
                worst_uncert = higher(worst_uncert, a.max_rel);
            }
        }
        choose_solve_point(
            worst_unsure,
            worst_shape,
            worst_uncert,
            all_certified,
            allow_certify,
        )
    }

    /// Emits certified rational-interpolated points inside `[freqs[k], freqs[k+1]]`
    /// if every curve is certified and at least one curve has shape need.
    fn densify_interval(&self, freqs: &[f64], curves: &[Curve]) -> Vec<(f64, Vec<Complex64>)> {
        let mut pairs: Vec<[Bary; 2]> = Vec::with_capacity(curves.len());
        let mut any_shape = false;
        for c in curves {
            let pair = self.fit_pair(freqs, c);
            let ends = [c.z[self.k].norm(), c.z[self.k + 1].norm()];
            let floor = c.floor[self.k].max(c.floor[self.k + 1]);
            if c.own || ends[0].max(ends[1]) > floor {
                let near = pair[0].eval_many(&self.at);
                let other = pair[1].eval_many(&self.at);
                let min_end = ends[0].min(ends[1]);
                let max_rel = near
                    .iter()
                    .zip(&other)
                    .map(|(&p, &q)| cert_rel_diff(p, q, min_end, floor, c.own))
                    .fold(0.0f64, f64::max);
                if !values_certified(&near, &other, ends, max_rel, c.own) {
                    return Vec::new();
                }
                if shape_need(&self.at, &near, ends, floor, c.own).is_some() {
                    any_shape = true;
                }
            }
            pairs.push(pair);
        }
        if !any_shape {
            return Vec::new();
        }
        subdivide_certified(freqs, self.k, curves, &pairs)
    }

    /// Evaluates specific `items = [(orig_idx, freq)]` inside this interval if
    /// every curve is certified on this interval and at each target frequency.
    fn eval_targets(
        &self,
        freqs: &[f64],
        curves: &[Curve],
        items: &[(usize, f64)],
    ) -> Vec<(usize, Option<Vec<Complex64>>)> {
        let Some(pairs) = self.certified_pairs(freqs, curves) else {
            return items.iter().map(|&(ti, _)| (ti, None)).collect();
        };
        let min_ends: Vec<f64> = curves
            .iter()
            .map(|c| c.z[self.k].norm().min(c.z[self.k + 1].norm()))
            .collect();
        let floors: Vec<f64> = curves
            .iter()
            .map(|c| c.floor[self.k].max(c.floor[self.k + 1]))
            .collect();
        let own: Vec<bool> = curves.iter().map(|c| c.own).collect();
        items
            .iter()
            .map(|&(ti, fq)| {
                (
                    ti,
                    eval_certified_point(fq, (&min_ends, &floors, &own), &pairs),
                )
            })
            .collect()
    }

    /// Fits `(near, other)` pairs for all curves and returns `Some(pairs)` only
    /// when every curve is certified across this interval's interior places.
    fn certified_pairs(&self, freqs: &[f64], curves: &[Curve]) -> Option<Vec<[Bary; 2]>> {
        let mut pairs = Vec::with_capacity(curves.len());
        for c in curves {
            let pair = self.fit_pair(freqs, c);
            let ends = [c.z[self.k].norm(), c.z[self.k + 1].norm()];
            let floor = c.floor[self.k].max(c.floor[self.k + 1]);
            if c.own || ends[0].max(ends[1]) > floor {
                let near = pair[0].eval_many(&self.at);
                let other = pair[1].eval_many(&self.at);
                let min_end = ends[0].min(ends[1]);
                let max_rel = near
                    .iter()
                    .zip(&other)
                    .map(|(&p, &q)| cert_rel_diff(p, q, min_end, floor, c.own))
                    .fold(0.0f64, f64::max);
                if !values_certified(&near, &other, ends, max_rel, c.own) {
                    return None;
                }
            }
            pairs.push(pair);
        }
        Some(pairs)
    }
}

/// Evaluates all curves at `f_new` from fitted `(near, other)` pairs, returning
/// `None` if any curve violates [`CERT_AGREE`] or passivity at `f_new`.
fn eval_certified_point(
    f_new: f64,
    (min_ends, floors, own): (&[f64], &[f64], &[bool]),
    pairs: &[[Bary; 2]],
) -> Option<Vec<Complex64>> {
    let mut vals = Vec::with_capacity(pairs.len());
    for (ci, [b_near, b_other]) in pairs.iter().enumerate() {
        let p = b_near.eval(f_new);
        let q = b_other.eval(f_new);
        if !p.is_finite() || !q.is_finite() {
            return None;
        }
        if cert_rel_diff(p, q, min_ends[ci], floors[ci], own[ci]) > CERT_AGREE {
            return None;
        }
        let avg = (p + q) * 0.5;
        if own[ci] && avg.re <= 0.0 {
            return None;
        }
        vals.push(avg);
    }
    Some(vals)
}

/// Returns whichever `(urgency, freq)` pair has the larger urgency.
fn higher(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    if b.0 > a.0 { b } else { a }
}

/// Picks the exact-solve frequency for an interval from aggregated curve status.
fn choose_solve_point(
    worst_unsure: (f64, f64),
    worst_shape: Option<(f64, f64)>,
    worst_uncert: (f64, f64),
    all_certified: bool,
    allow_certify: bool,
) -> Option<(f64, f64)> {
    if worst_unsure.0 > 1.0 {
        return Some(worst_unsure);
    }
    let shape = worst_shape?;
    if allow_certify && all_certified {
        return None;
    }
    if allow_certify && worst_uncert.0 > CERT_AGREE {
        let u = (worst_uncert.0 / CERT_AGREE, worst_uncert.1);
        return Some(higher(shape, u));
    }
    Some(shape)
}

/// Picks the highest-urgency `shape_need` frequency inside sub-interval `[f0, f1]`.
fn subinterval_shape_point(
    (f0, f1): (f64, f64),
    (z0, z1): (&[Complex64], &[Complex64]),
    (floors, own): (&[f64], &[bool]),
    pairs: &[[Bary; 2]],
) -> Option<f64> {
    let at = interior_places(f0, f1);
    let mut best: Option<(f64, f64)> = None;
    for (ci, [b_near, _]) in pairs.iter().enumerate() {
        let ends = [z0[ci].norm(), z1[ci].norm()];
        if !own[ci] && ends[0].max(ends[1]) <= floors[ci] {
            continue;
        }
        let near = b_near.eval_many(&at);
        if let Some(s) = shape_need(&at, &near, ends, floors[ci], own[ci]) {
            best = Some(best.map_or(s, |cur| higher(cur, s)));
        }
    }
    best.map(|(_, f)| f)
}

/// Recursively densifies one certified exact interval using its fitted rational
/// interpolants without any sparse solves.
fn subdivide_certified(
    freqs: &[f64],
    k: usize,
    curves: &[Curve],
    pairs: &[[Bary; 2]],
) -> Vec<(f64, Vec<Complex64>)> {
    let floors: Vec<f64> = curves
        .iter()
        .map(|c| c.floor[k].max(c.floor[k + 1]))
        .collect();
    let own: Vec<bool> = curves.iter().map(|c| c.own).collect();
    let mut pts: Vec<(f64, Vec<Complex64>)> = vec![
        (freqs[k], curves.iter().map(|c| c.z[k]).collect()),
        (freqs[k + 1], curves.iter().map(|c| c.z[k + 1]).collect()),
    ];
    for _ in 0..ROUNDS {
        let added = densify_round(&pts, (&floors, &own), pairs);
        if added.is_empty() {
            break;
        }
        pts.extend(added);
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    pts.drain(1..pts.len() - 1).collect()
}

fn densify_round(
    pts: &[(f64, Vec<Complex64>)],
    (floors, own): (&[f64], &[bool]),
    pairs: &[[Bary; 2]],
) -> Vec<(f64, Vec<Complex64>)> {
    let mut added = Vec::new();
    for m in 0..pts.len() - 1 {
        if pts.len() + added.len() - 2 >= MAX_DENSIFY_PER_INTERVAL {
            break;
        }
        let (f0, f1) = (pts[m].0, pts[m + 1].0);
        if f1 <= f0 * (1.0 + NARROWEST) {
            continue;
        }
        let Some(f_new) =
            subinterval_shape_point((f0, f1), (&pts[m].1, &pts[m + 1].1), (floors, own), pairs)
        else {
            continue;
        };
        let min_ends: Vec<f64> = pts[m]
            .1
            .iter()
            .zip(&pts[m + 1].1)
            .map(|(a, b)| a.norm().min(b.norm()))
            .collect();
        if let Some(vals) = eval_certified_point(f_new, (&min_ends, floors, own), pairs) {
            added.push((f_new, vals));
        }
    }
    added
}

/// Interior evaluation frequencies between `f0` and `f1`, log-spaced.
fn interior_places(f0: f64, f1: f64) -> Vec<f64> {
    let step = f1 / f0;
    (1..=PLACES).map(|i| f0 * step.powf(part(i))).collect()
}

/// How much `near` bends off the straight line or peaks above `ends`.
fn shape_need(
    at: &[f64],
    near: &[Complex64],
    ends: [f64; 2],
    floor: f64,
    own: bool,
) -> Option<(f64, f64)> {
    let db = |a: f64, b: f64| 20.0 * (a / b).log10();
    let bent = near.iter().zip(1..).map(|(p, i)| {
        if !own && p.norm() <= floor {
            return 0.0;
        }
        let line = ends[0] * (ends[1] / ends[0]).powf(part(i));
        let off = db(p.norm(), line) / DRAWN_DB;
        if own { off.abs() } else { off }
    });
    let above = near.iter().map(|p| {
        let over = db(p.norm(), ends[0].max(ends[1])) / PEAK_DB;
        if own { over } else { 0.0 }
    });
    let (bent, above) = (highest(at, bent), highest(at, above));
    let worst = if above.0 > bent.0 { above } else { bent };
    (worst.0 > 1.0).then_some(worst)
}

/// The highest of `values` at `at`, and its frequency.
fn highest(at: &[f64], values: impl Iterator<Item = f64>) -> (f64, f64) {
    values
        .zip(at.iter().copied())
        .fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
}

/// How far place `i` is through its interval, in `log f`.
fn part(i: usize) -> f64 {
    i as f64 / (PLACES + 1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane's capacitance and inductance with modes `(f0, Q, R)`.
    fn plane(f: f64, modes: &[(f64, f64, f64)]) -> Complex64 {
        let w = std::f64::consts::TAU * f;
        let base = Complex64::new(1e-3, w * 0.2e-9 - 1.0 / (w * 1e-9));
        modes.iter().fold(base, |z, &(f0, q, r)| {
            z + r / Complex64::new(1.0, q * (f / f0 - f0 / f))
        })
    }

    fn sweep(points: usize) -> Vec<f64> {
        let step = 2e6f64.powf(1.0 / (points - 1) as f64);
        (0..points).map(|k| 1e3 * step.powi(k as i32)).collect()
    }

    /// `f` resolved on `freqs`: the points and the curve there.
    fn resolved(f: &dyn Fn(f64) -> Complex64, own: bool) -> (Vec<f64>, Vec<f64>) {
        let mut freqs = sweep(210);
        let mut fresh = vec![true; freqs.len()];
        for round in 0.. {
            let z: Vec<Complex64> = freqs.iter().map(|&x| f(x)).collect();
            let floor = vec![0.0; z.len()];
            let more: Vec<f64> = wanted((&freqs, &fresh), &[Curve { z, floor, own }], 1)
                .into_iter()
                .map(|(_, f)| f)
                .collect();
            if more.is_empty() {
                break;
            }
            assert!(round < ROUNDS, "{more:?}");
            freqs.extend(&more);
            freqs.sort_by(f64::total_cmp);
            fresh = freqs.iter().map(|x| more.contains(x)).collect();
        }
        let z = freqs.iter().map(|&x| f(x).norm()).collect();
        (freqs, z)
    }

    #[test]
    fn peaks_between_the_points_are_found_at_their_height() {
        let modes = [
            (6.1e8, 60.0, 40.0),
            (1.05e9, 25.0, 3.0),
            (1.62e9, 90.0, 80.0),
        ];
        let f = |x: f64| plane(x, &modes);
        let (freqs, z) = resolved(&f, true);
        assert!(freqs.len() < 260, "{}", freqs.len());
        for (f0, q, _) in modes {
            let near = |x: f64| (x / f0 - 1.0).abs() < 1.0 / q;
            let truth = (0..4000)
                .map(|i| f0 * (1.0 + (f64::from(i) / 2000.0 - 1.0) / q))
                .map(|x| f(x).norm())
                .fold(0.0, f64::max);
            let of = freqs.iter().zip(&z).filter(|(x, _)| near(**x));
            let found = of.map(|(_, z)| *z).fold(0.0, f64::max);
            assert!((found / truth - 1.0).abs() < 0.01, "{f0:e} {found} {truth}");
        }
    }

    #[test]
    fn certified_densify_cuts_solves_while_holding_under_0_01_db() {
        let modes = [
            (6.1e8, 60.0, 40.0),
            (1.05e9, 25.0, 3.0),
            (1.62e9, 90.0, 80.0),
        ];
        let f = |x: f64| plane(x, &modes);
        let (ref_freqs, _) = resolved(&f, true);
        let mut exact_freqs = sweep(210);
        let mut fresh = vec![true; exact_freqs.len()];
        for _ in 0..ROUNDS {
            let z: Vec<Complex64> = exact_freqs.iter().map(|&x| f(x)).collect();
            let floor = vec![0.0; z.len()];
            let more: Vec<f64> = wanted_for_solve(
                (&exact_freqs, &fresh),
                &[Curve {
                    z,
                    floor,
                    own: true,
                }],
                1,
            )
            .into_iter()
            .map(|(_, f)| f)
            .collect();
            if more.is_empty() {
                break;
            }
            exact_freqs.extend(&more);
            exact_freqs.sort_by(f64::total_cmp);
            fresh = exact_freqs.iter().map(|x| more.contains(x)).collect();
        }
        assert!(
            exact_freqs.len() < ref_freqs.len(),
            "expected fewer exact solves: {} vs {}",
            exact_freqs.len(),
            ref_freqs.len()
        );
        let z_exact: Vec<Complex64> = exact_freqs.iter().map(|&x| f(x)).collect();
        let dense = densify(
            &exact_freqs,
            &[Curve {
                z: z_exact.clone(),
                floor: vec![0.0; z_exact.len()],
                own: true,
            }],
            2000,
            1,
        );
        assert!(!dense.is_empty(), "expected certified densified points");
        for (fx, vals) in &dense {
            let truth = f(*fx);
            let db_err = 20.0 * (vals[0].norm() / truth.norm()).log10().abs();
            assert!(
                db_err < 0.01,
                "at {fx:e} Hz: db_err={db_err:.6} dB ({} vs {truth})",
                vals[0]
            );
        }
        // Check peak heights on merged grid
        let mut all: Vec<(f64, f64)> = exact_freqs
            .iter()
            .zip(&z_exact)
            .map(|(&fx, z)| (fx, z.norm()))
            .chain(dense.iter().map(|(fx, v)| (*fx, v[0].norm())))
            .collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (f0, q, _) in modes {
            let near = |x: f64| (x / f0 - 1.0).abs() < 1.0 / q;
            let truth = (0..4000)
                .map(|i| f0 * (1.0 + (f64::from(i) / 2000.0 - 1.0) / q))
                .map(|x| f(x).norm())
                .fold(0.0, f64::max);
            let found = all
                .iter()
                .filter(|(x, _)| near(*x))
                .map(|(_, z)| *z)
                .fold(0.0, f64::max);
            assert!((found / truth - 1.0).abs() < 0.01, "{f0:e} {found} {truth}");
        }
    }

    #[test]
    fn a_curve_without_resonances_keeps_its_points() {
        let plain = |x: f64| Complex64::new(1e-3, -1.0 / (std::f64::consts::TAU * x * 1e-9));
        assert_eq!(resolved(&plain, true).0.len(), 210);
        let flat = resolved(&|_| Complex64::new(2.0, 0.0), true);
        assert_eq!(flat.0.len(), 210);
        let zero = resolved(&|_| Complex64::new(0.0, 0.0), false);
        assert_eq!(zero.0.len(), 210);
    }

    #[test]
    fn a_dip_is_resolved_for_a_port_and_not_for_a_transfer() {
        let dip = |x: f64| {
            let w = std::f64::consts::TAU * x;
            Complex64::new(1e-3, w * 0.5e-9 - 1.0 / (w * 1e-6))
        };
        let (own, transfer) = (resolved(&dip, true), resolved(&dip, false));
        assert!(own.0.len() > transfer.0.len());
        assert!(transfer.0.len() < 215, "{}", transfer.0.len());
        let lowest = own.1.iter().copied().fold(f64::MAX, f64::min);
        assert!(lowest < 1.1e-3, "{lowest}");
    }

    #[test]
    fn a_short_sweep_is_left_as_it_is() {
        let z = vec![Complex64::new(1.0, 0.0); 3];
        let floor = vec![0.0; 3];
        let c = [Curve {
            z,
            floor,
            own: true,
        }];
        assert!(wanted((&[1e6, 2e6, 3e6], &[true; 3]), &c, 1).is_empty());
    }

    #[test]
    fn decoupled_transfer_noise_below_floor_does_not_subdivide() {
        let freqs = sweep(160);
        // Deterministic pseudo-random 1e-12 ohm numerical noise on a decoupled transfer entry
        let z: Vec<Complex64> = freqs
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let re = ((i * 2654435761 % 997) as f64 / 997.0 - 0.5) * 1e-11;
                let im = ((i * 1597334677 % 991) as f64 / 991.0 - 0.5) * 1e-11;
                Complex64::new(re, im)
            })
            .collect();
        let floor = vec![TRANSFER_FLOOR; freqs.len()];
        let fresh = vec![true; freqs.len()];
        let c = [Curve {
            z,
            floor,
            own: false,
        }];
        assert!(
            wanted((&freqs, &fresh), &c, 1).is_empty(),
            "numerical noise below TRANSFER_FLOOR must not trigger subdivision"
        );
    }
}
