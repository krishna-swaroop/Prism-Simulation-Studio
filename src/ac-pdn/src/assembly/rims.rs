//! The field outside the board where the planes of a gap end together.
//!
//! Current along an outline drives flux out of the gap, round the planes and
//! back in elsewhere. The voltage along the edge is that flux, `V' = jω q`
//! per length, and its field outside costs `½ (1/jωμ₀) ∮∮ V'(s) V'(s') K`.
//!
//! `K`: flux from a point in the plane of a thin plate runs along the plate,
//! which therefore does not disturb it, so far from the edge's own size `K`
//! is that of open space, `1 / 4πR`. Near by it is `1 / 4π√(R² + ρ²)`, with `ρ`
//! from the closed form of two long parallel plates `h` apart, thickness `t`
//! (Palmer 1927, Yang et al. 1998): their width grows by
//! `(h/π) [1 + ln(2πW/h) + ln(1 + 2t/h + 2√(t/h + t²/h²))]`, which is
//! `(h/π) ln(W/ρ)`. Two gaps of one stack see each other at the mean log
//! distance of their openings on the same scale, so that a plane without
//! current between them changes nothing.
//!
//! The copper's own voltage along the edge is not flux: `V'` counts with the
//! magnetic share `jωμ₀h / Z_ser` of its gap.

use crate::assembly::edges::ends_together;
use crate::assembly::{Core, Gap, MlConstraint, MlPost, Regions, local_basis};
use crate::kernel::curve::{Pt, dist, dot, sub};
use crate::kernel::poly::{basis_at, gauss01};
use crate::kernel::shape::Conductor;
use crate::terms::{Term, TermBuilder};
use faer::Mat;
use sim_numerics::Complex64;
use sim_numerics::sparse::{SparseError, SymPattern};
use std::collections::BTreeMap;
use std::f64::consts::{E, PI};
use std::sync::Arc;

/// A step spans this share of its distance to the nearest port barrel, where the
/// field's detail comes from, but no less than a quarter of the gap and no
/// more than a twentieth of a wave at 2.5 GHz.
const REACH: f64 = 0.5;
const SHORTEST: f64 = 0.25;
const LONGEST: f64 = 3e-3;

/// A straight step along an outline with its voltage difference.
struct Step {
    gap: usize,
    a: Pt,
    b: Pt,
    drop: Vec<(u32, f64)>,
}

/// The outlines of a model.
pub struct Rims {
    steps: Vec<Step>,
    /// Depth of each gap's middle and its height.
    depth: Vec<(f64, f64, f64)>,
}

impl Rims {
    /// Every element edge on an outline.
    #[must_use]
    pub fn new(
        core: &Core,
        c: &MlConstraint,
        (regions, gaps, cs): (&Regions, &[Gap], &[Conductor]),
        posts: &[MlPost],
    ) -> Self {
        let mut steps = Vec::new();
        for (piece, curve) in ends_together(core, (regions, gaps, cs)) {
            let gp = &core.pieces[piece];
            let rows = local_basis(c, gp);
            let aff = &core.mesh.affine[gp.elem as usize];
            let value = |p: Pt| {
                let r = aff.to_ref(p);
                basis_at(r[0], r[1])
            };
            for (t0, t1) in [(0.0, 0.5), (0.5, 1.0)] {
                let (a, b) = (curve.at(t0), curve.at(t1));
                if dist(a, b) <= 0.0 {
                    continue;
                }
                let (va, vb) = (value(a), value(b));
                let drop = rows
                    .iter()
                    .map(|(f, w)| {
                        let one = |i: usize| (w[i] - w[6 + i]) * (vb[i] - va[i]);
                        (*f, (0..6).map(one).sum())
                    })
                    .collect();
                steps.push(Step {
                    gap: gp.gap as usize,
                    a,
                    b,
                    drop,
                });
            }
        }
        let steps = merge(steps, gaps, posts);
        // planes from the top: a gap's depth is the way down to its upper one
        let n = cs.len();
        let mut top = vec![0.0f64; n];
        for k in 1..n {
            for g in gaps.iter().filter(|g| g.lower == k) {
                let t = g.stack.thickness[1].unwrap_or(crate::policy::COPPER_THICKNESS);
                top[k] = top[k].max(top[g.upper] + g.stack.h + t);
            }
        }
        let depth = gaps
            .iter()
            .map(|g| {
                let t = g.stack.thickness[0].unwrap_or(crate::policy::COPPER_THICKNESS);
                (top[g.upper], g.stack.h, t)
            })
            .collect();
        Self { steps, depth }
    }

    /// Pattern entries of the terms, as [`crate::assembly::transfer::entries`].
    #[must_use]
    pub fn entries(&self) -> Vec<Vec<(usize, Complex64)>> {
        let mut all: Vec<u32> = self
            .steps
            .iter()
            .flat_map(|s| s.drop.iter().map(|d| d.0))
            .collect();
        all.sort_unstable();
        all.dedup();
        if all.is_empty() {
            return Vec::new();
        }
        let one = |f: u32| (f as usize, Complex64::new(1.0, 0.0));
        vec![all.into_iter().map(one).collect()]
    }

    /// `ρ` between two gaps.
    fn near(&self, i: usize, j: usize) -> f64 {
        let ((zi, a, t), (zj, b, _)) = (self.depth[i], self.depth[j]);
        let scale = 1.0 / (2.0 * PI * E);
        if i == j {
            let x = t / a;
            return scale * a / (1.0 + 2.0 * x + 2.0 * (x + x * x).sqrt());
        }
        // the mean of ln|z − z'| over two openings, against one's own ln h − 3/2
        let f = |x: f64| {
            if x == 0.0 {
                0.0
            } else {
                0.5 * x * x * (x.abs().ln() - 1.5)
            }
        };
        let (z0, z1) = (zi - zj, zi + a - zj);
        let mean = (f(z1) - f(z0) - f(z1 - b) + f(z0 - b)) / (a * b);
        scale * (mean + 1.5).exp()
    }

    /// The terms on `pattern`, one per pair of gaps.
    ///
    /// # Errors
    /// An entry outside the pattern.
    pub fn terms(
        &self,
        pattern: &Arc<SymPattern>,
        threads: usize,
    ) -> Result<Vec<((usize, usize), Term)>, SparseError> {
        let mut by_gap: BTreeMap<usize, Vec<&Step>> = BTreeMap::new();
        for s in &self.steps {
            by_gap.entry(s.gap).or_default().push(s);
        }
        let mut out = Vec::new();
        for (&i, si) in &by_gap {
            for (&j, sj) in by_gap.range(i..) {
                let rho = self.near(i, j);
                let rows: Vec<Vec<f64>> = crate::kernel::cut::par_map(si.len(), threads, &|m| {
                    sj.iter().map(|s| pair(si[m], s, rho)).collect()
                });
                let k = Mat::from_fn(si.len(), sj.len(), |m, n| {
                    if i == j {
                        0.5 * (rows[m][n] + rows[n][m])
                    } else {
                        rows[m][n]
                    }
                });
                let (fi, di) = drops(si);
                let (fj, dj) = drops(sj);
                let v = di.transpose() * (&k * &dj);
                let mut t = TermBuilder::new(Arc::clone(pattern));
                for (m, &fa) in fi.iter().enumerate() {
                    for (n, &fb) in fj.iter().enumerate() {
                        if i == j && fa > fb {
                            continue;
                        }
                        let x = if i != j && fa == fb { 2.0 } else { 1.0 };
                        t.add(fa as usize, fb as usize, x * v[(m, n)])?;
                    }
                }
                out.push(((i, j), t.finish()));
            }
        }
        Ok(out)
    }
}

/// Joins steps that follow each other to the length their place needs.
fn merge(mut steps: Vec<Step>, gaps: &[Gap], posts: &[MlPost]) -> Vec<Step> {
    // points of one corner differ in the last digits
    let key = |g: usize, p: Pt| {
        let r = |x: f64| (x * 1e8).round() as i64;
        (g, r(p[0]), r(p[1]))
    };
    let mut from: BTreeMap<(usize, i64, i64), Vec<usize>> = BTreeMap::new();
    let mut into: BTreeMap<(usize, i64, i64), usize> = BTreeMap::new();
    for (i, s) in steps.iter().enumerate() {
        from.entry(key(s.gap, s.a)).or_default().push(i);
        *into.entry(key(s.gap, s.b)).or_default() += 1;
    }
    let mut used = vec![false; steps.len()];
    // open runs from their start, then the closed ones from anywhere
    let mut order: Vec<usize> = (0..steps.len()).collect();
    order.sort_by_key(|&i| into.contains_key(&key(steps[i].gap, steps[i].a)));
    let mut out = Vec::new();
    for first in order {
        let mut next = Some(first).filter(|&i| !used[i]);
        let mut now: Option<Step> = None;
        while let Some(i) = next {
            used[i] = true;
            let s = &mut steps[i];
            let (end, gap) = (s.b, s.gap);
            let drop = std::mem::take(&mut s.drop);
            let joined = match now.take() {
                Some(mut n) => {
                    n.b = end;
                    n.drop.extend(drop);
                    n
                }
                None => Step {
                    gap,
                    a: s.a,
                    b: end,
                    drop,
                },
            };
            let near = posts
                .iter()
                .map(|p| dist(p.centre, end))
                .fold(f64::INFINITY, f64::min);
            let want = (REACH * near).clamp(SHORTEST * gaps[gap].stack.h, LONGEST);
            next = from
                .get(&key(gap, end))
                .and_then(|v| v.iter().copied().find(|&j| !used[j]));
            let turns = next.is_some_and(|j| {
                let (d, e) = (sub(joined.b, joined.a), sub(steps[j].b, steps[j].a));
                dot(d, e) < 0.9 * d[0].hypot(d[1]) * e[0].hypot(e[1])
            });
            if next.is_none() || turns || dist(joined.a, joined.b) >= want {
                out.push(joined);
            } else {
                now = Some(joined);
            }
        }
    }
    for s in &mut out {
        // what lies between the ends cancels
        let mut sum: BTreeMap<u32, f64> = BTreeMap::new();
        for (f, v) in s.drop.drain(..) {
            *sum.entry(f).or_default() += v;
        }
        s.drop = sum.into_iter().filter(|(_, v)| v.abs() > 1e-9).collect();
    }
    out.retain(|s| dist(s.a, s.b) > 0.0);
    out
}

/// The unknowns of some steps, and each step's voltage difference by them.
fn drops(steps: &[&Step]) -> (Vec<u32>, Mat<f64>) {
    let mut names: Vec<u32> = steps
        .iter()
        .flat_map(|s| s.drop.iter().map(|d| d.0))
        .collect();
    names.sort_unstable();
    names.dedup();
    let mut m = Mat::zeros(steps.len(), names.len());
    for (i, s) in steps.iter().enumerate() {
        for (f, v) in &s.drop {
            if let Ok(j) = names.binary_search(f) {
                m[(i, j)] += v;
            }
        }
    }
    (names, m)
}

/// Mean of `1 / 4π√(R² + ρ²)` between two steps.
fn pair(p: &Step, q: &Step, rho: f64) -> f64 {
    let (lp, lq) = (dist(p.a, p.b), dist(q.a, q.b));
    let mid = |s: &Step| [0.5 * (s.a[0] + s.b[0]), 0.5 * (s.a[1] + s.b[1])];
    let far = dist(mid(p), mid(q));
    if far > 6.0 * (lp + lq) {
        return 1.0 / (4.0 * PI * far.hypot(rho));
    }
    let d = sub(q.b, q.a);
    let u = [d[0] / lq, d[1] / lq];
    // along `q` exactly; along `p` by points crowded to its ends
    let (x, w) = gauss01(8);
    let mut s = 0.0;
    for (&x, &w) in x.iter().zip(&w) {
        for t in [0.5 * x * x, 1.0 - 0.5 * x * x] {
            let r = sub(
                [
                    p.a[0] + t * (p.b[0] - p.a[0]),
                    p.a[1] + t * (p.b[1] - p.a[1]),
                ],
                q.a,
            );
            let along = dot(r, u);
            let away = (r[0] * u[1] - r[1] * u[0]).hypot(rho);
            s += w * x * ((along / away).asinh() - ((along - lq) / away).asinh());
        }
    }
    s / (4.0 * PI * lq)
}

#[cfg(test)]
mod tests {
    use super::{Rims, Step, pair};

    fn step(a: [f64; 2], b: [f64; 2]) -> Step {
        Step {
            gap: 0,
            a,
            b,
            drop: Vec::new(),
        }
    }

    #[test]
    fn long_plates_are_as_wide_as_the_closed_form() {
        // two edges W apart, flux out of one and into the other
        let (h, w, long) = (1.0, 10.0, 4000.0);
        let r = Rims {
            steps: Vec::new(),
            depth: vec![(0.0, h, 0.0)],
        };
        let rho = r.near(0, 0);
        let one = step([0.0, -long], [0.0, long]);
        let mid = step([0.0, -1.0], [0.0, 1.0]);
        let other = step([w, -long], [w, long]);
        // potential per flux per length, twice for the two edges
        let grows = 2.0 * 2.0 * long * (pair(&mid, &one, rho) - pair(&mid, &other, rho)) * h;
        let pi = std::f64::consts::PI;
        let closed = h / pi * (1.0 + (2.0 * pi * w / h).ln());
        assert!((grows / closed - 1.0).abs() < 1e-3, "{grows} {closed}");
    }

    #[test]
    fn a_plane_without_current_changes_nothing() {
        // gaps a and b on both sides of a thin plane, flux by height
        let (a, b) = (0.3, 0.7);
        let r = Rims {
            steps: Vec::new(),
            depth: vec![(0.0, a, 0.0), (a, b, 0.0), (0.0, a + b, 0.0)],
        };
        let ln = |i, j| r.near(i, j).ln();
        let split = a * a * ln(0, 0) + 2.0 * a * b * ln(0, 1) + b * b * ln(1, 1);
        assert!((split - ln(2, 2)).abs() < 1e-9, "{split} {}", ln(2, 2));
    }
}
