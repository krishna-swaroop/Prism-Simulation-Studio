//! Partial inductance between vertical axisymmetric elements: via barrels
//! (annuli or thin tubes) and vertical filaments.
//!
//! Two parallel filaments with axial spans `[a0, a1]`, `[b0, b1]` at
//! transverse distance `d` have (Grover)
//!
//! ```text
//! M = mu0/(4 pi) sum_i c_i G(s_i, d),  G(s, d) = s asinh(s/d) - sqrt(s^2 + d^2)
//! ```
//!
//! with `s_i = b1-a0, b1-a1, b0-a0, b0-a1` and `c_i = +1, -1, -1, +1`. A barrel
//! pair averages `G` over the two cross-sections. Two routes:
//!
//! - **Coaxial** (same axis): average over the relative angle first. With
//!   `G = H(s, d) - |s| ln d` for `s != 0`, `H = |s| ln(|s| + sqrt(s^2 + d^2)) -
//!   sqrt(s^2 + d^2)`, and `G(0, d) = -d`, the ring averages of `ln d`
//!   (`ln max(r1, r2)`) and of `d` (`(2/pi)(r1 + r2) E(4 r1 r2 / (r1 + r2)^2)`)
//!   are exact; `H` is smooth and its angular mean is taken by graded Gauss
//!   panels (see [`mean_over_half_turn`]). The radial double integral is split
//!   at `r1 = r2` and at the other element's radii, with endpoint-flattening
//!   panels.
//! - **Disjoint** (axes `D` apart, `D > r_out_a + r_out_b`): the ring mean of a
//!   smooth function in the plane is `sum_k (r/2)^(2k) / (k!)^2 Lap^k F`
//!   (Pizzetti), so over two annuli
//!   `<G> = G(s, D) + sum_{n>=1} C_n Lap^n G(s, D)`,
//!   `C_n = sum_{j+k=n} E[r_a^(2j)] E[r_b^(2k)] / (4^n (j!)^2 (k!)^2)`.
//!   In the plane `Lap G = -1/rho` with `rho = sqrt(s^2 + D^2)`, and `1/rho` is
//!   harmonic in three dimensions, so `Lap^n G = (-1)^n d^(2n-2)/ds^(2n-2)
//!   (1/rho) ... = (-1)^n (2n-2)! P_(2n-2)(s/rho) / rho^(2n-1)`. This is exact
//!   along the axis; only the transverse series is truncated. With `|P| <= 1`,
//!   `rho >= D` and `E[r^(2j)] <= r_out^(2j)`, term `n` is at most
//!   `D kappa_n x^n`, `x = ((r_out_a + r_out_b)/D)^2`,
//!   `kappa_n = (2n-2)! / (4^n (n!)^2) ~ n^(-5/2) / (4 sqrt(pi))`, which gives
//!   the truncation bound used below.

use std::f64::consts::PI;

use super::KernelError;
use super::geometry::Cylinder;
use super::quadrature::{ellipe, ln_factorials, mean_over_half_turn, smooth_panel};

/// Most terms of the transverse series (touching barrels converge only
/// algebraically; their bound is reported, not met).
pub(crate) const SERIES_MAX_TERMS: usize = 1000;

/// Relative error stated for the coaxial route: the angular rule is below
/// 1e-15 by its panel construction; the radial panels are verified against
/// the adaptive-quadrature fixtures (largest error 3e-14 relative, see
/// `tests/barrel.rs`). Stated with margin.
pub(crate) const COAXIAL_BOUND: f64 = 1e-12;

const EPS: f64 = f64::EPSILON;

/// Unnormalised value `sum c <G>` (multiply by `mu0 / (4 pi)`) and bound.
pub(crate) struct Near {
    pub value: f64,
    pub bound: f64,
    pub coaxial: bool,
}

/// `(|s|, c)` pairs of the four-corner axial sum, merged on `|s|` (`G` is
/// even in `s`).
fn spans(a: &Cylinder, b: &Cylinder) -> Vec<(f64, f64)> {
    let raw = [
        (b.z[1] - a.z[0], 1.0),
        (b.z[1] - a.z[1], -1.0),
        (b.z[0] - a.z[0], -1.0),
        (b.z[0] - a.z[1], 1.0),
    ];
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(4);
    for (s, c) in raw {
        let s = s.abs();
        match out.iter_mut().find(|t| t.0 == s) {
            Some(t) => t.1 += c,
            None => out.push((s, c)),
        }
    }
    out.retain(|t| t.1 != 0.0);
    out
}

/// Pair of vertical axisymmetric elements.
///
/// # Errors
/// [`KernelError::Unsupported`] when the cross-sections overlap without
/// sharing an axis.
pub(crate) fn cylinder_pair(a: &Cylinder, b: &Cylinder) -> Result<Near, KernelError> {
    let d = (b.centre[0] - a.centre[0]).hypot(b.centre[1] - a.centre[1]);
    let sigma = a.r_outer + b.r_outer;
    // Treating centres `d` apart as coaxial changes the result by O((d/r)^2).
    if d <= 1e-9 * sigma {
        let value = coaxial(a, b);
        return Ok(Near {
            value,
            bound: COAXIAL_BOUND,
            coaxial: true,
        });
    }
    if d < sigma {
        return Err(KernelError::Unsupported(
            "barrel cross-sections overlap off-axis",
        ));
    }
    Ok(ring_series(a, b, d))
}

fn h(s: f64, d: f64) -> f64 {
    let rho = s.hypot(d);
    s * (s + rho).ln() - rho
}

/// `acosh(1 + t)` without cancellation.
fn acosh1p(t: f64) -> f64 {
    (t + (t * (t + 2.0)).sqrt()).ln_1p()
}

/// Angular mean of `sum c G(s, d) + L ln d` (`L = sum c |s|`) for coaxial
/// rings of radii `r1`, `r2`: the smooth part; the logarithm is added exactly
/// by [`mean_ln_max`].
fn ring_pair_mean(terms: &[(f64, f64)], r1: f64, r2: f64) -> f64 {
    let d_coef: f64 = terms.iter().filter(|t| t.0 == 0.0).map(|t| t.1).sum();
    let smooth: Vec<(f64, f64)> = terms.iter().copied().filter(|t| t.0 > 0.0).collect();
    let sum_h = |d: f64| smooth.iter().map(|&(s, c)| c * h(s, d)).sum::<f64>();
    if r1 * r2 == 0.0 {
        let d = r1.max(r2);
        return sum_h(d) - d_coef * d;
    }
    let gap2 = (r1 - r2) * (r1 - r2);
    let mean_h = if smooth.is_empty() {
        0.0
    } else {
        let s_min = smooth.iter().map(|t| t.0).fold(f64::INFINITY, f64::min);
        let alpha = acosh1p((gap2 + s_min * s_min) / (2.0 * r1 * r2));
        mean_over_half_turn(alpha, |phi| {
            let sh = (0.5 * phi).sin();
            sum_h((gap2 + 4.0 * r1 * r2 * sh * sh).sqrt())
        })
    };
    let sum = r1 + r2;
    mean_h - d_coef * 2.0 / PI * sum * ellipe(4.0 * r1 * r2 / (sum * sum))
}

/// Cumulative distribution of the radius, `F(t) = alpha + beta t^2` on the
/// piece containing `t` (area-uniform annulus; a step for a shell).
fn radius_cdf(c: &Cylinder, t: f64) -> (f64, f64) {
    if t >= c.r_outer {
        (1.0, 0.0)
    } else if t <= c.r_inner {
        (0.0, 0.0)
    } else {
        let a = c.r_outer * c.r_outer - c.r_inner * c.r_inner;
        (-c.r_inner * c.r_inner / a, 1.0 / a)
    }
}

/// `E[ln max(r1, r2)]` over two independent radii, exactly:
/// `ln T - int_0^T F1(t) F2(t) / t dt` (integration by parts, `T` the larger
/// outer radius), with `F1 F2 = a + b t^2 + c t^4` piecewise.
fn mean_ln_max(a: &Cylinder, b: &Cylinder) -> f64 {
    let mut cuts = vec![0.0, a.r_inner, a.r_outer, b.r_inner, b.r_outer];
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let top = a.r_outer.max(b.r_outer);
    let mut integral = 0.0;
    for w in cuts.windows(2) {
        let (t0, t1) = (w[0], w[1]);
        let mid = 0.5 * (t0 + t1);
        let ((a1, b1), (a2, b2)) = (radius_cdf(a, mid), radius_cdf(b, mid));
        let (c0, c2, c4) = (a1 * a2, a1 * b2 + a2 * b1, b1 * b2);
        let log_part = if c0 == 0.0 { 0.0 } else { c0 * (t1 / t0).ln() };
        integral +=
            log_part + 0.5 * c2 * (t1 * t1 - t0 * t0) + 0.25 * c4 * (t1.powi(4) - t0.powi(4));
    }
    top.ln() - integral
}

/// Radial nodes `(r, w)` of the area-uniform measure on `[r_inner, r_outer]`
/// (weights sum to one), panels split at `breaks` inside the range. A shell
/// is one node.
fn radial_nodes(c: &Cylinder, breaks: &[f64]) -> Vec<(f64, f64)> {
    if c.is_shell() {
        return vec![(c.r_outer, 1.0)];
    }
    let mut cuts = vec![c.r_inner];
    let mut inner: Vec<f64> = breaks
        .iter()
        .copied()
        .filter(|&r| r > c.r_inner && r < c.r_outer)
        .collect();
    inner.sort_by(f64::total_cmp);
    cuts.extend(inner);
    cuts.push(c.r_outer);
    let norm = 2.0 / (c.r_outer * c.r_outer - c.r_inner * c.r_inner);
    cuts.windows(2)
        .flat_map(|w| smooth_panel(w[0], w[1]))
        .map(|(r, w)| (r, w * r * norm))
        .collect()
}

/// Coaxial pair: unnormalised `sum c <G>`.
fn coaxial(a: &Cylinder, b: &Cylinder) -> f64 {
    let terms = spans(a, b);
    let log_coef: f64 = terms.iter().map(|&(s, c)| c * s).sum();
    let mut total = if log_coef == 0.0 {
        0.0
    } else {
        -log_coef * mean_ln_max(a, b)
    };
    for (r2, w2) in radial_nodes(b, &[a.r_inner, a.r_outer]) {
        let inner: f64 = radial_nodes(a, &[r2])
            .into_iter()
            .map(|(r1, w1)| w1 * ring_pair_mean(&terms, r1, r2))
            .sum();
        total += w2 * inner;
    }
    total
}

/// `ln E[r^(2j)] - 2j ln D` for `j = 0..=n` (area-uniform annulus).
/// `E[r^(2j)] = r_out^(2j) (1 + t + ... + t^j) / (j + 1)`, `t = (r_in/r_out)^2`.
fn log_moments(c: &Cylinder, d: f64, n: usize) -> Vec<f64> {
    if c.r_outer == 0.0 {
        let mut v = vec![f64::NEG_INFINITY; n + 1];
        v[0] = 0.0;
        return v;
    }
    let t = (c.r_inner / c.r_outer).powi(2);
    let lr = 2.0 * (c.r_outer / d).ln();
    let (mut geo, mut pow) = (0.0, 1.0);
    (0..=n)
        .map(|j| {
            geo += pow;
            pow *= t;
            j as f64 * lr + (geo / (j as f64 + 1.0)).ln()
        })
        .collect()
}

/// Number of series terms for a tail below `tol`, and the tail bound.
fn series_terms(x: f64, d: f64, tol: f64) -> (usize, f64) {
    let mut kappa = 0.25;
    let mut xp = x;
    for n in 1..=SERIES_MAX_TERMS {
        // kappa, xp hold kappa_n, x^n; the tail after n-1 terms starts at n.
        let shape = if x < 1.0 {
            (1.0 / (1.0 - x)).min(1.0 + n as f64 / 1.5)
        } else {
            1.0 + n as f64 / 1.5
        };
        let tail = d * kappa * xp * shape;
        if tail <= tol {
            return (n - 1, tail);
        }
        let nf = n as f64;
        kappa *= 2.0 * nf * (2.0 * nf - 1.0) / (4.0 * (nf + 1.0) * (nf + 1.0));
        xp *= x;
    }
    let n = SERIES_MAX_TERMS as f64 + 1.0;
    let shape = if x < 1.0 {
        (1.0 / (1.0 - x)).min(1.0 + n / 1.5)
    } else {
        1.0 + n / 1.5
    };
    (SERIES_MAX_TERMS, d * kappa * xp * shape)
}

/// `W_n = (2n-2)! C_n D^(-2n)` for `n = 1..=terms` (index `n - 1`).
fn series_weights(a: &Cylinder, b: &Cylinder, d: f64, terms: usize) -> Vec<f64> {
    let (la, lb) = (log_moments(a, d, terms), log_moments(b, d, terms));
    let lf = ln_factorials(2 * terms);
    let ln4 = 4.0_f64.ln();
    (1..=terms)
        .map(|n| {
            let base = lf[2 * n - 2] - n as f64 * ln4;
            (0..=n)
                .map(|j| (base - 2.0 * (lf[j] + lf[n - j]) + la[j] + lb[n - j]).exp())
                .sum()
        })
        .collect()
}

/// Disjoint pair: unnormalised `sum c <G>` by the transverse series.
fn ring_series(a: &Cylinder, b: &Cylinder, d: f64) -> Near {
    let terms = spans(a, b);
    let lead: Vec<f64> = terms
        .iter()
        .map(|&(s, c)| c * (s * super::primitives::ash(s, d) - s.hypot(d)))
        .collect();
    let lead_sum: f64 = lead.iter().sum();
    let magnitude: f64 = lead.iter().map(|v| v.abs()).sum();
    let coef_sum: f64 = terms.iter().map(|t| t.1.abs()).sum();
    let x = ((a.r_outer + b.r_outer) / d).powi(2);
    let tol = 0.25 * EPS * lead_sum.abs() / coef_sum;
    let (count, tail) = series_terms(x, d, tol);
    let weights = series_weights(a, b, d, count);
    let mut total = lead_sum;
    for &(s, c) in &terms {
        let rho = s.hypot(d);
        let (cth, q2) = (s / rho, (d / rho).powi(2));
        // Legendre recurrence; p1 holds P_m(cth) for m = 2n - 2.
        let (mut p0, mut p1) = (0.0, 1.0);
        let mut m = 0usize;
        let mut qn = 1.0;
        let mut sign = 1.0;
        for w in &weights {
            qn *= q2;
            sign = -sign;
            total += c * rho * sign * p1 * qn * w;
            for _ in 0..2 {
                let mf = m as f64;
                let p2 = ((2.0 * mf + 1.0) * cth * p1 - mf * p0) / (mf + 1.0);
                p0 = p1;
                p1 = p2;
                m += 1;
            }
        }
    }
    let bound = (coef_sum * tail + 16.0 * EPS * magnitude) / total.abs();
    Near {
        value: total,
        bound,
        coaxial: false,
    }
}
