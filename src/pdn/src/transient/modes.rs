//! Modes of a rational and the exact formulas every module shares.
//!
//! `d + s e + Σ c_n φ_n(s)` is written as modes `r / (s - p)`: a real pole
//! with a real residue, or a pair `a ± jb` kept once with the complex
//! residue `c1 + j c2` on `a + jb` and counted twice (`2 Re`).
//!
//! Poles of one board span many decades (regulator to cavity resonance), so
//! no search here uses one step size: [`spans`] steps with the fastest mode
//! that is still alive, and a mode stops counting when it has decayed below
//! a stated floor.

use sim_numerics::Complex64;
use sim_numerics::vfit::{Pole, Rational};
use std::f64::consts::TAU;

/// Search points per period (or per `2π` time constants) of the fastest
/// live mode; two sign changes closer than this are not separated.
pub(crate) const SCAN_PER_PERIOD: f64 = 24.0;

/// Largest number of points one search may take. More than this means a pole
/// with practically no damping, which a passive board does not have.
const MAX_SCAN_POINTS: f64 = 5e6;

/// One mode; `weight` is 2 for a pair and 1 for a real pole.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mode {
    pub p: Complex64,
    pub r: Complex64,
    pub weight: f64,
}

/// Splits a rational into its modes, in pole order.
///
/// # Errors
/// A pole that does not decay, or a residue list of the wrong length.
pub(crate) fn modes(r: &Rational) -> Result<Vec<Mode>, String> {
    let mut c = r.c.iter().copied();
    let mut next = || {
        c.next()
            .ok_or_else(|| "rational has fewer residues than its poles need".to_string())
    };
    let mut out = Vec::with_capacity(r.poles.len());
    for &pole in &r.poles {
        let m = match pole {
            Pole::Real(a) => Mode {
                p: Complex64::new(a, 0.0),
                r: Complex64::new(next()?, 0.0),
                weight: 1.0,
            },
            Pole::Pair(a, b) => Mode {
                p: Complex64::new(a, b),
                r: Complex64::new(next()?, next()?),
                weight: 2.0,
            },
        };
        if !(m.p.re < 0.0 && m.p.is_finite() && m.r.is_finite()) {
            return Err(format!("pole {} rad/s is not stable and finite", m.p));
        }
        out.push(m);
    }
    Ok(out)
}

/// `e^λ`, `u = ∫₀¹ e^{λs} ds` and `v = ∫₀¹ (1 - s) e^{λs} ds`.
///
/// With `λ = p dt` the brief's step coefficients are `a = dt u`, `b = dt v`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Phi {
    pub e: Complex64,
    pub u: Complex64,
    pub v: Complex64,
}

/// [`Phi`] at `l`. The power series `u = Σ λᵏ/(k+1)!`, `v = Σ λᵏ/(k+2)!` is
/// used up to `|λ| = 1`, because the closed form of `v` loses `1/|λ|²` in
/// precision; 20 terms are exact to rounding there.
pub(crate) fn phi(l: Complex64) -> Phi {
    let e = l.exp();
    if l.norm() < 1.0 {
        let mut term = Complex64::new(1.0, 0.0);
        let mut u = Complex64::new(0.0, 0.0);
        let mut v = Complex64::new(0.0, 0.0);
        for k in 0..20 {
            let k = f64::from(k);
            u += term / (k + 1.0);
            v += term / ((k + 1.0) * (k + 2.0));
            term *= l / (k + 1.0);
        }
        Phi { e, u, v }
    } else {
        let u = (e - 1.0) / l;
        Phi {
            e,
            u,
            v: (u - 1.0) / l,
        }
    }
}

/// Steady state for a constant current: `x = -r i / p`.
pub(crate) fn steady(modes: &[Mode], i: f64) -> Vec<Complex64> {
    modes.iter().map(|m| -m.r * i / m.p).collect()
}

/// A linear piece of current: `i0` at the start, slope `s`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ramp {
    pub i0: f64,
    pub s: f64,
}

/// State a time `t` into `ramp`: `x = e^{pt} x0 + r t (i0 u + s t v)`.
pub(crate) fn state_at(x0: &[Complex64], modes: &[Mode], ramp: Ramp, t: f64) -> Vec<Complex64> {
    x0.iter()
        .zip(modes)
        .map(|(x, m)| {
            let f = phi(m.p * t);
            f.e * x + m.r * t * (ramp.i0 * f.u + ramp.s * t * f.v)
        })
        .collect()
}

/// `Σ x` as a real voltage.
pub(crate) fn output(modes: &[Mode], x: &[Complex64]) -> f64 {
    modes.iter().zip(x).map(|(m, x)| m.weight * x.re).sum()
}

/// A stretch of time searched at one rate (rad/s), from the previous end.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Span {
    pub until: f64,
    pub rate: f64,
}

/// How long `amp e^{at}` stays above `floor`.
pub(crate) fn life(amp: f64, p: Complex64, floor: f64) -> f64 {
    if amp > floor && amp > 0.0 {
        (amp / floor).ln() / -p.re
    } else {
        0.0
    }
}

/// Splits `[0, end]` by the fastest mode alive; `lives` holds `(|p|, life)`.
pub(crate) fn spans(mut lives: Vec<(f64, f64)>, end: f64) -> Vec<Span> {
    lives.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out = Vec::new();
    let mut t = 0.0;
    for (rate, life) in lives {
        let until = life.min(end);
        if until > t {
            out.push(Span { until, rate });
            t = until;
        }
    }
    if t < end {
        out.push(Span {
            until: end,
            rate: 0.0,
        });
    }
    out
}

/// Periods of the live modes in `spans`: points needed per point-per-period.
pub(crate) fn periods(spans: &[Span]) -> f64 {
    let mut t = 0.0;
    let mut n = 0.0;
    for s in spans {
        n += (s.until - t) * s.rate / TAU;
        t = s.until;
    }
    n
}

/// Times `0 .. end` with `density` points per live period.
///
/// # Errors
/// The grid would need more than five million points.
pub(crate) fn grid(spans: &[Span], density: f64) -> Result<Vec<f64>, String> {
    let need = periods(spans) * density;
    if !need.is_finite() || need > MAX_SCAN_POINTS {
        let fastest = spans.iter().map(|s| s.rate).fold(0.0, f64::max) / TAU;
        return Err(format!(
            "a mode (fastest live one {fastest:.3e} Hz) rings for too many periods to search \
             ({need:.1e} points); its damping is not credible"
        ));
    }
    let mut out = vec![0.0];
    let mut t = 0.0;
    for s in spans {
        let len = s.until - t;
        let n = (len * s.rate * density / TAU).ceil().max(1.0) as usize;
        out.extend((1..=n).map(|k| {
            if k == n {
                s.until
            } else {
                t + len * k as f64 / n as f64
            }
        }));
        t = s.until;
    }
    Ok(out)
}

/// Root of `f` in `[a, b]`, whose end values `fa` and `fb` differ in sign,
/// to 1e-13 relative (Ridders' method).
pub(crate) fn root(f: impl Fn(f64) -> f64, a: (f64, f64), b: (f64, f64)) -> f64 {
    let ((mut a, mut fa), (mut b, mut fb)) = (a, b);
    let mut last = f64::INFINITY;
    for _ in 0..100 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        let q = (fm * fm - fa * fb).sqrt();
        if fm == 0.0 || q == 0.0 {
            return m;
        }
        let x = m + (m - a) * (fa - fb).signum() * fm / q;
        let fx = f(x);
        if fx == 0.0 || (x - last).abs() <= 1e-13 * x.abs() || b - a <= 1e-13 * b.abs() {
            return x;
        }
        last = x;
        // the tightest sign change among a, m, x, b
        let mut pts = [(a, fa), (m, fm), (x, fx), (b, fb)];
        pts.sort_by(|u, v| u.0.total_cmp(&v.0));
        for w in pts.windows(2) {
            if (w[0].1 > 0.0) != (w[1].1 > 0.0) {
                ((a, fa), (b, fb)) = (w[0], w[1]);
                break;
            }
        }
    }
    0.5 * (a + b)
}

/// Sign changes of `f` between consecutive points of `grid`.
pub(crate) fn crossings(f: impl Fn(f64) -> f64, grid: &[f64]) -> Vec<f64> {
    let mut out = Vec::new();
    let Some(&first) = grid.first() else {
        return out;
    };
    let mut prev = (first, f(first));
    for &t in &grid[1..] {
        let v = f(t);
        if v == 0.0 {
            continue;
        }
        if prev.1 != 0.0 && (prev.1 > 0.0) != (v > 0.0) {
            out.push(root(&f, prev, (t, v)));
        }
        prev = (t, v);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phi_series_and_closed_form_agree_where_they_meet() {
        for dir in [
            Complex64::new(-1.0, 0.0),
            Complex64::new(0.0, 1.0),
            Complex64::new(-0.6, 0.8),
        ] {
            let (a, b) = (phi(dir * 0.999_999_999), phi(dir * 1.000_000_001));
            assert!((a.u - b.u).norm() < 3e-9 && (a.v - b.v).norm() < 3e-9);
        }
        // small argument: u = 1 + λ/2, v = 1/2 + λ/6
        let f = phi(Complex64::new(-1e-6, 0.0));
        assert!((f.u.re - (1.0 - 0.5e-6)).abs() < 1e-12);
        assert!((f.v.re - (0.5 - 1e-6 / 6.0)).abs() < 1e-12);
    }

    #[test]
    fn root_is_tight() {
        let r = root(|x| x.cos(), (1.0, 1f64.cos()), (2.0, 2f64.cos()));
        assert!((r - TAU / 4.0).abs() < 1e-12);
    }
}
