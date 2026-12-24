//! Quadrature rules and special functions for the barrel kernels.

use std::f64::consts::PI;
use std::sync::OnceLock;

/// Gauss-Legendre points per panel of the graded angular rule.
pub(crate) const ANGLE_POINTS: usize = 12;
/// Gauss-Legendre points per radial panel.
pub(crate) const RADIAL_POINTS: usize = 16;

/// Gauss-Legendre nodes and weights on `[-1, 1]` (Newton on `P_n`).
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (p, d) = legendre_with_derivative(n, x);
            dp = d;
            let step = p / d;
            x -= step;
            if step.abs() <= 1e-16 {
                break;
            }
        }
        let (_, d) = legendre_with_derivative(n, x);
        dp = if d == 0.0 { dp } else { d };
        out.push((x, 2.0 / ((1.0 - x * x) * dp * dp)));
    }
    out
}

fn legendre_with_derivative(n: usize, x: f64) -> (f64, f64) {
    let (mut p0, mut p1) = (1.0, x);
    for k in 2..=n {
        let kf = k as f64;
        let p2 = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
        p0 = p1;
        p1 = p2;
    }
    let d = n as f64 * (x * p1 - p0) / (x * x - 1.0);
    (p1, d)
}

pub(crate) fn angle_rule() -> &'static [(f64, f64)] {
    static RULE: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    RULE.get_or_init(|| gauss_legendre(ANGLE_POINTS))
}

pub(crate) fn radial_rule() -> &'static [(f64, f64)] {
    static RULE: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    RULE.get_or_init(|| gauss_legendre(RADIAL_POINTS))
}

/// Mean of `f` over `[0, pi]` for an even, `2 pi`-periodic `f` whose nearest
/// complex singularity is at `phi = i alpha`.
///
/// Composite Gauss-Legendre on panels `[0, h], [h, 2h], [2h, 4h], ...` with
/// `h = min(alpha, pi)`. Every panel `[c, 2c]` lies at distance at least `c`
/// from the singularity, which is half its length or more, so its Bernstein
/// ellipse parameter is at least `2 + sqrt(5)`; the first panel `[0, alpha]`
/// has about 4.6. With 12 points per panel the Gauss error factor
/// `rho^(-24)` is below `1e-15` on every panel.
pub(crate) fn mean_over_half_turn(alpha: f64, mut f: impl FnMut(f64) -> f64) -> f64 {
    let rule = angle_rule();
    let mut lo = 0.0;
    let mut hi = alpha.clamp(1e-300, PI);
    let mut total = 0.0;
    loop {
        let (half, mid) = (0.5 * (hi - lo), 0.5 * (hi + lo));
        total += half
            * rule
                .iter()
                .map(|&(x, w)| w * f(mid + half * x))
                .sum::<f64>();
        if hi >= PI {
            return total / PI;
        }
        lo = hi;
        hi = (2.0 * hi).min(PI);
    }
}

/// Nodes and weights of `int_lo^hi g(r) dr` after the substitution
/// `r = lo + (hi - lo)(3u^2 - 2u^3)`, which flattens both ends (endpoint
/// singularities of the form `t^2 ln t` become `u^5 ln u`).
pub(crate) fn smooth_panel(lo: f64, hi: f64) -> impl Iterator<Item = (f64, f64)> {
    let span = hi - lo;
    radial_rule().iter().map(move |&(x, w)| {
        let u = 0.5 * (x + 1.0);
        let r = lo + span * u * u * (3.0 - 2.0 * u);
        (r, 0.5 * w * span * 6.0 * u * (1.0 - u))
    })
}

/// Complete elliptic integral of the second kind `E(m)`, parameter `m = k^2`,
/// by the arithmetic-geometric mean.
pub(crate) fn ellipe(m: f64) -> f64 {
    if m >= 1.0 {
        return 1.0;
    }
    let (mut a, mut b) = (1.0_f64, (1.0 - m).sqrt());
    let mut sum = 0.5 * m;
    let mut pow = 0.5;
    for _ in 0..64 {
        let c = 0.5 * (a - b);
        pow *= 2.0;
        sum += pow * c * c;
        let an = 0.5 * (a + b);
        b = (a * b).sqrt();
        a = an;
        if c.abs() <= 1e-17 * a {
            break;
        }
    }
    PI / (2.0 * a) * (1.0 - sum)
}

/// `ln k!` for `k = 0..=n`.
pub(crate) fn ln_factorials(n: usize) -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = vec![0.0; 2 * super::barrel::SERIES_MAX_TERMS + 2];
        for k in 1..t.len() {
            t[k] = t[k - 1] + (k as f64).ln();
        }
        t
    });
    &table[..=n.min(table.len() - 1)]
}
