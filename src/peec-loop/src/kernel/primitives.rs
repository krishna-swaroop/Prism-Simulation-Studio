//! Closed-form partial inductance of parallel axis-aligned boxes, including
//! sheets (one zero transverse extent) and filaments (two).
//!
//! The mutual partial inductance of two parallel elements with uniform
//! current is
//!
//! ```text
//! M = mu0 / (4 pi A1 A2) * int int 1 / |r - r'|
//! ```
//!
//! over the two bodies, with `A` the product of a body's non-zero transverse
//! extents. Per axis the double integral over two intervals reduces to a
//! corner sum of an antiderivative of the kernel: second order where both
//! bodies have extent along that axis (four corners), first order where one
//! has (two corners), none where neither has (one point). The current axis is
//! always second order. The antiderivatives `F_{2ab}` with `a, b` the orders
//! of the two transverse axes satisfy `d^2/dx^2 d^a/dy^a d^b/dz^b F = 1/rho`:
//!
//! - `F222`: Hoer and Love 1965 (bar with bar), as in
//!   `tests/pi_oracles/inductance.py`.
//! - `F220`, `F210`, `F200`: the tape, tape-filament and filament forms
//!   (Grover 1946 for `F200`).
//! - `F221`, `F211`: bar with sheet and bar with filament.
//!
//! All six were checked symbolically (`d^n F - 1/rho` evaluated at random
//! points to 50 digits, residual below 1e-50) and are tested against
//! independent quadrature fixtures. Each is written with the polynomial
//! prefactors chosen so that the function has the parity of its orders (even
//! where the order is 0 or 2, odd where it is 1) and is `C^1` across zero
//! along second-order axes; the evaluation therefore takes absolute values and
//! multiplies by the sign of each first-order argument. Every `asinh` or
//! `atan` term whose argument is singular (zero denominator) has a prefactor
//! that vanishes there faster than the logarithm grows, so such terms are set
//! to their limit, zero. The only divergent case is two filaments on the same
//! line with overlapping spans; it is reported as singular.

use super::KernelError;
use super::geometry::Bar;

/// `asinh(u / q)` for `u >= 0` in the cancellation-free form
/// `ln((u + sqrt(u^2 + q^2)) / q)`; zero when `q == 0` (its prefactor vanishes).
pub(crate) fn ash(u: f64, q: f64) -> f64 {
    if q == 0.0 {
        0.0
    } else {
        ((u + u.hypot(q)) / q).ln()
    }
}

/// `atan(a b / (c rho))`; zero when `c == 0` (its prefactor vanishes).
fn atn(a: f64, b: f64, c: f64, rho: f64) -> f64 {
    if c == 0.0 {
        0.0
    } else {
        (a * b / (c * rho)).atan()
    }
}

fn rho3(x: f64, y: f64, z: f64) -> f64 {
    (x * x + y * y + z * z).sqrt()
}

/// Hoer-Love sixfold antiderivative (orders 2, 2, 2), arguments `>= 0`.
fn f222(x: f64, y: f64, z: f64) -> f64 {
    let rho = rho3(x, y, z);
    if rho == 0.0 {
        return 0.0;
    }
    let (x2, y2, z2) = (x * x, y * y, z * z);
    let mut total =
        (x2 * x2 + y2 * y2 + z2 * z2 - 3.0 * (x2 * y2 + y2 * z2 + z2 * x2)) * rho / 60.0;
    for (u, v, w) in [(x, y, z), (y, z, x), (z, x, y)] {
        let (v2, w2) = (v * v, w * w);
        let coef = v2 * w2 / 4.0 - v2 * v2 / 24.0 - w2 * w2 / 24.0;
        if coef != 0.0 && u != 0.0 {
            total += coef * u * ash(u, v.hypot(w));
        }
        total -= u * v * w * w2 / 6.0 * atn(u, v, w, rho);
    }
    total
}

/// Orders 2, 2, 1 (bar with sheet), arguments `>= 0`.
fn f221(x: f64, y: f64, z: f64) -> f64 {
    let rho = rho3(x, y, z);
    if rho == 0.0 {
        return 0.0;
    }
    let (x2, y2, z2) = (x * x, y * y, z * z);
    x * z * (0.5 * y2 - z2 / 6.0) * ash(x, y.hypot(z))
        + y * z * (0.5 * x2 - z2 / 6.0) * ash(y, x.hypot(z))
        + (0.25 * x2 * y2 - (x2 * x2 + y2 * y2) / 24.0) * ash(z, x.hypot(y))
        - 0.5 * x * y * z2 * atn(x, y, z, rho)
        - x * x2 * y / 6.0 * atn(y, z, x, rho)
        - x * y * y2 / 6.0 * atn(x, z, y, rho)
        + rho * z * (z2 / 12.0 - (x2 + y2) / 8.0)
}

/// Orders 2, 2, 0 (two parallel tapes), arguments `>= 0`.
fn f220(x: f64, y: f64, z: f64) -> f64 {
    let rho = rho3(x, y, z);
    if rho == 0.0 {
        return 0.0;
    }
    let (x2, y2, z2) = (x * x, y * y, z * z);
    0.5 * (x2 - z2) * y * ash(y, x.hypot(z)) + 0.5 * (y2 - z2) * x * ash(x, y.hypot(z))
        - x * y * z * atn(x, y, z, rho)
        - rho * (x2 + y2 - 2.0 * z2) / 6.0
}

/// Orders 2, 1, 1 (bar with filament), arguments `>= 0`.
fn f211(x: f64, y: f64, z: f64) -> f64 {
    let rho = rho3(x, y, z);
    if rho == 0.0 {
        return 0.0;
    }
    let (x2, y2, z2) = (x * x, y * y, z * z);
    x * y * z * ash(x, y.hypot(z))
        + z * (0.5 * x2 - z2 / 6.0) * ash(y, x.hypot(z))
        + y * (0.5 * x2 - y2 / 6.0) * ash(z, x.hypot(y))
        - x * x2 / 6.0 * atn(y, z, x, rho)
        - 0.5 * x * y2 * atn(x, z, y, rho)
        - 0.5 * x * z2 * atn(x, y, z, rho)
        - y * z * rho / 3.0
}

/// Orders 2, 1, 0 (tape with filament), arguments `>= 0`.
fn f210(x: f64, y: f64, z: f64) -> f64 {
    let rho = rho3(x, y, z);
    if rho == 0.0 {
        return 0.0;
    }
    x * y * ash(x, y.hypot(z)) + 0.5 * (x * x - z * z) * ash(y, x.hypot(z))
        - x * z * atn(x, y, z, rho)
        - 0.5 * y * rho
}

/// Orders 2, 0, 0 (two filaments at transverse distance `hypot(y, z) > 0`):
/// `x asinh(x / d) - sqrt(x^2 + d^2)`.
fn f200(x: f64, y: f64, z: f64) -> f64 {
    let d = y.hypot(z);
    x * ash(x, d) - x.hypot(d)
}

/// Corner terms of one axis: `(argument, coefficient)` with equal |argument|
/// merged (sign folded into the coefficient for first-order axes).
struct AxisTerms {
    order: u8,
    terms: [(f64, f64); 4],
    len: usize,
}

impl AxisTerms {
    fn new(lo1: f64, hi1: f64, lo2: f64, hi2: f64) -> Self {
        let (e1, e2) = (hi1 > lo1, hi2 > lo2);
        let raw: &[(f64, f64)] = match (e1, e2) {
            (true, true) => &[
                (hi2 - lo1, 1.0),
                (hi2 - hi1, -1.0),
                (lo2 - lo1, -1.0),
                (lo2 - hi1, 1.0),
            ],
            (true, false) => &[(lo2 - lo1, 1.0), (lo2 - hi1, -1.0)],
            (false, true) => &[(hi2 - lo1, 1.0), (lo2 - lo1, -1.0)],
            (false, false) => &[(lo2 - lo1, 1.0)],
        };
        let order = u8::from(e1) + u8::from(e2);
        let mut out = Self {
            order,
            terms: [(0.0, 0.0); 4],
            len: 0,
        };
        for &(v, c) in raw {
            out.push(v, c);
        }
        out
    }

    fn push(&mut self, v: f64, c: f64) {
        let c = if self.order == 1 && v < 0.0 { -c } else { c };
        let a = v.abs();
        if let Some(t) = self.terms[..self.len].iter_mut().find(|t| t.0 == a) {
            t.1 += c;
            return;
        }
        self.terms[self.len] = (a, c);
        self.len += 1;
    }

    fn iter(&self) -> impl Iterator<Item = &(f64, f64)> {
        self.terms[..self.len].iter().filter(|t| t.1 != 0.0)
    }
}

/// Corner sum of a box pair: `(sum, sum of |terms|)`, unnormalised.
pub(crate) struct CornerSum {
    pub sum: f64,
    pub magnitude: f64,
}

/// `int int 1/|r - r'|` over two parallel boxes divided by `A1 A2`.
///
/// # Errors
/// [`KernelError::Singular`] for two filaments on one line with overlapping
/// spans (the integral diverges logarithmically).
pub(crate) fn box_pair(a: &Bar, b: &Bar) -> Result<CornerSum, KernelError> {
    let k = a.axis().index();
    let [t1, t2] = a.axis().transverse();
    let axis = |i: usize| AxisTerms::new(a.min()[i], a.max()[i], b.min()[i], b.max()[i]);
    let (ax, mut ay, mut az) = (axis(k), axis(t1), axis(t2));
    if ay.order < az.order {
        std::mem::swap(&mut ay, &mut az);
    }
    let f: fn(f64, f64, f64) -> f64 = match (ay.order, az.order) {
        (2, 2) => f222,
        (2, 1) => f221,
        (2, 0) => f220,
        (1, 1) => f211,
        (1, 0) => f210,
        _ => return filament_pair(a, b, &ax),
    };
    let mut out = CornerSum {
        sum: 0.0,
        magnitude: 0.0,
    };
    for &(x, cx) in ax.iter() {
        for &(y, cy) in ay.iter() {
            for &(z, cz) in az.iter() {
                let term = cx * cy * cz * f(x, y, z);
                out.sum += term;
                out.magnitude += term.abs();
            }
        }
    }
    let area = |bar: &Bar| {
        [t1, t2]
            .iter()
            .map(|&i| bar.extent(i))
            .filter(|&e| e > 0.0)
            .product::<f64>()
    };
    let norm = area(a) * area(b);
    Ok(CornerSum {
        sum: out.sum / norm,
        magnitude: out.magnitude / norm,
    })
}

/// Two parallel filaments (Grover). At zero transverse distance the
/// `-|x| ln d` parts carry the coefficient `2 * overlap`; without overlap
/// they cancel and `x asinh(x/d) - |x|` tends to `|x| ln |x|` up to terms
/// that also cancel, so the end-to-end case is finite.
fn filament_pair(a: &Bar, b: &Bar, ax: &AxisTerms) -> Result<CornerSum, KernelError> {
    let [t1, t2] = a.axis().transverse();
    let (dy, dz) = (b.min()[t1] - a.min()[t1], b.min()[t2] - a.min()[t2]);
    let d = dy.hypot(dz);
    let k = a.axis().index();
    if d == 0.0 && a.max()[k].min(b.max()[k]) > a.min()[k].max(b.min()[k]) {
        return Err(KernelError::Singular(
            "collinear filaments with overlapping spans",
        ));
    }
    let mut out = CornerSum {
        sum: 0.0,
        magnitude: 0.0,
    };
    for &(x, c) in ax.iter() {
        let g = if d == 0.0 {
            if x == 0.0 { 0.0 } else { x * x.ln() }
        } else {
            f200(x, dy.abs(), dz.abs())
        };
        out.sum += c * g;
        out.magnitude += (c * g).abs();
    }
    Ok(out)
}
