//! The potential of flux through missing copper.
//!
//! Unit flux through a point of a closed plane meets on each side either open
//! space, `1 / 2πR`, or a cavity of height `h`: the images `(1/2π) Σ 1/√(R² +
//! (2mh)²)`, on the plane across at the odd heights. Of a cavity's field the
//! part that is even over the height, `−ln R / 2πh`, is what the cavity's
//! voltage carries, so it is left out here. In the foil flux runs straight.

use crate::kernel::curve::{Pt, cross, dist, sub};
use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

/// Euler's constant.
const EULER: f64 = 0.577_215_664_901_532_9;

/// What the flux of an opening meets on one side.
#[derive(Clone, Copy, Debug)]
pub enum Side {
    /// Open space, felt as far as `reach`: `1/R − 1/reach` ends there, and
    /// the constant does nothing where no net flux passes.
    Open {
        reach: f64,
    },
    Cavity {
        h: f64,
    },
    /// Neither: the flux runs straight on, its own cells' matter alone.
    Straight,
}

impl Side {
    /// `2π` times the potential at `r` of unit flux, less its own `1/r`.
    fn smooth(self, r: f64) -> f64 {
        match self {
            Self::Open { reach } => -1.0 / reach,
            Self::Cavity { h } => cavity(r / h, false) / h,
            Self::Straight => 0.0,
        }
    }

    /// The whole potential at `r`, nothing past its reach.
    fn all(self, r: f64) -> f64 {
        if r < self.reach() {
            1.0 / r + self.smooth(r)
        } else {
            0.0
        }
    }

    /// How far it is felt.
    #[must_use]
    pub fn reach(self) -> f64 {
        match self {
            Self::Open { reach } => reach,
            Self::Cavity { h } => REACH * h,
            Self::Straight => 0.0,
        }
    }
}

/// Heights of a cavity within which its field varies over the height.
const REACH: f64 = 2.5;

/// [`Side::smooth`] of a cavity of height 1 on the same plane or `across` it,
/// and its radial derivative, from tables of what is left without `ln x`.
struct CavityTables {
    val: [Vec<f64>; 2],
    der: [Vec<f64>; 2],
}

const CAVITY_STEP: f64 = 0.002;
const CAVITY_END: usize = 2500;

fn cavity_tables() -> &'static CavityTables {
    static TABLES: OnceLock<CavityTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let val = [false, true].map(|across| {
            let at = |i: usize| (i as f64 * CAVITY_STEP).max(1e-6);
            let one = |i: usize| cavity_series(at(i), across) - at(i).ln();
            (0..=CAVITY_END).map(one).collect::<Vec<f64>>()
        });
        let der = [0, 1].map(|idx| {
            let t = &val[idx];
            (0..=CAVITY_END)
                .map(|k| {
                    if k == 0 {
                        (t[1] - t[0]) / CAVITY_STEP
                    } else if k == CAVITY_END {
                        (t[CAVITY_END] - t[CAVITY_END - 1]) / CAVITY_STEP
                    } else {
                        (t[k + 1] - t[k - 1]) / (2.0 * CAVITY_STEP)
                    }
                })
                .collect::<Vec<f64>>()
        });
        CavityTables { val, der }
    })
}

fn cavity(x: f64, across: bool) -> f64 {
    let t = &cavity_tables().val[usize::from(across)];
    let k = (x / CAVITY_STEP).floor() as usize;
    if k >= CAVITY_END {
        // the modes have died out
        return if across { 0.0 } else { -1.0 / x };
    }
    let f = x / CAVITY_STEP - k as f64;
    t[k] * (1.0 - f) + t[k + 1] * f + x.ln()
}

fn cavity_deriv(x: f64, across: bool) -> f64 {
    let dt = &cavity_tables().der[usize::from(across)];
    let k = (x / CAVITY_STEP).floor() as usize;
    if k >= CAVITY_END {
        return if across { 0.0 } else { 1.0 / (x * x) };
    }
    let f = x / CAVITY_STEP - k as f64;
    dt[k] * (1.0 - f) + dt[k + 1] * f + 1.0 / x
}

fn cavity_series(x: f64, across: bool) -> f64 {
    if x > 0.3 {
        // the modes over the height
        let mut s = 0.0;
        for n in 1..60 {
            let v = k0(f64::from(n) * PI * x);
            s += if across && n % 2 == 1 { -v } else { v };
            if v < 1e-9 {
                break;
            }
        }
        return 2.0 * s - if across { 0.0 } else { 1.0 / x };
    }
    let images: f64 = (1..=30)
        .map(|m| {
            let even = 2.0 * f64::from(m);
            let z = if across { even - 1.0 } else { even };
            2.0 * (1.0 / x.hypot(z) - 1.0 / even)
        })
        .sum();
    // the images left out: Σ 2 / (2m (2m − 1)) of those across
    let rest = if across { 0.5 / 30.5 } else { 0.0 };
    images + rest + (0.25 * x).ln() + EULER
}

/// `K₀(x) = ∫ exp(−x cosh t) dt`.
fn k0(x: f64) -> f64 {
    let step = 0.1;
    let mut s = 0.5 * (-x).exp();
    for i in 1..200 {
        let v = (-x * (f64::from(i) * step).cosh()).exp();
        s += v;
        if v < 1e-14 {
            break;
        }
    }
    s * step
}

/// A triangle of flux.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    p: [Pt; 3],
    pub centre: Pt,
    area: f64,
    /// Its longest edge.
    pub size: f64,
    /// Points of a rule exact to the second order, equal weights.
    at: [Pt; 3],
}

impl Cell {
    #[must_use]
    pub fn new(p: [Pt; 3]) -> Self {
        let mix = |w: [f64; 3]| [0, 1].map(|k| (0..3).map(|i| w[i] * p[i][k]).sum());
        let (a, b) = (2.0 / 3.0, 1.0 / 6.0);
        Self {
            p,
            centre: mix([1.0 / 3.0; 3]),
            area: 0.5 * cross(sub(p[1], p[0]), sub(p[2], p[0])).abs(),
            size: dist(p[0], p[1]).max(dist(p[1], p[2])).max(dist(p[2], p[0])),
            at: [mix([a, b, b]), mix([b, a, b]), mix([b, b, a])],
        }
    }

    /// Mean of `1/√(R² + z²)` over the triangle, seen from `x`.
    fn mean(&self, x: Pt, z: f64) -> f64 {
        let mut s = 0.0;
        for i in 0..3 {
            let (a, b) = (self.p[i], self.p[(i + 1) % 3]);
            let d = sub(b, a);
            let l = d[0].hypot(d[1]);
            let e = [d[0] / l, d[1] / l];
            let r = sub(a, x);
            let away = r[0] * e[1] - r[1] * e[0];
            let (l1, l2) = (r[0] * e[0] + r[1] * e[1], r[0] * e[0] + r[1] * e[1] + l);
            let r0 = away * away + z * z;
            let (r1, r2) = ((l1 * l1 + r0).sqrt(), (l2 * l2 + r0).sqrt());
            // the stable one of the logarithm's two forms
            let log = if l1 + l2 > 0.0 {
                ((r2 + l2).max(1e-300) / (r1 + l1).max(1e-300)).ln()
            } else {
                ((r1 - l1).max(1e-300) / (r2 - l2).max(1e-300)).ln()
            };
            s += away * log;
            if z > 0.0 {
                s -= z * ((away * l2).atan2(r0 + z * r2) - (away * l1).atan2(r0 + z * r1));
            }
        }
        s / self.area
    }
}

impl Cell {
    /// The gradient at `x` of the mean of `1/R` over the triangle.
    #[must_use]
    pub fn pull(&self, x: Pt) -> Pt {
        let r = sub(x, self.centre);
        let d = r[0].hypot(r[1]);
        if d > FAR * self.size {
            return r.map(|v| -v / (d * d * d));
        }
        // each edge as a line of charge along its normal
        let mut s = [0.0; 2];
        for i in 0..3 {
            let (a, b) = (self.p[i], self.p[(i + 1) % 3]);
            let l = dist(a, b);
            let (ra, rb) = (dist(a, x), dist(b, x));
            let log = ((ra + rb + l) / (ra + rb - l).max(1e-9 * l)).ln();
            s[0] -= (b[1] - a[1]) / l * log;
            s[1] += (b[0] - a[0]) / l * log;
        }
        s.map(|v| v / self.area)
    }

    /// The gradient at `x` of `2π` times the potential of unit flux through
    /// the triangle, on one side: of the plane it lies in, or `across` from
    /// it. Without what is even over a cavity's height.
    #[must_use]
    pub fn slope(&self, x: Pt, side: Side, over: bool) -> Pt {
        let rx = x[0] - self.centre[0];
        let ry = x[1] - self.centre[1];
        let d2 = rx * rx + ry * ry;
        let far_lim = FAR * self.size;
        if d2 > far_lim * far_lim {
            let d = d2.sqrt();
            let mut scale = if over { 0.0 } else { -1.0 / (d2 * d) };
            if let Side::Cavity { h } = side {
                let dm = d.max(0.02 * h);
                scale += cavity_deriv(dm / h, over) / (h * h * dm);
            }
            return [rx * scale, ry * scale];
        }
        let own = if over { [0.0; 2] } else { self.pull(x) };
        let Side::Cavity { h } = side else {
            return own;
        };
        // the table's part, by three points near by
        let min_d = 0.02 * h;
        let inv_h2 = 1.0 / (h * h);
        let one = |p: Pt| {
            let dx = x[0] - p[0];
            let dy = x[1] - p[1];
            let d = (dx * dx + dy * dy).sqrt().max(min_d);
            let k = cavity_deriv(d / h, over) * inv_h2 / d;
            [dx * k, dy * k]
        };
        let g = self.at.map(one);
        [
            own[0] + (g[0][0] + g[1][0] + g[2][0]) / 3.0,
            own[1] + (g[0][1] + g[1][1] + g[2][1]) / 3.0,
        ]
    }

    /// The three edge functions at `x`, each along its edge.
    #[must_use]
    pub fn edge_functions(&self, x: Pt) -> [Pt; 3] {
        [2, 0, 1].map(|k: usize| {
            let r = sub(x, self.p[k]);
            [-r[1] / (2.0 * self.area), r[0] / (2.0 * self.area)]
        })
    }

    /// Points of its rule.
    #[must_use]
    pub fn points(&self) -> &[Pt; 3] {
        &self.at
    }
}

/// Distances, in the larger triangle, from which one point stands for a
/// triangle and from which three do.
const FAR: f64 = 4.0;
const NEAR: f64 = 1.5;

fn between(a: &Cell, b: &Cell, f: &dyn Fn(f64) -> f64) -> f64 {
    // what the mean of `ln r` over a triangle with itself asks of a point
    // with itself
    let least = 0.18 * (a.area * b.area).sqrt().sqrt();
    let mut s = 0.0;
    for x in &a.at {
        for y in &b.at {
            s += f(dist(*x, *y).max(least)) / 9.0;
        }
    }
    s
}

/// The mean potential on one triangle of unit flux through another of the
/// same plane.
#[must_use]
pub fn same(a: &Cell, b: &Cell, sides: &[Side; 2]) -> f64 {
    let d = dist(a.centre, b.centre);
    let size = a.size.max(b.size);
    let smooth = |r: f64| sides.iter().map(|s| s.smooth(r)).sum::<f64>();
    let all = |r: f64| sides.iter().map(|s| s.all(r)).sum::<f64>();
    let v = if d > FAR * size {
        all(d)
    } else if d > NEAR * size {
        between(a, b, &all)
    } else {
        let one = |a: &Cell, b: &Cell| a.at.iter().map(|x| b.mean(*x, 0.0)).sum::<f64>() / 3.0;
        let met = sides.iter().filter(|s| !matches!(s, Side::Straight));
        0.5 * met.count() as f64 * (one(a, b) + one(b, a)) + between(a, b, &smooth)
    };
    v / TAU
}

/// The same through the plane across a cavity of height `h`.
#[must_use]
pub fn across(a: &Cell, b: &Cell, h: f64) -> f64 {
    let d = dist(a.centre, b.centre);
    let size = a.size.max(b.size);
    let all = |r: f64| cavity(r / h, true) / h;
    let v = if d > FAR * size {
        all(d)
    } else if d > NEAR * size || size < 0.7 * h {
        between(a, b, &all)
    } else {
        // the two nearest images over the triangles as they are
        let one = |a: &Cell, b: &Cell| a.at.iter().map(|x| b.mean(*x, h)).sum::<f64>() / 3.0;
        one(a, b) + one(b, a) + between(a, b, &|r| all(r) - 2.0 / r.hypot(h))
    };
    v / TAU
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_forms_of_the_cavity_field_meet() {
        assert!((k0(1.0) - 0.421_024_438_240_708).abs() < 1e-9);
        for across in [false, true] {
            let (a, b) = (
                cavity_series(0.299_999, across),
                cavity_series(0.300_001, across),
            );
            assert!((a - b).abs() < 2e-3 * a.abs(), "{a} {b}");
            for x in [0.0013, 0.0371, 0.2991, 0.7777, 3.333, 4.9999] {
                let (a, b) = (cavity(x, across), cavity_series(x, across));
                assert!((a - b).abs() < 1e-5 * (1.0 + b.abs()), "{x}: {a} {b}");
            }
        }
    }

    #[test]
    fn a_triangle_seen_from_afar_is_a_point() {
        let c = Cell::new([[0.0, 0.0], [1.0, 0.0], [0.2, 0.9]]);
        for z in [0.0, 0.5] {
            let x = [30.0, 40.0];
            let r = dist(x, c.centre).hypot(z);
            assert!((c.mean(x, z) * r - 1.0).abs() < 1e-3);
        }
        for x in [[0.4, 0.3], [1.7, -0.4], [-5.0, 2.0]] {
            let g = c.pull(x);
            let at = |d: Pt| c.mean([x[0] + d[0], x[1] + d[1]], 0.0);
            let e = 1e-5;
            let n = [
                (at([e, 0.0]) - at([-e, 0.0])) / (2.0 * e),
                (at([0.0, e]) - at([0.0, -e])) / (2.0 * e),
            ];
            assert!(dist(g, n) < 0.02 * n[0].hypot(n[1]), "{g:?} {n:?}");
        }
        // the mean of ln r over this triangle with itself, by 400,000 pairs
        let mean = between(&c, &c, &f64::ln);
        assert!((mean + 1.143).abs() < 0.01, "{mean}");
    }
}
