//! What flux and current do within a few thicknesses of a foil's edge.
//!
//! The openings are solved on the planes of the foil's two faces. What lies
//! between them, air as thick as the foil, comes in by laws from the exact
//! field round the end of a thick plate (thickness one here). Of that field
//! there are two kinds:
//!
//! * through the opening, `dz/dw = (2/π) √(w² − 1)`, potential `w`. On the line
//!   that carries a face on over the opening the potential is `s/2` times the
//!   normal flux.
//! * along the opening, `dz/dw = √((w − 1)/(w + 1)) / 2π` for the half above
//!   the middle. The flux along is `σ` times the slope of the potential.
//!
//! With `s` and `σ` at their places the exact field solves the equations of the
//! two planes. Both are one some thicknesses away.

use super::{field::Cell, plan::to_segment};
use crate::kernel::curve::{Pt, cross, sub};
use sim_numerics::Complex64;
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Distances of the tables, over the thickness: from, to, steps a factor two.
const FROM: f64 = 1e-4;
const TO: f64 = 100.0;
const STEPS: f64 = 24.0;

struct Tables {
    /// `s`, `σ`, and the flux over `1/√d`, what it is far off.
    at: Vec<[f64; 3]>,
}

fn place(x: f64) -> f64 {
    (x / FROM).log2() * STEPS
}

/// The root of `f` near `w`, which is never stepped onto `±1`.
fn root(mut w: Complex64, f: impl Fn(Complex64) -> (Complex64, Complex64)) -> Complex64 {
    for _ in 0..200 {
        let (v, slope) = f(w);
        let mut step = v / slope;
        let most = 0.3 * (w - 1.0).norm().min((w + 1.0).norm());
        if step.norm() > most {
            step *= most / step.norm();
        }
        w -= step;
        if step.norm() < 1e-14 * w.norm() {
            break;
        }
    }
    w
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let n = place(TO).ceil() as usize;
        let one = Complex64::new(1.0, 0.0);
        let mut through = Complex64::new(0.3, (PI * TO).sqrt());
        let mut along = Complex64::new(-2.0 * PI * TO, PI);
        let mut at: Vec<[f64; 3]> = (0..=n)
            .rev()
            .map(|k| {
                let x = FROM * (k as f64 / STEPS).exp2();
                let both = |w: Complex64| (w - one).sqrt() * (w + one).sqrt();
                through = root(through, |w| {
                    let r = both(w);
                    ((w * r - (w + r).ln()) / PI + x, r * (2.0 / PI))
                });
                let flux = (both(through).inv() * (0.5 * PI)).im.abs();
                along = root(along, |w| {
                    let r = both(w);
                    let slope = (w - one).sqrt() / (w + one).sqrt() / (2.0 * PI);
                    ((r - (w + r).ln()) / (2.0 * PI) + x, slope)
                });
                let slope = (along - one).sqrt() / (along + one).sqrt() / (2.0 * PI);
                [
                    2.0 * through.re / flux,
                    2.0 * along.im / slope.inv().re,
                    flux * x.sqrt() * 2.0 / PI.sqrt(),
                ]
            })
            .collect();
        at.reverse();
        Tables { at }
    })
}

fn at(x: f64, k: usize) -> f64 {
    let t = &tables().at;
    let p = place(x.max(FROM));
    if p >= (t.len() - 1) as f64 {
        return 1.0;
    }
    let (i, f) = (p as usize, p.fract());
    t[i][k] * (1.0 - f) + t[i + 1][k] * f
}

/// How flux crosses the foil at `x` thicknesses from its edge.
pub(super) fn crossing(x: f64) -> f64 {
    at(x, 0)
}

/// How much flux runs along an opening there.
pub(super) fn along(x: f64) -> f64 {
    at(x, 1)
}

/// Flux through the opening, `1/√x` far off.
pub(super) fn flux(x: f64) -> f64 {
    at(x, 2) / x.max(FROM).sqrt()
}

/// For current on a face, `1/√x` far off: `w` at `x`.
fn on_face(x: f64) -> f64 {
    // near the edge x = (4√2 / 3π) (w − 1)^(3/2), far off w²/π
    let mut w = 1.0 + (x * 3.0 * PI / (4.0 * 2f64.sqrt())).powf(2.0 / 3.0);
    for _ in 0..50 {
        let r = (w * w - 1.0).sqrt();
        let step = ((w * r - w.acosh()) / PI - x) / (2.0 * r / PI);
        w = (w - step).max(1.0 + 0.5 * (w - 1.0));
        if step.abs() < 1e-13 * w {
            break;
        }
    }
    w
}

/// The square of that current.
pub(super) fn current2(x: f64) -> f64 {
    let w = on_face(x);
    PI / (w * w - 1.0)
}

/// Its square's integral from the edge to `x`.
pub(super) fn face(x: f64) -> f64 {
    2.0 * on_face(x).acosh()
}

/// The same over the foil's end.
pub(super) const END: f64 = 2.0 * PI;

/// Part of a triangle and its share of the triangle's flux.
pub(super) struct Part {
    pub p: [Pt; 3],
    pub share: f64,
}

/// A triangle beside an edge.
pub(super) struct Beside {
    pub parts: Vec<Part>,
    /// `∫ b`, with `b` the flux `1/√d` far off (m^1.5).
    pub whole: f64,
    /// `A T ∫ s b² / (∫ b)²`: the way through the foil (m).
    pub way: f64,
}

/// Flux per area at `d` from the edge, `1/√d` some way off. Between two planes,
/// `tall` apart, it dies out.
fn density(d: f64, thick: f64, tall: Option<f64>) -> f64 {
    let dies = tall.map_or(1.0, |h| {
        let x = 2.0 * PI * d / h;
        if x < 1e-6 {
            1.0
        } else {
            (x / x.exp_m1()).sqrt()
        }
    });
    flux(d / thick) / thick.sqrt() * dies
}

/// Points of Gauss on `0..1` and their weights.
const GAUSS: [(f64, f64); 6] = [
    (0.033_765_242_898_424, 0.085_662_246_189_585),
    (0.169_395_306_766_868, 0.180_380_786_524_069),
    (0.380_690_406_958_402, 0.233_956_967_286_346),
    (0.619_309_593_041_598, 0.233_956_967_286_346),
    (0.830_604_693_233_132, 0.180_380_786_524_069),
    (0.966_234_757_101_576, 0.085_662_246_189_585),
];

/// Parts a triangle is cut in along each side for [`Bent`].
const CUTS: usize = 4;
/// Points in them.
const SAMPLES: usize = 3 * CUTS * CUTS;

/// Flux that is not even over a triangle has an electric field that edge
/// functions do not: along the edge, and what flux there is from the edge on.
/// This is how much more, at points of equal weight, for one of flux.
pub(super) struct Bent {
    all: [[f32; 2]; SAMPLES],
    /// And at the points of [`Cell::points`].
    pub at: [Pt; 3],
}

/// How straight an edge has to be: one corner has another field.
const STRAIGHT: f64 = 0.95;

impl Bent {
    /// Of triangle `p`, which touches some of `edges`; none at a corner.
    pub(super) fn new(
        p: [Pt; 3],
        edges: &[(Pt, Pt)],
        (thick, tall): (f64, Option<f64>),
    ) -> Option<Self> {
        // away from the edge, and how far
        let from = |x: Pt| {
            let one = |&(a, b): &(Pt, Pt)| {
                let (_, d) = to_segment(x, a, b);
                let along = sub(b, a);
                let l = along[0].hypot(along[1]);
                let side = (along[0] * (x[1] - a[1]) - along[1] * (x[0] - a[0])).signum() / l;
                (d, [-along[1] * side, along[0] * side])
            };
            let all = edges.iter().map(one);
            all.min_by(|a, b| a.0.total_cmp(&b.0))
        };
        let c = [0, 1].map(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0);
        let (_, out) = from(c)?;
        // the field along the edge: all flux there is up to `d`
        let field = |x: Pt| -> Option<Pt> {
            let (d, way) = from(x)?;
            if d > 1e-9 && way[0] * out[0] + way[1] * out[1] < STRAIGHT {
                return None;
            }
            let one = |&(y, w): &(f64, f64)| w * 2.0 * y * density(d * y * y, thick, tall);
            let sum = d * GAUSS.iter().map(one).sum::<f64>();
            Some([-out[1] * sum, out[0] * sum])
        };
        let mut on = [0.0; 3];
        for (k, on) in on.iter_mut().enumerate() {
            let (a, d) = (p[k], sub(p[(k + 1) % 3], p[k]));
            for (y, w) in GAUSS {
                // closer towards both ends
                let (s, ds) = (y * y * (3.0 - 2.0 * y), 6.0 * y * (1.0 - y));
                let v = field([a[0] + s * d[0], a[1] + s * d[1]])?;
                *on += w * ds * (v[0] * d[0] + v[1] * d[1]);
            }
        }
        let whole: f64 = on.iter().sum();
        let two = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        let grad = [0, 1, 2].map(|i: usize| {
            let d = sub(p[(i + 2) % 3], p[(i + 1) % 3]);
            [-d[1] / two, d[0] / two]
        });
        let more = |x: Pt| -> Option<Pt> {
            let w = [0, 1, 2].map(|i: usize| {
                let (a, b) = (p[(i + 1) % 3], p[(i + 2) % 3]);
                cross(sub(b, a), sub(x, a)) / two
            });
            let v = field(x)?;
            Some([0, 1].map(|k| {
                let even = |e: usize| {
                    let (i, j) = (e, (e + 1) % 3);
                    on[e] * (w[i] * grad[j][k] - w[j] * grad[i][k])
                };
                (v[k] - (0..3).map(even).sum::<f64>()) / whole
            }))
        };
        let mut all = [[0.0; 2]; SAMPLES];
        for (w, to) in samples().zip(&mut all) {
            let x = [0, 1].map(|k| (0..3).map(|i| w[i] * p[i][k]).sum());
            *to = more(x)?.map(|v| v as f32);
        }
        let mut at = [[0.0; 2]; 3];
        for (x, to) in Cell::new(p).points().iter().zip(&mut at) {
            *to = more(*x)?;
        }
        Some(Self { all, at })
    }

    /// `∫` of this times another, over the triangle's `area`.
    pub(super) fn with(&self, other: &Self, area: f64) -> f64 {
        let all = self.all.iter().zip(&other.all);
        let sum: f64 = all
            .map(|(a, b)| f64::from(a[0]) * f64::from(b[0]) + f64::from(a[1]) * f64::from(b[1]))
            .sum();
        area / SAMPLES as f64 * sum
    }

    /// The same with each of triangle `p`'s three edge functions.
    pub(super) fn with_edges(&self, p: [Pt; 3]) -> [f64; 3] {
        let two = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        let grad = [0, 1, 2].map(|i: usize| {
            let d = sub(p[(i + 2) % 3], p[(i + 1) % 3]);
            [-d[1] / two, d[0] / two]
        });
        let scale = 0.5 * two.abs() / SAMPLES as f64;
        [0, 1, 2].map(|e: usize| {
            let (i, j) = (e, (e + 1) % 3);
            let one = |(w, v): ([f64; 3], &[f32; 2])| {
                let f = |k: usize| (w[i] * grad[j][k] - w[j] * grad[i][k]) * f64::from(v[k]);
                f(0) + f(1)
            };
            scale * samples().zip(&self.all).map(one).sum::<f64>()
        })
    }
}

/// Where the points are, by the triangle's corners.
fn samples() -> impl Iterator<Item = [f64; 3]> {
    let n = CUTS as f64;
    let small = (0..CUTS).flat_map(|i| (0..CUTS - i).map(move |j| (i, j)));
    small.flat_map(move |(i, j)| {
        let (i0, j0) = (i as f64, j as f64);
        let up = Some([[i0, j0], [i0 + 1.0, j0], [i0, j0 + 1.0]]);
        let down =
            (i + j + 1 < CUTS).then_some([[i0 + 1.0, j0 + 1.0], [i0, j0 + 1.0], [i0 + 1.0, j0]]);
        up.into_iter().chain(down).flat_map(move |c| {
            (0..3).map(move |k: usize| {
                let w = |m: usize| if m == k { 2.0 / 3.0 } else { 1.0 / 6.0 };
                let x = [0, 1].map(|a| (0..3).map(|m| w(m) * c[m][a]).sum::<f64>() / n);
                [1.0 - x[0] - x[1], x[0], x[1]]
            })
        })
    })
}

/// Strips a triangle beside an edge is cut in, each with about as much flux.
const STRIPS: usize = 4;

/// The flux in a triangle with its corners `d` from the edge of foil `thick`
/// thick. Between two planes, `tall` apart, it dies out.
pub(super) fn beside(p: [Pt; 3], d: [f64; 3], thick: f64, tall: Option<f64>) -> Beside {
    let area = |p: &[Pt; 3]| {
        let (a, b) = (sub(p[1], p[0]), sub(p[2], p[0]));
        0.5 * (a[0] * b[1] - a[1] * b[0]).abs()
    };
    // all at an edge: what is between is further off
    let most = d.iter().copied().fold(0.0, f64::max);
    let pieces: Vec<([Pt; 3], [f64; 3])> = if most > 1e-3 * area(&p).sqrt() {
        vec![(p, d)]
    } else {
        let c = [0, 1].map(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0);
        let high = |i: usize| {
            let e = sub(p[(i + 1) % 3], p[i]);
            2.0 / 3.0 * area(&p) / e[0].hypot(e[1])
        };
        let deep = (0..3).map(high).fold(f64::INFINITY, f64::min);
        (0..3)
            .map(|i| ([p[i], p[(i + 1) % 3], c], [0.0, 0.0, deep]))
            .collect()
    };
    let b = |d: f64| density(d, thick, tall);
    let mut parts = Vec::new();
    let (mut whole, mut squares) = (0.0, 0.0);
    for (p, d) in pieces {
        let mut order = [0, 1, 2];
        order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
        let (q, e) = (order.map(|i| p[i]), order.map(|i| d[i]));
        let (near, far) = (e[0], e[2].max(e[0] + 1e-9));
        let mix = |i: usize, j: usize, at: f64| {
            let f = ((at - e[i]) / (e[j] - e[i]).max(1e-12)).clamp(0.0, 1.0);
            [0, 1].map(|k| q[i][k] * (1.0 - f) + q[j][k] * f)
        };
        // the triangle's two points at a distance
        let cut = |at: f64| {
            let side = if at < e[1] {
                mix(0, 1, at)
            } else {
                mix(1, 2, at)
            };
            [mix(0, 2, at), side]
        };
        let a = area(&p);
        // area per distance
        let wide = |at: f64| {
            let (up, down) = ((e[1] - near).max(1e-12), (far - e[1]).max(1e-12));
            let f = if at < e[1] {
                (at - near) / up
            } else {
                (far - at) / down
            };
            2.0 * a / (far - near) * f.clamp(0.0, 1.0)
        };
        let share = |f: &dyn Fn(f64) -> f64, lo: f64, hi: f64| {
            // by doubling from far below the thickness, two points each
            let mut s = 0.0;
            let mut from = lo;
            while from < hi {
                let to = hi.min((1.6 * from).max(lo + 1e-3 * thick));
                let (m, r) = (0.5 * (from + to), 0.5 * (to - from));
                for x in [-0.577_350_269, 0.577_350_269] {
                    let d = m + x * r;
                    s += r * f(d) * wide(d);
                }
                from = to;
            }
            s
        };
        let graded = |k: usize| near + (far - near) * (k as f64 / STRIPS as f64).powi(2);
        let mut levels: Vec<f64> = (0..=STRIPS).map(graded).chain([e[1]]).collect();
        levels.sort_by(f64::total_cmp);
        levels.dedup_by(|a, b| *a - *b < 1e-3 * (far - near));
        *levels.last_mut().unwrap_or(&mut 0.0) = far;
        for w in levels.windows(2) {
            let (lo, hi) = (w[0], w[1]);
            let inside = share(&b, lo, hi);
            whole += inside;
            squares += share(&|d| crossing(d / thick) * b(d) * b(d), lo, hi);
            let ([p0, p1], [p2, p3]) = (cut(lo), cut(hi));
            let two = [[p0, p1, p3], [p0, p3, p2]];
            let sizes = two.map(|p| area(&p));
            for (p, size) in two.into_iter().zip(sizes) {
                if size > 1e-9 * a {
                    let share = inside * size / (sizes[0] + sizes[1]);
                    parts.push(Part { p, share });
                }
            }
        }
    }
    let sum: f64 = parts.iter().map(|p| p.share).sum();
    parts.iter_mut().for_each(|p| p.share /= sum);
    Beside {
        parts,
        whole,
        way: area(&p) * thick * squares / (whole * whole),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn far_from_the_edge_the_foil_is_a_sheet() {
        for x in [5.0, 20.0, 99.0] {
            assert!((crossing(x) - 1.0).abs() < 0.01 / x.sqrt(), "{x}");
            assert!((along(x) - 1.0).abs() < 0.01, "{x}");
            assert!((flux(x) * x.sqrt() - 1.0).abs() < 0.2 / x.sqrt(), "{x}");
            assert!((current2(x) * x - 1.0).abs() < 0.8 / x.sqrt(), "{x}");
        }
        // by another solution of the same maps
        for (x, s, sigma) in [(0.121, 0.955_13, 0.409_27), (0.5797, 1.069_32, 0.884_97)] {
            assert!((crossing(x) - s).abs() < 1e-3, "{}", crossing(x));
            assert!((along(x) - sigma).abs() < 1e-3, "{}", along(x));
        }
    }

    #[test]
    fn the_current_on_a_face_adds_up() {
        // ln 4πx far off, and the integral of its square
        let far = 4000.0;
        assert!((face(far) - (4.0 * PI * far).ln()).abs() < 1e-3);
        let (mut s, n) = (0.0, 4000);
        for k in 0..n {
            let x = (1.0f64 / 9.0).ln() + 9f64.ln() * (k as f64 + 0.5) / f64::from(n);
            s += current2(x.exp()) * x.exp() * 9f64.ln() / f64::from(n);
        }
        assert!((s - (face(1.0) - face(1.0 / 9.0))).abs() < 1e-4, "{s}");
    }

    #[test]
    fn a_strip_beside_an_edge_has_the_plate_s_flux() {
        // two triangles of a strip 2 high, foil 1 thick
        let (a, b, c, d) = ([0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]);
        let one = beside([a, b, c], [0.0, 0.0, 2.0], 1.0, None);
        let two = beside([b, d, c], [0.0, 2.0, 2.0], 1.0, None);
        let (mut s, n) = (0.0, 20000);
        for k in 0..n {
            let u = (f64::from(k) + 0.5) / f64::from(n);
            s += 2.0 * flux(2.0 * u * u) * 4.0 * u / f64::from(n);
        }
        let sum = one.whole + two.whole;
        assert!((sum / s - 1.0).abs() < 5e-3, "{sum} {s}");
        for x in [&one, &two] {
            let all: f64 = x.parts.iter().map(|p| p.share).sum();
            assert!((all - 1.0).abs() < 1e-12 && x.way > 0.9, "{}", x.way);
        }
    }

    #[test]
    fn parts_make_up_their_triangle() {
        use crate::kernel::curve::dist;
        use crate::sheet::field::{Cell, Side, same};
        let (a, b, c) = ([0.0, 0.0], [0.1e-3, 0.0], [0.03e-3, 0.08e-3]);
        for d in [
            [0.0, 0.0, 0.08e-3],
            [0.0, 0.05e-3, 0.08e-3],
            [0.0; 3],
            [0.0, 0.07e-3, 0.07e-3],
        ] {
            let one = beside([a, b, c], d, 35e-6, None);
            let area = |p: &[Pt; 3]| {
                let (a, b) = (sub(p[1], p[0]), sub(p[2], p[0]));
                0.5 * (a[0] * b[1] - a[1] * b[0]).abs()
            };
            let all: f64 = one.parts.iter().map(|p| area(&p.p)).sum();
            assert!((all / area(&[a, b, c]) - 1.0).abs() < 1e-9, "{d:?} {all}");
            // even flux on the parts is that of the whole
            let whole = Cell::new([a, b, c]);
            let parts = one.parts.iter().map(|p| (p.p, area(&p.p) / all));
            let cut = Cell::new([a, b, c]).of_parts(parts);
            let sides = [Side::Open { reach: 4e-3 }, Side::Cavity { h: 0.1e-3 }];
            let (v, w) = (same(&cut, &cut, &sides), same(&whole, &whole, &sides));
            assert!((v / w - 1.0).abs() < 0.05, "{d:?} {v} {w}");
            let x = [0.2e-3, 0.1e-3];
            let (g, k) = (
                cut.slope(x, sides[1], false),
                whole.slope(x, sides[1], false),
            );
            assert!(dist(g, k) < 0.05 * k[0].hypot(k[1]), "{g:?} {k:?}");
        }
    }
}
