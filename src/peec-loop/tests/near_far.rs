//! Near/far switch, far-field error bounds, and convergence of the
//! numerical parts against closed forms.

#![allow(clippy::unwrap_used, reason = "integration test crate")]

mod common;

use common::{MM, UM, bar, barrel, rel};
use peec_loop::{Axis, Bar, Element, MU0, Method, evaluate, evaluate_exact, evaluate_far_field};

/// Shapes swept along three directions; each is paired with a copy of
/// itself shifted by `t * direction`.
fn shapes() -> Vec<(&'static str, Element)> {
    vec![
        ("cube", bar([0.0; 3], [MM; 3], Axis::X)),
        (
            "track bar",
            bar([0.0; 3], [MM, 0.2 * MM, 35.0 * UM], Axis::X),
        ),
        (
            "sheet cell",
            bar([0.0; 3], [0.5 * MM, 0.5 * MM, 0.0], Axis::X),
        ),
        (
            "filament",
            Bar::filament([0.0; 3], MM, Axis::X).unwrap().into(),
        ),
        (
            "barrel annulus",
            barrel([0.0, 0.0], [0.0, 0.3 * MM], 0.075 * MM, 0.1 * MM),
        ),
        (
            "barrel tube",
            barrel([0.0, 0.0], [0.0, 1.6 * MM], 0.15 * MM, 0.15 * MM),
        ),
    ]
}

fn shifted(e: &Element, d: [f64; 3]) -> Element {
    match e {
        Element::Bar(b) => {
            let (lo, hi) = (b.min(), b.max());
            bar(
                [0, 1, 2].map(|k| lo[k] + d[k]),
                [0, 1, 2].map(|k| hi[k] + d[k]),
                b.axis(),
            )
        }
        Element::Barrel(r) => {
            let (c, z) = (r.centre(), r.z());
            barrel(
                [c[0] + d[0], c[1] + d[1]],
                [z[0] + d[2], z[1] + d[2]],
                r.r_inner(),
                r.r_outer(),
            )
        }
    }
}

const DIRECTIONS: [[f64; 3]; 3] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.577_350_269_189_625_8; 3],
];

/// Across the switch to the far field the two routes agree within the sum
/// of their stated bounds. The largest jump over all shapes and directions
/// is printed: about 1e-12 for cubes, sheets, filaments and barrels; about
/// 2e-9 for a 35 um thick track, where the closed form's cancellation (it
/// grows with distance over the thinnest extent) meets an expansion whose
/// bound is still of that size. The limit is set at 1e-8 to catch regressions.
#[test]
fn near_far_switch_is_continuous() {
    let mut worst = 0.0_f64;
    for (name, e) in shapes() {
        for dir in DIRECTIONS {
            let mut t = 1.5 * MM;
            let mut switched = false;
            while t < 0.2 {
                let other = shifted(&e, dir.map(|v| v * t));
                let policy = evaluate(&e, &other).unwrap();
                if policy.method == Method::FarField && !switched {
                    switched = true;
                    let exact = evaluate_exact(&e, &other).unwrap();
                    let jump = rel(exact.value, policy.value);
                    assert!(
                        jump <= exact.error_bound + policy.error_bound,
                        "{name} {dir:?}: jump {jump:e}"
                    );
                    println!(
                        "{name:15} dir {dir:?}: switch at {:.2} mm, jump {jump:.1e}",
                        t / MM
                    );
                    worst = worst.max(jump);
                }
                t *= 1.05;
            }
            assert!(switched, "{name} {dir:?} never switched to the far field");
        }
    }
    println!("largest jump across the switch: {worst:.1e}");
    assert!(worst <= 1e-8);
}

/// Where the exact route is accurate, the expansion's error stays within its
/// stated bound at every order the policy picks and at the highest order.
#[test]
fn far_field_error_is_within_its_bound() {
    for (name, e) in shapes() {
        for dir in DIRECTIONS {
            for t in [3.0 * MM, 4.0 * MM, 6.0 * MM] {
                let other = shifted(&e, dir.map(|v| v * t));
                let Ok(far) = evaluate_far_field(&e, &other) else {
                    continue;
                };
                let exact = evaluate_exact(&e, &other).unwrap();
                let err = rel(far.value, exact.value);
                let allowed = far.error_bound + exact.error_bound;
                assert!(
                    err <= allowed,
                    "{name} {dir:?} t {t}: error {err:e} bound {:e}",
                    far.error_bound
                );
            }
        }
    }
}

fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut d = 1.0;
            for _ in 0..60 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let kf = k as f64;
                    (p0, p1) = (p1, ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf);
                }
                d = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                x -= p1 / d;
            }
            (x, 2.0 / ((1.0 - x * x) * d * d))
        })
        .collect()
}

/// Tensor Gauss-Legendre over the four transverse coordinates of two bars,
/// with the axial double integral in closed form (Grover), converges to the
/// Hoer-Love closed form.
#[test]
fn transverse_gauss_quadrature_converges_to_closed_form() {
    let (a, b) = (
        ([0.0, 2.0 * MM], [0.0, MM], [0.0, 0.5 * MM]),
        ([MM, 3.0 * MM], [1.5 * MM, 2.5 * MM], [0.2 * MM, 0.4 * MM]),
    );
    let ea = bar([a.0[0], a.1[0], a.2[0]], [a.0[1], a.1[1], a.2[1]], Axis::X);
    let eb = bar([b.0[0], b.1[0], b.2[0]], [b.0[1], b.1[1], b.2[1]], Axis::X);
    let closed = evaluate_exact(&ea, &eb).unwrap().value;
    let g = |s: f64, d: f64| s * (s / d).asinh() - s.hypot(d);
    let fil = |d: f64| {
        g(b.0[1] - a.0[0], d) - g(b.0[1] - a.0[1], d) - g(b.0[0] - a.0[0], d)
            + g(b.0[0] - a.0[1], d)
    };
    let mut errors = Vec::new();
    for n in [2, 4, 8, 12] {
        let rule = gauss_legendre(n);
        let map = |lo: f64, hi: f64| {
            rule.iter()
                .map(move |&(x, w)| (0.5 * (hi - lo) * x + 0.5 * (hi + lo), 0.5 * w))
                .collect::<Vec<_>>()
        };
        let (ya, za, yb, zb) = (
            map(a.1[0], a.1[1]),
            map(a.2[0], a.2[1]),
            map(b.1[0], b.1[1]),
            map(b.2[0], b.2[1]),
        );
        let mut sum = 0.0;
        for &(y1, w1) in &ya {
            for &(z1, w2) in &za {
                for &(y2, w3) in &yb {
                    sum += zb
                        .iter()
                        .map(|&(z2, w4)| w1 * w2 * w3 * w4 * fil((y2 - y1).hypot(z2 - z1)))
                        .sum::<f64>();
                }
            }
        }
        errors.push(rel(MU0 / (4.0 * std::f64::consts::PI) * sum, closed));
    }
    println!("tensor Gauss errors for n = 2, 4, 8, 12: {errors:?}");
    assert!(errors.windows(2).all(|w| w[1] < w[0] || w[1] < 1e-14));
    assert!(errors[3] <= 1e-12);
}

/// Long thin tube: the coaxial route against the thin-wire closed form
/// `mu0/(2 pi) [l ln(2l/r) - l + 4r/pi] + O(r^2/l)` (angular mean of
/// `d` over the ring is `4r/pi`).
#[test]
fn coaxial_tube_tends_to_thin_wire_form() {
    for ratio in [1e-2, 1e-3, 1e-4] {
        let (l, r) = (MM, ratio * MM);
        let tube = barrel([0.0, 0.0], [0.0, l], r, r);
        let e = evaluate(&tube, &tube).unwrap();
        let form = MU0 / (2.0 * std::f64::consts::PI)
            * (l * (2.0 * l / r).ln() - l + 4.0 * r / std::f64::consts::PI);
        let err = rel(e.value, form);
        println!("r/l {ratio:e}: relative difference {err:.1e}");
        assert!(err <= ratio * ratio, "r/l {ratio}: {err:e}");
    }
}

/// The transverse series for disjoint barrels holds against the tensor
/// oracle (fixture rows in `pairs.rs`); here, the value grows smoothly as two
/// barrels approach touching and stays finite there, with a finite bound.
#[test]
fn ring_series_is_finite_up_to_touching() {
    let (ri, ro, l) = (0.075 * MM, 0.1 * MM, 0.3 * MM);
    let a = barrel([0.0, 0.0], [0.0, l], ri, ro);
    let mut last = 0.0;
    for factor in [3.0, 1.5, 1.1, 1.01, 1.0] {
        let b = barrel([2.0 * ro * factor, 0.0], [0.0, l], ri, ro);
        let e = evaluate(&a, &b).unwrap();
        assert_eq!(e.method, Method::RingSeries);
        assert!(e.value.is_finite() && e.error_bound.is_finite());
        println!(
            "D = {factor} (ro_a + ro_b): value {:.6e}, bound {:.1e}",
            e.value, e.error_bound
        );
        assert!(e.value > last, "mutual grows as the barrels approach");
        last = e.value;
    }
}
