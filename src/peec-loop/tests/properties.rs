//! Symmetry, positivity, positive definiteness, scaling and additivity.

#![allow(clippy::unwrap_used, reason = "integration test crate")]

mod common;

use common::{MM, UM, bar, barrel, rel};
use peec_loop::{Axis, Bar, Element, KernelError, evaluate};

/// A mixed set: bars, sheets and filaments along every axis, barrels and a
/// vertical filament, near and far from each other.
fn mixed() -> Vec<Element> {
    let mut out = vec![
        bar([0.0; 3], [MM, 0.2 * MM, 35.0 * UM], Axis::X),
        bar(
            [0.3 * MM, 0.1 * MM, 0.0],
            [1.4 * MM, 0.3 * MM, 35.0 * UM],
            Axis::X,
        ),
        bar([0.0, 0.5 * MM, 0.0], [0.4 * MM, 0.9 * MM, 0.0], Axis::X),
        bar([0.0, 0.5 * MM, 0.0], [0.4 * MM, 0.9 * MM, 0.0], Axis::Y),
        bar(
            [2.0 * MM, 0.0, 0.1 * MM],
            [2.5 * MM, 0.5 * MM, 0.1 * MM],
            Axis::Y,
        ),
        bar([0.0, 0.0, 0.0], [0.0, 0.0, MM], Axis::Z),
        barrel([0.2 * MM, 0.2 * MM], [0.0, 0.8 * MM], 0.075 * MM, 0.1 * MM),
        barrel(
            [0.2 * MM, 0.2 * MM],
            [0.8 * MM, 1.6 * MM],
            0.075 * MM,
            0.1 * MM,
        ),
        barrel([0.7 * MM, 0.2 * MM], [0.0, 1.6 * MM], 0.15 * MM, 0.15 * MM),
        barrel([9.0 * MM, 4.0 * MM], [0.0, 1.6 * MM], 0.0, 0.1 * MM),
        bar(
            [20.0 * MM, 0.0, 0.0],
            [21.0 * MM, 1.0 * MM, 35.0 * UM],
            Axis::X,
        ),
    ];
    out.push(
        Bar::filament([0.0, 2.0 * MM, 0.0], MM, Axis::X)
            .unwrap()
            .into(),
    );
    out
}

#[test]
fn mutual_is_symmetric_bit_for_bit() {
    let set = mixed();
    for a in &set {
        for b in &set {
            let (ab, ba) = (evaluate(a, b), evaluate(b, a));
            match (ab, ba) {
                (Ok(x), Ok(y)) => assert_eq!(x.value.to_bits(), y.value.to_bits(), "{a:?} {b:?}"),
                (x, y) => assert_eq!(x, y),
            }
        }
    }
}

#[test]
fn self_terms_are_positive_and_mutuals_obey_cauchy_schwarz() {
    let set: Vec<Element> = mixed()
        .into_iter()
        .filter(|e| !matches!(e, Element::Bar(b) if b.is_filament()))
        .collect();
    let selfs: Vec<f64> = set.iter().map(|e| evaluate(e, e).unwrap().value).collect();
    assert!(selfs.iter().all(|&v| v > 0.0));
    for (i, a) in set.iter().enumerate() {
        for (j, b) in set.iter().enumerate() {
            let m = evaluate(a, b).unwrap().value;
            assert!(m * m <= selfs[i] * selfs[j] * (1.0 + 1e-12), "{i} {j}");
        }
    }
}

/// Cholesky factorisation; returns the smallest pivot.
fn cholesky_min_pivot(m: &[Vec<f64>]) -> f64 {
    let n = m.len();
    let mut l = vec![vec![0.0; n]; n];
    let mut min = f64::INFINITY;
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            if i == j {
                let d = m[i][i] - s;
                min = min.min(d / m[i][i]);
                l[i][i] = d.max(0.0).sqrt();
            } else {
                l[i][j] = (m[i][j] - s) / l[j][j];
            }
        }
    }
    min
}

fn matrix(set: &[Element]) -> Vec<Vec<f64>> {
    set.iter()
        .map(|a| set.iter().map(|b| evaluate(a, b).unwrap().value).collect())
        .collect()
}

#[test]
fn partial_inductance_matrices_are_positive_definite() {
    // 5 x 5 grid of touching sheet cells, x-directed current, plus a track
    // above it and a narrow strip beside it.
    let h = 0.2 * MM;
    let mut set: Vec<Element> = (0..25)
        .map(|k| {
            let (i, j) = ((k % 5) as f64, (k / 5) as f64);
            bar(
                [i * h, j * h, 0.0],
                [(i + 1.0) * h, (j + 1.0) * h, 0.0],
                Axis::X,
            )
        })
        .collect();
    set.push(bar(
        [0.0, 0.4 * MM, 0.1 * MM],
        [MM, 0.6 * MM, 0.135 * MM],
        Axis::X,
    ));
    set.push(bar([0.0, 1.3 * MM, 0.0], [MM, 1.31 * MM, 0.0], Axis::X));
    let pivot = cholesky_min_pivot(&matrix(&set));
    println!("sheet grid: smallest relative pivot {pivot:.3e}");
    assert!(pivot > 0.0);
    // A via of six stacked barrel segments and three neighbours.
    let mut vias: Vec<Element> = (0..6)
        .map(|k| {
            barrel(
                [0.0, 0.0],
                [k as f64 * 0.2 * MM, (k + 1) as f64 * 0.2 * MM],
                0.075 * MM,
                0.1 * MM,
            )
        })
        .collect();
    for x in [0.5, 1.0, 3.0] {
        vias.push(barrel([x * MM, 0.0], [0.0, 1.2 * MM], 0.15 * MM, 0.15 * MM));
    }
    let pivot = cholesky_min_pivot(&matrix(&vias));
    println!("via stack: smallest relative pivot {pivot:.3e}");
    assert!(pivot > 0.0);
}

fn scaled(e: &Element, s: f64) -> Element {
    match e {
        Element::Bar(b) => bar(b.min().map(|v| v * s), b.max().map(|v| v * s), b.axis()),
        Element::Barrel(r) => barrel(
            r.centre().map(|v| v * s),
            r.z().map(|v| v * s),
            r.r_inner() * s,
            r.r_outer() * s,
        ),
    }
}

#[test]
fn values_scale_linearly_with_size() {
    let set = mixed();
    for s in [2.0, 1000.0] {
        for a in &set {
            for b in &set {
                let (Ok(base), Ok(big)) = (evaluate(a, b), evaluate(&scaled(a, s), &scaled(b, s)))
                else {
                    continue;
                };
                if base.value != 0.0 {
                    let tol = 1e-12 + 4.0 * (base.error_bound + big.error_bound);
                    assert!(rel(big.value, s * base.value) <= tol, "{a:?} {b:?} x{s}");
                }
            }
        }
    }
}

/// `L(whole) = a^2 L(p) + b^2 L(q) + 2 a b M(p, q)` with `a`, `b` the shares
/// of the current: 1 and 1 for a split along the current, the area
/// fractions for a split across it (uniform current density).
#[test]
fn self_inductance_is_additive_over_a_split() {
    let f = |a: &Element, b: &Element| evaluate(a, b).unwrap().value;
    let check = |whole: Element, p: Element, q: Element, (a, b): (f64, f64)| {
        let parts = a * a * f(&p, &p) + b * b * f(&q, &q) + 2.0 * a * b * f(&p, &q);
        assert!(
            rel(f(&whole, &whole), parts) <= 1e-12,
            "{whole:?}: {:e}",
            rel(f(&whole, &whole), parts)
        );
    };
    let (l, w, t) = (MM, 0.2 * MM, 35.0 * UM);
    let whole = bar([0.0; 3], [l, w, t], Axis::X);
    check(
        whole,
        bar([0.0; 3], [0.4 * l, w, t], Axis::X),
        bar([0.4 * l, 0.0, 0.0], [l, w, t], Axis::X),
        (1.0, 1.0),
    );
    check(
        whole,
        bar([0.0; 3], [l, 0.3 * w, t], Axis::X),
        bar([0.0, 0.3 * w, 0.0], [l, w, t], Axis::X),
        (0.3, 0.7),
    );
    check(
        whole,
        bar([0.0; 3], [l, w, 0.4 * t], Axis::X),
        bar([0.0, 0.0, 0.4 * t], [l, w, t], Axis::X),
        (0.4, 0.6),
    );
    let sheet = bar([0.0; 3], [l, w, 0.0], Axis::X);
    check(
        sheet,
        bar([0.0; 3], [l, 0.5 * w, 0.0], Axis::X),
        bar([0.0, 0.5 * w, 0.0], [l, w, 0.0], Axis::X),
        (0.5, 0.5),
    );
    let (ri, ro) = (0.075 * MM, 0.1 * MM);
    let via = barrel([0.0; 2], [0.0, l], ri, ro);
    check(
        via,
        barrel([0.0; 2], [0.0, 0.3 * l], ri, ro),
        barrel([0.0; 2], [0.3 * l, l], ri, ro),
        (1.0, 1.0),
    );
    // Radial split of an annulus into two coaxial annuli.
    let rm = 0.09 * MM;
    let (a1, a2) = (
        (rm * rm - ri * ri) / (ro * ro - ri * ri),
        (ro * ro - rm * rm) / (ro * ro - ri * ri),
    );
    let (inner, outer) = (
        barrel([0.0; 2], [0.0, l], ri, rm),
        barrel([0.0; 2], [0.0, l], rm, ro),
    );
    let whole = barrel([0.0; 2], [0.0, l], ri, ro);
    let parts = a1 * a1 * f(&inner, &inner)
        + a2 * a2 * f(&outer, &outer)
        + 2.0 * a1 * a2 * f(&inner, &outer);
    assert!(rel(f(&whole, &whole), parts) <= 1e-12);
}

#[test]
fn filament_self_term_is_singular() {
    let fil: Element = Bar::filament([0.0; 3], MM, Axis::X).unwrap().into();
    assert!(matches!(
        evaluate(&fil, &fil),
        Err(KernelError::Singular(_))
    ));
}
