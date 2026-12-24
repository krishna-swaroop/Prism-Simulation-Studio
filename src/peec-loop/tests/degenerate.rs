//! Touching, overlapping and coincident elements, unsupported pairs and
//! invalid input: every case is finite or a named error.

#![allow(clippy::unwrap_used, reason = "integration test crate")]

mod common;

use common::{MM, bar, barrel, rel};
use peec_loop::{Axis, Bar, Barrel, Element, KernelError, Method, evaluate};

fn filament(start: [f64; 3], len: f64, axis: Axis) -> Element {
    Bar::filament(start, len, axis).unwrap().into()
}

#[test]
fn collinear_filaments_overlapping_are_singular_and_end_to_end_finite() {
    let a = filament([0.0; 3], MM, Axis::X);
    let overlapping = filament([0.5 * MM, 0.0, 0.0], MM, Axis::X);
    assert!(matches!(
        evaluate(&a, &overlapping),
        Err(KernelError::Singular(_))
    ));
    let touching = filament([MM, 0.0, 0.0], 2.0 * MM, Axis::X);
    let at_zero = evaluate(&a, &touching).unwrap().value;
    assert!(at_zero.is_finite() && at_zero > 0.0);
    // The limit is continuous: a lateral offset of 1e-9 mm changes it by O(d ln d).
    let near = filament([MM, 1e-12, 0.0], 2.0 * MM, Axis::X);
    assert!(rel(evaluate(&a, &near).unwrap().value, at_zero) <= 1e-8);
}

#[test]
fn coincident_boxes_give_the_self_term() {
    for e in [
        bar([0.0; 3], [MM, 0.2 * MM, 0.035 * MM], Axis::X),
        bar([0.0; 3], [MM, MM, 0.0], Axis::Y),
    ] {
        let copy = e;
        let v = evaluate(&e, &copy).unwrap();
        assert!(v.value.is_finite() && v.value > 0.0);
        assert_eq!(v.method, Method::ClosedForm);
    }
}

#[test]
fn barrels_overlapping_off_axis_are_unsupported() {
    let a = barrel([0.0, 0.0], [0.0, MM], 0.05 * MM, 0.1 * MM);
    let b = barrel([0.15 * MM, 0.0], [0.0, MM], 0.05 * MM, 0.1 * MM);
    assert!(matches!(evaluate(&a, &b), Err(KernelError::Unsupported(_))));
    // A vertical filament inside the annulus but off its axis is the same case.
    let f = filament([0.07 * MM, 0.0, 0.0], MM, Axis::Z);
    assert!(matches!(evaluate(&a, &f), Err(KernelError::Unsupported(_))));
}

#[test]
fn touching_barrels_are_finite_and_continuous() {
    let a = barrel([0.0, 0.0], [0.0, MM], 0.05 * MM, 0.1 * MM);
    let touching = evaluate(&a, &barrel([0.2 * MM, 0.0], [0.0, MM], 0.05 * MM, 0.1 * MM)).unwrap();
    let close = evaluate(
        &a,
        &barrel(
            [0.2 * MM * (1.0 + 1e-9), 0.0],
            [0.0, MM],
            0.05 * MM,
            0.1 * MM,
        ),
    )
    .unwrap();
    assert!(touching.value.is_finite() && touching.error_bound.is_finite());
    assert!(rel(touching.value, close.value) <= touching.error_bound + 1e-8);
}

#[test]
fn vertical_boxes_near_barrels_need_a_filament() {
    let a = barrel([0.0, 0.0], [0.0, MM], 0.05 * MM, 0.1 * MM);
    let slab = bar([0.3 * MM, 0.0, 0.0], [0.4 * MM, 0.1 * MM, MM], Axis::Z);
    assert!(matches!(
        evaluate(&a, &slab),
        Err(KernelError::Unsupported(_))
    ));
    let wire = filament([0.3 * MM, 0.0, 0.0], MM, Axis::Z);
    assert_eq!(evaluate(&a, &wire).unwrap().method, Method::RingSeries);
    // Far away the expansion covers any shape.
    let far = bar([30.0 * MM, 0.0, 0.0], [30.1 * MM, 0.1 * MM, MM], Axis::Z);
    assert_eq!(evaluate(&a, &far).unwrap().method, Method::FarField);
}

#[test]
fn perpendicular_currents_give_zero() {
    let x = bar([0.0; 3], [MM, MM, 0.0], Axis::X);
    let y = bar([0.0; 3], [MM, MM, 0.0], Axis::Y);
    let v = barrel([0.5 * MM, 0.5 * MM], [0.0, MM], 0.0, 0.1 * MM);
    for (a, b) in [(&x, &y), (&x, &v), (&v, &y)] {
        let e = evaluate(a, b).unwrap();
        assert_eq!((e.value, e.method), (0.0, Method::Perpendicular));
    }
}

#[test]
fn invalid_elements_are_rejected() {
    let bad = KernelError::InvalidElement("");
    let kind = |r: Result<Bar, KernelError>| {
        std::mem::discriminant(&r.unwrap_err()) == std::mem::discriminant(&bad)
    };
    assert!(kind(Bar::new([0.0; 3], [0.0, 1.0, 1.0], Axis::X)));
    assert!(kind(Bar::new([0.0; 3], [1.0, -1.0, 1.0], Axis::X)));
    assert!(kind(Bar::new([f64::NAN, 0.0, 0.0], [1.0; 3], Axis::X)));
    assert!(Barrel::new([0.0; 2], [0.0, 1.0], 0.2, 0.1).is_err());
    assert!(Barrel::new([0.0; 2], [1.0, 1.0], 0.0, 0.1).is_err());
    assert!(Barrel::new([0.0; 2], [0.0, 1.0], 0.0, 0.0).is_err());
}
