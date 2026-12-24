//! Every pair type against the quadrature oracle fixtures, including touching,
//! overlapping, coplanar and coincident configurations.

#![allow(clippy::unwrap_used, reason = "integration test crate")]

mod common;

use common::{bar_on, cylinder, fixture, rel};
use peec_loop::{Axis, Method, evaluate};

/// The oracle integrates adaptively to 1e-12 relative per level; this is
/// the tolerance the kernels must meet against it.
const ORACLE_TOL: f64 = 1e-10;

#[test]
fn box_pairs_match_quadrature_on_every_axis() {
    let mut worst = 0.0_f64;
    for (i, row) in fixture("box-pairs").iter().enumerate() {
        for axis in [Axis::X, Axis::Y, Axis::Z] {
            let (a, b) = (bar_on(&row[..6], axis), bar_on(&row[6..12], axis));
            let e = evaluate(&a, &b).unwrap();
            let err = rel(e.value, row[12]);
            worst = worst.max(err);
            println!(
                "row {i} axis {axis:?}: error {err:e} bound {:e}",
                e.error_bound
            );
            assert!(
                err <= ORACLE_TOL,
                "row {i} axis {axis:?}: {} vs {} ({err:e})",
                e.value,
                row[12]
            );
        }
    }
    println!("box pairs: worst relative error against quadrature {worst:e}");
}

#[test]
fn barrel_pairs_match_quadrature() {
    let mut worst = 0.0_f64;
    for (i, row) in fixture("barrel-pairs").iter().enumerate() {
        let (a, b) = (cylinder(&row[..6]), cylinder(&row[6..12]));
        let e = evaluate(&a, &b).unwrap();
        assert!(
            matches!(
                e.method,
                Method::Coaxial | Method::RingSeries | Method::FarField
            ),
            "row {i}: {:?}",
            e.method
        );
        let err = rel(e.value, row[12]);
        worst = worst.max(err);
        assert!(
            err <= ORACLE_TOL.max(e.error_bound),
            "row {i}: {} vs {} ({err:e}, bound {:e})",
            e.value,
            row[12],
            e.error_bound
        );
        assert!(e.error_bound <= 1e-11, "row {i}: bound {}", e.error_bound);
    }
    println!("barrel pairs: worst relative error against quadrature {worst:e}");
}
