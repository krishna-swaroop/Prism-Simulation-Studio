//! Network conversions against hand-computed one- and two-port values and
//! round-trip identities.

#![allow(clippy::unwrap_used, reason = "integration test crate")]

use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;
use sim_numerics::network::{NetworkData, ParameterKind, convert};
use std::f64::consts::TAU;

use ParameterKind::{S, Y, Z};

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn m1(a: Complex64) -> CMatrix {
    CMatrix::from_fn(1, |_, _| a)
}

fn m2(a: Complex64, b: Complex64, d: Complex64, e: Complex64) -> CMatrix {
    CMatrix::from_fn(2, |i, j| [a, b, d, e][2 * i + j])
}

/// Largest entry modulus of `a − b`.
fn apart(a: &CMatrix, b: &CMatrix) -> f64 {
    let pairs = a.as_slice().iter().zip(b.as_slice());
    pairs.map(|(x, y)| (x - y).norm()).fold(0.0, f64::max)
}

fn close(a: Complex64, b: Complex64, tol: f64) -> bool {
    (a - b).norm() <= tol * b.norm().max(1.0)
}

#[test]
fn series_rlc_one_port() {
    let (r, l, cap): (f64, f64, f64) = (10.0, 1e-9, 1e-9);
    // At resonance Z = R, so S11 = (10 - 50) / (10 + 50) = -2/3.
    let f0 = 1.0 / (TAU * (l * cap).sqrt());
    for (f, expected) in [(f0, Some(c(-2.0 / 3.0, 0.0))), (1e6, None), (1e9, None)] {
        let w = TAU * f;
        let z = c(r, w * l) + c(1.0, 0.0) / c(0.0, w * cap);
        let zm = m1(z);
        let s = convert(&zm, Z, S, &[50.0]).unwrap().get(0, 0);
        assert!(close(s, (z - 50.0) / (z + 50.0), 1e-12));
        if let Some(e) = expected {
            assert!(close(s, e, 1e-9), "{s}");
        }
        let y = convert(&zm, Z, Y, &[50.0]).unwrap().get(0, 0);
        assert!(close(y, c(1.0, 0.0) / z, 1e-12));
    }
}

#[test]
fn matched_and_short_and_open_one_port() {
    let z = m1;
    assert!(close(
        convert(&z(c(75.0, 0.0)), Z, S, &[75.0]).unwrap().get(0, 0),
        c(0.0, 0.0),
        1e-15
    ));
    assert!(close(
        convert(&z(c(0.0, 0.0)), Z, S, &[50.0]).unwrap().get(0, 0),
        c(-1.0, 0.0),
        1e-15
    ));
    // Open: Y = 0 -> S = +1; Z of an open does not exist.
    assert!(close(
        convert(&z(c(0.0, 0.0)), Y, S, &[50.0]).unwrap().get(0, 0),
        c(1.0, 0.0),
        1e-15
    ));
    assert!(convert(&z(c(1.0, 0.0)), S, Z, &[50.0]).is_err());
}

#[test]
fn series_resistor_two_port() {
    // Zs = 100 between port 1 and port 2, Z0 = 50:
    // S11 = Zs / (Zs + 2 Z0) = 0.5, S21 = 2 Z0 / (Zs + 2 Z0) = 0.5.
    let g = c(1.0 / 100.0, 0.0);
    let y = m2(g, -g, -g, g);
    let s = convert(&y, Y, S, &[50.0, 50.0]).unwrap();
    let expected = m2(c(0.5, 0.0), c(0.5, 0.0), c(0.5, 0.0), c(0.5, 0.0));
    assert!(apart(&s, &expected) < 1e-15);
    // A series element has no Z matrix.
    assert!(convert(&y, Y, Z, &[50.0, 50.0]).is_err());
    assert!(convert(&s, S, Z, &[50.0, 50.0]).is_err());
}

#[test]
fn series_resistor_unequal_references() {
    // Zs = 25, Z01 = 50, Z02 = 25:
    // S11 = (Zs + Z02 - Z01) / (Zs + Z01 + Z02) = 0,
    // S22 = (Zs + Z01 - Z02) / 100 = 0.5,
    // S21 = 2 sqrt(Z01 Z02) / (Zs + Z01 + Z02) = sqrt(1250) / 50.
    let g = c(1.0 / 25.0, 0.0);
    let y = m2(g, -g, -g, g);
    let s = convert(&y, Y, S, &[50.0, 25.0]).unwrap();
    let s21 = c(1250f64.sqrt() / 50.0, 0.0);
    let expected = m2(c(0.0, 0.0), s21, s21, c(0.5, 0.0));
    assert!(apart(&s, &expected) < 1e-15, "{s:?}");
}

#[test]
fn shunt_resistor_two_port() {
    // R = 25 to ground shared by both ports, Z0 = 50:
    // S11 = -Z0 / (2R + Z0) = -0.5, S21 = 2R / (2R + Z0) = 0.5.
    let r = c(25.0, 0.0);
    let z = m2(r, r, r, r);
    let s = convert(&z, Z, S, &[50.0, 50.0]).unwrap();
    let expected = m2(c(-0.5, 0.0), c(0.5, 0.0), c(0.5, 0.0), c(-0.5, 0.0));
    assert!(apart(&s, &expected) < 1e-15);
    assert!(convert(&z, Z, Y, &[50.0, 50.0]).is_err());
    // Back from S to Z recovers the shunt.
    assert!(apart(&convert(&s, S, Z, &[50.0, 50.0]).unwrap(), &z) < 1e-12);
}

/// A deterministic, passive-like, non-symmetric 4-port impedance matrix.
fn sample_z(scale: f64) -> CMatrix {
    CMatrix::from_fn(4, |i, j| {
        let k = (i * 4 + j) as f64;
        let off = c((0.37 * k).sin(), (0.91 * k).cos()) * 3.0;
        if i == j {
            (c(20.0 + 7.0 * i as f64, 5.0 - 3.0 * j as f64) + off) * scale
        } else {
            off * scale
        }
    })
}

#[test]
fn conversion_identities() {
    let refs = [50.0, 75.0, 10.0, 1e3];
    for scale in [1e-3, 1.0, 1e3] {
        let z = sample_z(scale);
        let tol = 1e-12;
        let s = convert(&z, Z, S, &refs).unwrap();
        let y = convert(&z, Z, Y, &refs).unwrap();
        let z_from_s = convert(&s, S, Z, &refs).unwrap();
        let z_from_y = convert(&y, Y, Z, &refs).unwrap();
        let s_from_y = convert(&y, Y, S, &refs).unwrap();
        let y_from_s = convert(&s, S, Y, &refs).unwrap();
        assert!(apart(&z_from_s, &z) <= tol * z.max_abs(), "Z-S-Z {scale}");
        assert!(apart(&z_from_y, &z) <= tol * z.max_abs(), "Z-Y-Z {scale}");
        assert!(apart(&s_from_y, &s) <= tol, "S(Y) vs S(Z) {scale}");
        assert!(
            apart(&y_from_s, &y) <= tol * y.max_abs(),
            "Y(S) vs Y(Z) {scale}"
        );
    }
}

#[test]
fn network_data_converts_every_frequency_and_names_the_failure() {
    let r = c(25.0, 0.0);
    let good = sample_z(1.0);
    let shunt = CMatrix::from_fn(4, |_, _| r);
    let data = NetworkData::new(Z, vec![50.0; 4], vec![1e6, 2e6], vec![good, shunt]).unwrap();
    let s = data.to_kind(S).unwrap();
    assert_eq!(s.kind, S);
    let back = s.to_kind(Z).unwrap();
    for (a, b) in back.matrices.iter().zip(&data.matrices) {
        assert!(apart(a, b) <= 1e-12 * b.max_abs());
    }
    let err = data.to_kind(Y).unwrap_err().to_string();
    assert!(err.contains("frequency index 1"), "{err}");
}

#[test]
fn network_data_rejects_bad_sets() {
    let m = CMatrix::identity(2);
    assert!(NetworkData::new(S, vec![], vec![], vec![]).is_err());
    assert!(NetworkData::new(S, vec![50.0, -1.0], vec![1.0], vec![m.clone()]).is_err());
    assert!(
        NetworkData::new(S, vec![50.0; 2], vec![2.0, 1.0], vec![m.clone(), m.clone()]).is_err()
    );
    assert!(NetworkData::new(S, vec![50.0; 3], vec![1.0], vec![m.clone()]).is_err());
    assert!(NetworkData::new(S, vec![50.0; 2], vec![1.0, 2.0], vec![m]).is_err());
}
