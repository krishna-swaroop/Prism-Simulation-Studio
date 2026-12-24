//! Touchstone files: the rules that differ between versions, and malformed
//! files, which fail with an error and never a panic.

#![allow(clippy::unwrap_used, reason = "integration test crate")]

use sim_numerics::Complex64;
use sim_numerics::network::NetworkData;
use sim_numerics::touchstone::{TouchstoneError, parse};

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn z11(t: &NetworkData, k: usize) -> Complex64 {
    t.matrices[k].get(0, 0)
}

#[test]
fn version_1_z_is_normalised_and_version_2_is_not() {
    // 0.5 at 0 deg normalised to R 40 is 20 ohms; the 2.0 file states 20.
    let v1 = parse("# MHz Z MA R 40\n100 0.5 0\n200 0.25 -90\n", Some(1)).unwrap();
    let v2 = parse(
        "[Version] 2.0\n# MHz Z MA\n[Number of Ports] 1\n[Number of Frequencies] 2\n\
         [Reference] 40\n[Network Data]\n100 20 0\n200 10 -90\n[End]\n",
        None,
    )
    .unwrap();
    assert!((z11(&v1, 0) - c(20.0, 0.0)).norm() < 1e-12);
    assert!((z11(&v1, 1) - c(0.0, -10.0)).norm() < 1e-12);
    assert_eq!(v1.reference_ohm, v2.reference_ohm);
    assert!((z11(&v2, 0) - c(20.0, 0.0)).norm() < 1e-12);
    assert!((z11(&v2, 1) - c(0.0, -10.0)).norm() < 1e-12);
    assert_eq!(v1.frequencies_hz, vec![100e6, 200e6]);
}

#[test]
fn version_1_y_is_normalised() {
    // y = 2 normalised to R 50 is 2 / 50 = 0.04 S.
    let t = parse("# Hz Y RI R 50\n1 2 0\n", Some(1)).unwrap();
    assert!((z11(&t, 0) - c(0.04, 0.0)).norm() < 1e-15);
}

#[test]
fn two_port_orders() {
    // Version 1: N11 N21 N12 N22.
    let v1 = parse("# Hz S RI\n1 11 0 21 0 12 0 22 0\n", Some(2)).unwrap();
    let head = "[Version] 2.0\n# Hz S RI\n[Number of Ports] 2\n[Number of Frequencies] 1\n";
    let v2a = parse(
        &format!("{head}[Two-Port Data Order] 12_21\n[Network Data]\n1 11 0 12 0 21 0 22 0\n"),
        None,
    )
    .unwrap();
    let v2b = parse(
        &format!("{head}[Two-Port Data Order] 21_12\n[Network Data]\n1 11 0 21 0 12 0 22 0\n"),
        None,
    )
    .unwrap();
    for t in [&v1, &v2a, &v2b] {
        let m = &t.matrices[0];
        assert_eq!(m.get(0, 1), c(12.0, 0.0));
        assert_eq!(m.get(1, 0), c(21.0, 0.0));
    }
}

#[test]
fn decibel_angle_values() {
    let t = parse(
        "# GHz S DB R 50\n1 0 90\n2 -6.020599913279624 180\n",
        Some(1),
    )
    .unwrap();
    assert!((z11(&t, 0) - c(0.0, 1.0)).norm() < 1e-15);
    assert!((z11(&t, 1) - c(-0.5, 0.0)).norm() < 1e-15);
    assert_eq!(t.frequencies_hz, vec![1e9, 2e9]);
}

#[test]
fn lower_and_upper_matrices_are_symmetric() {
    let head = "[Version] 2.0\n# Hz Z RI\n[Number of Ports] 3\n[Number of Frequencies] 1\n";
    let lower =
        format!("{head}[Matrix Format] Lower\n[Network Data]\n1 1 0\n 2 0 4 0\n 3 0 5 0 6 0\n");
    let upper =
        format!("{head}[Matrix Format] Upper\n[Network Data]\n1 1 0 2 0 3 0\n 4 0 5 0\n 6 0\n");
    let l = parse(&lower, None).unwrap();
    let u = parse(&upper, None).unwrap();
    let m = &l.matrices[0];
    assert_eq!(m.get(0, 2), c(3.0, 0.0));
    assert_eq!(m.get(2, 0), c(3.0, 0.0));
    assert_eq!(m.get(1, 2), c(5.0, 0.0));
    let u_m = &u.matrices[0];
    assert_eq!(u_m.get(1, 0), c(2.0, 0.0));
    assert_eq!(u_m.get(2, 1), c(5.0, 0.0));
    assert_eq!(u_m.get(1, 1), c(4.0, 0.0));
}

#[test]
fn reference_spans_lines_and_noise_data_is_skipped() {
    let text = "[Version] 2.0\n# GHz S RI R 50\n[Number of Ports] 3\n[Number of Frequencies] 1\n\
                [Number of Noise Frequencies] 1\n[Reference] 50 75\n 25\n[Network Data]\n\
                1 0 0 0 0 0 0\n 0 0 0 0 0 0\n 0 0 0 0 0 0\n[Noise Data]\n1 2 0.5 10 0.3\n[End]\n";
    let t = parse(text, None).unwrap();
    assert_eq!(t.reference_ohm, vec![50.0, 75.0, 25.0]);
    let v1 = "# GHz S MA R 50\n1 0.1 0 0.9 0 0.9 0 0.1 0\n2 0.1 0 0.9 0 0.9 0 0.1 0\n\
              ! noise parameters\n1 2.0 0.5 10 0.3\n2 2.1 0.5 12 0.3\n";
    assert_eq!(parse(v1, Some(2)).unwrap().frequencies_hz.len(), 2);
}

const V2_HEAD: &str = "[Version] 2.0\n# Hz S RI\n[Number of Ports] 1\n";

fn v2(rest: &str) -> String {
    format!("{V2_HEAD}{rest}")
}

#[test]
fn named_errors() {
    let cases: Vec<(String, Option<usize>, &str)> = vec![
        (String::new(), Some(1), "missing option line"),
        ("1 0 0\n".into(), Some(1), "data before"),
        ("# Hz S RI\n1 0 0\n".into(), None, "port count"),
        ("# Hz S RI\n1 0 x\n".into(), Some(1), "not a finite number"),
        ("# Hz S RI\n1 0 nan\n".into(), Some(1), "not a finite number"),
        ("# Hz S RI\n1 0 0\n2 0\n".into(), Some(1), "inside a frequency point"),
        ("# Hz S RI\n1 0 0 2\n 0 0\n".into(), Some(1), "start of a line"),
        ("# Hz S RI\n2 0 0\n1 0 0\n".into(), Some(1), "increasing"),
        ("# Hz S RI\n1 0 0\n1 0 0\n".into(), Some(1), "increasing"),
        ("# Hz G RI\n".into(), Some(2), "unsupported G"),
        ("# Hz S RI R -5\n".into(), Some(1), "positive"),
        ("# Hz S RI R\n".into(), Some(1), "without a value"),
        ("# Hz S XX\n".into(), Some(1), "unknown option"),
        ("# Hz S RI\n# Hz S RI\n".into(), Some(1), "second option line"),
        ("# Hz S RI\n[Number of Ports] 1\n".into(), Some(1), "need [Version]"),
        ("[Version] 3.0\n".into(), None, "unsupported version"),
        ("[Version] 2.0\n[Bogus] 1\n".into(), None, "unsupported keyword"),
        ("[Version] 2.0\n[Number of Ports\n".into(), None, "closing"),
        (v2("[Network Data]\n1 0 0\n"), None, "[Number of Frequencies]"),
        (v2("[Number of Frequencies] 1\n1 0 0\n"), None, "data before"),
        (v2("[Number of Frequencies] 1\n"), None, "[Network Data]"),
        (v2("[Number of Frequencies] 2\n[Network Data]\n1 0 0\n"), None, "expected 2"),
        (v2("[Number of Frequencies] 0\n"), None, "positive integer"),
        (v2("[Number of Frequencies] 1\n[Number of Frequencies] 1\n"), None, "twice"),
        (v2("[Reference] 50 60\n"), None, "more values"),
        (v2("[Mixed-Mode Order] D1,2\n"), None, "mixed-mode"),
        (v2("[Matrix Format] Diagonal\n"), None, "matrix format"),
        (v2("[Two-Port Data Order] 12_21\n[Number of Frequencies] 1\n[Network Data]\n1 0 0\n"), None, "without 2 ports"),
        (
            "[Version] 2.0\n# Hz S RI\n[Number of Ports] 2\n[Number of Frequencies] 1\n[Network Data]\n1 0 0 0 0 0 0 0 0\n".into(),
            None,
            "[Two-Port Data Order]",
        ),
        (v2("[Number of Frequencies] 1\n[Network Data]\n1 0 0\n"), Some(4), "disagrees"),
    ];
    for (text, hint, needle) in cases {
        let err = parse(&text, hint).expect_err(&text).to_string();
        assert!(
            err.to_lowercase().contains(&needle.to_lowercase()),
            "{text:?}: `{err}` lacks `{needle}`"
        );
    }
}

#[test]
fn missing_port_count_is_its_own_error() {
    assert!(matches!(
        parse("# Hz S RI\n1 0 0\n", None),
        Err(TouchstoneError::PortCountUnknown)
    ));
}

/// Every truncation and every single-byte substitution of valid files
/// returns, with or without an error, and never panics.
#[test]
fn mutations_never_panic() {
    let files = [
        "! a comment\n# MHz Z MA R 75\n100 0.99 -4\n200 0.80 -22\n",
        "[Version] 2.0\n# GHz S DB R 50\n[Number of Ports] 2\n[Two-Port Data Order] 21_12\n\
         [Number of Frequencies] 1\n[Reference] 50\n 75\n[Matrix Format] Lower\n\
         [Network Data]\n1 -3 10 -20 30 -3 10\n[End]\n",
    ];
    let subs = *b"0-[]#!\n ex";
    for text in files {
        let bytes = text.as_bytes();
        for cut in 0..=bytes.len() {
            let _ = parse(&String::from_utf8_lossy(&bytes[..cut]), Some(1));
            let _ = parse(&String::from_utf8_lossy(&bytes[..cut]), Some(2));
        }
        for at in 0..bytes.len() {
            for &s in &subs {
                let mut m = bytes.to_vec();
                m[at] = s;
                let _ = parse(&String::from_utf8_lossy(&m), Some(1));
            }
        }
    }
}
