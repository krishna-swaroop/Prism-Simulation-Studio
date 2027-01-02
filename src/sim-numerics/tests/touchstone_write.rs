//! The Touchstone writer: its layout against version 1 of the format, closed-form
//! networks, and what the reader makes of what it wrote.

#![allow(clippy::unwrap_used, reason = "integration test crate")]

use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;
use sim_numerics::network::{NetworkData, ParameterKind, asymmetry, convert, largest_gain};
use sim_numerics::touchstone::{Header, Writer, parse};
use std::f64::consts::TAU;

use ParameterKind::{S, Y, Z};

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

/// The file of `points` in `kind` with `digits` digits.
fn written(
    (kind, r): (ParameterKind, f64),
    digits: usize,
    points: &[(f64, CMatrix)],
) -> std::io::Result<String> {
    let n = points[0].1.n();
    let names: Vec<String> = (1..=n).map(|k| format!("C{k}@+3V3")).collect();
    let header = Header {
        kind,
        reference_ohm: r,
        names: &names,
        comments: &["a rail".to_owned()],
        digits,
    };
    let mut out = Vec::new();
    let mut w = Writer::new(&mut out, &header)?;
    for (f, m) in points {
        w.point(*f, m)?;
    }
    w.finish()?;
    Ok(String::from_utf8(out).unwrap())
}

fn data(text: &str) -> Vec<&str> {
    text.lines().skip_while(|l| l.starts_with('!')).collect()
}

/// `n × n` whose entry of row `i` and column `j` (from 1) is `10 i + j`.
fn numbered(n: usize) -> CMatrix {
    CMatrix::from_fn(n, |i, j| c((10 * (i + 1) + j + 1) as f64, 0.0))
}

/// Largest error of an entry relative to itself.
fn relative(got: &CMatrix, want: &CMatrix) -> f64 {
    let pairs = got.as_slice().iter().zip(want.as_slice());
    pairs
        .map(|(a, b)| (a - b).norm() / b.norm())
        .fold(0.0, f64::max)
}

/// A bare rail: its plane's capacitance under every port and milliohms
/// between them, an order apart from the nearest to the farthest.
fn rail(n: usize, f: f64) -> CMatrix {
    let w = TAU * f;
    let plane = c(1e-3, -1.0 / (w * 1e-9));
    CMatrix::from_fn(n, |i, j| {
        let shared = (i.min(j) + 1) as f64;
        let own = if i == j {
            c(5e-4, w * 3e-10)
        } else {
            c(0.0, 0.0)
        };
        plane + c(1e-4, w * 2e-11) * shared + own
    })
}

#[test]
fn the_rows_follow_the_format() {
    let text = |n| written((S, 50.0), 2, &[(1e3, numbered(n))]).unwrap();
    assert_eq!(
        text(1),
        "! a rail\n! Port[1] = C1@+3V3\n# Hz S RI R 50\n1e3 1.1e1 0.0e0\n"
    );
    // two ports: one line, 11 21 12 22
    assert_eq!(
        data(&text(2))[1..],
        ["1e3 1.1e1 0.0e0 2.1e1 0.0e0 1.2e1 0.0e0 2.2e1 0.0e0"]
    );
    // three: a line per row, the frequency on the first alone
    assert_eq!(
        data(&text(3))[1..],
        [
            "1e3 1.1e1 0.0e0 1.2e1 0.0e0 1.3e1 0.0e0",
            " 2.1e1 0.0e0 2.2e1 0.0e0 2.3e1 0.0e0",
            " 3.1e1 0.0e0 3.2e1 0.0e0 3.3e1 0.0e0",
        ]
    );
    // five: at most four values on a line, and a new one for each row
    let five = text(5);
    let widths: Vec<usize> = data(&five)[1..]
        .iter()
        .map(|l| l.split_whitespace().count())
        .collect();
    assert_eq!(widths, [9, 2, 8, 2, 8, 2, 8, 2, 8, 2]);
    assert!(data(&five)[3].starts_with(" 2.1e1 "));
}

#[test]
fn a_network_that_is_not_reciprocal_keeps_its_two_port_order() {
    // a voltage-controlled current source: Y21 = gm, Y12 = 0
    let (g, gm, r) = (0.02, 0.1, 50.0);
    let y = CMatrix::from_fn(2, |i, j| c([[g, 0.0], [gm, g]][i][j], 0.0));
    // matched at both ports: S11 = S22 = 0, S12 = 0, S21 = -gm R / 2
    let s = convert(&y, Y, S, &[r, r]).unwrap();
    let text = written((S, r), 15, &[(1e6, s)]).unwrap();
    let words: Vec<f64> = data(&text)[1]
        .split_whitespace()
        .map(|w| w.parse().unwrap())
        .collect();
    assert!((words[3] - -gm * r / 2.0).abs() < 1e-14, "S21 comes second");
    assert!(words[5].abs() < 1e-14, "S12 comes third");
    let back = parse(&text, Some(2)).unwrap().to_kind(Y).unwrap();
    assert!((back.matrices[0].get(1, 0) - gm).norm() < 1e-14);
    assert!(back.matrices[0].get(0, 1).norm() < 1e-15);
}

#[test]
fn closed_forms() {
    let (r, f) = (50.0, 1e8);
    let of = |z: &CMatrix| {
        let s = convert(z, Z, S, &[r, r]).unwrap();
        let text = written((S, r), 15, &[(f, s)]).unwrap();
        parse(&text, Some(2)).unwrap().matrices.remove(0)
    };
    // an impedance across both ports: S11 = -R / (2 Z + R), S21 = 2 Z / (2 Z + R)
    let z = c(0.003, TAU * f * 4e-10);
    let s = of(&CMatrix::from_fn(2, |_, _| z));
    assert!((s.get(0, 0) - -r / (2.0 * z + r)).norm() < 1e-14);
    assert!((s.get(1, 0) - 2.0 * z / (2.0 * z + r)).norm() < 1e-14);
    // a lossless line of the reference impedance: nothing back, all through
    let t = 0.7_f64;
    let (cot, csc) = (c(0.0, -r / t.tan()), c(0.0, -r / t.sin()));
    let s = of(&CMatrix::from_fn(2, |i, j| if i == j { cot } else { csc }));
    assert!(s.get(0, 0).norm() < 1e-14);
    assert!((s.get(1, 0) - Complex64::from_polar(1.0, -t)).norm() < 1e-14);
}

#[test]
fn every_parameter_gives_the_impedances_back() {
    let freqs = [1e3, 1e6, 1e9];
    let z: Vec<CMatrix> = freqs.iter().map(|&f| rail(12, f)).collect();
    for (kind, r) in [(S, 50.0), (S, 0.1), (Z, 50.0), (Z, 1.0), (Y, 50.0)] {
        let references = vec![r; 12];
        let points: Vec<(f64, CMatrix)> = freqs
            .iter()
            .zip(&z)
            .map(|(&f, z)| (f, convert(z, Z, kind, &references).unwrap()))
            .collect();
        let text = written((kind, r), 15, &points).unwrap();
        let read: NetworkData = parse(&text, Some(12)).unwrap();
        assert_eq!(read.kind, kind);
        assert_eq!(read.frequencies_hz, freqs);
        assert_eq!(read.reference_ohm, references);
        for (got, want) in read.to_kind(Z).unwrap().matrices.iter().zip(&z) {
            let e = relative(got, want);
            assert!(e < 1e-6, "{kind:?} at {r} ohm: {e:.1e}");
            assert!(e < 1e-9 || (kind, r) != (S, 50.0), "{e:.1e}");
        }
    }
}

#[test]
fn z_and_y_are_normalised_to_the_reference() {
    // 50 mohm and its 20 S, both at a reference of 0.1 ohm
    for (kind, value, want) in [(Z, 0.05, "5.0e-1"), (Y, 20.0, "2.0e0")] {
        let m = CMatrix::from_fn(1, |_, _| c(value, 0.0));
        let text = written((kind, 0.1), 2, &[(1e3, m)]).unwrap();
        assert_eq!(data(&text)[1], format!("1e3 {want} 0.0e0"));
    }
}

#[test]
fn hundreds_of_ports_read_back() {
    let n = 412;
    let z = rail(n, 1e5);
    let s = convert(&z, Z, S, &vec![50.0; n]).unwrap();
    let text = written((S, 50.0), 15, &[(1e5, s.clone())]).unwrap();
    // a row takes 103 lines of four values
    assert_eq!(data(&text).len(), 1 + n * n.div_ceil(4));
    let read = parse(&text, Some(n)).unwrap();
    assert!(relative(&read.matrices[0], &s) < 1e-14);
}

#[test]
fn comments_stay_on_their_line() {
    let header = Header {
        kind: S,
        reference_ohm: 50.0,
        names: &["U1@+1V0\n1 2 3".to_owned()],
        comments: &["Ω".to_owned()],
        digits: 3,
    };
    let mut out = Vec::new();
    Writer::new(&mut out, &header).unwrap().finish().unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "! ?\n! Port[1] = U1@+1V0?1 2 3\n# Hz S RI R 50\n"
    );
}

#[test]
fn what_is_no_network_is_refused() {
    let m = || numbered(2);
    assert!(written((S, 0.0), 3, &[(1.0, m())]).is_err());
    assert!(written((S, 50.0), 3, &[(2.0, m()), (1.0, m())]).is_err());
    assert!(written((S, 50.0), 3, &[(1.0, m()), (2.0, numbered(3))]).is_err());
    let nan = CMatrix::from_fn(2, |_, _| c(f64::NAN, 0.0));
    assert!(written((S, 50.0), 3, &[(1.0, nan)]).is_err());
}

#[test]
fn gain_and_asymmetry() {
    let of = |v: [f64; 4]| CMatrix::from_fn(2, |i, j| c(v[2 * i + j], 0.0));
    // an amplifier: S21 = 3 alone
    let amp = of([0.0, 0.0, 3.0, 0.0]);
    assert!((largest_gain(&amp).unwrap() - 3.0).abs() < 1e-14);
    assert_eq!(asymmetry(&amp), 3.0);
    // a through: lossless and reciprocal
    let through = of([0.0, 1.0, 1.0, 0.0]);
    assert!((largest_gain(&through).unwrap() - 1.0).abs() < 1e-14);
    assert_eq!(asymmetry(&through), 0.0);
}
