//! Ripple current and the periodic steady state against Fourier sums.
use super::common::*;
use pdn::transient::Complex64;
use pdn::transient::model::FitOptions;
use pdn::transient::response::{Pwl, ResponseOptions, Stimulus};
use pdn::transient::ripple::{Capacitor, PeriodicCurrent, ripple};
use sim_numerics::vfit::{Pole, Rational};
use std::f64::consts::{PI, TAU};

fn trapezoid() -> PeriodicCurrent {
    PeriodicCurrent {
        points: vec![
            (0.0, 0.0),
            (0.1e-6, 2.0),
            (0.9e-6, 2.0),
            (1.1e-6, 0.0),
            (2e-6, 0.0),
        ],
    }
}

#[test]
fn fourier_coefficients_of_known_shapes() {
    // square wave with jumps: |c_n| = 2/(nπ) · |sin(nπ/2)| / 2
    let square = PeriodicCurrent {
        points: vec![(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (2.0, 0.0)],
    };
    // triangle: c_n = -2/(nπ)² for odd n
    let tri = PeriodicCurrent {
        points: vec![(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)],
    };
    assert!((square.coefficient(0).unwrap().re - 0.5).abs() < 1e-15);
    for n in 1..40u32 {
        let odd = f64::from(n % 2);
        let x = f64::from(n) * PI;
        assert!((square.coefficient(n).unwrap().norm() - odd / x).abs() < 1e-14);
        assert!(
            (tri.coefficient(n).unwrap() - Complex64::new(-2.0 * odd / (x * x), 0.0)).norm()
                < 1e-14
        );
    }
}

#[test]
fn periodic_steady_state_equals_the_fourier_sum() {
    let r = Rational {
        poles: vec![
            Pole::Real(-4e5),
            Pole::Pair(-8e5, TAU * 1.4e6),
            Pole::Pair(-2e7, TAU * 6e7),
        ],
        c: vec![900.0, 4e3, -1e3, 5e4, 2e4],
        d: 2e-3,
        e: 0.0,
    };
    let one = trapezoid();
    let period = 2e-6;
    let periods = 40;
    let mut points = Vec::new();
    for k in 0..periods {
        points.extend(
            one.points[..4]
                .iter()
                .map(|p| (p.0 + f64::from(k) * period, p.1)),
        );
    }
    let end = f64::from(periods) * period;
    points.push((end, 0.0));
    let m = model_of(vec![r.clone()], (1e4, 1e9));
    let opt = ResponseOptions {
        v_nominal: 0.0,
        max_points: 40_000,
        t_stop: Some(end),
    };
    let out = response(&m, 0, &Stimulus::Pwl(Pwl(points)), &opt).unwrap();
    let c: Vec<Complex64> = (0..4000u32)
        .map(|n| one.coefficient(n).unwrap() * r.at(TAU * f64::from(n) / period))
        .collect();
    let fourier = |t: f64| {
        c[0].re
            + 2.0
                * (1..c.len())
                    .map(|n| (c[n] * Complex64::new(0.0, TAU * n as f64 * t / period).exp()).re)
                    .sum::<f64>()
    };
    let last: Vec<(f64, f64)> = out
        .times
        .iter()
        .copied()
        .zip(out.drop.iter().copied())
        .filter(|p| p.0 > end - period)
        .collect();
    let peak = last.iter().map(|p| p.1).fold(0.0, f64::max);
    let worst = last
        .iter()
        .map(|p| (p.1 - fourier(p.0)).abs())
        .fold(0.0, f64::max);
    println!(
        "periodic: worst difference {:.1e} of the peak",
        worst / peak
    );
    assert!(
        last.len() > 20 && worst < 5e-3 * peak,
        "{} {worst}",
        last.len()
    );
}

#[test]
fn capacitor_current_matches_the_exact_transfer() {
    // regulator and two capacitors on a small plane: currents are states
    let part = |r, l, c| Part {
        at: (0.5, 0.5),
        r,
        l,
        c: Some(c),
    };
    let reg = Part {
        at: (0.5, 0.5),
        r: 3e-3,
        l: 50e-9,
        c: None,
    };
    let s = board(
        1e-9,
        &[],
        &[reg, part(5e-3, 1e-9, 22e-6), part(20e-3, 0.5e-9, 1e-6)],
        &[(0.5, 0.5)],
    );
    let f = geomspace(3e4, 2e9, 160);
    let caps: Vec<Capacitor> = [2usize, 4]
        .iter()
        .map(|&state| Capacitor {
            name: format!("C{state}"),
            transfer: f.iter().map(|&f| (f, s.states(f, 0)[state])).collect(),
        })
        .collect();
    let opt = FitOptions {
        tolerance: 1e-4,
        max_order: 40,
        dc_tolerance: 1e-9,
    };
    let one = trapezoid();
    let esr = [5e-3, 20e-3];
    let out = ripple(&caps, &one, |k, _| esr[k], &opt).unwrap();
    for (k, state) in [2usize, 4].into_iter().enumerate() {
        let square: f64 = (1..5000u32)
            .map(|n| {
                let h = s.states(f64::from(n) / 2e-6, 0)[state];
                2.0 * (one.coefficient(n).unwrap() * h).norm_sqr()
            })
            .sum();
        println!(
            "{}: {} A, exact {}",
            out[k].name,
            out[k].rms_a,
            square.sqrt()
        );
        assert!((out[k].rms_a / square.sqrt() - 1.0).abs() < 1e-3);
        assert!((out[k].dissipation_w / (square * esr[k]) - 1.0).abs() < 2e-3);
        assert!(out[k].below_band == 0.0 && out[k].above_band < 1e-3);
    }
    let e = ripple(&caps, &one, |_, _| f64::NAN, &opt).unwrap_err();
    assert!(e.contains("C2") && e.contains("ESR"), "{e}");
    // a constant load has no ripple
    let flat = PeriodicCurrent {
        points: vec![(0.0, 1.0), (1e-6, 1.0)],
    };
    assert_eq!(
        ripple(&caps, &flat, |_, _| 1.0, &opt).unwrap()[0].rms_a,
        0.0
    );
}
