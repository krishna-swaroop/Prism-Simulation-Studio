//! The response in time against closed forms and independent integration.
use super::common::*;
use pdn::transient::model::Model;
use pdn::transient::response::{Pwl, ResponseOptions, Step, Stimulus};
use sim_numerics::vfit::{Pole, Rational};
use std::f64::consts::TAU;

fn step(i1: f64, rise: f64) -> Stimulus {
    Stimulus::Step(Step {
        i0: 0.0,
        i1,
        t_start: 0.0,
        rise,
    })
}

fn options(max_points: usize, t_stop: Option<f64>) -> ResponseOptions {
    ResponseOptions {
        v_nominal: 1.0,
        max_points,
        t_stop,
    }
}

/// Series R-L in parallel with a C: `Z = (R + sL) / (LC s² + RC s + 1)`.
fn tank(r: f64, l: f64, c: f64) -> System {
    System {
        n: 2,
        a: vec![0.0, -1.0 / c, 1.0 / l, -r / l],
        b: vec![vec![1.0 / c, 0.0]],
        c: vec![vec![1.0, 0.0]],
        series: vec![(0.0, 0.0)],
    }
}

#[test]
fn rlc_poles_and_step_match_the_closed_form() {
    let (r, l, c) = (5e-3, 10e-9, 10e-6);
    let data = tank(r, l, c).samples(&geomspace(3e3, 3e7, 120), 0, 0);
    let (m, rep) = Model::fit(&[self_port("load")], &[data], &[Some(r)], &TIGHT).unwrap();
    assert_eq!(rep.order, 2);
    let a = r / (2.0 * l);
    let w = (1.0 / (l * c) - a * a).sqrt();
    let Pole::Pair(ga, gb) = m.poles[0] else {
        panic!("{:?}", m.poles)
    };
    assert!((-ga / a - 1.0).abs() < 1e-6 && (gb / w - 1.0).abs() < 1e-6);

    // v = R + e^{-at} (-R cos wt + B sin wt), with v(0) = 0 and v'(0) = 1/C
    let b = (1.0 / c - a * r) / w;
    let exact = |t: f64| r + (-a * t).exp() * (-r * (w * t).cos() + b * (w * t).sin());
    let out = response(&m, 0, &step(1.0, 0.0), &options(500, None)).unwrap();
    let peak = out.max_drop;
    for (t, v) in out.times.iter().zip(&out.drop) {
        assert!((v - exact(*t)).abs() < 1e-6 * peak, "{t} {v} {}", exact(*t));
    }
    let fine = (0..200_000)
        .map(|k| exact(f64::from(k) * 1e-10))
        .fold(0.0, f64::max);
    assert!((peak / fine - 1.0).abs() < 1e-8, "{peak} {fine}");
    assert!((out.min_voltage - (1.0 - peak)).abs() < 1e-15);
    assert!((out.final_drop / r - 1.0).abs() < 1e-9 && out.unsettled < 1e-4 * peak);
}

/// `v` of `s` for a ramp of 1 A in `rise`, by the trapezoidal rule with
/// step `h`, at every step.
#[allow(clippy::unwrap_used, reason = "a helper that only tests call")]
fn trapezoid(s: &System, rise: f64, h: f64, steps: usize) -> Vec<f64> {
    let n = s.n;
    let id = |i: usize, j: usize| f64::from(u8::from(i == j));
    let c = |v: f64| pdn::transient::Complex64::new(v, 0.0);
    let left = (0..n * n)
        .map(|k| c(id(k / n, k % n) - 0.5 * h * s.a[k]))
        .collect();
    // columns: the step matrix, then the input
    let right = (0..n * (n + 1))
        .map(|k| {
            let (i, j) = (k / (n + 1), k % (n + 1));
            c(if j < n {
                id(i, j) + 0.5 * h * s.a[i * n + j]
            } else {
                0.5 * h * s.b[0][i]
            })
        })
        .collect();
    let m = sim_numerics::dense::solve(left, right, n, n + 1).unwrap();
    let mut x = vec![0.0; n];
    let mut out = vec![0.0];
    for k in 0..steps {
        let i = |k: usize| (k as f64 * h / rise).min(1.0);
        let u = i(k) + i(k + 1);
        x = (0..n)
            .map(|r| {
                (0..n).map(|q| m[r * (n + 1) + q].re * x[q]).sum::<f64>()
                    + m[r * (n + 1) + n].re * u
            })
            .collect();
        out.push(x.iter().zip(&s.c[0]).map(|(x, c)| x * c).sum());
    }
    out
}

#[test]
fn two_resonance_ladder_matches_trapezoidal_integration() {
    // regulator R-L, 10 uF with 1 nH, and 100 nF at the load
    let part = Part {
        at: (0.5, 0.5),
        r: 4e-3,
        l: 1e-9,
        c: Some(10e-6),
    };
    let reg = Part {
        at: (0.5, 0.5),
        r: 3e-3,
        l: 20e-9,
        c: None,
    };
    let s = board(100e-9, &[], &[reg, part], &[(0.5, 0.5)]);
    let data = s.samples(&geomspace(3e3, 3e8, 200), 0, 0);
    let (m, rep) = Model::fit(&[self_port("load")], &[data], &[None], &TIGHT).unwrap();
    assert_eq!(rep.order, 4);
    let (rise, end, h): (f64, f64, f64) = (10e-9, 4e-6, 0.02e-9);
    let steps = (end / h).round() as usize;
    let one = trapezoid(&s, rise, h, steps);
    let two = trapezoid(&s, rise, 0.5 * h, 2 * steps);
    // Richardson: the error of the rule is of order h²
    let exact = |k: usize| (4.0 * two[2 * k] - one[k]) / 3.0;
    let corner = (rise / h).round() as usize;
    let out = response(&m, 0, &step(1.0, rise), &options(4000, Some(end))).unwrap();
    let mut worst = 0.0_f64;
    for (t, v) in out.times.iter().zip(&out.drop) {
        // the parabola through three samples on one side of the edge's end
        let k = (((t / h) as usize).min(steps - 2)).max(if *t >= rise { corner } else { 0 });
        let k = if *t < rise { k.min(corner - 2) } else { k };
        let x = t / h - k as f64;
        let (a, b, c) = (exact(k), exact(k + 1), exact(k + 2));
        let want = a + x * (b - a) + 0.5 * x * (x - 1.0) * (c - 2.0 * b + a);
        worst = worst.max((v - want).abs() / out.max_drop);
    }
    println!("ladder: worst difference {worst:.1e} of the peak");
    let seen = out.times.len();
    assert!(seen > 100 && worst < 1e-6, "{seen} {worst}");
}

#[test]
fn final_value_is_the_dc_drop() {
    let s = real_board(1);
    let data = s.samples(&geomspace(3e4, 2e9, 160), 0, 0);
    let rdc = 1.2e-3 + 0.8e-3;
    let opt = pdn::transient::model::FitOptions {
        tolerance: 1e-3,
        max_order: 60,
        dc_tolerance: 1e-6,
    };
    let (m, _) = Model::fit(&[self_port("load")], &[data], &[Some(rdc)], &opt).unwrap();
    let out = response(&m, 0, &step(5.0, 10e-9), &options(500, None)).unwrap();
    assert!((out.final_drop / (rdc * 5.0) - 1.0).abs() < 1e-6);
    assert!((out.drop.last().unwrap() / (rdc * 5.0) - 1.0).abs() < 1e-4);
}

/// Resonances at 100 kHz and 1 GHz, some inductance.
fn wide() -> Model {
    let r = Rational {
        poles: vec![Pole::Pair(-1e5, TAU * 1e5), Pole::Pair(-5e7, TAU * 1e9)],
        c: vec![1e3, 200.0, 4e6, -1e6],
        d: 1e-3,
        e: 20e-12,
    };
    model_of(vec![r], (1e4, 2e9))
}

#[test]
fn extremes_do_not_depend_on_the_output_points() {
    let m = wide();
    let stim = Stimulus::Pwl(Pwl(vec![
        (0.0, 0.0),
        (1e-9, 3.0),
        (2e-6, 3.0),
        (2.003e-6, -1.0),
    ]));
    let few = response(&m, 0, &stim, &options(3, None)).unwrap();
    let many = response(&m, 0, &stim, &options(200_000, None)).unwrap();
    assert!(few.capped && !many.capped);
    // the 1 ns edge and the 20 µs tail are both drawn, without 200 000 points
    let on_edge = many.times.iter().filter(|&&t| t <= 1e-9).count();
    assert!(
        on_edge > 5 && many.times.len() < 40_000,
        "{on_edge} {}",
        many.times.len()
    );
    assert_eq!((few.max_drop, few.min_drop), (many.max_drop, many.min_drop));
    let top = many.drop.iter().copied().fold(f64::MIN, f64::max);
    let low = many.drop.iter().copied().fold(f64::MAX, f64::min);
    assert_eq!((top, low), (many.max_drop, many.min_drop));
    // the extremes are among even the fewest output points, times in order
    assert!(few.drop.contains(&few.max_drop) && few.drop.contains(&few.min_drop));
    assert!(few.times.windows(2).all(|w| w[1] >= w[0]));
    // the inductive part is reported on the edge and only there
    assert!((many.e_didt[0] - 20e-12 * 3e9).abs() < 1e-12);
    assert_eq!(*many.e_didt.last().unwrap(), 0.0);
}

#[test]
fn a_pole_above_the_band_keeps_its_slope_and_stops_ringing() {
    let mut m = wide();
    m.band_hz = (1e4, 5e8);
    let q = m.clone().without_ringing_above_band();
    assert_eq!((q.poles.len(), q.entries[0].c.len()), (1, 2));
    // well below the pole both are the same impedance
    for f in [0.0, 1e4, 1e5, 1e7] {
        let (a, b) = (m.entries[0].at(TAU * f), q.entries[0].at(TAU * f));
        assert!((a - b).norm() < 2e-3 * a.norm(), "{f}: {a} {b}");
    }
    let settle = |m: &Model| response(m, 0, &step(2.0, 2e-9), &options(2000, None)).unwrap();
    assert_eq!(settle(&q).final_drop, 2.0 * q.entries[0].at(0.0).re);
    // a pole within the band is untouched
    assert_eq!(wide().without_ringing_above_band().poles, wide().poles);
}

#[test]
fn a_fine_grid_finds_nothing_beyond_the_reported_extremes() {
    let m = wide();
    let out = response(&m, 0, &step(2.0, 0.5e-9), &options(40_000, Some(30e-9))).unwrap();
    assert!(!out.capped || out.wanted_points > 30_000.0);
    let uncapped = response(&m, 0, &step(2.0, 0.5e-9), &options(5, Some(30e-9))).unwrap();
    assert_eq!(out.max_drop, uncapped.max_drop);
    // a 30 ns window cannot show a 100 kHz resonance, and says so
    assert!(out.unsettled > 0.1 * out.final_drop.abs());
}

#[test]
fn bad_inputs_are_refused() {
    let m = wide();
    let e = response(&m, 0, &step(1.0, 0.0), &options(100, None)).unwrap_err();
    assert!(e.contains("rise time"), "{e}");
    assert!(response(&m, 1, &step(1.0, 1e-9), &options(100, None)).is_err());
    assert!(response(&m, 0, &step(1.0, -1.0), &options(100, None)).is_err());
    assert!(response(&m, 0, &step(f64::NAN, 1e-9), &options(100, None)).is_err());
    let back = Stimulus::Pwl(Pwl(vec![(1.0, 0.0), (0.0, 1.0)]));
    assert!(response(&m, 0, &back, &options(100, None)).is_err());
    assert!(response(&m, 0, &step(1.0, 1e-9), &options(100, Some(0.5e-9))).is_err());
    let mut undamped = wide();
    undamped.entries[0].poles[1] = Pole::Pair(-1.0, TAU * 1e9);
    let e = response(&undamped, 0, &step(1.0, 1.3e-9), &options(100, None)).unwrap_err();
    assert!(e.contains("damping"), "{e}");
    // an edge the band cannot show is allowed but marked
    assert!(
        response(&m, 0, &step(1.0, 0.1e-9), &options(100, None))
            .unwrap()
            .faster_than_band
    );
    assert!(
        !response(&m, 0, &step(1.0, 1e-9), &options(100, None))
            .unwrap()
            .faster_than_band
    );
}

#[test]
fn loads_that_act_together_add_exactly() {
    let (a, b) = (tank(5e-3, 10e-9, 10e-6), tank(20e-3, 1e-9, 1e-6));
    let f = geomspace(3e3, 3e8, 200);
    let ids = [self_port("own"), transfer("other")];
    let data = [a.samples(&f, 0, 0), b.samples(&f, 0, 0)];
    let dc = [Some(5e-3), Some(20e-3)];
    let (m, _) = Model::fit(&ids, &data, &dc, &TIGHT).unwrap();
    // different edges, one of them in the middle of the other's
    let late = Stimulus::Pwl(Pwl(vec![(0.0, 0.5), (20e-9, 0.5), (60e-9, 2.0)]));
    let own = step(1.0, 50e-9);
    let run = |end: f64| {
        let opt = options(4000, Some(end));
        let both = [(0, own.clone()), (1, late.clone())];
        [
            m.superposed(&both, &opt).unwrap(),
            response(&m, 0, &own, &opt).unwrap(),
            response(&m, 1, &late, &opt).unwrap(),
        ]
    };
    // the end of a run is always an output point: end it at many times
    for k in 0..60 {
        let end = 60e-9 * 1.08_f64.powi(k);
        let [both, a, b] = run(end).map(|r| *r.drop.last().unwrap());
        assert!((both - a - b).abs() < 1e-12, "{end}: {both} {}", a + b);
    }
    let [both, a, b] = run(5e-6);
    let start = 0.5 * 20e-3;
    assert!(
        (both.drop[0] - start).abs() < 1e-3 * start,
        "{}",
        both.drop[0]
    );
    assert!((both.final_drop - (5e-3 + 2.0 * 20e-3)).abs() < 1e-6);
    assert!(both.max_drop <= a.max_drop + b.max_drop + 1e-12);
}
