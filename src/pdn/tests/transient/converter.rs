//! The averaged converter against one that switches: the same power stage,
//! gains and board, with the switch turned on by a clock and off by the
//! inductor's peak current, marched in steps of a nanosecond. Nothing of the
//! crate under test but the gains is in it.
#![allow(clippy::unwrap_used, reason = "only tests call this")]

use crate::common::{geomspace, transfer};
use pdn::parts::buck::{Buck, Stage};
use pdn::transient::Complex64;
use pdn::transient::converter::{Between, Converter, Delivered, deliver};
use pdn::transient::edge::Edge;
use pdn::transient::model::{FitOptions, Model};
use pdn::transient::response::{Pwl, Response, ResponseOptions, Step, Stimulus};
use std::f64::consts::TAU;

const STAGE: Stage = Stage {
    input_v: 5.0,
    output_v: 1.1,
    inductance_h: 1e-6,
    switching_hz: 1e6,
};

/// Two capacitors, `[farad, ohm]`, at the converter and at the load, with
/// `[ohm, henry]` of copper between.
const NEAR: [f64; 2] = [47e-6, 3e-3];
const FAR: [f64; 2] = [22e-6, 4e-3];
const COPPER: [f64; 2] = [2e-3, 0.8e-9];

const RISE: f64 = 0.5e-6;

fn capacitor(c: [f64; 2], s: Complex64) -> Complex64 {
    1.0 / (s * c[0]) + c[1]
}

fn buck() -> Buck {
    let rail = |f: f64| {
        let s = Complex64::new(0.0, TAU * f);
        1.0 / (1.0 / capacitor(NEAR, s) + 1.0 / capacitor(FAR, s))
    };
    Buck::new(STAGE, None, rail).unwrap()
}

/// `[load from load, load from port, port from load, port from port]`.
fn impedance(b: &Buck, f: f64) -> [Complex64; 4] {
    let s = Complex64::new(0.0, TAU * f);
    let copper = 1.0 / (COPPER[0] + s * COPPER[1]);
    let near = b.admittance(s) + 1.0 / capacitor(NEAR, s) + copper;
    let far = 1.0 / capacitor(FAR, s) + copper;
    let det = near * far - copper * copper;
    [near / det, copper / det, copper / det, far / det]
}

fn board(b: &Buck) -> Model {
    let f = geomspace(100.0, 2e7, 500);
    let ids = ["l", "lp", "pl", "p"].map(transfer);
    let samples: Vec<Vec<(f64, Complex64)>> = (0..4)
        .map(|k| f.iter().map(|&f| (f, impedance(b, f)[k])).collect())
        .collect();
    let opt = FitOptions {
        tolerance: 1e-6,
        max_order: 20,
        dc_tolerance: 1e-9,
    };
    Model::fit(&ids, &samples, &[None; 4], &opt).unwrap().0
}

/// The drop at the load for its current going from `a` to `b`, with the
/// converter's limits.
fn averaged(a: f64, b: f64) -> (Response, Response, Delivered) {
    let buck = buck();
    let linear = board(&buck);
    let edge = Some(Edge::new(RISE).unwrap());
    let edged = linear.behind_edges(&[edge, None, edge, None]);
    let step = Stimulus::Step(Step {
        i0: a,
        i1: b,
        t_start: 0.0,
        rise: 0.0,
    });
    let options = ResponseOptions {
        v_nominal: STAGE.output_v,
        max_points: 4000,
        t_stop: None,
    };
    let load = (0, step.clone());
    let free = edged
        .superposed(std::slice::from_ref(&load), &options)
        .unwrap();
    let seat = Converter {
        buck,
        start_a: a,
        port: vec![(2, step.clone())],
        sense: vec![(2, step)],
    };
    let between = Between {
        port: vec![vec![3]],
        sense: vec![vec![3]],
    };
    let until = *free.times.last().unwrap();
    let mut all = deliver((&linear, &edged), &[seat], &between, (0.0, until)).unwrap();
    let delivered = all.remove(0);
    let held = match &delivered.beyond {
        None => free.clone(),
        Some(x) => {
            let less = x.0.iter().map(|p| (p.0, -p.1)).collect();
            let drives = [load, (1, Stimulus::Pwl(Pwl(less)))];
            edged.superposed(&drives, &options).unwrap()
        }
    };
    (free, held, delivered)
}

/// What the switching converter gives: `(t, volts at the load, inductor A)`
/// averaged over each switching period, `t` from the step, which falls `late`
/// periods after the clock.
fn switched(a: f64, b: f64, late: f64) -> Vec<(f64, f64, f64)> {
    const DT: f64 = 1e-9;
    let buck = buck();
    let period = 1.0 / STAGE.switching_hz;
    let ripple = STAGE.output_v * (1.0 - STAGE.output_v / STAGE.input_v) * period;
    let half = ripple / STAGE.inductance_h / 2.0;
    let edge = Edge::new(RISE)
        .unwrap()
        .current(&Pwl(vec![(0.0, a), (0.0, b)]))
        .0;
    let load = |t: f64| {
        let next = edge.partition_point(|p| p.0 <= t);
        match (next.checked_sub(1), edge.get(next)) {
            (None, _) => a,
            (_, None) => b,
            (Some(k), Some(q)) => {
                let p = edge[k];
                p.1 + (q.1 - p.1) * (t - p.0) / (q.0 - p.0)
            }
        }
    };
    let (vin, l) = (STAGE.input_v, STAGE.inductance_h);
    // inductor, near capacitor, far capacitor, copper, integral
    let mut x = [a, STAGE.output_v, STAGE.output_v - a * COPPER[0], a, a];
    let volts = |x: &[f64; 5]| x[1] + NEAR[1] * (x[0] - x[3]);
    let rate = |x: &[f64; 5], on: f64, i: f64| {
        let near = volts(x);
        let far = x[2] + FAR[1] * (x[3] - i);
        [
            (on * vin - near) / l,
            (x[0] - x[3]) / NEAR[0],
            (x[3] - i) / FAR[0],
            (near - far - COPPER[0] * x[3]) / COPPER[1],
            buck.integral * (STAGE.output_v - near),
        ]
    };
    let ahead = |x: &[f64; 5], k: &[f64; 5], h: f64| std::array::from_fn(|i| x[i] + h * k[i]);
    let per = (period / DT).round() as i64;
    let mut out = Vec::new();
    let (mut on, mut sums) = (false, [0.0; 2]);
    // settled for 200 periods before the step, watched for 150 after it
    for k in -200 * per..150 * per {
        let t = k as f64 * DT - late * period;
        let peak = buck.gain * (STAGE.output_v - volts(&x)) + x[4] + half;
        if k.rem_euclid(per) == 0 {
            if k > -200 * per {
                let n = per as f64;
                out.push((t - period / 2.0, sums[0] / n, sums[1] / n));
            }
            sums = [0.0; 2];
            on = true;
        }
        on &= x[0] < peak;
        let s = f64::from(u8::from(on));
        let k1 = rate(&x, s, load(t));
        let k2 = rate(&ahead(&x, &k1, DT / 2.0), s, load(t + DT / 2.0));
        x = ahead(&x, &k2, DT);
        sums[0] += x[2] + FAR[1] * (x[3] - load(t));
        sums[1] += x[0];
    }
    out
}

/// `[lowest, highest]` against where the rail was before the step, the mean
/// of steps all over the switching period: the averaged model knows none.
fn swing(a: f64, b: f64) -> [f64; 2] {
    const N: usize = 8;
    let each = (0..N).map(|k| swing_of(&switched(a, b, k as f64 / N as f64)));
    each.fold([0.0; 2], |s, w| {
        [s[0] + w[0] / N as f64, s[1] + w[1] / N as f64]
    })
}

fn swing_of(waves: &[(f64, f64, f64)]) -> [f64; 2] {
    let before = waves[150].1;
    let after = waves.iter().filter(|w| w.0 > 0.0).map(|w| w.1 - before);
    [
        after.clone().fold(f64::INFINITY, f64::min),
        after.fold(f64::NEG_INFINITY, f64::max),
    ]
}

/// The response averaged over the same periods.
fn over_periods(r: &Response, before: f64) -> [f64; 2] {
    let period = 1.0 / STAGE.switching_hz;
    let at = |t: f64| {
        let next = r
            .times
            .partition_point(|&x| x <= t)
            .clamp(1, r.times.len() - 1);
        let (a, b) = (r.times[next - 1], r.times[next]);
        let part = if b > a { (t - a) / (b - a) } else { 1.0 };
        -(r.drop[next - 1] + (r.drop[next] - r.drop[next - 1]) * part.min(1.0))
    };
    let mut out = [f64::INFINITY, f64::NEG_INFINITY];
    for k in 0..100 {
        let mean: f64 = (0..50)
            .map(|j| at((f64::from(k) + (f64::from(j) + 0.5) / 50.0) * period) + before)
            .sum::<f64>()
            / 50.0;
        out = [out[0].min(mean), out[1].max(mean)];
    }
    out
}

/// A release its inductor cannot follow: 5 A fall at 1.1 A/µs at most.
#[test]
fn a_release_rises_as_far_as_the_switching_converter_lets_it() {
    let (free, held, d) = averaged(6.0, 1.0);
    let real = switched(6.0, 1.0, 0.5);
    let before = |r: &Response| r.drop[0];
    let ([_, model], [_, truth]) = (over_periods(&held, before(&held)), swing(6.0, 1.0));
    assert!((model / truth - 1.0).abs() < 0.04, "{model} {truth}");
    // which the loop alone would hold far better
    assert!(over_periods(&free, before(&free))[1] < 0.75 * truth);
    assert!(d.limited_s > 3e-6 && d.beyond.is_some(), "{}", d.limited_s);
    // the inductors' currents run together
    for &(t, _, i) in real.iter().filter(|w| w.0 > 0.0 && w.0 < 40e-6) {
        let k = d.current.0.partition_point(|p| p.0 < t);
        let (a, b) = (d.current.0[k - 1], d.current.0[k]);
        let ours = a.1 + (b.1 - a.1) * (t - a.0) / (b.0 - a.0);
        assert!((ours - i).abs() < 0.75, "{t:e}: {ours} {i}");
    }
}

/// The step up has 3.9 V to raise the current with, and mostly keeps up.
#[test]
fn a_step_dips_as_far_as_with_the_switching_converter() {
    for (a, b) in [(1.0, 6.0), (1.0, 2.0)] {
        let (_, held, _) = averaged(a, b);
        let ([model, _], [truth, _]) = (over_periods(&held, held.drop[0]), swing(a, b));
        assert!((model / truth - 1.0).abs() < 0.08, "{model} {truth}");
    }
}

/// A converter that keeps up adds nothing, to the last digit.
#[test]
fn within_its_limits_the_answer_is_the_closed_form() {
    let (_, _, d) = averaged(1.0, 1.05);
    assert!(d.beyond.is_none() && d.limited_s == 0.0);
    let last = d.current.0.last().unwrap().1;
    assert!((last - 1.05).abs() < 1e-3, "{last}");
}
