//! Samples like the impedance engine's: 160 log-spaced points from 30 kHz
//! to 2 GHz of a regulator, a bulk capacitor, ten different ceramics and a
//! plane with four cavity resonances, seen at 1 to 6 ports.
use super::common::*;
use pdn::transient::Complex64;
use pdn::transient::edge::Edge;
use pdn::transient::model::{EntryId, FitOptions, Model};
use pdn::transient::response::{ResponseOptions, Step, Stimulus};
use pdn::transient::worst::LoadBounds;
use std::time::Instant;

const OPT: FitOptions = FitOptions {
    tolerance: 1e-3,
    max_order: 60,
    dc_tolerance: 1e-6,
};

/// All pairs `v ≥ j` of `ports`, fitted, checked against the exact board.
#[allow(clippy::unwrap_used, reason = "a helper that only tests call")]
fn check(ports: usize, dc_known: bool, noise: f64) {
    let s = real_board(ports);
    let f = geomspace(3e4, 2e9, 160);
    let pairs: Vec<(usize, usize)> = (0..ports)
        .flat_map(|v| (0..=v).map(move |j| (v, j)))
        .collect();
    let ids: Vec<EntryId> = pairs
        .iter()
        .map(|&(v, j)| {
            let name = format!("U{v}<-U{j}");
            if v == j {
                self_port(&name)
            } else {
                transfer(&name)
            }
        })
        .collect();
    let mut samples: Vec<_> = pairs.iter().map(|&(v, j)| s.samples(&f, v, j)).collect();
    // an error like a solver's, different at every sample
    let mut seed = 1.0_f64;
    let mut wobble = || {
        seed = (seed * 9301.0 + 49_297.0) % 233_280.0;
        noise * (2.0 * seed / 233_280.0 - 1.0)
    };
    for z in samples.iter_mut().flatten() {
        z.1 *= Complex64::new(1.0 + wobble(), wobble());
    }
    // the plane has no resistance, so the ports share the regulator's
    let dc: Vec<Option<f64>> = pairs
        .iter()
        .map(|&(v, j)| dc_known.then_some(if v == j { 2e-3 } else { 1.2e-3 }))
        .collect();
    let start = Instant::now();
    let (m, rep) = Model::fit(&ids, &samples, &dc, &OPT).unwrap();
    let time = start.elapsed().as_secs_f64();
    let max = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    println!(
        "{ports} ports, {} entries, DC known {dc_known}: order {}, RMS {:.1e}, worst sample {:.1e}, {time:.2} s, unresolved {:?}",
        pairs.len(),
        rep.order,
        max(&rep.rms),
        max(&rep.worst_sample),
        rep.unresolved_hz
    );
    let (di, rise) = (5.0, 2e-9);
    let mut worst = 0.0f64;
    for (e, &pair) in pairs.iter().enumerate() {
        let stim = Stimulus::Step(Step {
            i0: 0.0,
            i1: di,
            t_start: 0.0,
            rise,
        });
        for end in [30e-9, 1e-6, 60e-6] {
            let opt = ResponseOptions {
                v_nominal: 1.0,
                max_points: 400,
                t_stop: Some(end),
            };
            let out = response(&m, e, &stim, &opt).unwrap();
            // left limits only: the reference gives the value before the edge ends
            let k = out.times.iter().position(|&t| t == rise).unwrap();
            let (mut times, mut drop) = (out.times.clone(), out.drop.clone());
            if times[k + 1] == rise {
                times.remove(k + 1);
                drop.remove(k + 1);
            }
            let want = s.ramp_response(pair, di, rise, &times);
            let droop = want.iter().copied().fold(0.0, f64::max);
            let err = want
                .iter()
                .zip(&drop)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            worst = worst.max(err / droop);
            assert!(
                (out.max_drop / droop - 1.0).abs() < 0.01,
                "{pair:?} {end}: {} {droop}",
                out.max_drop
            );
        }
    }
    println!(
        "  step response: worst error {:.2} % of the droop",
        100.0 * worst
    );
    assert!(worst < 0.01, "{worst}");
}

#[test]
fn one_port() {
    check(1, true, 0.0);
}

#[test]
fn one_port_without_dc() {
    check(1, false, 0.0);
}

#[test]
fn three_ports() {
    check(3, true, 0.0);
}

#[test]
fn six_ports() {
    check(6, true, 0.0);
}

#[test]
fn samples_with_solver_error() {
    for noise in [1e-5, 1e-4, 5e-4] {
        println!("sample error {noise}");
        check(2, true, noise);
    }
}

#[test]
fn worst_case_of_a_real_board() {
    let s = real_board(2);
    let f = geomspace(3e4, 2e9, 160);
    let samples = [s.samples(&f, 0, 0), s.samples(&f, 0, 1)];
    let ids = [self_port("U0"), transfer("U0<-U1")];
    let (m, _) = Model::fit(&ids, &samples, &[Some(2e-3), Some(1.2e-3)], &OPT).unwrap();
    let load = |entry| LoadBounds {
        entry,
        i_min: 0.0,
        i_max: 5.0,
    };
    let edge = Edge::new(2e-9).ok();
    let m = m.behind_edges(&[edge, edge]);
    let start = Instant::now();
    let w = m.worst(&[load(0), load(1)], 1e-9).unwrap();
    println!(
        "worst case: droop {:.2} mV, rise {:.2} mV, {:.2} s",
        1e3 * w.droop_v,
        1e3 * w.rise_v,
        start.elapsed().as_secs_f64()
    );
    for c in &w.contributions[..4] {
        println!(
            "  {:.3e} Hz, Q {:?}: {:.2} mV, share {:.2}",
            c.frequency_hz,
            c.q,
            1e3 * c.part_v,
            c.share
        );
    }
    let stim = Stimulus::Step(Step {
        i0: 0.0,
        i1: 5.0,
        t_start: 0.0,
        rise: 0.0,
    });
    let opt = ResponseOptions {
        v_nominal: 1.0,
        max_points: 100,
        t_stop: None,
    };
    let step: f64 = (0..2)
        .map(|e| response(&m, e, &stim, &opt).unwrap().max_drop)
        .sum();
    assert!(w.droop_v > step);
}
