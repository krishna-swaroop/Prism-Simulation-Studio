//! The worst case against closed forms, brute force and the response.
use super::common::*;
use pdn::transient::edge::Edge;
use pdn::transient::model::Model;
use pdn::transient::response::{Pwl, ResponseOptions, Stimulus};
use pdn::transient::worst::LoadBounds;
use sim_numerics::vfit::{Pole, Rational};
use std::f64::consts::{PI, TAU};

const DECAY: f64 = 1e-12;

fn load(entry: usize, i_max: f64) -> LoadBounds {
    LoadBounds {
        entry,
        i_min: 0.0,
        i_max,
    }
}

/// Regulator, bulk, die-side resonance and a small plateau.
fn rail(e: f64) -> Model {
    let poles = vec![
        Pole::Real(-3e5),
        Pole::Pair(-2e5, TAU * 1.5e5),
        Pole::Pair(-3e6, TAU * 1.2e7),
        Pole::Pair(-2e7, TAU * 3e8),
    ];
    let a = Rational {
        poles: poles.clone(),
        c: vec![200.0, 900.0, 150.0, 6e4, -8e3, 5e5, 1e5],
        d: 0.5e-3,
        e,
    };
    let b = Rational {
        c: vec![150.0, 700.0, -100.0, -2e4, 9e3, 1e5, -2e5],
        d: -0.1e-3,
        e: 0.0,
        poles,
    };
    model_of(vec![a, b], (3e4, 2e9))
}

#[test]
fn one_pair_integral_matches_the_closed_form() {
    for q in [0.7, 5.0, 200.0] {
        let w = TAU * 1e7;
        let a = w / (2.0 * q);
        // r e^{-at} sin wt has the residue -j r / 2 on the upper pole
        let r = 3e6;
        let z = Rational {
            poles: vec![Pole::Pair(-a, w)],
            c: vec![0.0, -r / 2.0],
            d: 0.0,
            e: 0.0,
        };
        let out = model_of(vec![z], (1e6, 1e8))
            .worst(
                &[LoadBounds {
                    entry: 0,
                    i_min: -1.0,
                    i_max: 1.0,
                }],
                DECAY,
            )
            .unwrap();
        let want = r * w / (a * a + w * w) / (PI * a / (2.0 * w)).tanh();
        assert!(
            (out.droop_v / want - 1.0).abs() < 1e-9,
            "Q {q}: {} {want}",
            out.droop_v
        );
        assert!((out.rise_v / want - 1.0).abs() < 1e-9);
        let c = &out.contributions[0];
        assert!((c.abs_integral_ohm / want - 1.0).abs() < 1e-9, "{c:?}");
        assert!((c.part_v / want - 1.0).abs() < 1e-9 && (c.share - 1.0).abs() < 1e-12);
        assert!((c.frequency_hz / 1e7 - 1.0).abs() < 1e-12);
    }
}

/// Feeds the worst currents back and returns the drop extremes.
#[allow(clippy::unwrap_used, reason = "a helper that only tests call")]
fn replay(m: &Model, loads: &[LoadBounds], currents: &[&Pwl]) -> (f64, f64) {
    let opt = ResponseOptions {
        v_nominal: 0.0,
        max_points: 100,
        t_stop: None,
    };
    let (mut max, mut min) = (0.0, 0.0);
    for (l, c) in loads.iter().zip(currents) {
        let i: Vec<f64> = c.0.iter().map(|p| p.1).collect();
        assert!(i.iter().all(|&i| i >= l.i_min && i <= l.i_max));
        let r = response(m, l.entry, &Stimulus::Pwl((*c).clone()), &opt).unwrap();
        max += r.max_drop;
        min += r.min_drop;
    }
    (max, min)
}

#[test]
fn the_worst_current_reproduces_its_own_extreme() {
    let high = LoadBounds {
        i_min: 0.5,
        ..load(0, 4.0)
    };
    let loads = [high, load(1, 2.0)];
    let edges = [Edge::new(2e-9).ok(), Edge::new(400e-9).ok()];
    for m in [rail(0.0), rail(5e-12).behind_edges(&edges)] {
        let w = m.worst(&loads, DECAY).unwrap();
        let droop: Vec<&Pwl> = w.loads.iter().map(|l| &l.droop_current).collect();
        let rise: Vec<&Pwl> = w.loads.iter().map(|l| &l.rise_current).collect();
        let (max, _) = replay(&m, &loads, &droop);
        let (_, min) = replay(&m, &loads, &rise);
        println!(
            "droop {} replayed {max}; rise {} replayed {}",
            w.droop_v, w.rise_v, -min
        );
        assert!((max / w.droop_v - 1.0).abs() < 1e-5);
        assert!((-min / w.rise_v - 1.0).abs() < 1e-5);
    }
}

/// The slower the edge, the less a load can do, down to what the DC
/// resistance alone gives.
#[test]
fn slower_edges_do_less_harm() {
    let m = rail(0.0);
    let droop = |m: &Model| m.worst(&[load(0, 1.0)], DECAY).unwrap().droop_v;
    let mut last = droop(&m);
    for rise in [1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4] {
        let now = droop(&m.behind_edges(&[Edge::new(rise).ok()]));
        println!("{rise:.0e} s: {now:.6} V");
        // an edge overshoots by 0.8 %
        assert!(now < 1.01 * last, "{now} {last}");
        last = now;
    }
    let dc = m.entries[0].at(0.0).re;
    assert!(last > dc && last < 1.1 * dc, "{last} {dc}");
}

#[test]
fn blame_follows_the_edge() {
    let m = rail(0.0);
    let fast = m.worst(&[load(0, 1.0)], DECAY).unwrap();
    let edged = m.behind_edges(&[Edge::new(1e-6).ok()]);
    let slow = edged.worst(&[load(0, 1.0)], DECAY).unwrap();
    let part = |w: &pdn::transient::worst::Worst, f: f64| {
        w.contributions
            .iter()
            .find(|c| (c.frequency_hz / f - 1.0).abs() < 1e-9)
            .unwrap()
            .part_v
    };
    // a 1 us edge cannot excite 12 MHz, but |h| alone would still blame it
    assert!(part(&slow, 1.2e7).abs() < 1e-3 * part(&fast, 1.2e7).abs());
    for w in [&fast, &slow] {
        // the edge's own poles are not a cause
        assert_eq!(w.contributions.len(), m.poles.len());
        let sum: f64 = w.contributions.iter().map(|c| c.share).sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }
}

#[test]
fn inputs_that_cannot_be_answered_are_refused() {
    let e = rail(5e-12).worst(&[load(0, 1.0)], DECAY).unwrap_err();
    assert!(e.contains("slew limit"), "{e}");
    assert!(rail(0.0).worst(&[], DECAY).is_err());
    assert!(rail(0.0).worst(&[load(0, -1.0)], DECAY).is_err());
    assert!(rail(0.0).worst(&[load(0, 1.0)], 0.0).is_err());
}
