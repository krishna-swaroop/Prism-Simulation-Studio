//! The smooth edge against its definition and against the same current fed in
//! point by point.
use super::common::*;
use pdn::transient::edge::Edge;
use pdn::transient::model::Model;
use pdn::transient::response::{Pwl, ResponseOptions, Stimulus};
use sim_numerics::vfit::{Pole, Rational};
use std::f64::consts::TAU;

const RISE: f64 = 5e-9;

/// A regulator, a capacitor's resonance, a plane's, and some inductance.
fn board() -> Model {
    let r = Rational {
        poles: vec![
            Pole::Real(-3e5),
            Pole::Pair(-3e6, TAU * 1.2e7),
            Pole::Pair(-2e7, TAU * 1e9),
        ],
        c: vec![600.0, 6e4, -8e3, 5e5, 1e5],
        d: 1e-3,
        e: 100e-12,
    };
    model_of(vec![r], (1e4, 2e9))
}

fn jumps(points: &[(f64, f64)]) -> Pwl {
    let mut out = vec![points[0]];
    for w in points.windows(2) {
        out.extend([(w[1].0, w[0].1), w[1]]);
    }
    Pwl(out)
}

fn options(max_points: usize) -> ResponseOptions {
    ResponseOptions {
        v_nominal: 0.0,
        max_points,
        t_stop: Some(300e-9),
    }
}

#[test]
fn the_edge_takes_as_long_as_the_ramp_it_stands_for() {
    let edge = Edge::new(RISE).unwrap();
    let i = edge.current(&jumps(&[(0.0, 1.0), (0.0, 3.0)])).0;
    let at = |level: f64| {
        let k = i.iter().position(|p| p.1 >= level).unwrap();
        let (a, b) = (i[k - 1], i[k]);
        a.0 + (level - a.1) / (b.1 - a.1) * (b.0 - a.0)
    };
    // 10 to 90 % of a straight ramp is 0.8 of it
    let ratio = (at(2.8) - at(1.2)) / (0.8 * RISE);
    // the points are joined by lines
    assert!((ratio - 1.0).abs() < 3e-3, "{ratio}");
    let top = i.iter().map(|p| p.1).fold(f64::MIN, f64::max);
    assert!(top < 1.0 + 2.0 * 1.009, "{top}");
    let last = i.last().unwrap();
    assert!((last.1 - 3.0).abs() < 0.01, "{last:?}");
    // the charge it leaves behind is the jump's, one delay long
    let area: f64 = i
        .windows(2)
        .map(|w| (w[1].0 - w[0].0) * (3.0 - 0.5 * (w[0].1 + w[1].1)))
        .sum();
    assert!((area / (2.0 * edge.delay_s()) - 1.0).abs() < 0.02, "{area}");
    assert!(Edge::new(0.0).is_err() && Edge::new(f64::NAN).is_err());
}

/// The model behind the edge gives what the bare model gives when the same
/// smooth current is fed in as many short lines.
#[test]
fn the_low_pass_is_the_current_it_draws() {
    let pattern = jumps(&[(0.0, 0.5), (0.0, 2.5), (4e-9, 1.0), (40e-9, 2.0)]);
    let edge = Edge::new(RISE).unwrap();
    let m = board();
    let edged = m.behind_edges(&[Some(edge)]);
    let (a, b) = (m.entries[0].at(0.0), edged.entries[0].at(0.0));
    assert!((a - b).norm() < 1e-9 * a.norm(), "{a} {b}");
    let seen = Stimulus::Pwl(edge.current(&pattern));
    let want = response(&m, 0, &seen, &options(20_000)).unwrap();
    let got = response(&edged, 0, &Stimulus::Pwl(pattern), &options(20_000)).unwrap();
    println!("{} V against {} V", got.max_drop, want.max_drop);
    assert!((got.max_drop / want.max_drop - 1.0).abs() < 3e-3);
    assert!((got.final_drop / want.final_drop - 1.0).abs() < 1e-3);
    // no corner: the inductance's voltage comes and goes smoothly
    let swing = got.max_drop - got.min_drop;
    let jump = |v: &[f64]| {
        v.windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f64::max)
    };
    assert!(jump(&got.drop) < 0.15 * swing, "{}", jump(&got.drop));
    assert!(got.times.windows(2).all(|w| w[1] >= w[0]));
}

/// Two loads on different edges, and one that jumps, in one model.
#[test]
fn every_entry_has_its_own_edge() {
    let m = board();
    let one = |k: usize| Rational {
        c: m.entries[0].c.iter().map(|c| c * k as f64).collect(),
        e: 0.0,
        ..m.entries[0].clone()
    };
    let m = model_of(vec![one(1), one(2), one(3)], m.band_hz);
    let edges = [Edge::new(RISE).ok(), None, Edge::new(1e-6).ok()];
    let all = m.behind_edges(&edges);
    assert_eq!(all.edge_poles, 4);
    for (k, edge) in edges.iter().enumerate() {
        let alone = model_of(vec![m.entries[k].clone()], m.band_hz).behind_edges(&[*edge]);
        for f in [0.0, 1e5, 1e7, 3e8] {
            let (a, b) = (all.entries[k].at(TAU * f), alone.entries[0].at(TAU * f));
            assert!(
                (a - b).norm() <= 1e-9 * m.entries[k].at(TAU * f).norm(),
                "{k} {f}: {a} {b}"
            );
        }
    }
}
