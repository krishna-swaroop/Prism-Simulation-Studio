//! The board algebra against full evaluations, and the rankings.

#![allow(
    clippy::unwrap_used,
    reason = "helpers of tests, where a failure should panic"
)]

use super::common::{
    TAU, board, board_on_plane, c, empty, log_grid, part, problem, score_after, three_parts,
};
use pdn::decoupling::Complex64;
use pdn::decoupling::loaded::{Change, Loaded};
use pdn::decoupling::moves::Move;
use pdn::decoupling::problem::{Part, Problem, State};
use pdn::decoupling::rank::{RankOptions, rank};
use pdn::decoupling::score::score;
use pdn::impedance::evaluate::{Site, evaluate};
use pdn::impedance::extraction::Extraction;
use pdn::impedance::target::margin_db;

const OPTIONS: RankOptions = RankOptions {
    idle_db: 0.1,
    inductance_hz: 1e8,
    share: 0.1,
};

/// The reference solution: every part attached at once by [`pdn::impedance`].
fn full(p: &Problem<'_>, state: &State, observed: &[usize]) -> Vec<Vec<Complex64>> {
    let sites: Vec<Site> = p
        .sites
        .iter()
        .zip(&state.0)
        .filter_map(|(site, part)| {
            part.map(|i| Site {
                at: (site.port).into(),
                z: p.parts[i].z.clone(),
            })
        })
        .collect();
    let e = evaluate(p.x, observed, &sites).unwrap();
    e.points.into_iter().map(|a| a.z).collect()
}

/// Every kind of trial after `adds` parts against the full attach. Returns
/// the largest relative error of a load impedance.
fn worst_trial(x: &Extraction, adds: usize) -> f64 {
    let p = problem(x, three_parts(&x.freqs), 21, [0.05, 0.05]);
    let state = State((0..21).map(|i| (i < adds).then_some(i % 3)).collect());
    let loaded = Loaded::build(&p, &state).unwrap();
    let put = |site: usize| (0..3).map(move |part| Some((site, part)));
    let mut changes: Vec<Change> = put(20).map(|put| Change { out: None, put }).collect();
    for out in 0..adds {
        let puts = put(out).chain(put(20)).chain([None]);
        changes.extend(puts.map(|put| Change {
            out: Some(out),
            put,
        }));
    }
    let mut worst = 0.0_f64;
    for (change, curves) in changes.iter().zip(loaded.trials(&p, &changes).unwrap()) {
        let mut after = state.clone();
        if let Some(site) = change.out {
            after.0[site] = None;
        }
        if let Some((site, part)) = change.put {
            after.0[site] = Some(part);
        }
        for (ai, z) in full(&p, &after, &[0, 1]).iter().enumerate() {
            for load in 0..2 {
                let (got, want) = (curves[ai * 2 + load], z[load * 3]);
                worst = worst.max((got - want).norm() / want.norm());
            }
        }
    }
    worst
}

/// The matrix after adding impedance `t` at port `s`.
fn plus(m: &[Complex64], n: usize, s: usize, t: Complex64) -> Vec<Complex64> {
    let d = m[s * n + s] + t;
    (0..n * n)
        .map(|k| m[k] - m[k / n * n + s] * m[s * n + k % n] / d)
        .collect()
}

/// A regulator of 1 milliohm and 5 nH.
fn regulator(freqs: &[f64]) -> Vec<Complex64> {
    freqs.iter().map(|&f| c(1e-3, TAU * f * 5e-9)).collect()
}

#[test]
fn trials_equal_a_full_attach_after_1_5_and_20_adds() {
    // the board as extracted with its regulator in place, at port 22
    let mut x = board(3, 23, &log_grid(24, 1e5, 1e9));
    for (m, t) in x.z.iter_mut().zip(regulator(&x.freqs)) {
        *m = plus(m, 23, 22, t);
    }
    for adds in [0, 1, 5, 20] {
        let worst = worst_trial(&x, adds);
        println!("after {adds} adds: worst relative error {worst:.1e}");
        assert!(worst <= 1e-9);
    }
    // printed only: without any regulator the full attach has fewer digits
    let x = board_on_plane(3, 23, &log_grid(24, 1e5, 1e9), 2e-9);
    for adds in [1, 5, 20] {
        println!("2 nF alone, {adds} adds: {:.1e}", worst_trial(&x, adds));
    }
}

#[test]
fn a_locked_regulator_costs_no_digits_and_a_free_one_is_refused() {
    let n = 22;
    for from in [1e5, 1e3, 10.0] {
        let x = board_on_plane(3, n, &log_grid(24, from, 1e8), 2e-9);
        let mut parts = three_parts(&x.freqs);
        parts.push(Part {
            z: regulator(&x.freqs),
            ..parts[0].clone()
        });
        let mut p = problem(&x, parts, 20, [0.05, 0.05]);
        let state = State(
            (0..20)
                .map(|i| Some(if i == 19 { 3 } else { i % 3 }))
                .collect(),
        );
        // the regulator first, then one part after the other
        let mut z = x.z.clone();
        for site in [19].into_iter().chain(0..19) {
            let part = &p.parts[state.0[site].unwrap()];
            for (m, t) in z.iter_mut().zip(&part.z) {
                *m = plus(m, n, p.sites[site].port, *t);
            }
        }
        let free = Loaded::build(&p, &state).unwrap().curves();
        let refused = score(&p, &state);
        p.sites[19].locked = true;
        score(&p, &state).unwrap();
        let locked = Loaded::build(&p, &state).unwrap().curves();
        let error = |curves: &[Complex64]| {
            (0..curves.len())
                .map(|i| {
                    let exact = z[i / 2][i % 2 * (n + 1)];
                    (curves[i] - exact).norm() / exact.norm()
                })
                .fold(0.0, f64::max)
        };
        println!(
            "from {from:e} Hz: locked {:.1e}, free {:.1e}, refused {}",
            error(&locked),
            error(&free),
            refused.is_err()
        );
        // what one cancellation of 1e9 to 1 leaves of 16 digits, 1e-5 dB
        assert!(error(&locked) <= 1e-6);
        assert!(refused.is_err() || error(&free) <= 2e-5);
    }
}

#[test]
fn leave_one_out_is_the_difference_of_two_full_evaluations() {
    let x = board(5, 8, &log_grid(40, 1e5, 1e8));
    let p = problem(&x, three_parts(&x.freqs), 6, [0.05, 0.04]);
    let state = State(vec![Some(0), None, Some(1), Some(2), Some(2), Some(0)]);
    // margins straight from the reference solution, not through this crate
    let margins = |state: &State| -> Vec<f64> {
        let z = full(&p, state, &[0, 1]);
        [(0, 0.05), (3, 0.04)]
            .iter()
            .map(|&(at, limit)| {
                z.iter()
                    .map(|m| margin_db(limit, m[at].norm()))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect()
    };
    let with = margins(&state);
    let worst = |m: &[f64]| m[0].min(m[1]);
    let rows = rank(&p, &state, &OPTIONS).unwrap();
    assert_eq!(rows.len(), 5);
    let area = score(&p, &state).unwrap().violation_db_decades;
    for r in rows {
        let mut less = state.clone();
        less.0[r.site] = None;
        let without = margins(&less);
        assert!((r.effectiveness_db - (worst(&with) - worst(&without))).abs() < 1e-9);
        for load in 0..2 {
            let one = with[load] - without[load];
            assert!((r.load_effectiveness_db[load] - one).abs() < 1e-9);
        }
        let more = score(&p, &less).unwrap().violation_db_decades - area;
        assert!((r.violation_area_db_decade - more).abs() < 1e-9);
        assert_eq!(r.idle, r.effectiveness_db < 0.1 && more < 0.1);
    }
}

#[test]
fn a_users_changes_score_as_the_state_they_lead_to() {
    let x = board(5, 8, &log_grid(40, 1e5, 1e8));
    let mut p = problem(&x, three_parts(&x.freqs), 6, [0.05, 0.04]);
    p.sites[5].locked = true;
    p.sites[4].allowed = vec![1];
    let state = State(vec![Some(0), None, Some(1), None, None, Some(0)]);
    let moves = [
        Move::Add { site: 1, part: 2 },
        Move::Swap { site: 0, part: 1 },
        Move::Relocate { from: 2, to: 4 },
        Move::Remove { site: 1 },
    ];
    let after = State(vec![Some(1), None, None, None, Some(1), Some(0)]);
    let got = score_after(&p, &state, &moves).unwrap();
    assert_eq!(got, score(&p, &after).unwrap());
    assert_eq!((got.count, got.bom_lines), (2, 1));
    assert_eq!(
        score_after(&p, &state, &[]).unwrap(),
        score(&p, &state).unwrap()
    );
    for (bad, says) in [
        (Move::Remove { site: 5 }, "locked"),
        (Move::Remove { site: 1 }, "empty"),
        (Move::Add { site: 0, part: 1 }, "occupied"),
        (Move::Add { site: 4, part: 0 }, "not allowed"),
        (Move::Add { site: 9, part: 0 }, "out of range"),
        (Move::Relocate { from: 0, to: 0 }, "source and destination"),
    ] {
        let e = score_after(&p, &state, &[bad]).unwrap_err();
        assert!(e.contains(says), "{e}");
    }
}

/// Load and site with known self and mutual inductance.
fn two_ports(freqs: &[f64], mutual: f64) -> Extraction {
    let at = |f: f64, r: f64, l: f64| c(r, TAU * f * l);
    Extraction {
        names: vec!["U0".into(), "U1".into(), "S0".into()],
        freqs: freqs.to_vec(),
        z: freqs
            .iter()
            .map(|&f| {
                let m = at(f, 1e-3, mutual);
                let far = at(f, 1e-3, 0.0);
                let (load, site) = (at(f, 0.02, 2e-9), at(f, 0.01, 1e-9));
                vec![load, far, m, far, load, far, m, far, site]
            })
            .collect(),
    }
}

#[test]
fn loop_inductance_and_band_of_a_constructed_matrix() {
    let freqs = log_grid(9, 1e6, 1e8);
    let mut options = OPTIONS;
    options.inductance_hz = freqs[4];
    let placed = State(vec![Some(0)]);
    let parts = || vec![part("c", &freqs, [100e-9, 1e-2, 0.5e-9, 0.1])];
    let x = two_ports(&freqs, 0.5e-9);
    let p = problem(&x, parts(), 1, [1.0, 1.0]);
    let r = &rank(&p, &placed, &options).unwrap()[0];
    // 2 + 1 − 2 · 0.5 nH, and 2 + 1 nH to the uncoupled load
    assert!((r.loop_inductance_h[0].unwrap() - 2e-9).abs() < 1e-18);
    assert!((r.loop_inductance_h[1].unwrap() - 3e-9).abs() < 1e-18);
    // current of the one part: Z_sd / (Z_ss + Z_part)
    let acts: Vec<f64> = freqs
        .iter()
        .enumerate()
        .filter(|&(i, _)| (x.z[i][2] / (x.z[i][8] + p.parts[0].z[i])).norm() > options.share)
        .map(|(_, &f)| f)
        .collect();
    assert!(!acts.is_empty() && acts.len() < freqs.len());
    assert_eq!(r.band_of_action[0], Some([acts[0], acts[acts.len() - 1]]));
    // more mutual than self inductance has no loop to speak of
    let x = two_ports(&freqs, 2e-9);
    let p = problem(&x, parts(), 1, [1.0, 1.0]);
    let r = &rank(&p, &placed, &options).unwrap()[0];
    assert_eq!(r.loop_inductance_h[0], None);
    // a frequency that is not on the grid is refused, not guessed
    options.inductance_hz = 1.5e6;
    assert!(
        rank(&p, &placed, &options)
            .unwrap_err()
            .contains("not an extraction frequency")
    );
}

#[test]
fn violation_area_is_the_trapezoid_over_log_frequency() {
    // bare |Z| of 1, 10, 10, 1 ohm a decade apart against 1 ohm: 0, 20, 20, 0 dB
    let x = Extraction {
        names: vec!["U0".into(), "U1".into()],
        freqs: vec![1e5, 1e6, 1e7, 1e8],
        z: [1.0, 10.0, 10.0, 1.0]
            .iter()
            .map(|&r| vec![c(r, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(0.5, 0.0)])
            .collect(),
    };
    let mut p = problem(&x, Vec::new(), 0, [1.0, 1.0]);
    let s = score(&p, &empty(&p)).unwrap();
    assert!((s.loads[0].violation_db_decades - 40.0).abs() < 1e-9);
    assert_eq!(s.loads[1].violation_db_decades, 0.0);
    assert!((s.worst_margin_db + 20.0).abs() < 1e-12 && !s.met);
    assert_eq!((s.loads[0].at_hz, s.loads[0].judged_hz), (1e6, [1e5, 1e8]));
    // the band cuts the integral, and one point is not enough to judge
    p.band = [1e6, 1e7];
    assert!((score(&p, &empty(&p)).unwrap().violation_db_decades - 20.0).abs() < 1e-9);
    p.band = [1e6, 2e6];
    assert!(
        score(&p, &empty(&p))
            .unwrap_err()
            .contains("`U0` has 1 extraction")
    );
}

#[test]
fn a_bad_problem_is_refused_by_name() {
    let x = board(1, 5, &log_grid(5, 1e5, 1e8));
    let good = || problem(&x, three_parts(&x.freqs), 3, [0.1, 0.1]);
    assert!(good().check().is_ok());
    let says = |change: fn(&mut Problem<'_>), text: &str| {
        let mut p = good();
        change(&mut p);
        let e = p.check().unwrap_err();
        assert!(e.contains(text), "{e}");
    };
    says(|p| p.sites[2].port = 9, "`S2` port 9 is out of range");
    says(|p| p.sites[2].port = 2, "`S2` repeats port 2");
    says(|p| p.sites[0].allowed.push(3), "`S0` allows part 3");
    says(|p| p.parts[1].z.truncate(2), "`mid` has 2 impedances");
    says(|p| p.parts[1].z[0].re = f64::NAN, "`mid` has a non-finite");
    says(|p| p.parts[0].cost = Some(-1.0), "`bulk`: cost");
    says(|p| p.parts[0].area_m2 = Some(f64::NAN), "`bulk`: area");
    says(|p| p.observed[1].port = 7, "`U1` port 7");
    says(|p| p.observed.clear(), "no observed loads");
    says(|p| p.band = [2.0, 1.0], "band");
    says(|p| p.guard_db = f64::INFINITY, "guard_db");
    let p = good();
    assert!(
        score(&p, &State(vec![None]))
            .unwrap_err()
            .contains("expected 3")
    );
    assert!(score(&p, &State(vec![Some(5), None, None])).is_err());
}
