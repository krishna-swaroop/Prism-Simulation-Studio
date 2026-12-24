//! Suggestions, limits, and determinism.

#![allow(
    clippy::unwrap_used,
    reason = "helpers of tests, where a failure should panic"
)]

use super::common::{board, empty, log_grid, problem, score_after, three_parts};
use pdn::decoupling::moves::{Move, apply};
use pdn::decoupling::optimise::{
    CostTerm, Existing, Limits, Objective, Outcome, Suggestion, optimise, suggest,
};
use pdn::decoupling::problem::{Problem, State};
use pdn::decoupling::score::{Score, score};
use pdn::impedance::extraction::Extraction;
use rayon::ThreadPoolBuilder;

const FREE: Limits = Limits {
    max_count: None,
    max_bom_lines: None,
    existing: Existing::Removable,
    max_moves: 200,
};

fn min_count() -> Objective {
    Objective::MinCost {
        priority: vec![CostTerm::Count],
    }
}

fn small() -> Extraction {
    board(4, 8, &log_grid(31, 1e5, 1e8))
}

/// Every single move there is, legal or not.
fn every_move(p: &Problem<'_>) -> Vec<Move> {
    let sites = 0..p.sites.len();
    let mut out = Vec::new();
    for site in sites.clone() {
        out.push(Move::Remove { site });
        for part in 0..p.parts.len() {
            out.push(Move::Add { site, part });
            out.push(Move::Swap { site, part });
        }
        out.extend(sites.clone().map(|to| Move::Relocate { from: site, to }));
    }
    out
}

#[test]
fn suggestions_are_the_best_of_every_single_move() {
    let x = small();
    let mut p = problem(&x, three_parts(&x.freqs), 6, [0.2, 0.2]);
    p.sites[0].locked = true;
    let state = State(vec![Some(0), Some(1), Some(1), None, None, Some(2)]);
    let now = score(&p, &state).unwrap();
    let step = |v: f64| (v / 1e-6).round();
    let key = |s: &Score| (step(s.violation_db_decades), step(-s.worst_margin_db));
    let mut known: Vec<Score> = every_move(&p)
        .iter()
        .filter(|mv| !matches!(mv, Move::Swap { site, part } if state.0[*site] == Some(*part)))
        .filter_map(|&mv| score_after(&p, &state, &[mv]).ok())
        .filter(|s| key(s).0 <= key(&now).0)
        .collect();
    known.sort_by(|a, b| key(a).partial_cmp(&key(b)).unwrap());
    let got = suggest(&p, &state, 8).unwrap();
    assert_eq!(got.len(), 8);
    for (Suggestion { mv, score }, want) in got.iter().zip(&known) {
        assert_eq!(key(score), key(want), "{mv:?}");
        let again = score_after(&p, &state, &[*mv]).unwrap();
        assert!((again.worst_margin_db - score.worst_margin_db).abs() < 1e-7);
        assert_eq!((again.count, again.cost), (score.count, score.cost));
    }
    assert!(suggest(&p, &state, 1000).unwrap().iter().all(|s| {
        key(&s.score).0 <= key(&now).0
            && !matches!(s.mv, Move::Remove { site: 0 } | Move::Swap { site: 0, .. })
    }));
}

#[test]
fn a_met_board_is_offered_cheaper_moves_but_none_that_breaks_it() {
    let x = small();
    let p = problem(&x, three_parts(&x.freqs), 6, [3.0, 3.0]);
    let full = State(vec![Some(1); 6]);
    assert!(score(&p, &full).unwrap().met);
    let all = suggest(&p, &full, 1000).unwrap();
    assert!(all.iter().all(|s| s.score.met));
    assert!(all.iter().any(|s| matches!(s.mv, Move::Remove { .. })));
}

/// The trajectory must lead from the initial state to the result, with the
/// scores it states.
fn replay(p: &Problem<'_>, initial: &State, out: &Outcome) {
    let mut state = initial.clone();
    for step in &out.trajectory {
        state = apply(p, &state, step.mv).unwrap();
        assert_eq!(step.score, score(p, &state).unwrap());
    }
    assert_eq!(state, out.state);
    assert!(out.trajectory.last().is_none_or(|s| !s.partial));
    assert_eq!(out.score, score(p, &state).unwrap());
}

#[test]
fn what_is_already_there_changes_only_as_permitted() {
    let x = small();
    let mut p = problem(&x, three_parts(&x.freqs), 6, [0.2, 0.2]);
    p.sites[1].locked = true;
    p.sites[2].locked = true;
    let start = State(vec![Some(2), Some(2), None, Some(2), None, None]);
    for existing in [Existing::Fixed, Existing::Swappable, Existing::Removable] {
        let limits = Limits { existing, ..FREE };
        for objective in [min_count(), Objective::MinViolation { count: 3 }] {
            let out = optimise(&p, &start, &objective, &limits).unwrap();
            replay(&p, &start, &out);
            assert_eq!(out.state.0[1..3], start.0[1..3], "locked");
            for point in &out.front {
                assert_eq!(point.state.0[1..3], start.0[1..3], "locked");
                let now = [point.state.0[0], point.state.0[3]];
                match existing {
                    Existing::Fixed => assert_eq!(now, [Some(2); 2]),
                    Existing::Swappable => assert!(now.iter().all(Option::is_some)),
                    Existing::Removable => {}
                }
            }
            assert!(
                out.front
                    .iter()
                    .any(|f| f.score.worst_margin_db >= out.score.worst_margin_db - 1e-6)
            );
        }
    }
}

#[test]
fn a_count_limit_below_the_present_count_is_kept_or_reported() {
    let x = small();
    let p = problem(&x, three_parts(&x.freqs), 6, [0.2, 0.2]);
    let full = State(vec![Some(1); 6]);
    let two = Objective::MinViolation { count: 2 };
    let out = optimise(&p, &full, &two, &FREE).unwrap();
    replay(&p, &full, &out);
    assert!(out.score.count <= 2 && out.limits_broken.is_empty());
    assert!(out.front.iter().all(|f| f.score.count <= 2));
    let from_empty = optimise(&p, &empty(&p), &two, &FREE).unwrap();
    assert!((out.score.worst_margin_db - from_empty.score.worst_margin_db).abs() < 1e-6);

    // targets that are met, but by parts that may not be taken away
    let p = problem(&x, three_parts(&x.freqs), 6, [3.0, 3.0]);
    let limits = Limits {
        max_count: Some(4),
        existing: Existing::Fixed,
        ..FREE
    };
    let out = optimise(&p, &full, &min_count(), &limits).unwrap();
    assert!(out.score.met && !out.met && out.front.is_empty());
    assert_eq!(out.limits_broken.len(), 1);
    assert!(out.limits_broken[0].contains("6 parts against a limit of 4"));
}

#[test]
fn a_board_that_breaks_the_limits_does_as_well_as_an_empty_one() {
    let freqs = log_grid(31, 1e5, 1e8);
    for seed in 1..=10 {
        let x = board(seed, 8, &freqs);
        let few = Objective::MinViolation { count: 3 };
        let p = problem(&x, three_parts(&freqs), 6, [0.1, 0.1]);
        // a target that three parts can meet
        let reach = optimise(&p, &empty(&p), &few, &FREE).unwrap();
        let ohm = 0.1 * 10f64.powf((0.3 - reach.score.worst_margin_db) / 20.0);
        let p = problem(&x, three_parts(&freqs), 6, [ohm, ohm]);
        let limits = Limits {
            max_bom_lines: Some(2),
            max_count: Some(5),
            ..FREE
        };
        let mixed = State([0, 1, 2, 0, 1, 2].map(Some).to_vec());
        let fresh = optimise(&p, &empty(&p), &min_count(), &limits).unwrap();
        let out = optimise(&p, &mixed, &min_count(), &limits).unwrap();
        replay(&p, &mixed, &out);
        assert!(out.limits_broken.is_empty());
        assert_eq!((out.met, out.score.count), (fresh.met, fresh.score.count));
    }
}

#[test]
fn part_ids_are_merged_when_they_are_a_cost() {
    let x = small();
    let p = problem(&x, three_parts(&x.freqs), 6, [3.0, 3.0]);
    let start = State(vec![Some(0), Some(0), Some(1), Some(2), None, None]);
    let objective = Objective::MinCost {
        priority: vec![CostTerm::BomLines, CostTerm::Count],
    };
    let limits = Limits {
        existing: Existing::Swappable,
        ..FREE
    };
    let out = optimise(&p, &start, &objective, &limits).unwrap();
    replay(&p, &start, &out);
    assert!(out.met);
    assert_eq!((out.score.bom_lines, out.score.count), (1, 4));
}

#[test]
fn missing_costs_are_refused_where_they_matter() {
    let x = small();
    let mut p = problem(&x, three_parts(&x.freqs), 6, [0.2, 0.2]);
    p.parts[1].cost = None;
    let by_cost = Objective::MinCost {
        priority: vec![CostTerm::Count, CostTerm::Cost],
    };
    let e = optimise(&p, &empty(&p), &by_cost, &FREE).unwrap_err();
    assert!(
        e.contains("`mid` has no value for the cost term Cost"),
        "{e}"
    );
    let none = Objective::MinCost { priority: vec![] };
    assert!(optimise(&p, &empty(&p), &none, &FREE).is_err());
    assert!(optimise(&p, &empty(&p), &min_count(), &FREE).is_ok());
    let s = score(&p, &State(vec![Some(1), None, None, None, None, None])).unwrap();
    assert!(s.cost.is_none() && s.area_m2.is_some());
}

#[test]
fn the_move_limit_is_kept_and_reported() {
    let x = small();
    let p = problem(&x, three_parts(&x.freqs), 6, [1e-5, 1e-5]);
    for max_moves in 0..4 {
        let limits = Limits { max_moves, ..FREE };
        let out = optimise(&p, &empty(&p), &min_count(), &limits).unwrap();
        replay(&p, &empty(&p), &out);
        assert!(out.trajectory.len() <= max_moves && out.stopped_early && !out.met);
    }
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    // large enough that the trials are shared between threads
    let x = board(9, 16, &log_grid(200, 1e5, 1e8));
    let p = problem(&x, three_parts(&x.freqs), 14, [0.2, 0.25]);
    let limits = Limits {
        max_bom_lines: Some(2),
        ..FREE
    };
    let run = || {
        let out = optimise(&p, &empty(&p), &min_count(), &limits).unwrap();
        let next = suggest(&p, &out.state, 10).unwrap();
        (out, next)
    };
    let first = run();
    assert!(!first.0.trajectory.is_empty());
    assert_eq!(first, run());
    for threads in [1, 4] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(first, pool.install(run), "{threads} threads");
    }
}
