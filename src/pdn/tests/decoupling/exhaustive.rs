//! The search against every state of small boards.

#![allow(
    clippy::unwrap_used,
    reason = "helpers of tests, where a failure should panic"
)]

use super::common::{board, empty, log_grid, problem, three_parts};
use pdn::decoupling::Complex64;
use pdn::decoupling::optimise::{CostTerm, Existing, Limits, Objective, Outcome, optimise};
use pdn::decoupling::problem::Problem;
use pdn::decoupling::score::score;
use pdn::impedance::extraction::Extraction;
use pdn::impedance::target::margin_db;

/// Slack above the best state of the intended size, dB. Small, so that few
/// states of that size meet the target and the search is hard.
const SLACK_DB: f64 = 0.3;

/// Differences below this are none to the search, dB.
const STEP_DB: f64 = 1e-5;

/// A target no state comes near, ohm.
const INFEASIBLE: f64 = 1e-5;

fn limits() -> Limits {
    Limits {
        max_count: None,
        max_bom_lines: None,
        existing: Existing::Removable,
        max_moves: 200,
    }
}

fn min_cost(terms: &[CostTerm]) -> Objective {
    Objective::MinCost {
        priority: terms.to_vec(),
    }
}

/// Boards 1 to 30, or `COUNT` boards from seed `FIRST` for a wider survey.
fn boards() -> Vec<Extraction> {
    let freqs = log_grid(31, 1e5, 1e8);
    let first: u64 = std::env::var("FIRST").map_or(1, |v| v.parse().unwrap());
    let count: u64 = std::env::var("COUNT").map_or(30, |v| v.parse().unwrap());
    (first..first + count)
        .map(|seed| board(seed, 8, &freqs))
        .collect()
}

/// One state of the exhaustive search, reckoned without this crate.
struct Known {
    count: usize,
    cost: f64,
    /// One bit for each part used.
    ids: u32,
    /// Largest |Z| of each load over the grid.
    peak: [f64; 2],
    /// Violation area against 1e-5 ohm at both loads.
    area: f64,
}

impl Known {
    fn margin(&self, targets: [f64; 2]) -> f64 {
        margin_db(targets[0], self.peak[0]).min(margin_db(targets[1], self.peak[1]))
    }
}

/// Every state, by adding one site's part at a time to the whole matrix.
fn every_state(p: &Problem<'_>) -> Vec<Known> {
    let mut out = Vec::new();
    let bare = Known {
        count: 0,
        cost: 0.0,
        ids: 0,
        peak: [0.0; 2],
        area: 0.0,
    };
    descend(p, 0, &p.x.z, &bare, &mut out);
    out
}

fn descend(
    p: &Problem<'_>,
    site: usize,
    z: &[Vec<Complex64>],
    so_far: &Known,
    out: &mut Vec<Known>,
) {
    let (count, cost, ids) = (so_far.count, so_far.cost, so_far.ids);
    let n = p.x.ports();
    if site == p.sites.len() {
        let mags = |load: usize| z.iter().map(move |m| m[load * n + load].norm());
        let peak = [0, 1].map(|load| mags(load).fold(0.0, f64::max));
        let logs: Vec<f64> = p.x.freqs.iter().map(|f| f.log10()).collect();
        let area = [0, 1].map(|load| {
            let short: Vec<f64> = mags(load).map(|m| -margin_db(INFEASIBLE, m)).collect();
            (1..short.len())
                .map(|i| 0.5 * (short[i] + short[i - 1]) * (logs[i] - logs[i - 1]))
                .sum::<f64>()
        });
        out.push(Known {
            count,
            cost,
            ids,
            peak,
            area: area[0] + area[1],
        });
        return;
    }
    descend(p, site + 1, z, so_far, out);
    let s = p.sites[site].port;
    for (i, part) in p.parts.iter().enumerate() {
        let after: Vec<Vec<Complex64>> = z
            .iter()
            .zip(&part.z)
            .map(|(m, t)| {
                let d = m[s * n + s] + t;
                (0..n * n)
                    .map(|k| m[k] - m[k / n * n + s] * m[s * n + k % n] / d)
                    .collect()
            })
            .collect();
        let next = Known {
            count: count + 1,
            cost: cost + part.cost.unwrap(),
            ids: ids | 1 << i,
            peak: [0.0; 2],
            area: 0.0,
        };
        descend(p, site + 1, &after, &next, out);
    }
}

/// A board whose targets the best states of `size` parts just meet, and all
/// its states.
fn tight(x: &Extraction, size: usize) -> (Problem<'_>, [f64; 2], Vec<Known>) {
    let all = every_state(&problem(x, three_parts(&x.freqs), 6, [1.0, 1.0]));
    let start = [0.1, 0.13];
    let best = all
        .iter()
        .filter(|s| s.count == size)
        .map(|s| s.margin(start))
        .fold(f64::NEG_INFINITY, f64::max);
    let targets = start.map(|t| t * 10f64.powf((SLACK_DB - best) / 20.0));
    (problem(x, three_parts(&x.freqs), 6, targets), targets, all)
}

/// What must hold for every result, optimal or not.
fn check_honest(p: &Problem<'_>, out: &Outcome) {
    assert_eq!(out.score, score(p, &out.state).unwrap());
    assert_eq!(out.met, out.score.met && out.limits_broken.is_empty());
    for pair in out.front.windows(2) {
        assert!(pair[0].cost < pair[1].cost);
        assert!(pair[0].score.worst_margin_db < pair[1].score.worst_margin_db);
    }
    for point in &out.front {
        let again = score(p, &point.state).unwrap();
        assert!((again.worst_margin_db - point.score.worst_margin_db).abs() < STEP_DB);
    }
}

/// Runs the search on tight boards and prints it beside the exhaustive
/// optimum. Returns how many it missed.
fn compare(
    boards: &[Extraction],
    terms: &[CostTerm],
    max_bom_lines: Option<usize>,
    value: fn(&Known) -> f64,
) -> usize {
    let within = |s: &&Known| max_bom_lines.is_none_or(|most| s.ids.count_ones() as usize <= most);
    let limits = Limits {
        max_bom_lines,
        ..limits()
    };
    let (mut missed, mut unmet) = (0, 0);
    println!(
        "{terms:?}, ids {max_bom_lines:?}: board, intended size | states that meet it | exhaustive | found"
    );
    for (i, x) in boards.iter().enumerate() {
        let size = 2 + i % 4;
        let (p, targets, all) = tight(x, size);
        let out = optimise(&p, &empty(&p), &min_cost(terms), &limits).unwrap();
        check_honest(&p, &out);
        let met: Vec<f64> = all
            .iter()
            .filter(within)
            .filter(|s| s.margin(targets) >= 0.0)
            .map(value)
            .collect();
        let want = met.iter().copied().fold(f64::INFINITY, f64::min);
        let got = out.score.term(terms[0]).unwrap();
        let miss = !met.is_empty() && (!out.met || got > want + 1e-9);
        assert!(!met.is_empty() || !out.met, "no such state exists");
        assert!(!out.met || got >= want - 1e-9, "better than the best");
        missed += usize::from(miss);
        unmet += usize::from(miss && !out.met);
        println!(
            "{:>4} {size} | {:>4} of 4096 | {want:.2} | {got:.2}{}{}",
            i + 1,
            met.len(),
            if out.met { "" } else { " not met" },
            if miss { "  MISS" } else { "" }
        );
    }
    println!(
        "{terms:?}, ids {max_bom_lines:?}: {missed} of {} missed, {unmet} of them not met",
        boards.len()
    );
    missed
}

#[test]
fn fewest_parts_match_the_exhaustive_search() {
    let missed = compare(&boards(), &[CostTerm::Count], None, |s| s.count as f64);
    assert_eq!(missed, 0);
}

/// The search is a heuristic. On 400 further boards (seeds from 1000 and
/// 2000) it never missed the fewest parts, and missed the least cost on 3,
/// by 0.10 against 0.50 to 0.70.
#[test]
fn least_cost_is_close_to_the_exhaustive_search() {
    let missed = compare(&boards(), &[CostTerm::Cost, CostTerm::Count], None, |s| {
        s.cost
    });
    assert!(missed * 20 <= boards().len(), "{missed}");
}

#[test]
fn fewest_parts_with_few_part_ids_match_the_exhaustive_search() {
    for ids in [1, 2] {
        let missed = compare(&boards(), &[CostTerm::Count], Some(ids), |s| s.count as f64);
        assert_eq!(missed, 0);
    }
}

/// The same for the best margin: 9 of 1600 missed, by 0.55 dB at most.
#[test]
fn best_margin_of_a_few_parts_is_close_to_the_exhaustive_search() {
    let (mut missed, mut tried, mut worst) = (0, 0, 0.0_f64);
    for (i, x) in boards().iter().enumerate() {
        let p = problem(x, three_parts(&x.freqs), 6, [0.1, 0.13]);
        let all = every_state(&p);
        for count in 1..=4 {
            let few = Objective::MinViolation { count };
            let out = optimise(&p, &empty(&p), &few, &limits()).unwrap();
            check_honest(&p, &out);
            assert!(out.score.count <= count);
            let best = all
                .iter()
                .filter(|s| s.count <= count)
                .map(|s| s.margin([0.1, 0.13]))
                .fold(f64::NEG_INFINITY, f64::max);
            let short = best - out.score.worst_margin_db;
            assert!(short > -STEP_DB, "better than the best");
            tried += 1;
            if short > STEP_DB {
                missed += 1;
                worst = worst.max(short);
                println!("MISS board {}, {count} parts: {short:.3} dB short", i + 1);
            }
        }
    }
    println!("best margin: {missed} of {tried} missed, by {worst:.3} dB at most");
    assert!(missed * 50 <= tried && worst < 0.6);
}

#[test]
fn an_infeasible_target_is_not_met_and_the_least_violation_is_found() {
    for (i, x) in boards().iter().enumerate().take(8) {
        let p = problem(x, three_parts(&x.freqs), 6, [INFEASIBLE; 2]);
        let all = every_state(&p);
        let out = optimise(&p, &empty(&p), &min_cost(&[CostTerm::Count]), &limits()).unwrap();
        check_honest(&p, &out);
        assert!(!out.met && out.limits_broken.is_empty());
        let area = all.iter().map(|s| s.area).fold(f64::INFINITY, f64::min);
        println!(
            "infeasible {}: area {:.6}, exhaustive {area:.6}",
            i + 1,
            out.score.violation_db_decades
        );
        assert!(out.score.violation_db_decades <= area * (1.0 + 1e-9));
    }
}
