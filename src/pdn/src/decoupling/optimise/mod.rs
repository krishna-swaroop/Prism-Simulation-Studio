//! The best next change, and the cheapest part set that meets the targets.
//!
//! [`suggest`] is exhaustive over single moves. [`optimise`] is a local
//! search: it proves nothing about sets it did not visit. `met: false` means
//! that no set was found, not that none exists, and a found set may not be
//! the cheapest one. Every state is scored exactly, so `met: true` holds for
//! the stored matrix, the part models and the judged frequencies given.

mod bom;
mod front;
mod grow;
mod options;
mod order;
mod search;

pub use crate::decoupling::moves::Move;
pub use crate::decoupling::score::CostTerm;

use crate::decoupling::loaded::Loaded;
use crate::decoupling::problem::{Problem, State};
use crate::decoupling::score::{Judge, Score};
use options::Permit;
use order::{by_margin, by_violation};
use rayon::prelude::*;
use search::{Growth, Search};
use std::cmp::Ordering;

/// What the search looks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Objective {
    /// Meet every target at the least cost, terms compared in order. Equal
    /// cost is settled by the better worst margin.
    MinCost {
        /// Cost terms, most important first.
        priority: Vec<CostTerm>,
    },
    /// The best worst margin with at most `count` parts on unlocked sites.
    MinViolation {
        /// Most parts allowed on unlocked sites.
        count: usize,
    },
}

/// What may happen to the parts of the initial state. Sites that start
/// empty are always free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Existing {
    /// They stay as they are.
    Fixed,
    /// Their sites stay filled, but may get another part.
    Swappable,
    /// They may be swapped, moved and removed.
    Removable,
}

/// Limits of a search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Most parts on unlocked sites.
    pub max_count: Option<usize>,
    /// Most distinct part ids on unlocked sites.
    pub max_bom_lines: Option<usize>,
    /// What may happen to the parts already there.
    pub existing: Existing,
    /// Most moves from the initial state to the result.
    pub max_moves: usize,
}

/// A single move and the score after it.
#[derive(Clone, Debug, PartialEq)]
pub struct Suggestion {
    /// The move.
    pub mv: Move,
    /// The score after it.
    pub score: Score,
}

/// One move of a search.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The move.
    pub mv: Move,
    /// The score after it.
    pub score: Score,
    /// The move is one of several made as a single change, and more of them
    /// follow. The score here is a stop on the way and may be worse than
    /// before; it is the finished change that the search judged.
    pub partial: bool,
}

/// A state on the trade-off curve: no visited state within the limits is
/// both as cheap and better.
#[derive(Clone, Debug, PartialEq)]
pub struct FrontPoint {
    /// Primary cost term: the first of `priority`, or the part count.
    pub cost: f64,
    /// Score of the state.
    pub score: Score,
    /// The state.
    pub state: State,
}

/// The result of a search.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// Moves from the initial state to `state`, in order.
    pub trajectory: Vec<Step>,
    /// The best state found.
    pub state: State,
    /// Its score.
    pub score: Score,
    /// Every target is met and every limit is kept.
    pub met: bool,
    /// Limits the state breaks because no permitted change could restore
    /// them; empty when all are kept.
    pub limits_broken: Vec<String>,
    /// `max_moves` stopped the search while it still had an improvement.
    pub stopped_early: bool,
    /// Trade-off between the primary cost term and the worst margin over
    /// every state tried within the limits, cheapest first. For `MinCost` the
    /// search stops at the guard, so ask again with a higher `guard_db` to
    /// extend the curve towards more margin.
    pub front: Vec<FrontPoint>,
}

/// Whether a move is worth showing: less violation, or no more violation
/// and something else better.
fn makes_better(after: &Score, before: &Score) -> bool {
    match order::area(after, before) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => {
            order::margin(after, before) == Ordering::Less
                || order::cheaper(after.cost, before.cost)
                || after.count < before.count
        }
    }
}

/// The best `n` single moves on unlocked sites, best first: least violation
/// area, then best worst margin, least cost, fewest parts, and last the
/// lower site and part index. A move that adds violation, or that makes
/// nothing better, is left out. One that helps a load may still cost another
/// its margin: the score lists every load.
///
/// # Errors
/// An invalid problem or state, or a singular trial.
pub fn suggest(problem: &Problem<'_>, state: &State, n: usize) -> Result<Vec<Suggestion>, String> {
    problem.check()?;
    let loaded = Loaded::build_checked(problem, state)?;
    let judge = Judge::new(problem);
    let before = judge.score(state, &loaded.curves())?;
    let permit = Permit::new(problem, state, Existing::Removable);
    let mut changes = permit.additions(state);
    changes.extend(permit.single_changes(state));
    let mut rows = Vec::new();
    for (change, curves) in changes.iter().zip(loaded.trials(problem, &changes)?) {
        let after = change.applied(state);
        let score = judge.score(&after, &curves)?;
        if !makes_better(&score, &before) {
            continue;
        }
        // a change of this kind is always exactly one move
        rows.extend(
            crate::decoupling::moves::between(state, &after)
                .into_iter()
                .map(|mv| {
                    (
                        change.key(state),
                        Suggestion {
                            mv,
                            score: score.clone(),
                        },
                    )
                }),
        );
    }
    rows.sort_by(|(ka, a), (kb, b)| {
        by_violation(&a.score, &b.score)
            .then_with(|| order::optional(a.score.cost, b.score.cost))
            .then_with(|| a.score.count.cmp(&b.score.count))
            .then_with(|| ka.cmp(kb))
    });
    rows.truncate(n);
    Ok(rows.into_iter().map(|(_, s)| s).collect())
}

/// Refuses an objective that needs cost data some usable part lacks.
fn check_objective(
    problem: &Problem<'_>,
    initial: &State,
    objective: &Objective,
) -> Result<(), String> {
    let Objective::MinCost { priority } = objective else {
        return Ok(());
    };
    if priority.is_empty() {
        return Err("optimise: MinCost needs at least one cost term".into());
    }
    let usable = problem
        .sites
        .iter()
        .zip(&initial.0)
        .filter(|(site, _)| !site.locked)
        .flat_map(|(site, now)| site.allowed.iter().chain(now));
    for &p in usable {
        let part = &problem.parts[p];
        let missing = priority.iter().find(|term| match term {
            CostTerm::Cost => part.cost.is_none(),
            CostTerm::Area => part.area_m2.is_none(),
            CostTerm::Count | CostTerm::BomLines => false,
        });
        if let Some(term) = missing {
            return Err(format!(
                "optimise: part {p} `{}` has no value for the cost term {term:?}",
                part.id
            ));
        }
    }
    Ok(())
}

/// Searches for the best part set from `initial`.
///
/// The search is run from several first sets and the best result is
/// returned, the greedy one on a tie:
///
/// - greedy: the addition with the least violation area, while it is worth
///   it; with a limit on part ids, once more with that limit held;
/// - by size: the best sets of each size, found by additions and exchanges
///   from a board without the parts that may be removed, judged by violation area and once more by worst margin.
///
/// Each first set is pruned, least effective part first, and refined by swaps
/// and relocations, then by moving and changing a part at once, then by
/// replacing two parts with one or, where the first cost term is not the
/// count, one with two. If there are too many part ids, the least used are
/// replaced. A change of these that makes a load miss a guard it met is
/// refused. The result does not depend on the thread count.
///
/// The limits are hard: parts beyond `max_count` (or the count of
/// `MinViolation`) are removed first even where that adds violation.
///
/// # Errors
/// An invalid problem or state, an empty `priority`, a cost term for which a
/// usable part has no value, a singular trial, or a result with too few digits
/// left.
pub fn optimise(
    problem: &Problem<'_>,
    initial: &State,
    objective: &Objective,
    limits: &Limits,
) -> Result<Outcome, String> {
    problem.check()?;
    problem.check_state(initial)?;
    check_objective(problem, initial, objective)?;
    let mut runs = vec![
        Growth::Greedy { hold_ids: false },
        Growth::BySize(by_violation),
        Growth::BySize(by_margin),
    ];
    if limits.max_bom_lines.is_some() {
        runs.push(Growth::Greedy { hold_ids: true });
    }
    let done: Vec<Result<Outcome, String>> = runs
        .par_iter()
        .map(|&growth| Search::new(problem, initial, objective, limits)?.run(growth))
        .collect();
    let mut best: Option<Outcome> = None;
    for run in done {
        let run = run?;
        best = Some(match best {
            Some(best) => better_of(objective, best, run),
            None => run,
        });
    }
    let best = best.ok_or("optimise: no search was run")?;
    Loaded::build_checked(problem, &best.state)?;
    Ok(best)
}

/// The better result, `a` on a tie, with the trade-off curves of both.
fn better_of(objective: &Objective, a: Outcome, b: Outcome) -> Outcome {
    let order = (b.limits_broken.len().cmp(&a.limits_broken.len()))
        .then_with(|| objective.rank(&b.score, &a.score));
    let (mut best, other) = if order == Ordering::Less {
        (b, a)
    } else {
        (a, b)
    };
    best.front = front::merged(best.front, other.front);
    best
}
