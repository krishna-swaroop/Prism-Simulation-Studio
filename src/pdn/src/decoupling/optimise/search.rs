//! The local search behind [`super::optimise`].

use super::front::Front;
use super::options::Permit;
use super::order::{by_violation, margin};
use super::{CostTerm, Limits, Objective, Outcome, Step};
use crate::decoupling::loaded::{Change, Loaded};
use crate::decoupling::moves::{Move, apply, between};
use crate::decoupling::problem::{Problem, State};
use crate::decoupling::score::{Judge, Score};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::sync::Arc;

/// Relative drop in violation area below which an addition is not worth it.
const LEAST_GAIN: f64 = 1e-9;

/// Fewest scores in one parallel task: one score is a few microseconds.
const SCORES_PER_TASK: usize = 128;

/// Compares two scores, less is better.
pub(super) type Order = fn(&Score, &Score) -> Ordering;

/// How a run builds its first full set.
#[derive(Clone, Copy)]
pub(super) enum Growth {
    /// One best addition after another while each is worth it.
    Greedy {
        /// Additions keep the limit on part ids from the start.
        hold_ids: bool,
    },
    /// The best sets of each size in turn, found by additions and then
    /// exchanges, in the given order. Goes on where one more part alone makes
    /// matters worse, which is where the greedy growth stops.
    BySize(Order),
}

/// A state with its matrix.
pub(super) struct Base {
    pub(super) state: State,
    pub(super) loaded: Loaded,
}

impl Base {
    pub(super) fn new(problem: &Problem<'_>, state: State) -> Result<Self, String> {
        let loaded = Loaded::build(problem, &state)?;
        Ok(Self { state, loaded })
    }

    pub(super) fn trials(&self) -> Start<'_> {
        (&self.state, &self.loaded)
    }
}

/// The state that trials start from, and its matrix.
pub(super) type Start<'a> = (&'a State, &'a Loaded);

/// A scored state that is not yet accepted.
pub(super) type Found = (State, Score);

/// A state the search stood on, after so many moves.
struct Stop {
    moves: usize,
    state: State,
    score: Score,
}

pub(super) struct Search<'p, 'x> {
    pub(super) problem: &'p Problem<'x>,
    judge: Judge<'p, 'x>,
    pub(super) permit: Permit<'p, 'x>,
    pub(super) objective: &'p Objective,
    pub(super) limits: &'p Limits,
    pub(super) base: Arc<Base>,
    pub(super) score: Score,
    trajectory: Vec<Step>,
    stops: Vec<Stop>,
    front: Front,
    out_of_moves: bool,
    /// Exchanges the growth by size may still try.
    pub(super) effort: usize,
    /// During growth by size: the primary cost sets must stay below.
    pub(super) ceiling: Option<f64>,
    /// During growth by size: the score of the set it starts from.
    pub(super) grown_from: Option<Score>,
}

impl<'p, 'x> Search<'p, 'x> {
    pub(super) fn new(
        problem: &'p Problem<'x>,
        initial: &State,
        objective: &'p Objective,
        limits: &'p Limits,
    ) -> Result<Self, String> {
        let judge = Judge::new(problem);
        let base = Arc::new(Base::new(problem, initial.clone())?);
        let score = judge.score(initial, &base.loaded.curves())?;
        let mut search = Self {
            problem,
            judge,
            permit: Permit::new(problem, initial, limits.existing),
            objective,
            limits,
            base,
            score: score.clone(),
            trajectory: Vec::new(),
            stops: Vec::new(),
            front: Front::new(objective),
            out_of_moves: false,
            effort: usize::MAX,
            ceiling: None,
            grown_from: None,
        };
        search.stand(score);
        Ok(search)
    }

    /// The score of a state from its own matrix.
    pub(super) fn judged(&self, base: &Base) -> Result<Score, String> {
        self.judge.score(&base.state, &base.loaded.curves())
    }

    pub(super) fn state(&self) -> &State {
        &self.base.state
    }

    /// Records the state the search now stands on.
    fn stand(&mut self, score: Score) {
        if self.broken(&score).is_empty() {
            self.front.offer(&score, || self.base.state.clone());
        }
        self.stops.push(Stop {
            moves: self.trajectory.len(),
            state: self.base.state.clone(),
            score: score.clone(),
        });
        self.score = score;
    }

    pub(super) fn cap(&self) -> Option<usize> {
        match self.objective {
            Objective::MinCost { .. } => self.limits.max_count,
            Objective::MinViolation { count } => {
                Some(self.limits.max_count.map_or(*count, |m| m.min(*count)))
            }
        }
    }

    /// The limits a score breaks.
    pub(super) fn broken(&self, score: &Score) -> Vec<String> {
        [
            ("parts", score.count, self.cap()),
            ("part ids", score.bom_lines, self.limits.max_bom_lines),
        ]
        .iter()
        .filter_map(|&(what, n, most)| {
            let most = most.filter(|&most| n > most)?;
            Some(format!(
                "{n} {what} against a limit of {most}: no permitted change was found to lower it"
            ))
        })
        .collect()
    }

    /// Breaks no limit further than the present state does, or than the set
    /// that growth by size starts from.
    pub(super) fn keeps_limits(&self, s: &Score) -> bool {
        let from = self.grown_from.as_ref().unwrap_or(&self.score);
        let within =
            |n: usize, most: Option<usize>, now: usize| most.is_none_or(|m| n <= m.max(now));
        within(s.count, self.cap(), from.count)
            && within(s.bom_lines, self.limits.max_bom_lines, from.bom_lines)
    }

    /// Keeps the limits, and every load that meets the guard still does.
    pub(super) fn admissible(&self, s: &Score) -> bool {
        self.keeps_limits(s) && !self.score.newly_violated(s, self.problem.guard_db)
    }

    /// Scores every change from `base`, in order.
    fn tried(&self, base: Start<'_>, changes: &[Change]) -> Result<Vec<(Change, Score)>, String> {
        let (state, loaded) = base;
        let curves = loaded.trials(self.problem, changes)?;
        let scores: Vec<Result<Score, String>> = changes
            .par_iter()
            .with_min_len(SCORES_PER_TASK)
            .zip(&curves)
            .map(|(change, curves)| self.judge.score(&change.applied(state), curves))
            .collect();
        changes
            .iter()
            .zip(scores)
            .map(|(&change, score)| Ok((change, score?)))
            .collect()
    }

    /// The best `n` of the changes from `base` that pass, the earlier one
    /// first in a tie, after offering all of them to the trade-off curve.
    pub(super) fn top(
        &mut self,
        base: Start<'_>,
        changes: &[Change],
        passes: impl Fn(&Self, &Score) -> bool,
        order: impl Fn(&Score, &Score) -> Ordering,
        n: usize,
    ) -> Result<Vec<(Change, Score)>, String> {
        let mut tried = self.tried(base, changes)?;
        for (change, score) in &tried {
            if self.broken(score).is_empty() {
                self.front.offer(score, || change.applied(base.0));
            }
        }
        tried.retain(|(_, score)| passes(self, score));
        tried.sort_by(|(_, a), (_, b)| order(a, b));
        tried.truncate(n);
        Ok(tried)
    }

    /// The best of [`Self::top`] from the present state, then accepted. False
    /// when nothing passes.
    fn advance(
        &mut self,
        changes: &[Change],
        passes: impl Fn(&Self, &Score) -> bool,
        order: impl Fn(&Score, &Score) -> Ordering,
    ) -> Result<bool, String> {
        let base = Arc::clone(&self.base);
        match self.top(base.trials(), changes, passes, order, 1)?.pop() {
            Some((change, _)) => self.accept(change.applied(&base.state)),
            None => Ok(false),
        }
    }

    /// Goes to `state`, rebuilding the matrix. False when it is the present
    /// state, or when the moves left do not reach it.
    pub(super) fn accept(&mut self, state: State) -> Result<bool, String> {
        let moves = between(&self.base.state, &state);
        if moves.is_empty() {
            // a search must not take standing still for progress
            return Ok(false);
        }
        if self.trajectory.len() + moves.len() > self.limits.max_moves {
            self.out_of_moves = true;
            return Ok(false);
        }
        let mut left = moves;
        while !left.is_empty() {
            let mv = left.remove(self.next_of(&left)?);
            let next = apply(self.problem, &self.base.state, mv)?;
            self.base = Arc::new(Base::new(self.problem, next)?);
            let score = self
                .judge
                .score(&self.base.state, &self.base.loaded.curves())?;
            self.trajectory.push(Step {
                mv,
                score,
                partial: !left.is_empty(),
            });
        }
        if let Some(step) = self.trajectory.last() {
            let score = step.score.clone();
            self.stand(score);
        }
        Ok(true)
    }

    /// The move to make first, by the violation right after it. The moves
    /// touch different sites, so any order leads to the same state.
    fn next_of(&self, moves: &[Move]) -> Result<usize, String> {
        if moves.len() < 2 {
            return Ok(0);
        }
        let changes = moves
            .iter()
            .map(|&mv| Change::of(mv, &self.base.state))
            .collect::<Result<Vec<_>, String>>()?;
        let tried = self.tried(self.base.trials(), &changes)?;
        Ok((0..tried.len())
            .min_by(|&a, &b| by_violation(&tried[a].1, &tried[b].1))
            .unwrap_or(0))
    }

    /// Removes parts beyond the count limit, least harm first.
    fn trim(&mut self) -> Result<(), String> {
        while self.cap().is_some_and(|cap| self.score.count > cap) {
            let changes = self.permit.removals(&self.base.state);
            if !self.advance(&changes, |_, _| true, by_violation)? {
                break;
            }
        }
        Ok(())
    }

    /// Adds parts while each addition is worth it. The first pass goes by
    /// violation area; later passes must improve the objective, so that they
    /// cannot undo a refinement.
    fn grow(&mut self, first: bool, hold_ids: bool) -> Result<(), String> {
        let min_cost = matches!(self.objective, Objective::MinCost { .. });
        while !self.is_full() && !(min_cost && self.score.met) {
            let changes = self.permit.additions(&self.base.state);
            let passes = |s: &Self, new: &Score| {
                let now = s.score.violation_db_decades;
                let gains = now - new.violation_db_decades > LEAST_GAIN * now;
                (!hold_ids || s.keeps_limits(new))
                    && ((first || min_cost) && gains || s.objective.improves(new, &s.score))
            };
            if !self.advance(&changes, passes, by_violation)? {
                break;
            }
        }
        Ok(())
    }

    /// True when the part count has reached its limit.
    fn is_full(&self) -> bool {
        self.cap().is_some_and(|cap| self.score.count >= cap)
    }

    /// Removes parts, least effective first, while every target stays met.
    fn prune(&mut self) -> Result<bool, String> {
        let mut changed = false;
        while matches!(self.objective, Objective::MinCost { .. }) && self.score.met {
            let changes = self.permit.removals(&self.base.state);
            if !self.advance(&changes, |s, new| new.met && s.admissible(new), margin)? {
                break;
            }
            changed = true;
        }
        Ok(changed)
    }

    pub(super) fn improves(&self, new: &Score) -> bool {
        self.admissible(new) && self.objective.improves(new, &self.score)
    }

    /// Makes one improvement: a single move, else a part moved and changed
    /// at once, else two parts replaced by one, else one by two.
    fn refine(&mut self) -> Result<bool, String> {
        let objective = self.objective;
        let order = |a: &Score, b: &Score| objective.rank(a, b);
        let single = self.permit.single_changes(&self.base.state);
        if self.advance(&single, Self::improves, order)? {
            return Ok(true);
        }
        let exchanges = self.permit.exchanges(&self.base.state);
        if self.advance(&exchanges, Self::improves, order)? {
            return Ok(true);
        }
        let Objective::MinCost { priority } = objective else {
            return Ok(false);
        };
        if !self.score.met {
            return Ok(false);
        }
        if self.two_for_one()? {
            return Ok(true);
        }
        if priority[0] == CostTerm::Count {
            return Ok(false);
        }
        let state = self.one_for_two()?;
        state.map_or(Ok(false), |state| self.accept(state))
    }

    /// Takes one part out and exchanges another, over every pair: the way out
    /// of a set in which no part can be spared but one better placed part
    /// would do the work of two.
    fn two_for_one(&mut self) -> Result<bool, String> {
        let objective = self.objective;
        let order = |a: &Score, b: &Score| objective.rank(a, b);
        let mut best: Option<Found> = None;
        for removal in self.permit.removals(&self.base.state) {
            let base = Base::new(self.problem, removal.applied(&self.base.state))?;
            let changes = self.permit.exchanges(&base.state);
            let found = self.top(base.trials(), &changes, Self::improves, order, 1)?;
            let found = found
                .into_iter()
                .map(|(change, score)| (change.applied(&base.state), score));
            best = best
                .into_iter()
                .chain(found)
                .min_by(|a, b| order(&a.1, &b.1));
        }
        match best {
            Some((state, _)) => self.accept(state),
            None => Ok(false),
        }
    }

    /// Goes to the best state tried so far when that beats the present one:
    /// a state passed over during growth can turn out cheaper.
    fn revisit(&mut self) -> Result<bool, String> {
        let best = self
            .front
            .points()
            .iter()
            .filter(|p| self.improves(&p.score))
            .min_by(|a, b| self.objective.rank(&a.score, &b.score))
            .map(|p| p.state.clone());
        best.map_or(Ok(false), |state| self.accept(state))
    }

    /// Grows, prunes and refines until a full pass changes nothing.
    fn settle(&mut self, hold_ids: bool) -> Result<(), String> {
        let mut first = true;
        while !self.out_of_moves {
            self.grow(first, hold_ids)?;
            first = false;
            let pruned = self.prune()?;
            if !self.refine()? && !pruned {
                break;
            }
        }
        Ok(())
    }

    /// Runs the search.
    pub(super) fn run(mut self, growth: Growth) -> Result<Outcome, String> {
        self.trim()?;
        let hold_ids = match growth {
            Growth::Greedy { hold_ids } => hold_ids,
            Growth::BySize(order) => {
                let grown = self.by_size_and_cost(order);
                self.grown_from = None;
                self.accept(grown?)?;
                true
            }
        };
        loop {
            self.settle(hold_ids)?;
            if self.out_of_moves || !(self.drop_part_id()? || self.revisit()?) {
                break;
            }
        }
        self.finish()
    }

    /// The best state the search stood on, by limits kept, then objective,
    /// then fewest moves.
    fn finish(mut self) -> Result<Outcome, String> {
        let objective = self.objective;
        let best = std::mem::take(&mut self.stops)
            .into_iter()
            .map(|stop| (self.broken(&stop.score), stop))
            .min_by(|(ba, a), (bb, b)| {
                (ba.len().cmp(&bb.len())).then_with(|| objective.rank(&a.score, &b.score))
            });
        let (limits_broken, stop) = best.ok_or("optimise: no state was visited")?;
        self.trajectory.truncate(stop.moves);
        Ok(Outcome {
            trajectory: self.trajectory,
            met: stop.score.met && limits_broken.is_empty(),
            state: stop.state,
            score: stop.score,
            limits_broken,
            stopped_early: self.out_of_moves,
            front: self.front.into_points(),
        })
    }

    /// Scores `state` with every swap of `site` to one of `parts`, and
    /// returns the one with the least violation.
    pub(super) fn best_swap(
        &mut self,
        state: State,
        site: usize,
        parts: &[usize],
    ) -> Result<Option<Found>, String> {
        let base = Base::new(self.problem, state)?;
        let changes: Vec<Change> = parts
            .iter()
            .map(|&p| Change {
                out: Some(site),
                put: Some((site, p)),
            })
            .collect();
        Ok(self
            .top(base.trials(), &changes, |_, _| true, by_violation, 1)?
            .pop()
            .map(|(change, score)| (change.applied(&base.state), score)))
    }
}
