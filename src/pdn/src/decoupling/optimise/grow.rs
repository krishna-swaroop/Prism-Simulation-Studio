//! Growth size by size: the best sets of each size, one size after the other.

use super::order::{by_violation, cheaper, improves_by};
use super::search::{Base, Found, Order, Search};
use super::{CostTerm, Objective};
use crate::decoupling::loaded::{Change, Loaded};
use crate::decoupling::problem::{Part, State};
use crate::decoupling::score::Score;
use std::collections::BTreeSet;

/// Sets of one size that are grown further. One set misses sets whose parts
/// only work together; the constructed boards of the exhaustive test set the
/// value.
const WIDTH: usize = 32;

/// Most sets of the next size taken from one set, so that the sets kept do
/// not all share their beginnings.
const PER_SET: usize = 8;

/// Exchanges tried in looking for a better set near the best one, for each
/// order: about two seconds of one core on 40 sites and 160 frequencies, and
/// more than the boards of the exhaustive test use. A count, not a time, so
/// that the result is the same on every machine.
const EFFORT: usize = 100_000;

/// A set that is grown further, with its matrix.
struct Grown {
    set: Found,
    loaded: Loaded,
}

impl Search<'_, '_> {
    /// The growth by size, repeated among cheaper sets only while that finds
    /// one: the best sets by violation are seldom the cheap ones.
    pub(super) fn by_size_and_cost(&mut self, order: Order) -> Result<State, String> {
        let mut best = self.by_size(order)?;
        while let Some(cost) = self.cost_to_beat(&best) {
            self.ceiling = Some(cost);
            let next = self.by_size(order);
            self.ceiling = None;
            let next = next?;
            if !self.objective.improves(&next.1, &best.1) {
                break;
            }
            best = next;
        }
        Ok(best.0)
    }

    /// The primary cost of a set that meets the targets, where the number of
    /// parts does not settle it.
    fn cost_to_beat(&self, set: &Found) -> Option<f64> {
        match self.objective {
            Objective::MinCost { priority }
                if set.1.met && matches!(priority[0], CostTerm::Cost | CostTerm::Area) =>
            {
                set.1.term(priority[0])
            }
            _ => None,
        }
    }

    /// Keeps the limits and the ceiling on cost.
    fn may_grow(&self, new: &Score) -> bool {
        let below = |ceiling: f64| match self.objective {
            Objective::MinCost { priority } => cheaper(new.term(priority[0]), Some(ceiling)),
            Objective::MinViolation { .. } => true,
        };
        self.keeps_limits(new) && self.ceiling.is_none_or(below)
    }

    /// Adds every part to each of the best sets of one size, keeps the best
    /// sets of the next, exchanges parts in the very best, and so on up to
    /// the limits, whether or not a larger set is better. Returns the best
    /// set seen by the objective. Nothing is accepted.
    fn by_size(&mut self, order: Order) -> Result<Found, String> {
        let start = self.stripped()?;
        let mut best = (self.base.state.clone(), self.score.clone());
        if self.broken(&start.1).len() < self.broken(&best.1).len() {
            // the present state is no result while it breaks a limit
            best = start.clone();
        }
        self.grown_from = Some(start.1.clone());
        // the sets of each size, without their matrices
        let mut sizes: Vec<Vec<Found>> = vec![vec![start.clone()]];
        let mut sets = vec![self.grown(start)?];
        while self.worth_growing(&sets, &best.1) {
            sets = self.next_size(&sets, order)?;
            let Some(first) = sets.first().map(|g| g.set.clone()) else {
                break;
            };
            let first = self.exchanged(first, order, &mut BTreeSet::new())?;
            if self.objective.improves(&first.1, &best.1) {
                best = first.clone();
            }
            if !sets.iter().any(|g| g.set.0 == first.0) {
                sets.insert(0, self.grown(first)?);
                sets.truncate(WIDTH);
            }
            sizes.push(sets.iter().map(|g| g.set.clone()).collect());
        }
        self.effort = EFFORT;
        let best = self.try_harder(&sizes, best, order);
        self.effort = usize::MAX;
        best
    }

    /// The present state without the parts that may be taken away.
    fn stripped(&self) -> Result<Found, String> {
        let mut state = self.base.state.clone();
        for removal in self.permit.removals(&self.base.state) {
            state = removal.applied(&state);
        }
        let base = Base::new(self.problem, state)?;
        let score = self.judged(&base)?;
        Ok((base.state, score))
    }

    /// Looks for a better set near the best one, again after each success:
    /// at the same size when the targets are not met, before they are called
    /// not met; else at every smaller size, as three parts can do where no
    /// four parts do. Starts from the best set less any one part, and from
    /// every set kept of the size.
    fn try_harder(
        &mut self,
        sizes: &[Vec<Found>],
        mut best: Found,
        order: Order,
    ) -> Result<Found, String> {
        let least = sizes[0][0].1.count;
        loop {
            let fewer = self.wants_fewer(&best.1);
            let mut starts = self.less_one(&best.0, fewer, order)?;
            let top = best.1.count.saturating_sub(least).min(sizes.len());
            let wanted = if fewer { 0..top } else { top..top + 1 };
            starts.extend(
                sizes
                    .get(wanted)
                    .unwrap_or_default()
                    .iter()
                    .rev()
                    .flatten()
                    .cloned(),
            );
            let mut found = false;
            let mut seen = BTreeSet::new();
            for set in starts {
                let set = self.exchanged(set, order, &mut seen)?;
                if self.objective.improves(&set.1, &best.1) {
                    best = set;
                    found = true;
                    break;
                }
            }
            if !found {
                return Ok(best);
            }
        }
    }

    /// The set less any one part; unless `fewer` is wanted, settled at that
    /// size and grown by the best part again.
    fn less_one(&mut self, set: &State, fewer: bool, order: Order) -> Result<Vec<Found>, String> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for removal in self.permit.removals(set) {
            let base = Base::new(self.problem, removal.applied(set))?;
            let score = self.judged(&base)?;
            let less = (base.state, score);
            if fewer {
                out.push(less);
                continue;
            }
            let less = self.exchanged(less, order, &mut seen)?;
            let base = Base::new(self.problem, less.0)?;
            let changes = self.permit.additions(&base.state);
            let grown = self.top(base.trials(), &changes, Self::may_grow, order, 1)?;
            out.extend(
                grown
                    .into_iter()
                    .map(|(change, score)| (change.applied(&base.state), score)),
            );
        }
        Ok(out)
    }

    /// The set meets the targets and a cheaper one is asked for.
    fn wants_fewer(&self, score: &Score) -> bool {
        score.met && matches!(self.objective, Objective::MinCost { .. })
    }

    fn grown(&self, set: Found) -> Result<Grown, String> {
        let loaded = Loaded::build(self.problem, &set.0)?;
        Ok(Grown { set, loaded })
    }

    /// The best sets with one part more than `sets`.
    fn next_size(&mut self, sets: &[Grown], order: Order) -> Result<Vec<Grown>, String> {
        // (set grown from, addition, set and score after it)
        let mut pool: Vec<(usize, Change, Found)> = Vec::new();
        let mut seen = BTreeSet::new();
        let per_set = PER_SET.max(WIDTH / sets.len().max(1));
        for (from, grown) in sets.iter().enumerate() {
            let state = &grown.set.0;
            let changes = self.permit.additions(state);
            let top = self.top(
                (state, &grown.loaded),
                &changes,
                Self::may_grow,
                order,
                per_set,
            )?;
            for (change, score) in top {
                let after = change.applied(state);
                if seen.insert(after.clone()) {
                    pool.push((from, change, (after, score)));
                }
            }
        }
        pool.sort_by(|a, b| order(&a.2.1, &b.2.1));
        pool.truncate(WIDTH);
        pool.into_iter()
            .filter_map(|(from, change, set)| {
                let (site, part) = change.put?;
                let loaded = sets[from].loaded.added(self.problem, site, part);
                Some(loaded.map(|loaded| Grown { set, loaded }))
            })
            .collect()
    }

    /// Exchanges parts, best first, until none makes the set better, the
    /// effort is spent, nothing more is asked of it, or it becomes a set in
    /// `seen`, whose way on is known.
    fn exchanged(
        &mut self,
        mut now: Found,
        order: Order,
        seen: &mut BTreeSet<State>,
    ) -> Result<Found, String> {
        while self.effort > 0 && !self.wants_fewer(&now.1) && seen.insert(now.0.clone()) {
            let base = Base::new(self.problem, now.0.clone())?;
            let changes = self.permit.exchanges(&base.state);
            self.effort = self.effort.saturating_sub(changes.len());
            let better = |s: &Self, new: &Score| s.may_grow(new) && improves_by(order, new, &now.1);
            match self.top(base.trials(), &changes, better, order, 1)?.pop() {
                Some((change, score)) => now = (change.applied(&base.state), score),
                None => break,
            }
        }
        Ok(now)
    }

    /// Takes one part out and puts two in, over every part and the best
    /// first additions: two cheap parts can do the work of a dear one.
    pub(super) fn one_for_two(&mut self) -> Result<Option<State>, String> {
        let objective = self.objective;
        let order = |a: &Score, b: &Score| objective.rank(a, b);
        let mut best: Option<Found> = None;
        for removal in self.permit.removals(&self.base.state) {
            let state = removal.applied(&self.base.state);
            let less = self.grown((state, self.score.clone()))?;
            for grown in self.next_size(&[less], by_violation)? {
                let start = (&grown.set.0, &grown.loaded);
                let changes = self.permit.additions(start.0);
                let found = self.top(start, &changes, Self::improves, order, 1)?;
                best = best
                    .into_iter()
                    .chain(
                        found
                            .into_iter()
                            .map(|(c, score)| (c.applied(start.0), score)),
                    )
                    .min_by(|a, b| order(&a.1, &b.1));
            }
        }
        Ok(best.map(|(state, _)| state))
    }

    /// Whether a set larger than `sets` may be better than `best`.
    fn worth_growing(&self, sets: &[Grown], best: &Score) -> bool {
        let Some(size) = sets.first().map(|g| g.set.1.count) else {
            return false;
        };
        if self.cap().is_some_and(|cap| size >= cap) {
            return false;
        }
        match self.objective {
            Objective::MinViolation { .. } => true,
            Objective::MinCost { priority } => {
                !best.met
                    || self.least(priority[0], size + 1)
                        < best.term(priority[0]).unwrap_or(f64::INFINITY)
            }
        }
    }

    /// The least that `size` parts can come to in one cost term.
    fn least(&self, term: CostTerm, size: usize) -> f64 {
        let cheapest = |value: fn(&Part) -> Option<f64>| {
            let parts = self.problem.parts.iter().filter_map(value);
            size as f64 * parts.fold(f64::INFINITY, f64::min)
        };
        match term {
            CostTerm::Count => size as f64,
            CostTerm::BomLines => 1.0,
            CostTerm::Area => cheapest(|p| p.area_m2),
            CostTerm::Cost => cheapest(|p| p.cost),
        }
    }
}
