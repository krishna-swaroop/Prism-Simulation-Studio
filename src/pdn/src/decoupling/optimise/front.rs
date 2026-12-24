//! The trade-off curve between the primary cost term and the worst margin.

use super::{CostTerm, FrontPoint, Objective, order};
use crate::decoupling::problem::State;
use crate::decoupling::score::Score;
use std::cmp::Ordering;

/// The non-dominated points offered so far: cost and margin both rise.
pub(super) struct Front {
    term: CostTerm,
    points: Vec<FrontPoint>,
}

fn insert(points: &mut Vec<FrontPoint>, cost: f64, score: &Score, state: impl FnOnce() -> State) {
    // the best margin among points that cost no more is the last of them
    let after = points.partition_point(|p| p.cost <= cost);
    if after > 0 && order::margin(&points[after - 1].score, score) != Ordering::Greater {
        return;
    }
    let from = points.partition_point(|p| p.cost < cost);
    let beaten = points[from..]
        .iter()
        .take_while(|p| order::margin(score, &p.score) != Ordering::Greater)
        .count();
    let point = FrontPoint {
        cost,
        score: score.clone(),
        state: state(),
    };
    points.splice(from..from + beaten, [point]);
}

impl Front {
    pub(super) fn new(objective: &Objective) -> Self {
        let term = match objective {
            Objective::MinCost { priority } => priority.first().copied(),
            Objective::MinViolation { .. } => None,
        };
        Self {
            term: term.unwrap_or(CostTerm::Count),
            points: Vec::new(),
        }
    }

    /// Offers a state; one whose cost is unknown has no place on the curve.
    pub(super) fn offer(&mut self, score: &Score, state: impl FnOnce() -> State) {
        if let Some(cost) = score.term(self.term) {
            insert(&mut self.points, cost, score, state);
        }
    }

    pub(super) fn points(&self) -> &[FrontPoint] {
        &self.points
    }

    pub(super) fn into_points(self) -> Vec<FrontPoint> {
        self.points
    }
}

/// The curve of two searches together.
pub(super) fn merged(mut a: Vec<FrontPoint>, b: Vec<FrontPoint>) -> Vec<FrontPoint> {
    for point in b {
        insert(&mut a, point.cost, &point.score, || point.state.clone());
    }
    a
}
