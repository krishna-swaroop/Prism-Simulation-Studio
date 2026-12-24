//! How scores are compared.
//!
//! Sorting needs a total order, which "equal within a tolerance" is not, so
//! ranks compare decibels rounded to a fixed step: states that differ by
//! round-off tie, and the tie is settled by index. Accepting a change needs
//! more than a tie broken by round-off, so [`Objective::improves`] asks for a
//! difference above the same step.

use super::Objective;
use crate::decoupling::score::Score;
use std::cmp::Ordering;

/// Step below which two margins (dB) or areas (dB·decades) are the same. A
/// trial and a rebuilt matrix were seen to differ by 7e-6 dB for 20 parts on
/// a 2 nF plane; this is above that and far below any meaning.
const STEP_DB: f64 = 1e-5;

/// Relative difference below which two sums of costs are the same: above
/// the round-off of a sum of a few hundred values.
const SAME_COST: f64 = 1e-12;

fn rounded(a: f64, b: f64) -> Ordering {
    // `+ 0.0` turns a negative zero into zero
    let step = |v: f64| (v / STEP_DB).round() + 0.0;
    step(a).total_cmp(&step(b))
}

/// Less when `a` has the smaller violation area.
pub(super) fn area(a: &Score, b: &Score) -> Ordering {
    rounded(a.violation_db_decades, b.violation_db_decades)
}

/// Less when `a` has the better worst margin.
pub(super) fn margin(a: &Score, b: &Score) -> Ordering {
    rounded(b.worst_margin_db, a.worst_margin_db)
}

/// Violation area, then worst margin.
pub(super) fn by_violation(a: &Score, b: &Score) -> Ordering {
    area(a, b).then_with(|| margin(a, b))
}

/// Worst margin, then violation area.
pub(super) fn by_margin(a: &Score, b: &Score) -> Ordering {
    margin(a, b).then_with(|| area(a, b))
}

/// Whether `after` comes before `before` in an order of decibels, and by
/// more than round-off can move either across a step.
pub(super) fn improves_by(
    order: fn(&Score, &Score) -> Ordering,
    after: &Score,
    before: &Score,
) -> bool {
    let moved = |a: f64, b: f64| (a - b).abs() > STEP_DB;
    order(after, before) == Ordering::Less
        && (moved(after.worst_margin_db, before.worst_margin_db)
            || moved(after.violation_db_decades, before.violation_db_decades))
}

/// Known values in order, an unknown one last.
pub(super) fn optional(a: Option<f64>, b: Option<f64>) -> Ordering {
    let known = |v: Option<f64>| v.unwrap_or(f64::INFINITY);
    known(a).total_cmp(&known(b))
}

/// `a` is known to cost less than `b`.
pub(super) fn cheaper(a: Option<f64>, b: Option<f64>) -> bool {
    matches!((a, b), (Some(a), Some(b)) if b - a > SAME_COST * b)
}

/// One level of a comparison, lower is better.
enum Level {
    Db(f64),
    Cost(Option<f64>),
}

impl Objective {
    /// The levels of a score, most important first. The first says whether
    /// the targets are met, so later levels are only compared between
    /// scores of the same kind.
    fn levels(&self, s: &Score) -> Vec<Level> {
        let (area, margin) = (
            Level::Db(s.violation_db_decades),
            Level::Db(-s.worst_margin_db),
        );
        match self {
            Self::MinCost { priority } => {
                let costs = priority.iter().map(|&t| Level::Cost(s.term(t)));
                let mut levels = vec![Level::Cost(Some(f64::from(u8::from(!s.met))))];
                if s.met {
                    levels.extend(costs);
                    levels.push(margin);
                } else {
                    levels.extend([area, margin]);
                    levels.extend(costs);
                }
                levels
            }
            Self::MinViolation { .. } => vec![
                margin,
                area,
                Level::Cost(Some(s.count as f64)),
                Level::Cost(s.cost),
            ],
        }
    }

    /// Total order, less is better.
    pub(super) fn rank(&self, a: &Score, b: &Score) -> Ordering {
        self.levels(a)
            .iter()
            .zip(&self.levels(b))
            .map(|(a, b)| match (a, b) {
                (Level::Db(a), Level::Db(b)) => rounded(*a, *b),
                (Level::Cost(a), Level::Cost(b)) => optional(*a, *b),
                _ => Ordering::Equal,
            })
            .find(|o| o.is_ne())
            .unwrap_or(Ordering::Equal)
    }

    /// Whether `after` is better than `before` by more than round-off.
    pub(super) fn improves(&self, after: &Score, before: &Score) -> bool {
        for (a, b) in self.levels(after).iter().zip(&self.levels(before)) {
            let (better, worse) = match (a, b) {
                (Level::Db(a), Level::Db(b)) => (b - a > STEP_DB, a - b > STEP_DB),
                (Level::Cost(a), Level::Cost(b)) => (cheaper(*a, *b), cheaper(*b, *a)),
                _ => (false, false),
            };
            if better || worse {
                return better;
            }
        }
        false
    }
}
