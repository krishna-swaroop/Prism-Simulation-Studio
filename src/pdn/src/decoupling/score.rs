//! Scoring a state: margin per load, violation area, and cost terms.

use crate::decoupling::loaded::{Curves, Loaded};
use crate::decoupling::problem::{Problem, State};
use crate::impedance::target::margin_db;
use std::collections::BTreeSet;

/// A cost term of a part set. Locked sites are not counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostTerm {
    /// Number of placed parts.
    Count,
    /// Number of distinct part ids.
    BomLines,
    /// Total footprint area.
    Area,
    /// Total cost.
    Cost,
}

/// How one observed load does against its target.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadScore {
    /// Load name.
    pub name: String,
    /// Port of the load in the extraction.
    pub port: usize,
    /// Smallest margin over the judged frequencies, dB.
    pub worst_margin_db: f64,
    /// Frequency of the worst margin, Hz.
    pub at_hz: f64,
    /// `∫ max(0, guard_db − margin_db) d log10(f)`, trapezoid rule on the
    /// extraction's grid, dB·decades.
    pub violation_db_decades: f64,
    /// Lowest and highest judged frequency, Hz. The score says nothing
    /// outside it, even where the target does.
    pub judged_hz: [f64; 2],
}

/// The score of a state.
#[derive(Clone, Debug, PartialEq)]
pub struct Score {
    /// Per observed load, in the problem's order.
    pub loads: Vec<LoadScore>,
    /// Smallest margin over the loads, dB.
    pub worst_margin_db: f64,
    /// Violation area summed over the loads, dB·decades.
    pub violation_db_decades: f64,
    /// Whether every load's worst margin is at least the guard.
    pub met: bool,
    /// Parts on unlocked sites.
    pub count: usize,
    /// Distinct part ids on unlocked sites.
    pub bom_lines: usize,
    /// Total cost on unlocked sites, `None` if any part lacks it.
    pub cost: Option<f64>,
    /// Total area on unlocked sites, `None` if any part lacks it.
    pub area_m2: Option<f64>,
}

impl Score {
    /// The value of one cost term, `None` when an input to it is missing.
    #[must_use]
    pub fn term(&self, term: CostTerm) -> Option<f64> {
        match term {
            CostTerm::Count => Some(self.count as f64),
            CostTerm::BomLines => Some(self.bom_lines as f64),
            CostTerm::Area => self.area_m2,
            CostTerm::Cost => self.cost,
        }
    }

    /// Whether a load that meets the guard here misses it in `after`.
    #[must_use]
    pub fn newly_violated(&self, after: &Self, guard_db: f64) -> bool {
        self.loads
            .iter()
            .zip(&after.loads)
            .any(|(b, a)| b.worst_margin_db >= guard_db && a.worst_margin_db < guard_db)
    }
}

/// Sum of the values, `None` if any is missing. Added in value order, so
/// equal sets of parts give the same bits wherever they sit.
fn total(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let mut v = values.collect::<Option<Vec<f64>>>()?;
    v.sort_by(f64::total_cmp);
    Some(v.iter().fold(0.0, |a, b| a + b))
}

/// The targets on the active frequencies, looked up once.
pub(crate) struct Judge<'p, 'x> {
    problem: &'p Problem<'x>,
    /// `(Hz, log10 Hz)` of each active frequency.
    grid: Vec<(f64, f64)>,
    /// Per load, the limit (Ω) at each active frequency.
    limits: Vec<Vec<Option<f64>>>,
}

impl<'p, 'x> Judge<'p, 'x> {
    pub(crate) fn new(problem: &'p Problem<'x>) -> Self {
        let freqs: Vec<f64> = problem
            .active_frequencies()
            .iter()
            .map(|&i| problem.x.freqs[i])
            .collect();
        let limits = problem
            .observed
            .iter()
            .map(|o| freqs.iter().map(|&f| o.target.at(f)).collect())
            .collect();
        Self {
            problem,
            grid: freqs.iter().map(|&f| (f, f.log10())).collect(),
            limits,
        }
    }

    /// Scores `state`, whose load curves are `curves`.
    pub(crate) fn score(&self, state: &State, curves: &Curves) -> Result<Score, String> {
        let loads = (0..self.limits.len())
            .map(|load| self.load(load, curves))
            .collect::<Result<Vec<_>, String>>()?;
        let worst_margin_db = loads
            .iter()
            .map(|l| l.worst_margin_db)
            .fold(f64::INFINITY, f64::min);
        let placed: Vec<_> = state
            .0
            .iter()
            .zip(&self.problem.sites)
            .filter(|(_, site)| !site.locked)
            .filter_map(|(part, _)| part.map(|p| &self.problem.parts[p]))
            .collect();
        let ids: BTreeSet<&str> = placed.iter().map(|p| p.id.as_str()).collect();
        Ok(Score {
            worst_margin_db,
            violation_db_decades: loads.iter().map(|l| l.violation_db_decades).sum(),
            met: worst_margin_db >= self.problem.guard_db,
            count: placed.len(),
            bom_lines: ids.len(),
            cost: total(placed.iter().map(|p| p.cost)),
            area_m2: total(placed.iter().map(|p| p.area_m2)),
            loads,
        })
    }

    fn load(&self, load: usize, curves: &Curves) -> Result<LoadScore, String> {
        let stride = self.limits.len();
        let observed = &self.problem.observed[load];
        // squares are compared, so that a logarithm is taken only where needed
        let mut worst = (0.0_f64, 0.0);
        let short_from = 10f64.powf(-self.problem.guard_db / 10.0);
        let mut area = 0.0;
        let mut judged = [f64::INFINITY, 0.0_f64];
        let mut last: Option<(f64, f64)> = None;
        for (ai, &(f, log_f)) in self.grid.iter().enumerate() {
            let Some(limit) = self.limits[load][ai] else {
                // a target that falls silent ends the interval
                last = None;
                continue;
            };
            let square = curves[ai * stride + load].norm_sqr();
            if square <= 0.0 || !square.is_finite() {
                return Err(format!(
                    "score: load `{}` has no finite margin at {f} Hz",
                    observed.name
                ));
            }
            let ratio = square / (limit * limit);
            if ratio > worst.0 {
                worst = (ratio, f);
            }
            judged = [judged[0].min(f), judged[1].max(f)];
            let short = if ratio > short_from {
                (self.problem.guard_db - margin_db(1.0, ratio.sqrt())).max(0.0)
            } else {
                0.0
            };
            if let Some((log_a, short_a)) = last {
                area += 0.5 * (short + short_a) * (log_f - log_a);
            }
            last = Some((log_f, short));
        }
        if judged[1] == 0.0 {
            return Err(format!("score: load `{}` is not judged", observed.name));
        }
        Ok(LoadScore {
            name: observed.name.clone(),
            port: observed.port,
            worst_margin_db: margin_db(1.0, worst.0.sqrt()),
            at_hz: worst.1,
            violation_db_decades: area,
            judged_hz: judged,
        })
    }
}

/// Scores a state with every part attached at once.
///
/// # Errors
/// An invalid problem or state, a singular point, or too few digits left.
pub fn score(problem: &Problem<'_>, state: &State) -> Result<Score, String> {
    problem.check()?;
    let loaded = Loaded::build_checked(problem, state)?;
    Judge::new(problem).score(state, &loaded.curves())
}
