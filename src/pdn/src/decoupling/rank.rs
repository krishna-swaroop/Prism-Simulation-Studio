//! What each placed part does.

use crate::decoupling::loaded::{Change, Loaded};
use crate::decoupling::problem::{Problem, State};
use crate::decoupling::score::{Judge, Score};

/// Relative distance at which a caller's frequency is taken to be a grid
/// frequency: covers printing and parsing, not interpolation.
const SAME_FREQUENCY: f64 = 1e-9;

/// Thresholds of a ranking, all from the caller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankOptions {
    /// A part is idle when both its measures are below this value.
    pub idle_db: f64,
    /// Frequency of the loop inductance, Hz; must be an extraction frequency.
    pub inductance_hz: f64,
    /// Share of a load's unit current above which a part is acting.
    pub share: f64,
}

/// What the part at one unlocked site does.
#[derive(Clone, Debug, PartialEq)]
pub struct Ranked {
    /// Site index.
    pub site: usize,
    /// Site name.
    pub name: String,
    /// Port of the site in the extraction.
    pub port: usize,
    /// Placed part index.
    pub part: usize,
    /// Worst margin over the loads with the part minus without it, dB.
    /// Negative when the part makes the worst load worse.
    pub effectiveness_db: f64,
    /// The same per load. A part can hold up one load without moving the
    /// worst margin, which another load sets.
    pub load_effectiveness_db: Vec<f64>,
    /// Violation area without the part minus with it, dB·decades.
    pub violation_area_db_decade: f64,
    /// `effectiveness_db` and `violation_area_db_decade` are both below
    /// `idle_db`. This is about removing this part alone: two idle parts may
    /// cover for each other, so check the remaining
    /// parts before removing both.
    pub idle: bool,
    /// Per load, `Im(Z_ss + Z_dd − Z_sd − Z_ds) / ω` of the bare board, H;
    /// `None` unless positive.
    pub loop_inductance_h: Vec<Option<f64>>,
    /// Per load, the lowest and highest active frequency (Hz) where the part
    /// carries more than `share` of the load's unit current.
    pub band_of_action: Vec<Option<[f64; 2]>>,
}

impl RankOptions {
    /// Checks the values and finds the inductance frequency on the grid.
    fn grid_index(&self, problem: &Problem<'_>) -> Result<usize, String> {
        if !self.idle_db.is_finite() || !self.share.is_finite() || self.share < 0.0 {
            return Err("rank: idle_db must be finite, share finite and not negative".into());
        }
        let f = self.inductance_hz;
        if !f.is_finite() || f <= 0.0 {
            return Err("rank: inductance_hz must be positive and finite".into());
        }
        let freqs = &problem.x.freqs;
        freqs
            .iter()
            .position(|g| (g / f - 1.0).abs() <= SAME_FREQUENCY)
            .ok_or_else(|| format!("rank: inductance_hz {f} is not an extraction frequency"))
    }
}

fn loop_inductance(problem: &Problem<'_>, fi: usize, s: usize, d: usize) -> Option<f64> {
    let (p, z) = (problem.x.ports(), &problem.x.z[fi]);
    let around = z[s * p + s] + z[d * p + d] - z[s * p + d] - z[d * p + s];
    let l = around.im / (std::f64::consts::TAU * problem.x.freqs[fi]);
    (l > 0.0).then_some(l)
}

fn acting(
    problem: &Problem<'_>,
    loaded: &Loaded,
    site: usize,
    load: usize,
    share: f64,
) -> Option<[f64; 2]> {
    let current = loaded.part_current(site, load)?;
    let mut above = loaded
        .active()
        .iter()
        .zip(&current)
        .filter(|(_, i)| i.norm() > share)
        .map(|(&fi, _)| problem.x.freqs[fi]);
    let lo = above.next()?;
    Some([lo, above.next_back().unwrap_or(lo)])
}

/// What every site's description shares.
struct Bench<'p, 'x> {
    problem: &'p Problem<'x>,
    options: &'p RankOptions,
    /// Extraction frequency index of the loop inductance.
    fi: usize,
    loaded: Loaded,
    /// The score with every part in place.
    with: Score,
}

impl Bench<'_, '_> {
    fn describe(&self, site: usize, part: usize, without: &Score) -> Ranked {
        let (with, options) = (&self.with, self.options);
        let effectiveness_db = with.worst_margin_db - without.worst_margin_db;
        let violation_area_db_decade = without.violation_db_decades - with.violation_db_decades;
        let port = self.problem.sites[site].port;
        let observed = &self.problem.observed;
        Ranked {
            site,
            name: self.problem.sites[site].name.clone(),
            port,
            part,
            effectiveness_db,
            load_effectiveness_db: with
                .loads
                .iter()
                .zip(&without.loads)
                .map(|(a, b)| a.worst_margin_db - b.worst_margin_db)
                .collect(),
            violation_area_db_decade,
            idle: effectiveness_db < options.idle_db && violation_area_db_decade < options.idle_db,
            loop_inductance_h: observed
                .iter()
                .map(|o| loop_inductance(self.problem, self.fi, port, o.port))
                .collect(),
            band_of_action: (0..observed.len())
                .map(|load| acting(self.problem, &self.loaded, site, load, options.share))
                .collect(),
        }
    }
}

/// Describes every placed part on an unlocked site, in site order.
///
/// # Errors
/// An invalid problem, state or option, or a singular point.
pub fn rank(
    problem: &Problem<'_>,
    state: &State,
    options: &RankOptions,
) -> Result<Vec<Ranked>, String> {
    problem.check()?;
    let fi = options.grid_index(problem)?;
    let loaded = Loaded::build_checked(problem, state)?;
    let judge = Judge::new(problem);
    let with = judge.score(state, &loaded.curves())?;
    let placed: Vec<(usize, usize)> = (0..state.0.len())
        .filter(|&s| !problem.sites[s].locked)
        .filter_map(|s| state.0[s].map(|part| (s, part)))
        .collect();
    let removals: Vec<Change> = placed
        .iter()
        .map(|&(s, _)| Change {
            out: Some(s),
            put: None,
        })
        .collect();
    let curves = loaded.trials(problem, &removals)?;
    let bench = Bench {
        problem,
        options,
        fi,
        loaded,
        with,
    };
    placed
        .iter()
        .zip(removals.iter().zip(&curves))
        .map(|(&(site, part), (removal, curves))| {
            let without = judge.score(&removal.applied(state), curves)?;
            Ok(bench.describe(site, part, &without))
        })
        .collect()
}
