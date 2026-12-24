//! What happens as an analysis runs through its phases: every step's
//! reported temperatures, the peaks and when limits are passed, and the whole
//! board at each phase's end and at its hottest.

use crate::model::Model;
use crate::parts::Part;
use crate::report::{Temperatures, judge};
use crate::transient::{Copper, Moment, Phase, Watch};
use sim_contracts::{BoardPeak, ComponentPeak, PhaseResult, ThermalOverTimeSummary};

/// The reported temperatures at one time.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub t_s: f64,
    pub phase: usize,
    pub cycle: usize,
    pub ends_phase: bool,
    /// The board's highest, C.
    pub board_c: f64,
    /// In the order of the model's parts.
    pub parts: Vec<Temperatures>,
}

/// Every node's temperature at one time.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub t_s: f64,
    pub phase: usize,
    pub temperature_c: Vec<f64>,
}

/// Takes down a run as it goes.
pub struct Recorder<'a> {
    model: &'a Model,
    phases: &'a [Phase],
    cycles: usize,
    rows: Vec<Row>,
    /// The ends of the last cycle's phases.
    ends: Vec<Field>,
    hottest: Option<(f64, Field)>,
}

impl<'a> Recorder<'a> {
    #[must_use]
    pub fn new((model, phases): (&'a Model, &'a [Phase]), cycles: usize) -> Self {
        Self {
            model,
            phases,
            cycles,
            rows: Vec::new(),
            ends: Vec::new(),
            hottest: None,
        }
    }

    /// What was recorded, of `parts` with the power they are judged at, in
    /// phases of these `names`.
    #[must_use]
    pub fn finish(
        self,
        parts: Vec<Part>,
        names: Vec<String>,
        (copper, limit_c): (&Copper, Option<f64>),
    ) -> Record {
        let heat = |f: &Field| self.phases[f.phase].heat_at(copper, &f.temperature_c);
        Record {
            end_heat_w: self.ends.iter().map(heat).collect(),
            durations_s: self.phases.iter().map(|p| p.duration_s).collect(),
            rows: self.rows,
            ends: self.ends,
            hottest: self.hottest.map(|h| h.1),
            parts,
            names,
            limit_c,
        }
    }
}

impl Watch for Recorder<'_> {
    fn at(&mut self, now: &Moment<'_>) {
        let t = now.temperature_c;
        let board_c = self.model.hottest(t).1;
        self.rows.push(Row {
            t_s: now.t_s,
            phase: now.phase,
            cycle: now.cycle,
            ends_phase: now.ends_phase,
            board_c,
            parts: (0..self.model.placed.len())
                .map(|i| Temperatures::of(self.model, i, t))
                .collect(),
        });
        let field = || Field {
            t_s: now.t_s,
            phase: now.phase,
            temperature_c: t.to_vec(),
        };
        if now.ends_phase && now.cycle + 1 == self.cycles {
            self.ends.push(field());
        }
        if self.hottest.as_ref().is_none_or(|h| board_c > h.0) {
            self.hottest = Some((board_c, field()));
        }
    }
}

/// A run through the phases.
#[derive(Clone, Debug)]
pub struct Record {
    pub rows: Vec<Row>,
    /// The board at the ends of the last cycle's phases, in order.
    pub ends: Vec<Field>,
    end_heat_w: Vec<f64>,
    durations_s: Vec<f64>,
    /// The board when its highest temperature was reached.
    pub hottest: Option<Field>,
    /// The parts, each with the most power it has in any phase.
    pub parts: Vec<Part>,
    /// The phases' ids.
    pub names: Vec<String>,
    /// Highest board temperature allowed.
    pub limit_c: Option<f64>,
}

/// A temperature that passed a limit.
#[derive(Clone, Debug, PartialEq)]
pub struct Crossing {
    pub t_s: f64,
    pub phase: usize,
}

/// What is past its limit, its temperature and the limit, C.
type Past = (&'static str, f64, f64);

/// The highest a part gets.
#[derive(Clone, Debug, PartialEq)]
pub struct Peak {
    /// Each temperature's own highest.
    pub at: Temperatures,
    /// When the hottest of them is reached.
    pub t_s: f64,
    pub phase: usize,
    /// When a limit is first passed.
    pub over: Option<Crossing>,
}

/// The highest temperature of a part.
#[must_use]
pub fn hottest_of(t: &Temperatures) -> f64 {
    t.board
        .max(t.case.unwrap_or(f64::MIN))
        .max(t.junction.unwrap_or(f64::MIN))
}

fn higher(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    a.zip(b).map(|(a, b)| a.max(b))
}

/// The time between two steps at which a value that went from `was` to `is`
/// passed `limit`.
fn passed((was_s, was): (f64, f64), (is_s, is): (f64, f64), limit: f64) -> f64 {
    if is > was {
        was_s + (is_s - was_s) * ((limit - was) / (is - was)).clamp(0.0, 1.0)
    } else {
        is_s
    }
}

impl Record {
    /// The first time `over` gives a value and the limit it is past, and the
    /// value `own` gives a step earlier.
    fn crossing(
        &self,
        over: &dyn Fn(&Row) -> Option<Past>,
        own: &dyn Fn(&Row, &'static str) -> f64,
    ) -> Option<Crossing> {
        let mut rows = self.rows.iter().enumerate();
        let (index, (what, value, limit)) = rows.find_map(|(i, r)| Some((i, over(r)?)))?;
        let row = &self.rows[index];
        let t_s = index.checked_sub(1).map_or(row.t_s, |before| {
            let before = &self.rows[before];
            passed((before.t_s, own(before, what)), (row.t_s, value), limit)
        });
        Some(Crossing {
            t_s,
            phase: row.phase,
        })
    }

    /// Part `index` at its hottest.
    #[must_use]
    pub fn peak(&self, index: usize) -> Peak {
        let mut at = self.rows[0].parts[index];
        let mut top = &self.rows[0];
        for row in &self.rows {
            let now = &row.parts[index];
            at = Temperatures {
                junction: higher(at.junction, now.junction),
                case: higher(at.case, now.case),
                board: at.board.max(now.board),
            };
            if hottest_of(now) > hottest_of(&top.parts[index]) {
                top = row;
            }
        }
        let part = &self.parts[index];
        let over = |row: &Row| {
            let judged = judge(part, &row.parts[index]);
            judged.worst.filter(|_| judged.verdict == "fail")
        };
        let own = |row: &Row, what: &'static str| {
            let t = &row.parts[index];
            let node = if what == "junction" {
                t.junction
            } else {
                t.case
            };
            node.unwrap_or(t.board)
        };
        Peak {
            at,
            t_s: top.t_s,
            phase: top.phase,
            over: self.crossing(&over, &own),
        }
    }

    /// The board's highest temperature, when, and when it first passes its
    /// limit.
    #[must_use]
    pub fn board(&self) -> (&Row, Option<Crossing>) {
        let mut top = &self.rows[0];
        for row in &self.rows {
            if row.board_c > top.board_c {
                top = row;
            }
        }
        let limit = self.limit_c.unwrap_or(f64::INFINITY);
        let over = |row: &Row| (row.board_c > limit).then_some(("board", row.board_c, limit));
        (top, self.crossing(&over, &|row, _| row.board_c))
    }

    /// The largest change of a reported temperature from the end of the last
    /// cycle but one to the end of the last.
    #[must_use]
    pub fn drift_k(&self) -> Option<f64> {
        let last = self.names.len() - 1;
        let mut ends = self.rows.iter().rev();
        let mut end = || ends.find(|r| r.ends_phase && r.phase == last);
        let (now, before) = (end()?, end()?);
        let parts = now.parts.iter().zip(&before.parts);
        let moved = parts.map(|(a, b)| (hottest_of(a) - hottest_of(b)).abs());
        Some(moved.fold((now.board_c - before.board_c).abs(), f64::max))
    }

    fn component(&self, index: usize) -> ComponentPeak {
        let part = &self.parts[index];
        let peak = self.peak(index);
        let judged = judge(part, &peak.at);
        ComponentPeak {
            component: part.reference.clone(),
            case_c: peak.at.case,
            junction_c: peak.at.junction,
            board_c: peak.at.board,
            at_s: peak.t_s,
            margin_k: judged.worst.map(|(_, at, limit)| limit - at),
            verdict: Some(judged.verdict.into()),
            over_limit_from_s: peak.over.map(|o| o.t_s),
        }
    }

    /// The summary's part of a run from `start`.
    #[must_use]
    pub fn summary(&self, start: &str) -> ThermalOverTimeSummary {
        let (top, over) = self.board();
        let result = |(end, heat_w): (&Field, &f64)| PhaseResult {
            phase: self.names[end.phase].clone(),
            start_s: end.t_s - self.durations_s[end.phase],
            end_s: end.t_s,
            heat_w: *heat_w,
            board_c: self
                .rows
                .iter()
                .rev()
                .find(|r| r.t_s <= end.t_s)
                .map_or(f64::NAN, |r| r.board_c),
        };
        ThermalOverTimeSummary {
            start: start.into(),
            duration_s: self.rows.last().map_or(0.0, |r| r.t_s),
            board: BoardPeak {
                max_temperature_c: top.board_c,
                at_s: top.t_s,
                margin_k: self.limit_c.map(|l| l - top.board_c),
                verdict: Some(
                    match self.limit_c {
                        Some(l) if top.board_c > l => "fail",
                        Some(_) => "pass",
                        None => "unjudged",
                    }
                    .into(),
                ),
                over_limit_from_s: over.map(|o| o.t_s),
            },
            components: (0..self.parts.len()).map(|i| self.component(i)).collect(),
            phases: self.ends.iter().zip(&self.end_heat_w).map(result).collect(),
            cycle_drift_k: self.drift_k(),
        }
    }
}
