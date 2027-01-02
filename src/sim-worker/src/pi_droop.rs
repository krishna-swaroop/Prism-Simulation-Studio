//! `pdn-transient`: how far each load's voltage dips when the power tree's
//! load steps hit the loaded rails, how far it rises when they fall back, the
//! worst pattern within those steps, and the switching current each capacitor
//! carries. The impedance is the
//! named check's; the steps, limits and ratings are the tree's.

mod converters;
mod drawn;
mod limits;
mod tolerance;

use crate::Produced;
use crate::output::Failure;
use crate::pi_engine::extraction_summary;
use crate::pi_links::Links;
use crate::pi_network::{Fitted, Network, network};
use crate::progress::Progress;
use crate::staging::Staged;
use converters::{Ports, Rails, edges};
use drawn::{Drawn, current, drawn, top_hz};
use limits::{Limits, Swing};
use pdn::impedance::evaluate::{Evaluation, Site, evaluate};
use pdn::transient::edge::Edge;
use pdn::transient::model::{EntryId, FitOptions, FitReport, Model};
use pdn::transient::response::{Pwl, Response, ResponseOptions, Stimulus};
use pdn::transient::ripple::{Capacitor, PeriodicCurrent, ripple};
use pdn::transient::worst::{LoadBounds, LoadWorst, Worst};
use sim_contracts::{
    Analysis, AnalysisRealization, AnalysisSpec, AnalysisSummary, Axis, CapacitorRipple, Converter,
    Defaults, DroopExtreme, DroopFit, DroopLoadSummary, Finding, PdnTransientSettings,
    PdnTransientSummary, PiAcLoad, Quantity, RealSeriesValues, ResonanceContribution, ResultField,
    SeriesField, SeriesValues, SimSetup,
};
use std::collections::BTreeMap;

pub const ENGINE_ID: &str = "pdn-transient";

/// RMS relative errors of the fit tried in turn when the setup sets none.
/// Boards of modelled parts reach the first; a measured part's noise may not.
const TOLERANCES: [f64; 3] = [1e-3, 3e-3, 1e-2];
/// The worst pattern is searched until `h` has decayed to this part; what
/// the rest could add is in the answer.
const MEMORY_DECAY: f64 = 1e-2;
/// A converter at its limits is named as a cause when it makes the voltage
/// swing this many times as far.
const HELD_BACK: f64 = 1.1;
/// Resonances with a smaller share of the droop are left out.
const SMALL_SHARE: f64 = 0.01;

/// The analysis' settings with the contract's defaults.
#[derive(Clone)]
struct Settings {
    /// Tried in turn until one fits.
    fits: Vec<FitOptions>,
    max_points: usize,
    t_stop: Option<f64>,
    worst_case: bool,
    tolerances: bool,
}

fn settings(s: &mut PdnTransientSettings, d: &mut Defaults) -> Settings {
    let max_order = d.fill("/max_order", &mut s.max_order, 60) as usize;
    Settings {
        fits: s
            .fit_tolerance
            .map_or_else(|| TOLERANCES.to_vec(), |t| vec![t])
            .into_iter()
            .map(|tolerance| FitOptions {
                tolerance,
                max_order,
                dc_tolerance: 1e-6,
            })
            .collect(),
        max_points: d.fill("/max_points", &mut s.max_points, 2000) as usize,
        t_stop: s.t_stop_s,
        worst_case: d.fill("/worst_case", &mut s.worst_case, true),
        tolerances: s.tolerances.unwrap_or(false),
    }
}

/// What `solve` gives with the first of `fits` it succeeds with, and that
/// one's tolerance; else the last one's error.
fn loosening<T>(
    fits: &[FitOptions],
    solve: impl Fn(&FitOptions) -> Result<T, String>,
) -> Result<(T, f64), String> {
    let mut last = Err("no fit tolerance".to_owned());
    for opt in fits {
        last = solve(opt).map(|found| (found, opt.tolerance));
        if last.is_ok() {
            break;
        }
    }
    last
}

/// The rational model of the loaded rails between every pair of loads.
struct Fit {
    model: Model,
    report: FitReport,
    /// The error it was let have.
    tolerance: f64,
    top_hz: f64,
}

impl Fit {
    fn new(
        ports: &Ports,
        e: &Evaluation,
        top_hz: f64,
        fits: &[FitOptions],
    ) -> Result<Self, Failure> {
        Self::new_from(ports, e, top_hz, fits, 2)
    }

    fn new_from(
        ports: &Ports,
        e: &Evaluation,
        top_hz: f64,
        fits: &[FitOptions],
        start_order: usize,
    ) -> Result<Self, Failure> {
        let (mut ids, mut samples) = (Vec::new(), Vec::new());
        for (a, b, kind) in ports.entries() {
            ids.push(EntryId {
                name: format!("{a} from {b}"),
                kind,
            });
            let mut curve = e.curve(a, b);
            curve.retain(|p| p.0 <= top_hz);
            samples.push(curve);
        }
        let dc = vec![None; ids.len()];
        let fitted = loosening(fits, |opt| {
            Model::fit_from(&ids, &samples, &dc, opt, start_order)
        })
        .or_else(|e| {
            if start_order > 2 {
                loosening(fits, |opt| Model::fit(&ids, &samples, &dc, opt))
            } else {
                Err(e)
            }
        });
        let ((model, report), tolerance) = fitted.map_err(|e| Failure::new("fit-failed", e))?;
        Ok(Self {
            model: model.without_ringing_above_band(),
            report,
            tolerance,
            top_hz,
        })
    }

    fn summary(&self) -> DroopFit {
        let r = &self.report;
        let own = r.passivity.iter().flatten();
        let extrapolated = r.low_frequency.first();
        DroopFit {
            order: u32::try_from(r.order).unwrap_or(u32::MAX),
            f_max_hz: self.top_hz,
            rms_relative_error: r.rms.iter().copied().fold(0.0, f64::max),
            passive: own.clone().all(|p| p.violations_after == 0),
            low_frequency: extrapolated.map_or_else(String::new, |l| l.note.clone()),
        }
    }
}

fn wave(
    id: String,
    load: &str,
    (quantity, unit): (&str, &str),
    t: &[f64],
    v: Vec<f64>,
) -> ResultField {
    ResultField::Series(SeriesField {
        id,
        quantity: Quantity {
            name: quantity.into(),
            unit: unit.into(),
        },
        axes: vec![Axis {
            name: "time".into(),
            unit: "s".into(),
            values: t.to_vec(),
        }],
        refs: Some(vec![load.to_owned()]),
        values: SeriesValues::Real(RealSeriesValues { values: v }),
    })
}

const VOLTAGE: (&str, &str) = ("voltage_v", "V");
const CURRENT: (&str, &str) = ("current_a", "A");

/// What the loads of one run share.
struct Run<'a> {
    staged: &'a Staged,
    loads: &'a [PiAcLoad],
    drawn: Vec<Drawn>,
    ports: Ports,
    links: &'a Links,
    fit: Fit,
    settings: Settings,
}

/// The loads of one case: what they switch by load, the board as seen from
/// behind their edges, and the drop before them.
struct Case {
    tag: &'static str,
    drives: Vec<(usize, Stimulus)>,
    model: Model,
    /// The victim's own edge.
    edge: Option<Edge>,
    before: f64,
}

/// A case played: how far the voltage moved, and the waveforms.
#[derive(Default)]
struct Played {
    swing: Swing,
    /// See [`Answered::held_back`].
    held_back: bool,
    fields: Vec<ResultField>,
}

/// The voltage in a case, and how long a converter was at its limits.
struct Answered {
    response: Response,
    limited_s: Option<f64>,
    /// Those limits moved the voltage's extremes.
    held_back: bool,
}

/// One load's answer with its waveforms.
struct Answer {
    summary: DroopLoadSummary,
    fields: Vec<ResultField>,
    findings: Vec<Finding>,
}

impl Run<'_> {
    /// The drop at load `k` with every load `j` at the current `of` gives.
    fn settled(&self, k: usize, of: impl Fn(&Drawn) -> f64) -> Result<f64, Failure> {
        let mut out = 0.0;
        for (j, d) in self.drawn.iter().enumerate() {
            let e = self
                .fit
                .model
                .entry(self.ports.between(k, j))
                .map_err(fail)?;
            out += e.eval(pdn::impedance::Complex64::new(0.0, 0.0)).re * of(d);
        }
        Ok(out)
    }

    /// What every load does by `of`.
    fn drives(&self, of: impl Fn(&Drawn) -> Option<Stimulus>) -> Vec<(usize, Stimulus)> {
        let all = self.drawn.iter().enumerate();
        all.filter_map(|(j, d)| Some((j, of(d)?))).collect()
    }

    /// The response of load `k` to `case` with its waveforms: voltages by
    /// `limits`, from the drop `idle`. `None` when nothing switches.
    fn play(
        &self,
        k: usize,
        case: &Case,
        (limits, idle): (&Limits, f64),
    ) -> Result<Option<Played>, Failure> {
        let Some((answered, supplied)) = self.response(k, case)? else {
            return Ok(None);
        };
        let mut fields = Vec::new();
        let r = &answered.response;
        let load = &self.loads[k].id;
        // a waveform the setup gives may have corners, where the path's
        // inductance drops its voltage at once: the level before comes first
        let first = r.times.first().copied().unwrap_or(0.0);
        let t: Vec<f64> = [first].iter().chain(&r.times).copied().collect();
        let drops = [case.before].into_iter().chain(r.drop.iter().copied());
        let v = drops.map(|d| limits.volts(d - idle)).collect();
        let id = format!("v-{load}{}", case.tag);
        fields.push(wave(id, load, VOLTAGE, &t, v));
        if let Some((_, s)) = case.drives.iter().find(|x| x.0 == k) {
            let (t, i) = current(s, case.edge);
            let id = format!("i-{load}{}", case.tag);
            fields.push(wave(id, load, CURRENT, &t, i));
        }
        if let Some(i) = supplied {
            let (t, i) = i.0.into_iter().unzip::<_, _, Vec<_>, _>();
            let id = format!("l-{load}{}", case.tag);
            fields.push(wave(id, load, CURRENT, &t, i));
        }
        Ok(Some(Played {
            swing: Swing::of(r, idle, answered.limited_s),
            held_back: answered.held_back,
            fields,
        }))
    }

    /// The voltage at load `k`, with what the converters on its rail deliver.
    fn response(&self, k: usize, case: &Case) -> Result<Option<(Answered, Option<Pwl>)>, Failure> {
        if case.drives.is_empty() {
            return Ok(None);
        }
        let at = |(j, s): &(usize, Stimulus)| (self.ports.between(k, *j), s.clone());
        let mut drives: Vec<(usize, Stimulus)> = case.drives.iter().map(at).collect();
        let options = ResponseOptions {
            v_nominal: 0.0,
            max_points: self.settings.max_points,
            t_stop: self.settings.t_stop,
        };
        let respond = |drives: &[(usize, Stimulus)]| {
            let r = case.model.superposed(drives, &options);
            r.map_err(fail)
        };
        let free = respond(&drives)?;
        let rails = Rails {
            setup: &self.staged.setup,
            loads: self.loads,
            ports: &self.ports,
            links: self.links,
        };
        let ends = (free.times.first(), free.times.last());
        let span = (*ends.0.unwrap_or(&0.0), *ends.1.unwrap_or(&0.0));
        let supply = rails.supply((&self.fit, &case.model), k, &case.drives, span)?;
        let Some(supply) = supply else {
            let answered = Answered {
                response: free,
                limited_s: None,
                held_back: false,
            };
            return Ok(Some((answered, None)));
        };
        let last = self.settings.t_stop.unwrap_or(f64::INFINITY);
        let kept_up = supply.beyond.is_empty();
        for (entry, s) in supply.beyond {
            drives.push((entry, cut(s, last)));
        }
        let response = if kept_up {
            free.clone()
        } else {
            respond(&drives)?
        };
        let swing = |r: &Response| r.max_drop - r.min_drop;
        let answered = Answered {
            held_back: swing(&response) > HELD_BACK * swing(&free),
            response,
            limited_s: Some(supply.limited_s),
        };
        Ok(Some((answered, Some(supply.current.until(last)))))
    }

    /// The fit as load `k` sees every load `j` behind the edge `of` gives.
    fn behind(&self, k: usize, of: impl Fn(&Drawn) -> Option<Edge>) -> Model {
        let edges = edges(&self.ports, &self.drawn, k, of);
        self.fit.model.behind_edges(&edges)
    }

    fn worst(&self, k: usize, model: &Model) -> Result<Option<Worst>, Failure> {
        let bounds: Vec<LoadBounds> = self
            .drawn
            .iter()
            .enumerate()
            .filter_map(|(j, d)| {
                let (i_min, i_max) = d.bounds?;
                Some(LoadBounds {
                    entry: self.ports.between(k, j),
                    i_min,
                    i_max,
                })
            })
            .collect();
        if bounds.is_empty() || !self.settings.worst_case {
            return Ok(None);
        }
        let w = model.worst(&bounds, MEMORY_DECAY);
        w.map(Some).map_err(fail)
    }

    /// The currents of the worst pattern at load `k`, by load: the one for a
    /// dip, or turned over, every load high where it was low, for a rise.
    fn pattern(&self, k: usize, w: &Worst, rise: bool) -> Vec<(usize, Stimulus)> {
        let names = &self.fit.model.names;
        let one = |l: &LoadWorst| {
            let mut loads = 0..self.drawn.len();
            let load = loads.find(|&j| names[self.ports.between(k, j)] == l.name)?;
            let mut current = l.droop_current.clone();
            if let Some((low, high)) = self.drawn[load].bounds.filter(|_| rise) {
                for p in &mut current.0 {
                    p.1 = low + high - p.1;
                }
            }
            Some((load, Stimulus::Pwl(current)))
        };
        w.loads.iter().filter_map(one).collect()
    }

    /// The worst case at load `k`, its waveforms and what it is made of. The
    /// pattern is that of the model without limits, whose rises mirror its
    /// dips; what the converters make of it, and of the load's own step and
    /// release in `seen`, counts where that is more.
    fn worst_case(
        &self,
        k: usize,
        (limits, idle): (&Limits, f64),
        seen: [Option<&Swing>; 2],
    ) -> Result<Option<(DroopExtreme, Played, Vec<ResonanceContribution>)>, Failure> {
        let model = self.behind(k, |d| d.bounds_edge);
        let Some(worst) = self.worst(k, &model)? else {
            return Ok(None);
        };
        let mut case = Case {
            tag: "-worst",
            drives: self.pattern(k, &worst, false),
            model,
            edge: self.drawn[k].bounds_edge,
            before: idle,
        };
        let play = |case: &Case| self.play(k, case, (limits, idle));
        let mut drawn = play(&case)?.unwrap_or_default();
        let (mut dip, mut rise) = (drawn.swing.dip, drawn.swing.rise);
        if drawn.swing.limited_s.is_some() {
            case.drives = self.pattern(k, &worst, true);
            case.before = self.settled(k, |d| d.bounds.map_or(d.start_a, |b| b.1))?;
            let turned = play(&case)?.unwrap_or_default();
            dip = dip.max(turned.swing.dip);
            rise = rise.max(turned.swing.rise);
            if turned.swing.rise > drawn.swing.dip {
                drawn = turned;
            }
        }
        for s in seen.into_iter().flatten() {
            (dip, rise) = (dip.max(s.dip), rise.max(s.rise));
        }
        let extreme = limits.extreme(&Swing {
            dip: dip.max(worst.droop_v + worst.tail_v - idle),
            rise: rise.max(idle + worst.rise_v + worst.tail_v),
            limited_s: drawn.swing.limited_s,
            ..Swing::default()
        });
        Ok(Some((extreme, drawn, contributions(&worst))))
    }

    fn answer(&self, k: usize) -> Result<Answer, Failure> {
        let load = &self.loads[k];
        let rail =
            self.staged.setup.rail(&load.rail).ok_or_else(|| {
                Failure::new("setup-unreadable", format!("no rail {}", load.rail))
            })?;
        let limits = Limits::new(rail);
        let idle = self.settled(k, |d| d.start_a)?;
        let loaded = self.settled(k, |d| d.release.as_ref().map_or(d.start_a, |s| s.i0))?;
        let stepped = self.behind(k, |d| d.edge);
        let step = Case {
            tag: "",
            drives: self.drives(|d| d.stimulus.clone()),
            model: stepped.clone(),
            edge: self.drawn[k].edge,
            before: idle,
        };
        let release = Case {
            tag: "-release",
            drives: self.drives(|d| d.release.map(Stimulus::Step)),
            model: stepped,
            edge: self.drawn[k].edge,
            before: loaded,
        };
        let step = self.play(k, &step, (&limits, idle))?;
        let release = self.play(k, &release, (&limits, idle))?;
        let seen = [&step, &release].map(|p| p.as_ref().map(|p| &p.swing));
        let worst = self.worst_case(k, (&limits, idle), seen)?;
        let held_back = [&step, &release].map(|p| p.as_ref().is_some_and(|p| p.held_back));
        let mut fields = Vec::new();
        let mut taken = |p: Played| {
            fields.extend(p.fields);
            limits.extreme(&p.swing)
        };
        let (step, release) = (step.map(&mut taken), release.map(&mut taken));
        let (worst_case, contributions) = worst.map_or((None, Vec::new()), |(e, p, c)| {
            fields.extend(p.fields);
            (Some(e), c)
        });
        let judged = [&worst_case, &step, &release].into_iter().flatten();
        let margin = judged.filter_map(|e| e.margin_v).reduce(f64::min);
        let verdict = match margin {
            None => "unjudged",
            Some(m) if m < 0.0 => "fail",
            Some(_) => "pass",
        };
        let summary = DroopLoadSummary {
            id: load.id.clone(),
            part: load.part.clone(),
            rail: load.rail.clone(),
            start_v: limits.volts(0.0),
            step,
            release,
            worst_case,
            verdict: verdict.into(),
            contributions,
        };
        let findings = findings(self.staged, &summary, &limits, held_back);
        Ok(Answer {
            summary,
            fields,
            findings,
        })
    }

    /// Like [`Self::play`], returning only the [`Swing`] without building
    /// waveform fields.
    fn swing_only(&self, k: usize, case: &Case, idle: f64) -> Result<Option<Swing>, Failure> {
        let Some((answered, _)) = self.response(k, case)? else {
            return Ok(None);
        };
        Ok(Some(Swing::of(
            &answered.response,
            idle,
            answered.limited_s,
        )))
    }
}

/// `s` with nothing after `last`.
fn cut(s: Stimulus, last: f64) -> Stimulus {
    match s {
        Stimulus::Pwl(p) => Stimulus::Pwl(p.until(last)),
        step @ Stimulus::Step(_) => step,
    }
}

fn fail(e: String) -> Failure {
    Failure::new("droop-failed", e)
}

fn contributions(w: &Worst) -> Vec<ResonanceContribution> {
    w.contributions
        .iter()
        .filter(|c| c.share >= SMALL_SHARE)
        .map(|c| ResonanceContribution {
            frequency_hz: c.frequency_hz,
            // a real pole does not ring
            q: c.q.unwrap_or(0.0),
            share: c.share,
        })
        .collect()
}

/// The findings on a load over its limit: of its step and of the loads
/// falling back, which ask for different cures, else of the worst pattern.
/// `held_back` says of the first two that a converter at its limits made them
/// worse.
fn findings(
    staged: &Staged,
    s: &DroopLoadSummary,
    limits: &Limits,
    held_back: [bool; 2],
) -> Vec<Finding> {
    let over = |e: &Option<DroopExtreme>, how, held_back| {
        let e = e.as_ref()?;
        let over = e.margin_v.is_some_and(|m| m < 0.0);
        over.then(|| finding(staged, s, limits, (e, how, held_back)))
    };
    let mut out: Vec<Finding> = [
        over(&s.step, "under its load step", held_back[0]),
        over(&s.release, "when the loads fall back", held_back[1]),
    ]
    .into_iter()
    .flatten()
    .collect();
    if out.is_empty() {
        out.extend(over(&s.worst_case, "under the worst load pattern", false));
    }
    out
}

fn finding(
    staged: &Staged,
    s: &DroopLoadSummary,
    limits: &Limits,
    (e, how, held_back): (&DroopExtreme, &str, bool),
) -> Finding {
    let dips = e.droop_v >= e.overshoot_v;
    let value = if dips { e.droop_v } else { e.overshoot_v };
    // the shares are the worst pattern's
    let worst = s.worst_case.as_ref() == Some(e);
    let main = s.contributions.first().filter(|_| worst);
    let cause = match main {
        Some(c) => format!(
            " The resonance at {} takes {:.0} % of it.",
            hertz(c.frequency_hz),
            100.0 * c.share
        ),
        None if held_back => " The current of its converter's output inductor cannot change fast \
                              enough, however fast its control loop: more capacitance or a \
                              smaller inductor helps."
            .to_owned(),
        None => String::new(),
    };
    Finding {
        check: "droop".into(),
        kind: if dips {
            "droop-over-limit"
        } else {
            "overshoot-over-limit"
        }
        .into(),
        severity: "fail".into(),
        text: format!(
            "{} {} {:.1} mV {how}, {:.1} mV more than allowed.{cause}",
            s.part,
            if dips { "dips" } else { "rises" },
            value * 1e3,
            -e.margin_v.unwrap_or_default() * 1e3
        ),
        rail: Some(s.rail.clone()),
        load: Some(s.id.clone()),
        value: Some(value),
        limit: limits.ripple,
        unit: Some("V".into()),
        margin_pct: limits.ripple.map(|r| 100.0 * (r - value) / r),
        at_hz: main.map(|c| c.frequency_hz),
        at_s: if dips { e.t_min_s } else { e.t_max_s },
        objects: vec![format!("{}:{}", staged.setup.bundle.board_id, s.part)],
        ..Finding::default()
    }
}

/// `n` things, in words that fit one of them too.
pub(crate) fn counted(n: usize, thing: &str) -> String {
    format!("{n} {thing}{}", if n == 1 { "" } else { "s" })
}

pub(crate) fn hertz(f: f64) -> String {
    match f {
        f if f >= 1e9 => format!("{:.2} GHz", f / 1e9),
        f if f >= 1e6 => format!("{:.2} MHz", f / 1e6),
        f if f >= 1e3 => format!("{:.1} kHz", f / 1e3),
        f => format!("{f:.0} Hz"),
    }
}

/// The input current of the step-down converter at `load` over one period:
/// its output current while the switch is on.
fn switching(setup: &SimSetup, load: &PiAcLoad) -> Option<PeriodicCurrent> {
    let at = |c: &&Converter| {
        c.input_rail == load.rail
            && c.component
                .split_once(':')
                .map_or(c.component.as_str(), |x| x.1)
                == load.part
    };
    let c = setup.converters.iter().find(at)?;
    let period = c.switching_hz?.recip();
    let at = setup.tree_point(c)?;
    let duty = at.output_v.abs() / at.input_v.abs();
    if !(duty > 0.0 && duty < 1.0) {
        return None;
    }
    let i = at.output_a;
    let off = duty * period;
    (i > 0.0).then(|| PeriodicCurrent {
        points: vec![(0.0, i), (off, i), (off, 0.0), (period, 0.0)],
    })
}

/// The ripple of every capacitor under the converters' switching. Several
/// converters run at their own frequencies, so their squares add.
fn ripples(
    staged: &Staged,
    (loads, e, top_hz): (&[PiAcLoad], &Evaluation, f64),
    sites: &[Fitted<'_>],
    fits: &[FitOptions],
) -> Result<Vec<CapacitorRipple>, Failure> {
    // regulators have a port too, but no ripple rating
    let capacitors: Vec<(usize, &Fitted<'_>)> = sites
        .iter()
        .enumerate()
        .filter(|(_, s)| s.port.site())
        .collect();
    let mut sums: BTreeMap<String, [f64; 2]> = BTreeMap::new();
    for (k, load) in loads.iter().enumerate() {
        let Some(current) = switching(&staged.setup, load) else {
            continue;
        };
        let transfers: Vec<Capacitor> = capacitors
            .iter()
            .map(|&(j, s)| Capacitor {
                name: s.port.part.clone(),
                transfer: e
                    .freqs
                    .iter()
                    .zip(&e.points)
                    .filter(|(f, _)| **f <= top_hz)
                    .map(|(&f, p)| (f, p.part_currents(k)[j]))
                    .collect(),
            })
            .collect();
        let esr = |c: usize, f: f64| {
            let s = capacitors[c].1;
            s.part
                .impedance(std::f64::consts::TAU * f, &s.conditions)
                .re
        };
        let each = loosening(fits, |opt| ripple(&transfers, &current, esr, opt));
        for r in each.map_err(fail)?.0 {
            let sum = sums.entry(r.name).or_default();
            sum[0] += r.rms_a * r.rms_a;
            sum[1] += r.dissipation_w;
        }
    }
    let board = &staged.setup.bundle.board_id;
    let facts = staged.setup.part_facts.as_ref();
    let mut out: Vec<CapacitorRipple> = sums
        .into_iter()
        .map(|(part, [square, watts])| {
            let component = format!("{board}:{part}");
            let rating = facts.and_then(|f| f.get(&component)?.max_ripple_current_a);
            let rms = square.sqrt();
            CapacitorRipple {
                component,
                rms_current_a: rms,
                dissipation_w: Some(watts),
                limit_a: rating,
                verdict: match rating {
                    None => "unjudged",
                    Some(l) if rms > l => "fail",
                    Some(_) => "pass",
                }
                .into(),
            }
        })
        .collect();
    out.sort_by(|a, b| b.rms_current_a.total_cmp(&a.rms_current_a));
    Ok(out)
}

fn ripple_finding(r: &CapacitorRipple) -> Option<Finding> {
    let limit = r.limit_a.filter(|&l| r.rms_current_a > l)?;
    Some(Finding {
        check: "droop".into(),
        kind: "ripple-current-over-rating".into(),
        severity: "fail".into(),
        text: format!(
            "{} carries {:.2} A RMS of switching current; it is rated for {limit:.2} A.",
            r.component, r.rms_current_a
        ),
        value: Some(r.rms_current_a),
        limit: Some(limit),
        unit: Some("A".into()),
        margin_pct: Some(100.0 * (limit - r.rms_current_a) / limit),
        objects: vec![r.component.clone()],
        ..Finding::default()
    })
}

/// What the answer rests on that the board does not have yet.
fn gaps(staged: &Staged, net: &Network, fit: &FitReport) -> Vec<Finding> {
    let mut out = Vec::new();
    let board = &staged.setup.bundle.board_id;
    let open = net.unmodelled(staged);
    if !open.is_empty() {
        out.push(Finding {
            check: "droop".into(),
            kind: "parts-without-model".into(),
            severity: "warn".into(),
            text: format!(
                "No model for {} on these rails: counted as absent.",
                counted(open.len(), "part")
            ),
            objects: open.iter().map(|p| format!("{board}:{p}")).collect(),
            ..Finding::default()
        });
    }
    if !net.plan.senses.ignored.is_empty() {
        let ignored = &net.plan.senses.ignored;
        out.push(Finding {
            check: "droop".into(),
            kind: "sense-ignored".into(),
            severity: "warn".into(),
            text: crate::pi_regulator::ignored(ignored),
            objects: ignored.iter().map(|p| format!("{board}:{p}")).collect(),
            ..Finding::default()
        });
    }
    if let Some(&f) = fit.unresolved_hz.first() {
        out.push(Finding {
            check: "droop".into(),
            kind: "resonance-between-samples".into(),
            severity: "info".into(),
            text: format!(
                "The impedance sweep's points lie too far apart to confirm the height of {}, the \
                 first at {}.",
                counted(fit.unresolved_hz.len(), "resonance"),
                hertz(f)
            ),
            at_hz: Some(f),
            ..Finding::default()
        });
    }
    out
}

/// Runs the droop analysis of the staged job.
///
/// # Errors
/// A [`Failure`] with a stable code: `no-load-step` and
/// `regulator-unmodelled` name what the power tree lacks.
pub fn run(
    staged: &Staged,
    analysis: &Analysis,
    geometry: &prism_geometry::Geometry<'_>,
    progress: &mut Progress,
) -> Result<Produced, Failure> {
    let spec = analysis
        .spec()
        .map_err(|e| Failure::new("setup-unreadable", e))?;
    let Some(AnalysisSpec::PdnTransient(mut a)) = spec else {
        let what = format!("{} is not pdn-transient", analysis.id);
        return Err(Failure::new("wrong-analysis", what));
    };
    let net = network(staged, &a.impedance, geometry, progress)?;
    let loads = &net.plan.a.loads;
    let drawn = drawn(staged, &a, loads)?;
    let unregulated = net.plan.unregulated(&net.models);
    if !unregulated.is_empty() {
        let what = format!(
            "no output impedance for the regulator of {}, so what a load step settles to is \
             unknown: add its model to the power tree",
            unregulated.join(", ")
        );
        return Err(Failure::new("regulator-unmodelled", what));
    }
    progress.stage("evaluate");
    let fitted = net.fitted(staged);
    let load_ports = net.load_ports()?;
    let ports = Ports::new(load_ports.clone(), &fitted);
    let sites: Vec<Site> = fitted.iter().map(|f| f.site.clone()).collect();
    let e =
        evaluate(&net.ex.x, &ports.at, &sites).map_err(|e| Failure::new("evaluate-failed", e))?;
    let mut defaults = Defaults::default();
    let mut given = a.settings.take().unwrap_or_default();
    let settings = settings(&mut given, &mut defaults);
    let converters = ports.judged(&staged.setup, (&e, &fitted))?;
    let top = top_hz(&drawn, &net);
    let fit = Fit::new(&ports, &e, top, &settings.fits)?;
    defaults.fill("/fit_tolerance", &mut given.fit_tolerance, fit.tolerance);
    let capacitors = ripples(
        staged,
        (loads, &e, net.ex.validity_hz),
        &fitted,
        &settings.fits,
    )?;
    let run = Run {
        staged,
        ports,
        links: &net.plan.links,
        loads,
        drawn,
        fit,
        settings,
    };
    let (mut out, mut fields, mut findings) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..loads.len() {
        progress.fraction(k as f64 / loads.len() as f64, "droop");
        let answer = run.answer(k)?;
        out.push(answer.summary);
        fields.extend(answer.fields);
        findings.extend(answer.findings);
    }
    findings.extend(capacitors.iter().filter_map(ripple_finding));
    findings.extend(gaps(staged, &net, &run.fit.report));
    let tolerances = if run.settings.tolerances {
        progress.stage("tolerances");
        let (tol_sum, tol_findings) = tolerance::run(
            staged,
            &net,
            &fitted,
            (&load_ports, &e, &out),
            (&run.drawn, top, run.fit.report.order, &run.settings),
        )?;
        findings.extend(tol_findings);
        Some(tol_sum)
    } else {
        None
    };
    Ok(Produced {
        summary: AnalysisSummary::PdnTransient(PdnTransientSummary {
            kind: "pdn-transient".into(),
            extraction: extraction_summary(&net.ex),
            loads: out,
            converters,
            capacitors,
            fit: run.fit.summary(),
            findings,
            tolerances,
        }),
        realization: Some(AnalysisRealization::PdnTransient(net.ex.realization(
            "pdn-transient",
            given,
            defaults,
        ))),
        warnings: crate::pi_summary::engine_warnings(&net.ex),
        artifacts: Vec::new(),
        fields,
    })
}
