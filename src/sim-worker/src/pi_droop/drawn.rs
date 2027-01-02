//! What the loads draw: the power tree's steps, or the setup's stimuli. A step
//! is a jump inside the chip that reaches the board through an [`Edge`]; a
//! waveform the setup gives point by point is taken as it is.

use crate::output::Failure;
use crate::pi_network::Network;
use crate::staging::Staged;
use pdn::transient::edge::Edge;
use pdn::transient::response::{Pwl, Step, Stimulus};
use sim_contracts::{PdnTransientAnalysis, PiAcLoad, SimSetup};

/// The model reaches this many times the frequency `1 / t` of the fastest
/// edge: a hundredth of an [`Edge`] of `t` lies above.
const EDGE_MULTIPLE: f64 = 2.0;
/// The same for a given waveform, whose corners reach further.
const CORNER_MULTIPLE: f64 = 5.0;
/// The model reaches at least this high, above the ceramic capacitors'
/// resonances with the regulator.
const LEAST_TOP_HZ: f64 = 3e6;

/// What a load draws: its current in time, its way back, and the limits of
/// the worst pattern. A load without any only listens.
#[derive(Clone, Default)]
pub(super) struct Drawn {
    pub stimulus: Option<Stimulus>,
    /// The tree's step the other way.
    pub release: Option<Step>,
    /// What the stimulus and the release reach the board through.
    pub edge: Option<Edge>,
    pub bounds: Option<(f64, f64)>,
    /// What the worst pattern reaches the board through.
    pub bounds_edge: Option<Edge>,
    /// The current before anything happens.
    pub start_a: f64,
    /// The highest frequency its current needs; `None` when it only listens.
    top_hz: Option<f64>,
}

impl Drawn {
    /// With content up to `multiple` over the edge time `t`; without end for
    /// a jump.
    fn reaching(&mut self, multiple: f64, t: f64) {
        let top = if t > 0.0 { multiple / t } else { f64::INFINITY };
        self.top_hz = Some(self.top_hz.map_or(top, |f| f.max(top)));
    }
}

/// The highest frequency the droop needs.
pub(super) fn top_hz(drawn: &[Drawn], net: &Network) -> f64 {
    let tops = drawn.iter().filter_map(|d| d.top_hz);
    tops.fold(LEAST_TOP_HZ, f64::max).min(net.ex.validity_hz)
}

/// A jump from `i0` to `i1`.
fn jump(i0: f64, i1: f64, t_start: f64) -> Step {
    Step {
        i0,
        i1,
        t_start,
        rise: 0.0,
    }
}

/// `load`'s step in the power tree.
fn tree_step(setup: &SimSetup, load: &PiAcLoad) -> Result<Drawn, String> {
    let Some(step) = setup.part_step(&load.part, &load.rail) else {
        return Ok(Drawn::default());
    };
    let i0 = step.from_a.unwrap_or(0.0);
    let i1 = i0 + step.amplitude_a;
    let edge = Some(Edge::new(step.rise_time_s)?);
    let mut out = Drawn {
        stimulus: Some(Stimulus::Step(jump(i0, i1, 0.0))),
        release: Some(jump(i1, i0, 0.0)),
        edge,
        bounds: Some((i0, i1)),
        bounds_edge: edge,
        start_a: i0,
        top_hz: None,
    };
    out.reaching(EDGE_MULTIPLE, step.rise_time_s);
    Ok(out)
}

/// The named stimuli on `load`: a waveform for the response, bounds for the
/// worst pattern. An edge without a rise time is a jump the board sees.
fn named(setup: &SimSetup, names: &[String], load: &str) -> Result<Drawn, String> {
    let all = setup.stimuli.iter().flatten();
    let edge = |rise: f64| (rise > 0.0).then(|| Edge::new(rise)).transpose();
    let mut out = Drawn::default();
    for s in all {
        match s {
            sim_contracts::Stimulus::Step(s) if s.port == load && names.contains(&s.id) => {
                out.start_a = s.i_initial_a;
                let step = jump(s.i_initial_a, s.i_final_a, s.t_start_s);
                out.stimulus = Some(Stimulus::Step(step));
                out.edge = edge(s.rise_time_s)?;
                out.reaching(EDGE_MULTIPLE, s.rise_time_s);
            }
            sim_contracts::Stimulus::Pwl(s) if s.port == load && names.contains(&s.id) => {
                out.start_a = s.points.first().map_or(0.0, |p| p.i_a);
                let points: Vec<_> = s.points.iter().map(|p| (p.t_s, p.i_a)).collect();
                let edges = points.windows(2).filter(|w| w[0].1 != w[1].1);
                let fastest = edges.map(|w| w[1].0 - w[0].0).fold(f64::INFINITY, f64::min);
                out.reaching(CORNER_MULTIPLE, fastest);
                out.edge = None;
                out.stimulus = Some(Stimulus::Pwl(Pwl(points)));
            }
            sim_contracts::Stimulus::Bounds(s) if s.port == load && names.contains(&s.id) => {
                let rise = s.slew_a_per_s.map_or(0.0, |v| (s.i_max_a - s.i_min_a) / v);
                out.bounds = Some((s.i_min_a, s.i_max_a));
                out.bounds_edge = edge(rise)?;
                out.reaching(EDGE_MULTIPLE, rise);
                out.start_a = s.i_min_a;
            }
            _ => {}
        }
    }
    Ok(out)
}

pub(super) fn drawn(
    staged: &Staged,
    a: &PdnTransientAnalysis,
    loads: &[PiAcLoad],
) -> Result<Vec<Drawn>, Failure> {
    let each = loads.iter().map(|l| match &a.stimuli {
        Some(names) => named(&staged.setup, names, &l.id),
        None => tree_step(&staged.setup, l),
    });
    let out: Vec<Drawn> = each
        .collect::<Result<_, _>>()
        .map_err(|e| Failure::new("bad-load-step", e))?;
    if out
        .iter()
        .all(|d| d.stimulus.is_none() && d.bounds.is_none())
    {
        return Err(Failure::new(
            "no-load-step",
            "no load or converter input of these rails has a current step: add one to the power tree",
        ));
    }
    Ok(out)
}

/// A load's current at the board, from what it switches.
pub(super) fn current(s: &Stimulus, edge: Option<Edge>) -> (Vec<f64>, Vec<f64>) {
    let switched = match s {
        Stimulus::Step(s) => Pwl(vec![(s.t_start, s.i0), (s.t_start, s.i1)]),
        Stimulus::Pwl(p) => p.clone(),
    };
    let seen = edge.map_or_else(|| switched.clone(), |e| e.current(&switched));
    let before = switched.0.first().map(|p| (0.0, p.1));
    before.into_iter().chain(seen.0).unzip()
}
