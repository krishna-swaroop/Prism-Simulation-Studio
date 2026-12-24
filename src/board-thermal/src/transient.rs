//! Temperature in time, `C dT/dt + K T = q(T) + G(T) (T_s - T)`, by TR-BDF2
//! (Bank et al., 1985) with step-doubling error control.
//!
//! Time runs through [`Phase`]s; within one the parts' heat, the
//! surroundings and what the mounts are held at stay the same. A step of `h`
//! from `T_n`, with `g = 2 - sqrt 2`:
//! - trapezoid to `t + g h`;
//! - BDF2 to `t + h`.
//!
//! With this `g` both stages share the matrix `2C/(g h) + K + G0`. The surface
//! coefficients `G` and the copper's loss follow the temperature: they are
//! taken at a temperature extrapolated to the stage's end, `G0` of them
//! implicitly and the rest on the right, so one factorisation serves many
//! steps. A matrix is factored again only when its `G0` has gone stale
//! (`STALE`).
//!
//! Error control: the local error `C h^3 d3T/dt3` from the heat flows at the
//! step's start, stage and end (Hosea and Shampine, 1996), with what the
//! extrapolated surfaces and copper missed at its end, both through the
//! step's own matrix, so that what is much faster than the step does not
//! count.
//!
//! Factoring costs as much as tens of solves, so a phase uses few step sizes:
//! its duration, or that of the shortest phase where it is a few of those,
//! over powers of `RUNG`. A step starts on a multiple of
//! itself, and so steps land on the phase's end. A phase starts with a long
//! step and shortens it until it is accurate; the matrices tried on the way
//! down serve on the way up.

use crate::direct::{Factor, Places};
use crate::error::ThermalError;
use crate::network::{Linear, Network, Surface, multiply};
use crate::steady::{self, Coefficients, Environment};
use dc_grid::network::System;
use faer::Mat;
use faer::linalg::solvers::Solve;
use std::collections::BTreeMap;

/// `2 - sqrt 2`.
pub const GAMMA: f64 = 2.0 - std::f64::consts::SQRT_2;
/// The local error over `h^3 d3T/dt3`.
const THIRD: f64 = (4.0 * GAMMA - 3.0 * GAMMA * GAMMA - 2.0) / (12.0 * (2.0 - GAMMA));
/// Step sizes are apart by a factor of 2 to this.
const RUNG: u32 = 2;
/// No step is a finer part of its phase's unit of time than 2 to minus this.
pub const FINEST: u32 = 40;
/// The first step no longer than this is the shortest, s, and is taken
/// whatever its error: what a part does in less depends on what is inside it.
/// It is at most 1/256 of a phase.
const SHORTEST_S: f64 = 0.01;
/// A phase's first step with an error this many times what is allowed is far
/// off.
const FAR: f64 = 4.0;
/// A phase first tries a step of its unit of time over 2 to this.
const START: u32 = 4;
/// A step this far inside the tolerance is followed by a longer one: the
/// error grows with the cube of the step or more slowly.
const ROOM: f64 = 1.0 / 64.0;
/// Factor again once the surfaces' conductance has moved by this share of
/// what the matrix holds against the whole board's temperature.
const STALE: f64 = 0.1;
/// Tries at where the nodes without capacity are when a phase starts.
const SETTLING: usize = 60;
/// Factorisations kept are at least [`KEPT`] and at most [`KEPT_MOST`],
/// between them as many as have this many numbers together: 2 GB.
const KEPT_VALUES: usize = 250_000_000;
const KEPT: usize = 2;
const KEPT_MOST: usize = 10;
/// A phase this many times as long as the shortest, or a whole number of times
/// less, takes the same step sizes as that one.
const SHARED: f64 = 16.0;

/// A stretch of time with the same heat and surroundings.
#[derive(Clone, Debug, PartialEq)]
pub struct Phase {
    pub duration_s: f64,
    /// Heat that does not follow the temperature, per node, W.
    pub heat_w: Vec<f64>,
    /// Copper loss per node with the copper at [`Copper::at_c`], W; empty for
    /// none.
    pub copper_w: Vec<f64>,
    pub environment: Environment,
    /// What each of the network's ties is held at, C.
    pub held_c: Vec<f64>,
}

/// How copper loss follows the temperature at a given current.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Copper {
    /// The node temperatures the phases' copper loss was solved at, C.
    pub at_c: Vec<f64>,
    /// Resistivity change per kelvin, as a share of that at `reference_c`.
    pub coefficient_per_k: f64,
    pub reference_c: f64,
}

impl Phase {
    /// The heat given off at node temperatures `t`, W.
    #[must_use]
    pub fn heat_at(&self, copper: &Copper, t: &[f64]) -> f64 {
        let lost = self.copper_w.iter().enumerate().filter(|c| *c.1 != 0.0);
        let copper: f64 = lost.map(|(n, w)| w * copper.factor(n, t[n])).sum();
        self.heat_w.iter().sum::<f64>() + copper
    }
}

impl Copper {
    /// Loss at `t` over loss at [`Self::at_c`] on `node`.
    #[must_use]
    pub fn factor(&self, node: usize, t: f64) -> f64 {
        let rho = |t: f64| 1.0 + self.coefficient_per_k * (t - self.reference_c);
        rho(t) / rho(self.at_c[node])
    }
}

/// What the run is told as it goes: the time and every node's temperature at
/// the start and after each accepted step, with the phase it is in and
/// whether that phase ends there.
pub trait Watch {
    fn at(&mut self, now: &Moment<'_>);
}

/// An instant of the run.
pub struct Moment<'a> {
    pub t_s: f64,
    /// Index into the phases.
    pub phase: usize,
    /// How many times the phases have been through.
    pub cycle: usize,
    pub ends_phase: bool,
    pub temperature_c: &'a [f64],
}

/// How the run went.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Counts {
    pub accepted: usize,
    pub rejected: usize,
    pub factorizations: usize,
}

/// Steps of one size, for convergence studies: `Some(k)` is a phase's unit of
/// time over 2 to `k`, without error control.
pub type FixedStep = Option<u32>;

/// What is integrated, and how.
#[derive(Clone, Copy, Debug)]
pub struct Problem<'a> {
    pub net: &'a Network,
    pub phases: &'a [Phase],
    /// Times the phases are gone through.
    pub repeat: usize,
    pub copper: &'a Copper,
    pub start_c: &'a [f64],
    /// No step's error is above this, K.
    pub tolerance_k: f64,
    pub fixed: FixedStep,
}

/// Integrates `problem` in time, telling `watch`; returns the last
/// temperatures.
///
/// # Errors
/// No heat path, a failed factorisation, or temperatures that run away.
pub fn solve(
    problem: &Problem<'_>,
    watch: &mut dyn Watch,
) -> Result<(Vec<f64>, Counts), ThermalError> {
    for phase in problem.phases {
        let live = |s: &Surface| phase.environment.of(s).is_live();
        problem.net.check_grounded(live)?;
    }
    let mut run = Stepper::new(problem)?;
    let mut t_c = problem.start_c.to_vec();
    watch.at(&Moment {
        t_s: 0.0,
        phase: 0,
        cycle: 0,
        ends_phase: false,
        temperature_c: &t_c,
    });
    let mut from_s = 0.0;
    for cycle in 0..problem.repeat {
        for index in 0..problem.phases.len() {
            t_c = run.through((index, cycle, from_s), t_c, watch)?;
            from_s += problem.phases[index].duration_s;
        }
    }
    Ok((t_c, run.counts))
}

/// Where a phase is, in steps of a unit of time over a power of two.
struct Clock {
    unit_s: f64,
    /// The phase's length and now, in the finest steps.
    whole: u64,
    ticks: u64,
    level: u32,
}

impl Clock {
    const UNIT: u64 = 1 << FINEST;

    /// A phase of `duration_s` where the shortest is `shortest_s`.
    fn new((duration_s, shortest_s): (f64, f64), level: u32) -> Self {
        let times = duration_s / shortest_s;
        let shared = times <= SHARED && (times - times.round()).abs() < 1e-9;
        let units = if shared { times.round() } else { 1.0 };
        Self {
            unit_s: if shared { shortest_s } else { duration_s },
            whole: units as u64 * Self::UNIT,
            ticks: 0,
            level,
        }
    }
    fn done(&self) -> bool {
        self.ticks >= self.whole
    }
    fn length(&self) -> u64 {
        Self::UNIT >> self.level
    }
    fn seconds(&self, ticks: u64) -> f64 {
        self.unit_s * (ticks as f64 / Self::UNIT as f64)
    }
    fn step_s(&self) -> f64 {
        self.seconds(self.length())
    }
    fn now_s(&self) -> f64 {
        self.seconds(self.ticks)
    }
    /// The level no step goes below.
    fn floor(&self) -> u32 {
        let parts = (self.unit_s / SHORTEST_S).log2() - f64::from(START);
        let rungs = (parts / f64::from(RUNG)).ceil().max(2.0) as u32;
        (START + RUNG * rungs).min(FINEST)
    }
    /// A shorter step, for an error `over` times what is allowed; whether
    /// there is one. A phase's first step goes straight to the shortest when
    /// it is far off: after a jump of the heat the error hardly falls until
    /// the step is.
    fn shorten(&mut self, over: f64) -> bool {
        let floor = self.floor();
        if self.level >= floor {
            return false;
        }
        let far = self.ticks == 0 && over > FAR;
        let rungs = (over.log2() / f64::from(3 * RUNG)).ceil().max(1.0) as u32;
        let next = if far {
            floor
        } else {
            self.level + RUNG * rungs
        };
        self.level = next.min(floor);
        true
    }
    /// Takes the step, and a longer one next when there is `room` for it and
    /// it would start on a multiple of itself.
    fn advance(&mut self, room: bool) {
        self.ticks += self.length();
        let longer = self.length() << RUNG;
        if room && self.level >= RUNG && self.ticks.is_multiple_of(longer) {
            self.level -= RUNG;
        }
    }
}

/// A step and its error, K.
struct Taken {
    end_c: Vec<f64>,
    drive: Drive,
    error_k: f64,
}

/// A factored step matrix.
struct Factored {
    h: f64,
    /// The surfaces' conductance per node it holds, W/K.
    g0: Vec<f64>,
    solver: Factor,
}

/// Heat into the nodes that follows the temperature: the surfaces'
/// conductance per node, and everything else, W.
struct Drive {
    g: Vec<f64>,
    q: Vec<f64>,
}

impl Drive {
    /// The heat into node `i` at `t`, W, but for `g0 t` that the matrix takes.
    fn lagged(&self, i: usize, g0: f64, t: f64) -> f64 {
        self.q[i] - (self.g[i] - g0) * t
    }
}

/// The nodes without heat capacity.
struct Light {
    light: Vec<usize>,
    /// `K` over them.
    own: Mat<f64>,
    /// Heat the others send them, W.
    sent: Vec<f64>,
}

/// The second stage of a step.
struct Stage<'a> {
    phase: &'a Phase,
    solver: &'a Factor,
    g0: &'a [f64],
    mass: &'a [f64],
    /// Where the stage starts, C.
    start: &'a [f64],
    /// The local error's heat, W, but for the end's part.
    bend: &'a [f64],
}

impl Stage<'_> {
    /// The largest error of `end_c`, K, whose surfaces and copper gave
    /// `missed` too little heat, W.
    ///
    /// Where the heat has just jumped, nodes much faster than the step seem to
    /// err by as much as they jump, whatever the step; once more through the
    /// matrix takes them out (Hosea and Shampine, 1996).
    fn error(&self, end_c: &[f64], missed: &[f64], tolerance_k: f64) -> Result<f64, ThermalError> {
        let share = 4.0 * THIRD / GAMMA / (1.0 - GAMMA);
        let rhs: Vec<f64> = (0..end_c.len())
            .map(|i| -(self.bend[i] + share * self.mass[i] * end_c[i] + missed[i]))
            .collect();
        let error = self.solver.solve(&rhs)?;
        let once = largest(&error);
        if once <= tolerance_k {
            return Ok(once);
        }
        let again = error.iter().zip(self.mass).zip(missed);
        let rhs: Vec<f64> = again.map(|((e, m), missed)| -(e * m + missed)).collect();
        Ok(largest(&self.solver.solve(&rhs)?))
    }
}

struct Stepper<'a> {
    problem: &'a Problem<'a>,
    net: &'a Network,
    /// `K` with the ties, negated, every diagonal entry present.
    base: System,
    diagonal: Vec<usize>,
    places: Places,
    /// The latest used last.
    kept: Vec<Factored>,
    /// The step before: its length and where it started.
    last: Option<(f64, Vec<f64>)>,
    shortest_s: f64,
    /// The level each phase's first step was accepted at.
    first: Vec<u32>,
    counts: Counts,
}

impl<'a> Stepper<'a> {
    fn new(problem: &'a Problem<'a>) -> Result<Self, ThermalError> {
        let net = problem.net;
        let linear = Linear::new(net);
        let (base, diagonal) = (linear.system, linear.diagonal);
        let durations = problem.phases.iter().map(|p| p.duration_s);
        Ok(Self {
            problem,
            net,
            places: Places::new(&base)?,
            base,
            diagonal,
            kept: Vec::new(),
            last: None,
            shortest_s: durations.fold(f64::INFINITY, f64::min),
            first: vec![problem.fixed.unwrap_or(START); problem.phases.len()],
            counts: Counts::default(),
        })
    }

    /// Phase `index` of `cycle`, which starts at `from_s`, from `t_c`.
    fn through(
        &mut self,
        (index, cycle, from_s): (usize, usize, f64),
        mut t_c: Vec<f64>,
        watch: &mut dyn Watch,
    ) -> Result<Vec<f64>, ThermalError> {
        let phase = &self.problem.phases[index];
        // What came before says nothing of where the temperatures go now.
        self.last = None;
        self.settle(phase, &mut t_c)?;
        let mut drive = self.drive(phase, &t_c);
        let mut clock = Clock::new((phase.duration_s, self.shortest_s), self.first[index]);
        while !clock.done() {
            let h = clock.step_s();
            let next = self.step(phase, h, (&t_c, &drive))?;
            let over = next.error_k / self.problem.tolerance_k;
            if self.problem.fixed.is_none() && over > 1.0 && clock.shorten(over) {
                self.counts.rejected += 1;
                continue;
            }
            self.counts.accepted += 1;
            let hottest = next.end_c.iter().copied().fold(f64::MIN, f64::max);
            if !hottest.is_finite() || hottest > steady::RUNAWAY_C {
                return Err(ThermalError::Runaway(hottest));
            }
            if clock.ticks == 0 {
                self.first[index] = clock.level;
            }
            clock.advance(self.problem.fixed.is_none() && over < ROOM);
            drive = next.drive;
            self.last = Some((h, std::mem::replace(&mut t_c, next.end_c)));
            watch.at(&Moment {
                t_s: from_s + clock.now_s(),
                phase: index,
                cycle,
                ends_phase: clock.done(),
                temperature_c: &t_c,
            });
        }
        Ok(t_c)
    }

    /// One TR-BDF2 step of `h` from `t_n`, where the heat is `now`.
    fn step(
        &mut self,
        phase: &Phase,
        h: f64,
        (t_n, now): (&[f64], &Drive),
    ) -> Result<Taken, ThermalError> {
        let at = self.factored(h, &now.g)?;
        let Factored { g0, solver, .. } = &self.kept[at];
        let n = self.net.nodes;
        let mass: Vec<f64> = self.masses(h).collect();
        // The heat that raises each node at the start.
        let k_t = multiply(&self.base.entries, t_n);
        let f_n: Vec<f64> = (0..n)
            .map(|i| now.q[i] - now.g[i] * t_n[i] + k_t[i])
            .collect();
        // Stage 1: m (T_g - T_n) + K T_g = F_n + S(T_g), with T_g on the
        // right by the last step's slope.
        let ahead: Vec<f64> = match &self.last {
            Some((before, from)) => {
                let reach = GAMMA * h / before;
                let next = t_n.iter().zip(from).map(|(t, f)| t + reach * (t - f));
                next.collect()
            }
            None => t_n.to_vec(),
        };
        let then = self.drive(phase, &ahead);
        let rhs: Vec<f64> = (0..n)
            .map(|i| -(mass[i] * t_n[i] + f_n[i] + then.lagged(i, g0[i], ahead[i])))
            .collect();
        let t_g = solver.solve(&rhs)?;
        // Stage 2: m c (T_1 / c - T_g + d T_n) + K T_1 = S(T_1).
        let ahead: Vec<f64> = (0..n).map(|i| t_n[i] + (t_g[i] - t_n[i]) / GAMMA).collect();
        let c = 1.0 / (GAMMA * (2.0 - GAMMA));
        let d = (1.0 - GAMMA).powi(2);
        let start: Vec<f64> = (0..n).map(|i| c * (t_g[i] - d * t_n[i])).collect();
        // The local error's heat but for what the end adds to it; a node
        // without capacity follows the others and has none of its own.
        let share = 4.0 * THIRD / GAMMA;
        let bend: Vec<f64> = (0..n)
            .map(|i| {
                let f_g = mass[i] * (t_g[i] - t_n[i]) - f_n[i];
                let held = f_n[i] / GAMMA - f_g / (GAMMA * (1.0 - GAMMA));
                let own = held - mass[i] * start[i] / (1.0 - GAMMA);
                if mass[i] > 0.0 { share * own } else { 0.0 }
            })
            .collect();
        let stage = Stage {
            phase,
            solver,
            g0,
            mass: &mass,
            start: &start,
            bend: &bend,
        };
        self.land(&stage, &ahead)
    }

    /// The second stage, its surfaces and copper at `ahead`, a guess at
    /// where it ends.
    fn land(&self, stage: &Stage<'_>, ahead: &[f64]) -> Result<Taken, ThermalError> {
        let n = self.net.nodes;
        let lagged = |drive: &Drive, t: &[f64]| -> Vec<f64> {
            (0..n).map(|i| drive.lagged(i, stage.g0[i], t[i])).collect()
        };
        let heat = lagged(&self.drive(stage.phase, ahead), ahead);
        let rhs: Vec<f64> = (0..n)
            .map(|i| -(stage.mass[i] * stage.start[i] + heat[i]))
            .collect();
        let end_c = stage.solver.solve(&rhs)?;
        let drive = self.drive(stage.phase, &end_c);
        // The heat the step used at its end against what it is there.
        let there = lagged(&drive, &end_c);
        let missed: Vec<f64> = there.iter().zip(&heat).map(|(a, b)| a - b).collect();
        let error_k = stage.error(&end_c, &missed, self.problem.tolerance_k)?;
        Ok(Taken {
            end_c,
            drive,
            error_k,
        })
    }

    /// The nodes without capacity, with the others at `t`.
    fn light(&self, t: &[f64]) -> Light {
        let capacity = self.net.capacity_j_per_k.iter().enumerate();
        let light: Vec<usize> = capacity.filter(|c| *c.1 <= 0.0).map(|c| c.0).collect();
        let place = light.iter().enumerate().map(|(at, &node)| (node, at));
        let place: BTreeMap<usize, usize> = place.collect();
        let mut own = Mat::<f64>::zeros(light.len(), light.len());
        let mut sent = vec![0.0; light.len()];
        for &(row, column, value) in &self.base.entries {
            match (place.get(&row), place.get(&column)) {
                (Some(&r), Some(&c)) => own[(r, c)] -= value,
                (Some(&r), None) => sent[r] += value * t[column],
                _ => {}
            }
        }
        Light { light, own, sent }
    }

    /// Takes the nodes without capacity to where their heat puts them at once,
    /// the others staying where they are.
    ///
    /// Heat that has just jumped does not balance there, and the first stage
    /// would carry that imbalance on.
    fn settle(&self, phase: &Phase, t: &mut [f64]) -> Result<(), ThermalError> {
        let Light { light, own, sent } = self.light(t);
        if light.is_empty() {
            return Ok(());
        }
        let mut before = 0.0;
        for _ in 0..SETTLING {
            let drive = self.drive(phase, t);
            let mut matrix = own.clone();
            let rhs = Mat::from_fn(light.len(), 1, |r, _| sent[r] + drive.q[light[r]]);
            for (r, &node) in light.iter().enumerate() {
                matrix[(r, r)] += drive.g[node];
            }
            let next = matrix.partial_piv_lu().solve(&rhs);
            let moves = light.iter().enumerate().map(|(r, &i)| next[(r, 0)] - t[i]);
            let most = moves.fold(0.0, |m: f64, d| if d.abs() > m.abs() { d } else { m });
            // Half way where it swings about its end.
            let share = if most * before < 0.0 { 0.5 } else { 1.0 };
            before = most;
            for (r, &node) in light.iter().enumerate() {
                t[node] += share * (next[(r, 0)] - t[node]);
            }
            if most.abs() < 0.01 * self.problem.tolerance_k {
                return Ok(());
            }
        }
        Err(ThermalError::NotConverged {
            what: "the parts without heat capacity",
            iterations: SETTLING,
            last_change_k: before.abs(),
        })
    }

    /// `2 C / (g h)` per node.
    fn masses(&self, h: f64) -> impl Iterator<Item = f64> {
        let capacity = self.net.capacity_j_per_k.iter();
        capacity.map(move |c| 2.0 * c / (GAMMA * h))
    }

    /// The heat at `t`: parts, copper, ties and surfaces.
    fn drive(&self, phase: &Phase, t: &[f64]) -> Drive {
        let net = self.net;
        let env = &phase.environment;
        // Once more from the surface's own temperature, which the resistance
        // under it puts below the node's.
        let start: Coefficients = vec![(0.0, 0.0); net.surfaces.len()];
        let h = steady::coefficients(net, env, t, &start);
        let h = steady::coefficients(net, env, t, &h);
        let mut q = phase.heat_w.clone();
        for (node, w) in phase.copper_w.iter().enumerate().filter(|c| *c.1 != 0.0) {
            q[node] += w * self.problem.copper.factor(node, t[node]);
        }
        for (tie, held) in net.ties.iter().zip(&phase.held_c) {
            q[tie.node] += tie.conductance_w_per_k * held;
        }
        let mut g = vec![0.0; net.nodes];
        for (node, (surface, sink)) in steady::extra(net, env, &h).into_iter().enumerate() {
            g[node] = surface;
            q[node] += surface * sink;
        }
        Drive { g, q }
    }

    /// The index of a factorisation for steps of `h` whose surfaces are near
    /// enough to `g`, made if there is none.
    fn factored(&mut self, h: f64, g: &[f64]) -> Result<usize, ThermalError> {
        let holds: f64 = g.iter().sum::<f64>() + self.masses(h).sum::<f64>();
        let fresh = |f: &Factored| {
            let moved: f64 = f.g0.iter().zip(g).map(|(a, b)| (a - b).abs()).sum();
            f.h == h && moved <= STALE * holds
        };
        if let Some(at) = self.kept.iter().position(fresh) {
            let used = self.kept.remove(at);
            self.kept.push(used);
            return Ok(self.kept.len() - 1);
        }
        let mut system = System {
            size: self.base.size,
            entries: self.base.entries.clone(),
            rhs: Vec::new(),
        };
        for ((&at, mass), g) in self.diagonal.iter().zip(self.masses(h)).zip(g) {
            system.entries[at].2 -= mass + g;
        }
        self.kept.retain(|f| f.h != h);
        let room = (KEPT_VALUES / self.places.values().max(1)).clamp(KEPT, KEPT_MOST);
        if self.kept.len() >= room {
            self.kept.remove(0);
        }
        self.kept.push(Factored {
            h,
            g0: g.to_vec(),
            solver: self.places.factor(&system)?,
        });
        self.counts.factorizations += 1;
        Ok(self.kept.len() - 1)
    }
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}
