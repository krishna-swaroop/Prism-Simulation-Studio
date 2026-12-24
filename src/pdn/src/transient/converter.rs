//! What step-down converters do when a response asks more of them than their
//! switches can give.
//!
//! A model fitted with a [`Buck`] at its port holds the converter as its
//! control loop would have it, linear and without limits. Its inductor's
//! current can move no faster than the voltage across it lets it
//! ([`Buck::slopes`]). Where the loop asks for more, the converter delivers
//! something else, and that difference `x(t)` is a current into its port of
//! the same linear model: with the loop's own current `i` and the voltages
//! from the model,
//!
//! ```text
//! i′ = w (c − i),   (i + x)′ = clamp(w (c − i − x)),   c = Kp e + Ki ∫e
//! ```
//!
//! The error `e` holds the answer to `x` too, so these are marched together;
//! the model's own response is exact at every step. `x` is then one more
//! current into the closed form of [`Model::superposed`]. While no converter
//! reaches its limit `x` is 0 and nothing is marched into the answer.

use crate::parts::buck::Buck;
use crate::transient::model::Model;
use crate::transient::modes::{self, Mode, Phi};
use crate::transient::response::{Pwl, Stimulus};
use sim_numerics::Complex64;

/// Steps per switching period.
const STEPS: f64 = 100.0;
/// Most steps before the window is marched in longer ones.
const MOST: f64 = 2e5;
/// Without limits the difference is rounding: this part of the largest
/// current stands for 0.
const NOTHING: f64 = 1e-9;
/// Corners of a drawn or superposed current left out move it by less than
/// this part of its range.
const THIN: f64 = 2e-4;
/// The march goes on to this many times the response's own length while a
/// converter is still behind.
const LONGEST: f64 = 4.0;

/// A converter and what the loads do to it.
#[derive(Clone, Debug)]
pub struct Converter {
    pub buck: Buck,
    /// What it delivers before anything happens, A.
    pub start_a: f64,
    /// The loads by the entries to its own port.
    pub port: Vec<(usize, Stimulus)>,
    /// The same to where it senses.
    pub sense: Vec<(usize, Stimulus)>,
}

/// The entries between converters: `[to][from]`.
#[derive(Clone, Debug, Default)]
pub struct Between {
    pub port: Vec<Vec<usize>>,
    pub sense: Vec<Vec<usize>>,
}

/// What a converter delivered.
#[derive(Clone, Debug)]
pub struct Delivered {
    /// The inductor's current, without its ripple.
    pub current: Pwl,
    /// What it delivered beyond the model's own; `None` when it kept up.
    pub beyond: Option<Pwl>,
    /// How long it was at its limit, s.
    pub limited_s: f64,
}

/// The answer of one entry to a current marched in equal steps.
struct Marched {
    modes: Vec<Mode>,
    phi: Vec<Phi>,
    x: Vec<Complex64>,
    d: f64,
    e: f64,
    dt: f64,
    out: f64,
}

impl Marched {
    fn new(model: &Model, entry: usize, dt: f64) -> Result<Self, String> {
        let r = model.entry(entry)?;
        let modes = modes::modes(r)?;
        Ok(Self {
            phi: modes.iter().map(|m| modes::phi(m.p * dt)).collect(),
            x: vec![Complex64::new(0.0, 0.0); modes.len()],
            modes,
            d: r.d,
            e: r.e,
            dt,
            out: 0.0,
        })
    }

    /// One step with the current going from `a` to `b`.
    fn step(&mut self, a: f64, b: f64) {
        for ((x, m), f) in self.x.iter_mut().zip(&self.modes).zip(&self.phi) {
            *x = f.e * *x + m.r * self.dt * (a * f.u + (b - a) * f.v);
        }
        self.out = modes::output(&self.modes, &self.x) + self.d * b + self.e * (b - a) / self.dt;
    }
}

/// One converter on the march.
struct State {
    integral: f64,
    /// The loop's own current, and the inductor's.
    asked: f64,
    given: f64,
    beyond: f64,
    limited: f64,
    /// What the converters' `beyond` does at its port and where it senses.
    port: Vec<Marched>,
    sense: Vec<Marched>,
}

impl State {
    fn new(
        (linear, c): (&Model, &Converter),
        (port, sense): (&[usize], &[usize]),
        dt: f64,
    ) -> Result<Self, String> {
        let all = |from: &[usize]| {
            let each = from.iter().map(|&entry| Marched::new(linear, entry, dt));
            each.collect::<Result<Vec<_>, _>>()
        };
        Ok(Self {
            integral: c.start_a,
            asked: c.start_a,
            given: c.start_a,
            beyond: 0.0,
            limited: 0.0,
            port: all(port)?,
            sense: all(sense)?,
        })
    }

    /// The currents after `dt` with the drops the loads alone cause at its
    /// port and where it senses.
    fn step(&mut self, buck: &Buck, (port, sense): (f64, f64), dt: f64) {
        let raised = |by: &[Marched]| by.iter().map(|m| m.out).sum::<f64>();
        let error = sense - raised(&self.sense);
        let volts = buck.stage.output_v - port + raised(&self.port);
        let command = buck.gain * error + self.integral;
        self.integral += buck.integral * error * dt;
        // what a command held for the step does in it
        let rate = -(-buck.follows() * dt).exp_m1() / dt;
        let [fall, rise] = buck.slopes(volts);
        let wanted = rate * (command - self.given);
        let slope = wanted.clamp(fall.min(0.0), rise.max(0.0));
        if (slope - wanted).abs() > NOTHING * wanted.abs() {
            self.limited += dt;
        }
        self.asked += rate * (command - self.asked) * dt;
        self.given += slope * dt;
    }

    /// What it delivers beyond the loop's own current, before the last step
    /// and after it.
    fn moved(&mut self) -> (f64, f64) {
        let now = self.given - self.asked;
        (std::mem::replace(&mut self.beyond, now), now)
    }

    /// Takes up what every converter's `beyond` did over the step, from and to.
    fn answer(&mut self, moved: &[(f64, f64)]) {
        for by in [&mut self.port, &mut self.sense] {
            for (m, &(a, b)) in by.iter_mut().zip(moved) {
                m.step(a, b);
            }
        }
    }
}

/// The converters of `linear` (the model with their loops closed) under the
/// loads, which act through `edged` (the same entries behind the loads'
/// edges), from `from` to `until` or until they have caught up.
///
/// # Errors
/// As [`Model::superposed`].
pub fn deliver(
    (linear, edged): (&Model, &Model),
    converters: &[Converter],
    between: &Between,
    (from, until): (f64, f64),
) -> Result<Vec<Delivered>, String> {
    let period = |c: &Converter| 1.0 / c.buck.stage.switching_hz;
    let fastest = converters.iter().map(period).fold(f64::INFINITY, f64::min);
    let long = until - from;
    if !(fastest.is_finite() && long > 0.0 && long.is_finite()) {
        return Ok(Vec::new());
    }
    let dt = (fastest / STEPS).max(long / MOST);
    let n = (long / dt).ceil() as usize;
    let grid: Vec<f64> = (0..=n).map(|k| from + dt * k as f64).collect();
    let mut march = Vec::new();
    for (i, c) in converters.iter().enumerate() {
        let entries = (between.port[i].as_slice(), between.sense[i].as_slice());
        march.push(Marching {
            buck: &c.buck,
            port: edged.at(&c.port, &grid)?,
            sense: edged.at(&c.sense, &grid)?,
            state: State::new((linear, c), entries, dt)?,
            given: Vec::new(),
            beyond: Vec::new(),
        });
    }
    let longest = LONGEST * n as f64;
    let mut k = 0;
    while k <= n || (march.iter().any(Marching::behind) && (k as f64) < longest) {
        for m in &mut march {
            m.step((k, from + dt * k as f64), dt);
        }
        let moved: Vec<(f64, f64)> = march.iter_mut().map(|m| m.state.moved()).collect();
        for m in &mut march {
            m.state.answer(&moved);
        }
        k += 1;
    }
    Ok(march.into_iter().map(Marching::done).collect())
}

/// One converter with the drops the loads alone cause at its port and where
/// it senses, and its currents so far.
struct Marching<'a> {
    buck: &'a Buck,
    port: Vec<f64>,
    sense: Vec<f64>,
    state: State,
    given: Vec<(f64, f64)>,
    beyond: Vec<(f64, f64)>,
}

impl Marching<'_> {
    /// Whether the inductor's current is not yet where the loop has it.
    fn behind(&self) -> bool {
        let (given, asked) = (self.state.given, self.state.asked);
        (given - asked).abs() > THIN * given.abs().max(asked.abs())
    }

    /// Step `k`, at time `t`.
    fn step(&mut self, (k, t): (usize, f64), dt: f64) {
        let s = &mut self.state;
        self.given.push((t, s.given));
        self.beyond.push((t, s.given - s.asked));
        // past its own length the response has settled
        let now = k.min(self.port.len() - 1);
        s.step(self.buck, (self.port[now], self.sense[now]), dt);
    }

    fn done(self) -> Delivered {
        let limited_s = self.state.limited;
        Delivered {
            current: thinned(&self.given),
            beyond: (limited_s > 0.0).then(|| thinned(&self.beyond)),
            limited_s,
        }
    }
}

/// `points` without those a straight line between their neighbours replaces.
fn thinned(points: &[(f64, f64)]) -> Pwl {
    let ends = points.iter().map(|p| p.1);
    let range = ends.clone().fold(f64::NEG_INFINITY, f64::max) - ends.fold(f64::INFINITY, f64::min);
    let let_off = THIN * range;
    let mut out: Vec<(f64, f64)> = points.first().copied().into_iter().collect();
    let mut from = 0;
    // the slopes from the last kept point that pass every point since
    let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
    for (k, p) in points.iter().enumerate().skip(1) {
        let a = points[from];
        let (run, up) = (p.0 - a.0, p.1 - a.1);
        let slope = up / run;
        if slope < low || slope > high {
            from = k - 1;
            out.push(points[from]);
            let a = points[from];
            let run = p.0 - a.0;
            low = (p.1 - a.1 - let_off) / run;
            high = (p.1 - a.1 + let_off) / run;
        } else {
            low = low.max((up - let_off) / run);
            high = high.min((up + let_off) / run);
        }
    }
    if points.len() > 1 {
        out.extend(points.last());
    }
    Pwl(out)
}
