//! Exact response to a piecewise-linear load current.
//!
//! For each pole `p` with residue `r`, over a step `dt` with the current
//! going linearly from `i0` to `i1`:
//!
//! `x1 = e^{p dt} x0 + r [ i0 a + (i1 - i0) b ]`,
//! `a = (e^{p dt} - 1)/p`, `b = (e^{p dt} - 1 - p dt)/(p² dt)`.
//!
//! The start is the steady state of the first current, `x = -r i0 / p`.
//! The drop is `v(t) = Σ x + d i + e di/dt` and the rail is
//! `V_nominal - v`: a positive load current lowers the rail.
//!
//! The largest and smallest drop come from the zeros of `dv/dt`, searched
//! at the rate of the fastest mode still ringing. They do not depend on the
//! number of output points.

use crate::transient::model::Model;
use crate::transient::modes::{self, Mode, Ramp, Span};
use sim_numerics::Complex64;

/// A mode is left out of the search for extremes when it can move the
/// voltage by less than this part of the largest one.
const EXTREME_FLOOR: f64 = 1e-9;

/// Without an end time the response runs until its transient is below this
/// part of the largest mode.
const SETTLED: f64 = 1e-5;

/// Modes below this part of the drop's range do not make the output finer.
const VISIBLE: f64 = 1e-3;

/// Output points per period of the fastest visible mode, before the cap.
const POINTS_PER_PERIOD: f64 = 40.0;

/// Bandwidth of an edge times its rise time (10 to 90 % of a single pole).
pub(crate) const EDGE_BANDWIDTH: f64 = 0.35;

/// A current step with a linear edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub i0: f64,
    pub i1: f64,
    pub t_start: f64,
    /// Length of the whole edge, 0 to 100 %; 0 is an ideal jump.
    pub rise: f64,
}

/// Current points `(t, i)` joined by lines; two equal times make a jump.
/// The current is constant before the first and after the last point.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Pwl(pub Vec<(f64, f64)>);

impl Pwl {
    /// The current at `t`; at a jump, just after it.
    #[must_use]
    pub fn at(&self, t: f64) -> f64 {
        current(&self.0, t, true)
    }

    /// The same current with nothing after `t`.
    #[must_use]
    pub fn until(mut self, t: f64) -> Self {
        if self.0.last().is_some_and(|p| p.0 > t) {
            let end = self.at(t);
            self.0.retain(|p| p.0 < t);
            self.0.push((t, end));
        }
        self
    }
}

/// The current through `p` just before (`after` false) or just after `t`:
/// constant before the first point and after the last.
fn current(p: &[(f64, f64)], t: f64, after: bool) -> f64 {
    let next = p.partition_point(|q| if after { q.0 <= t } else { q.0 < t });
    match (next.checked_sub(1).map(|k| p[k]), p.get(next)) {
        (Some(a), Some(b)) if b.0 != t => a.1 + (b.1 - a.1) * (t - a.0) / (b.0 - a.0),
        (_, Some(b)) => b.1,
        (Some(a), None) => a.1,
        (None, None) => 0.0,
    }
}

/// A load current.
#[derive(Clone, Debug, PartialEq)]
pub enum Stimulus {
    Step(Step),
    Pwl(Pwl),
}

/// What to compute.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResponseOptions {
    /// Rail voltage without load.
    pub v_nominal: f64,
    /// Most output points. Breakpoints and extremes are always kept.
    pub max_points: usize,
    /// End time; `None` runs until the response has settled.
    pub t_stop: Option<f64>,
}

/// The drop over time and its true extremes.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Response {
    /// Times in order. A time appears twice where the drop jumps: the value
    /// just before, then just after.
    pub times: Vec<f64>,
    /// `v(t)`: how far the rail is below nominal.
    pub drop: Vec<f64>,
    /// `V_nominal - v(t)`.
    pub voltage: Vec<f64>,
    /// The part `e di/dt` of [`Self::drop`].
    pub e_didt: Vec<f64>,
    pub max_drop: f64,
    pub max_drop_time: f64,
    pub min_drop: f64,
    pub min_drop_time: f64,
    pub min_voltage: f64,
    pub max_voltage: f64,
    /// `Z(0) i_last`: the drop the response settles to.
    pub final_drop: f64,
    /// Most the drop can still be away from [`Self::final_drop`] at or after
    /// the end time. If this is large, an extreme may lie after the end.
    pub unsettled: f64,
    /// The grid was coarsened to meet `max_points`.
    pub capped: bool,
    /// Points wanted before the cap.
    pub wanted_points: f64,
    /// An edge of the current is faster than the highest fitted frequency
    /// can show, so the start of the response rests on the extrapolated fit.
    pub faster_than_band: bool,
}

/// A linear segment: start and end time, and per load its current and its
/// modes' state at the start.
struct Segment {
    t0: f64,
    t1: f64,
    loads: Vec<(Ramp, Vec<Complex64>)>,
}

/// One load's transfer to the victim and its current's points.
struct Drive {
    modes: Vec<Mode>,
    d: f64,
    e: f64,
    points: Vec<(f64, f64)>,
}

/// Every load that acts on the victim; their drops add.
struct Parts(Vec<Drive>);

fn largest(v: &[f64]) -> f64 {
    v.iter().copied().fold(0.0, f64::max)
}

/// `(time, drop, e di/dt)`.
type Point = (f64, f64, f64);

impl Drive {
    fn current(&self, t: f64, after: bool) -> f64 {
        current(&self.points, t, after)
    }

    /// `x0` minus the state that follows the ramp without a transient.
    fn transient(&self, (ramp, x0): &(Ramp, Vec<Complex64>)) -> Vec<f64> {
        x0.iter()
            .zip(&self.modes)
            .map(|(x, m)| m.weight * (x + m.r / m.p * (ramp.i0 + ramp.s / m.p)).norm())
            .collect()
    }
}

impl Parts {
    fn modes(&self) -> impl Iterator<Item = &Mode> {
        self.0.iter().flat_map(|d| &d.modes)
    }

    fn drop_at(&self, s: &Segment, t: f64) -> Point {
        let (mut v, mut l) = (0.0, 0.0);
        for (d, (ramp, x0)) in self.0.iter().zip(&s.loads) {
            let x = modes::state_at(x0, &d.modes, *ramp, t);
            v += modes::output(&d.modes, &x) + d.d * (ramp.i0 + ramp.s * t);
            l += d.e * ramp.s;
        }
        (s.t0 + t, v + l, l)
    }

    fn transient(&self, s: &Segment) -> Vec<f64> {
        let each = self.0.iter().zip(&s.loads);
        each.flat_map(|(d, l)| d.transient(l)).collect()
    }

    /// The segment split by the fastest mode still above `floor`.
    fn spans(&self, s: &Segment, floor: f64) -> Vec<Span> {
        let lives = self
            .transient(s)
            .iter()
            .zip(self.modes())
            .map(|(&a, m)| (m.p.norm(), modes::life(a, m.p, floor)))
            .collect();
        modes::spans(lives, s.t1 - s.t0)
    }

    /// Candidates for the extremes: both ends and every zero of `dv/dt`.
    /// `y = dx/dt` starts at `p x0 + r i0` and obeys `y' = p y + r s`.
    fn extremes(&self, s: &Segment) -> Result<Vec<Point>, String> {
        let spans = self.spans(s, EXTREME_FLOOR * largest(&self.transient(s)));
        let grid = modes::grid(&spans, modes::SCAN_PER_PERIOD)?;
        let y0: Vec<Vec<Complex64>> = self
            .0
            .iter()
            .zip(&s.loads)
            .map(|(d, (ramp, x0))| {
                let each = x0.iter().zip(&d.modes);
                each.map(|(x, m)| m.p * x + m.r * ramp.i0).collect()
            })
            .collect();
        let slope = |t: f64| {
            self.0
                .iter()
                .zip(&s.loads)
                .zip(&y0)
                .map(|((d, (ramp, _)), y)| {
                    let push = Ramp { i0: ramp.s, s: 0.0 };
                    modes::output(&d.modes, &modes::state_at(y, &d.modes, push, t)) + d.d * ramp.s
                })
                .sum()
        };
        let mut out = vec![self.drop_at(s, 0.0), self.drop_at(s, s.t1 - s.t0)];
        out.extend(
            modes::crossings(slope, &grid)
                .into_iter()
                .map(|t| self.drop_at(s, t)),
        );
        Ok(out)
    }

    /// Every load's breakpoints together, in order.
    fn times(&self) -> Vec<f64> {
        let mut out: Vec<f64> = self
            .0
            .iter()
            .flat_map(|d| d.points.iter().map(|p| p.0))
            .collect();
        out.sort_by(f64::total_cmp);
        out.dedup();
        out
    }
}

impl Model {
    /// The drop at one victim under several load currents at once: the
    /// entries of `drives` are that victim's own and its transfers from the
    /// other loads. Their exact responses add, so the extremes are those of
    /// the sum.
    ///
    /// # Errors
    /// No drive, a bad stimulus or option, an ideal jump into an entry with
    /// series inductance, or a mode without credible damping.
    pub fn superposed(
        &self,
        drives: &[(usize, Stimulus)],
        options: &ResponseOptions,
    ) -> Result<Response, String> {
        if options.max_points == 0 || !options.v_nominal.is_finite() {
            return Err("response needs max_points above 0 and a finite nominal voltage".into());
        }
        if drives.is_empty() {
            return Err("response needs a load current".into());
        }
        let each = drives.iter().map(|(entry, s)| self.drive(*entry, s));
        let parts = Parts(each.collect::<Result<_, _>>()?);
        let segments = segments(&parts, options.t_stop)?;
        let mut out = solve(&parts, &segments, options)?;
        for ((entry, _), d) in drives.iter().zip(&parts.0) {
            let i_last = d.points.last().map_or(0.0, |p| p.1);
            out.final_drop += self.entry(*entry)?.eval(Complex64::new(0.0, 0.0)).re * i_last;
            out.faster_than_band |= d
                .points
                .windows(2)
                .any(|w| w[0].1 != w[1].1 && (w[1].0 - w[0].0) * self.band_hz.1 < EDGE_BANDWIDTH);
        }
        Ok(out)
    }

    /// The drop under `drives` at each of `times`, which rise.
    ///
    /// # Errors
    /// As [`Self::superposed`].
    pub fn at(&self, drives: &[(usize, Stimulus)], times: &[f64]) -> Result<Vec<f64>, String> {
        if drives.is_empty() {
            return Ok(vec![0.0; times.len()]);
        }
        let each = drives.iter().map(|(entry, s)| self.drive(*entry, s));
        let parts = Parts(each.collect::<Result<_, _>>()?);
        let end = times.last().copied().unwrap_or(0.0);
        let last = parts.times().last().copied().unwrap_or(0.0);
        let segments = segments(&parts, Some(end.max(last)))?;
        let mut now = 0;
        let mut out = Vec::with_capacity(times.len());
        for &t in times {
            while now + 1 < segments.len() && segments[now].t1 <= t {
                now += 1;
            }
            let s = &segments[now];
            out.push(parts.drop_at(s, (t - s.t0).max(0.0)).1);
        }
        Ok(out)
    }

    fn drive(&self, entry: usize, stimulus: &Stimulus) -> Result<Drive, String> {
        let r = self.entry(entry)?;
        let points = points_of(stimulus)?;
        let jumps = points
            .windows(2)
            .any(|w| w[0].0 == w[1].0 && w[0].1 != w[1].1);
        if jumps && !self.inductance_negligible(entry)? {
            return Err(format!(
                "entry '{}' has {:.3e} H in series: an ideal current jump gives an infinite \
                 voltage, so give the step a rise time",
                self.names[entry], r.e
            ));
        }
        Ok(Drive {
            modes: modes::modes(r)?,
            d: r.d,
            e: r.e,
            points,
        })
    }
}

fn points_of(stimulus: &Stimulus) -> Result<Vec<(f64, f64)>, String> {
    let points = match stimulus {
        Stimulus::Step(s) => {
            if s.rise.is_nan() || s.rise < 0.0 {
                return Err(format!("step rise must be 0 or more, got {}", s.rise));
            }
            vec![(s.t_start, s.i0), (s.t_start + s.rise, s.i1)]
        }
        Stimulus::Pwl(p) => p.0.clone(),
    };
    check_points(&points)?;
    Ok(points)
}

/// Checks that a current has points, all finite, in time order.
pub(crate) fn check_points(points: &[(f64, f64)]) -> Result<(), String> {
    if points.is_empty() {
        return Err("the current has no points".into());
    }
    if points.iter().any(|p| !p.0.is_finite() || !p.1.is_finite()) {
        return Err("the current has a point that is not finite".into());
    }
    if points.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("the current's times go backwards".into());
    }
    Ok(())
}

/// The linear pieces with their exact start states, and the constant rest.
fn segments(parts: &Parts, t_stop: Option<f64>) -> Result<Vec<Segment>, String> {
    let times = parts.times();
    let first = times[0];
    let mut out = Vec::with_capacity(times.len());
    let mut x: Vec<Vec<Complex64>> = parts
        .0
        .iter()
        .map(|d| modes::steady(&d.modes, d.current(first, false)))
        .collect();
    for w in times.windows(2) {
        let (t0, t1) = (w[0], w[1]);
        let mut loads = Vec::with_capacity(x.len());
        for (d, x) in parts.0.iter().zip(&mut x) {
            let i0 = d.current(t0, true);
            let ramp = Ramp {
                i0,
                s: (d.current(t1, false) - i0) / (t1 - t0),
            };
            let next = modes::state_at(x, &d.modes, ramp, t1 - t0);
            loads.push((ramp, std::mem::replace(x, next)));
        }
        out.push(Segment { t0, t1, loads });
    }
    let last = times[times.len() - 1];
    let loads: Vec<(Ramp, Vec<Complex64>)> = parts
        .0
        .iter()
        .zip(x)
        .map(|(d, x)| {
            let i0 = d.current(last, true);
            (Ramp { i0, s: 0.0 }, x)
        })
        .collect();
    let mut rest = Segment {
        t0: last,
        t1: last,
        loads,
    };
    rest.t1 = match t_stop {
        Some(t) if t.is_finite() && t >= last => t,
        Some(t) => {
            return Err(format!(
                "end time {t} s is before the current's last point at {last} s"
            ));
        }
        None => last + settle_time(parts, &rest),
    };
    out.push(rest);
    Ok(out)
}

fn settle_time(parts: &Parts, rest: &Segment) -> f64 {
    let amps = parts.transient(rest);
    let floor = SETTLED * largest(&amps);
    amps.iter()
        .zip(parts.modes())
        .map(|(&a, m)| modes::life(a, m.p, floor))
        .fold(0.0, f64::max)
}

fn solve(parts: &Parts, segments: &[Segment], opt: &ResponseOptions) -> Result<Response, String> {
    let t0 = segments[0].t0;
    let mut max = (0, (t0, f64::NEG_INFINITY, 0.0));
    let mut min = (0, (t0, f64::INFINITY, 0.0));
    for (j, s) in segments.iter().enumerate() {
        for p in parts.extremes(s)? {
            if p.1 > max.1.1 {
                max = (j, p);
            }
            if p.1 < min.1.1 {
                min = (j, p);
            }
        }
    }
    if !(max.1.1.is_finite() && min.1.1.is_finite()) {
        return Err("the response is not finite".into());
    }
    // a rail settles over many periods of its fast modes: the points follow
    // the modes still visible, so an edge is drawn as finely as its tail
    let floor = VISIBLE * (max.1.1 - min.1.1);
    let spans: Vec<Vec<Span>> = segments.iter().map(|s| parts.spans(s, floor)).collect();
    let live: f64 = spans.iter().map(|s| modes::periods(s)).sum();
    let wanted = (live * POINTS_PER_PERIOD).ceil().max(1.0);
    // both ends of every segment and the two extremes come first
    let room = opt.max_points.saturating_sub(2 * segments.len() + 2) as f64;
    let density = POINTS_PER_PERIOD * (room / wanted).min(1.0);
    let mut points: Vec<Point> = Vec::new();
    let mut starts = Vec::with_capacity(segments.len());
    for (j, s) in segments.iter().enumerate() {
        starts.push(points.len());
        points.push(parts.drop_at(s, 0.0));
        if density > 0.0 {
            let grid = modes::grid(&spans[j], density)?;
            let inside = grid.iter().filter(|&&t| t > 0.0 && t < s.t1 - s.t0);
            points.extend(inside.map(|&t| parts.drop_at(s, t)));
        }
        points.push(parts.drop_at(s, s.t1 - s.t0));
    }
    starts.push(points.len());
    insert(&mut points, &mut starts, max.0, max.1);
    insert(&mut points, &mut starts, min.0, min.1);
    let (max, min) = (max.1, min.1);
    points.dedup();
    let last = &segments[segments.len() - 1];
    let unsettled = parts
        .transient(last)
        .iter()
        .zip(parts.modes())
        .map(|(a, m)| a * (m.p.re * (last.t1 - last.t0)).exp())
        .sum();
    Ok(Response {
        times: points.iter().map(|p| p.0).collect(),
        drop: points.iter().map(|p| p.1).collect(),
        voltage: points.iter().map(|p| opt.v_nominal - p.1).collect(),
        e_didt: points.iter().map(|p| p.2).collect(),
        max_drop: max.1,
        max_drop_time: max.0,
        min_drop: min.1,
        min_drop_time: min.0,
        min_voltage: opt.v_nominal - max.1,
        max_voltage: opt.v_nominal - min.1,
        final_drop: 0.0,
        unsettled,
        capped: room < wanted,
        wanted_points: wanted,
        faster_than_band: false,
    })
}

/// Puts `p` in time order among segment `seg`'s points.
fn insert(points: &mut Vec<Point>, starts: &mut [usize], seg: usize, p: Point) {
    let own = &points[starts[seg]..starts[seg + 1]];
    if own.contains(&p) {
        return;
    }
    let at = starts[seg] + own.partition_point(|q| q.0 < p.0);
    points.insert(at, p);
    for s in &mut starts[seg + 1..] {
        *s += 1;
    }
}
