//! The worst drop any allowed load current can cause.
//!
//! With the impulse response `h(t) = Σ r e^{pt} + d δ + e δ'`, the drop at
//! time `T` is `v = ∫ h(τ) i(T - τ) dτ + d i(T) + e i'(T)`.
//!
//! The worst current is `i_max` where `h > 0` and `i_min` where `h < 0`: a
//! pattern of jumps. `h` is integrated in closed form between its zeros. How
//! fast the loads' edges are is in the model
//! ([`Model::behind_edges`]), so its `h` starts at zero and has no `e`.

use crate::transient::model::Model;
use crate::transient::modes::{self, Mode, Ramp};
use crate::transient::response::Pwl;
use std::f64::consts::{PI, TAU};

/// Limits of one load's current.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoadBounds {
    /// Model entry: this load's transfer to the victim.
    pub entry: usize,
    pub i_min: f64,
    pub i_max: f64,
}

/// One load's part of the worst case.
#[derive(Clone, Debug, serde::Serialize)]
pub struct LoadWorst {
    pub name: String,
    /// Largest drop this load can cause.
    pub droop_v: f64,
    /// Smallest drop this load can cause, with the sign turned: how far it
    /// can lift the rail above nominal (negative if it never does).
    pub rise_v: f64,
    /// The current that causes [`Self::droop_v`] at its last point.
    pub droop_current: Pwl,
    /// The current that causes [`Self::rise_v`] at its last point.
    pub rise_current: Pwl,
}

/// One pole or pole pair's part in the droop. **Approximate**: modes
/// overlap and partly cancel, so parts are a guide to the cause, not
/// separate voltages.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Contribution {
    /// Ringing frequency of a pair, corner frequency of a real pole.
    pub frequency_hz: f64,
    /// `|p| / (2 |Re p|)`; `None` for a real pole.
    pub q: Option<f64>,
    /// `∫ |h_pair| dt`, summed over the loads.
    pub abs_integral_ohm: f64,
    /// This mode's voltage at the worst instant, about the middle current.
    /// It includes what the loads' edges take away from fast modes.
    pub part_v: f64,
    /// `|part_v|` over the sum of all modes' `|part_v|`.
    pub share: f64,
}

/// The worst case of all loads together.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Worst {
    /// Largest drop below nominal, all loads at their worst together.
    pub droop_v: f64,
    /// Largest lift above nominal (negative if the rail never gets there).
    pub rise_v: f64,
    /// Most that the unsearched rest of `h` can add.
    pub tail_v: f64,
    pub loads: Vec<LoadWorst>,
    /// Largest share first.
    pub contributions: Vec<Contribution>,
}

/// `h` of one entry without its `d` and `e` parts.
struct Impulse {
    modes: Vec<Mode>,
}

/// Where `h` changes sign and its integrals above and below zero.
struct Lobes {
    zeros: Vec<f64>,
    /// `h > 0` just after 0.
    first_positive: bool,
    positive: f64,
    negative: f64,
    /// Bound on `∫ |h|` after the searched time.
    tail: f64,
}

/// Largest drop, its current by age `τ` (newest first).
struct Best {
    volts: f64,
    by_age: Vec<(f64, f64)>,
}

struct Solved {
    h: Impulse,
    droop: Best,
    lift: Best,
    tail: f64,
}

impl Impulse {
    fn at(&self, t: f64) -> f64 {
        self.modes
            .iter()
            .map(|m| m.weight * (m.r * (m.p * t).exp()).re)
            .sum()
    }

    /// `∫_t^∞ h`.
    fn rest(&self, t: f64) -> f64 {
        self.modes
            .iter()
            .map(|m| -m.weight * (m.r / m.p * (m.p * t).exp()).re)
            .sum()
    }

    /// Bound on each mode's `∫_0^∞ |h|`.
    fn sizes(&self) -> Vec<f64> {
        self.modes
            .iter()
            .map(|m| m.weight * m.r.norm() / -m.p.re)
            .collect()
    }

    /// `(|p|, life)` of each mode for a floor on its remaining integral.
    fn lives(&self, floor: f64) -> Vec<(f64, f64)> {
        self.sizes()
            .iter()
            .zip(&self.modes)
            .map(|(&a, m)| (m.p.norm(), modes::life(a, m.p, floor)))
            .collect()
    }

    fn tail(&self, t: f64) -> f64 {
        self.sizes()
            .iter()
            .zip(&self.modes)
            .map(|(a, m)| a * (m.p.re * t).exp())
            .sum()
    }

    fn lobes(&self, floor: f64) -> Result<Lobes, String> {
        let lives = self.lives(floor);
        let end = lives.iter().map(|l| l.1).fold(0.0, f64::max);
        let grid = modes::grid(&modes::spans(lives, end), modes::SCAN_PER_PERIOD)?;
        let zeros = modes::crossings(|t| self.at(t), &grid);
        let probe = zeros.first().map_or(end, |z| *z) * 0.5;
        let first_positive = self.at(probe) >= 0.0;
        let (mut positive, mut negative) = (0.0, 0.0);
        let mut rest = self.rest(0.0);
        let ends = zeros.iter().map(|&z| self.rest(z)).chain([0.0]);
        for next in ends {
            let part = rest - next;
            if part > 0.0 {
                positive += part;
            } else {
                negative += part;
            }
            rest = next;
        }
        Ok(Lobes {
            zeros,
            first_positive,
            positive,
            negative,
            tail: self.tail(end),
        })
    }

    /// [`Self::lobes`] with the tail below `decay` of `∫|h|`.
    fn searched(&self, decay: f64) -> Result<Lobes, String> {
        let n = self.modes.len().max(1) as f64;
        let mut floor = decay / n * self.sizes().iter().copied().fold(0.0, f64::max);
        // modes that cancel make the whole smaller than the largest one, so
        // the floor may have to go down a few times
        for _ in 0..50 {
            let l = self.lobes(floor)?;
            let total = l.positive - l.negative;
            if l.tail <= decay * total || total == 0.0 {
                return Ok(l);
            }
            floor *= 0.5 * decay * total / l.tail;
        }
        Err("the modes cancel too completely to bound the impulse response".into())
    }
}

impl Lobes {
    /// Largest `∫ h i` for `lo ≤ i ≤ hi`, with `d` at the last instant.
    fn best(&self, d: f64, lo: f64, hi: f64) -> Best {
        let pick = |up: bool| if up { hi } else { lo };
        let mut up = self.first_positive;
        let mut by_age = Vec::new();
        if d != 0.0 && (d > 0.0) != up {
            by_age.push((0.0, pick(!up)));
        }
        by_age.push((0.0, pick(up)));
        for &z in &self.zeros {
            by_age.push((z, pick(up)));
            up = !up;
            by_age.push((z, pick(up)));
        }
        let volts = hi * (self.positive + d.max(0.0)) + lo * (self.negative + d.min(0.0));
        Best { volts, by_age }
    }
}

fn solve_load(model: &Model, load: &LoadBounds, memory_decay: f64) -> Result<Solved, String> {
    let r = model.entry(load.entry)?;
    let named = |e| format!("entry '{}': {e}", model.names[load.entry]);
    if !model.inductance_negligible(load.entry)? {
        return Err(named(format!(
            "{:.3e} H in series: jumps of the current have no worst drop, so give this load a \
             slew limit",
            r.e
        )));
    }
    let h = Impulse {
        modes: modes::modes(r).map_err(named)?,
    };
    let (lo, hi) = (load.i_min, load.i_max);
    let lobes = h.searched(memory_decay).map_err(named)?;
    // the smallest drop swaps the two limits
    let mut lift = lobes.best(r.d, hi, lo);
    lift.volts = -lift.volts;
    Ok(Solved {
        droop: lobes.best(r.d, lo, hi),
        lift,
        tail: lobes.tail * (hi - lo),
        h,
    })
}

/// Turns ages into times that end at `end`; oldest first.
fn waveform(best: &Best, end: f64) -> Pwl {
    let mut points: Vec<(f64, f64)> = Vec::with_capacity(best.by_age.len());
    for &(age, i) in best.by_age.iter().rev() {
        points.push((end - age, i));
    }
    // a constant stretch needs only its two ends
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(points.len());
    for (k, &p) in points.iter().enumerate() {
        let inside =
            k > 0 && k + 1 < points.len() && points[k - 1].1 == p.1 && points[k + 1].1 == p.1;
        if !inside {
            out.push(p);
        }
    }
    Pwl(out)
}

/// `∫_0^∞ |h|` of one mode in closed form. A pair is
/// `A e^{at} cos(bt + φ)`: the lobe before the first zero, then half
/// periods that shrink by `e^{aπ/b}`.
fn abs_integral(m: &Mode) -> f64 {
    let a = -m.p.re;
    if m.p.im == 0.0 {
        return m.r.norm() / a;
    }
    let b = m.p.im;
    let rest = |t: f64| -m.weight * (m.r / m.p * (m.p * t).exp()).re;
    let first = (PI / 2.0 - m.r.arg()).rem_euclid(PI) / b;
    let lobe = (rest(first) - rest(first + PI / b)).abs();
    (rest(0.0) - rest(first)).abs() + lobe / -(-a * PI / b).exp_m1()
}

/// Each mode's voltage at the end of `current`, about the current `mid`.
fn mode_volts(h: &Impulse, current: &Pwl, mid: f64) -> Vec<f64> {
    let p = &current.0;
    let mut x = modes::steady(&h.modes, p[0].1 - mid);
    for w in p.windows(2) {
        let dt = w[1].0 - w[0].0;
        if dt > 0.0 {
            let ramp = Ramp {
                i0: w[0].1 - mid,
                s: (w[1].1 - w[0].1) / dt,
            };
            x = modes::state_at(&x, &h.modes, ramp, dt);
        }
    }
    x.iter()
        .zip(&h.modes)
        .map(|(x, m)| m.weight * x.re)
        .collect()
}

fn check(model: &Model, loads: &[LoadBounds], memory_decay: f64) -> Result<(), String> {
    if loads.is_empty() {
        return Err("worst case needs at least one load".into());
    }
    if !(memory_decay > 0.0 && memory_decay < 1.0) {
        return Err(format!(
            "memory_decay must be between 0 and 1, got {memory_decay}"
        ));
    }
    loads.iter().try_for_each(|l| check_load(model, l))
}

fn check_load(model: &Model, l: &LoadBounds) -> Result<(), String> {
    model.entry(l.entry)?;
    let name = &model.names[l.entry];
    if !(l.i_min.is_finite() && l.i_max.is_finite() && l.i_min <= l.i_max) {
        return Err(format!(
            "load '{name}': current bounds {} to {} A are not a range",
            l.i_min, l.i_max
        ));
    }
    Ok(())
}

impl Model {
    /// The worst drop and lift at one victim. `loads` are the victim's own
    /// load and every other load that acts on it; they are independent, so
    /// the worst case is the sum of each one's. `h` is searched until its
    /// rest is below the part `memory_decay` of `∫|h|`.
    ///
    /// # Errors
    /// Bad bounds, series inductance, or a mode without credible damping.
    pub fn worst(&self, loads: &[LoadBounds], memory_decay: f64) -> Result<Worst, String> {
        check(self, loads, memory_decay)?;
        let mut solved = Vec::with_capacity(loads.len());
        for l in loads {
            solved.push(solve_load(self, l, memory_decay)?);
        }
        let age = |b: &Best| b.by_age.last().map_or(0.0, |p| p.0);
        let end = solved
            .iter()
            .map(|s| age(&s.droop).max(age(&s.lift)))
            .fold(0.0, f64::max);
        let mut modal = vec![(0.0, 0.0); self.poles.len()];
        let mut out = Worst {
            droop_v: 0.0,
            rise_v: 0.0,
            tail_v: 0.0,
            loads: Vec::with_capacity(loads.len()),
            contributions: Vec::new(),
        };
        for (l, s) in loads.iter().zip(&solved) {
            let current = waveform(&s.droop, end);
            let parts = mode_volts(&s.h, &current, 0.5 * (l.i_min + l.i_max));
            for ((sum, m), v) in modal.iter_mut().zip(&s.h.modes).zip(parts) {
                sum.0 += abs_integral(m);
                sum.1 += v;
            }
            out.droop_v += s.droop.volts;
            out.rise_v += s.lift.volts;
            out.tail_v += s.tail;
            out.loads.push(LoadWorst {
                name: self.names[l.entry].clone(),
                droop_v: s.droop.volts,
                rise_v: s.lift.volts,
                droop_current: current,
                rise_current: waveform(&s.lift, end),
            });
        }
        out.contributions =
            contributions(&solved[0].h, &modal[..self.poles.len() - self.edge_poles]);
        Ok(out)
    }
}

fn contributions(h: &Impulse, modal: &[(f64, f64)]) -> Vec<Contribution> {
    let total: f64 = modal.iter().map(|m| m.1.abs()).sum();
    let mut out: Vec<Contribution> = h
        .modes
        .iter()
        .zip(modal)
        .map(|(m, &(abs_integral_ohm, part_v))| {
            let pair = m.p.im != 0.0;
            Contribution {
                frequency_hz: if pair { m.p.im } else { m.p.norm() } / TAU,
                q: pair.then(|| m.p.norm() / (-2.0 * m.p.re)),
                abs_integral_ohm,
                part_v,
                share: if total > 0.0 {
                    part_v.abs() / total
                } else {
                    0.0
                },
            }
        })
        .collect();
    out.sort_by(|a, b| b.share.total_cmp(&a.share));
    out
}
