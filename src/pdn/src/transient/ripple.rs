//! Current and heat in each capacitor under a periodic load current.
//!
//! `H_c(f)` is capacitor `c`'s branch current per ampere drawn by the load.
//! A capacitor carries no direct current, so `H_c(0) = 0` is imposed.
//!
//! A piecewise-linear current of period `T` has the exact Fourier
//! coefficients `c_n = (1/T) ∫ i e^{-jnωt} dt` in closed form. With
//! `I_n = 2 |c_n H_c(n/T)|` the RMS current is `√(Σ I_n²/2)` and the heat
//! `Σ I_n² ESR(n/T) / 2`.
//!
//! The mean square of the load current is known exactly, so what the
//! harmonics not summed still hold is known too. Harmonics above the
//! sampled band use `|H|` and the ESR at its upper edge.

use crate::transient::model::{EntryId, EntryKind, FitOptions, FitReport, Model};
use crate::transient::modes::phi;
use crate::transient::response::check_points;
use sim_numerics::Complex64;
use sim_numerics::vfit::Samples;
use std::f64::consts::TAU;

/// Harmonics are summed until the rest is below this part of the sum.
const TAIL: f64 = 1e-6;

/// Safety factor on the largest sampled `|H|` when bounding the rest: a
/// peak between two samples can be higher than both.
const PEAK_MARGIN: f64 = 4.0;

/// Most harmonics to sum. The period of a load and a 2 GHz band need fewer.
const MAX_HARMONICS: u32 = 20_000_000;

/// One period of a load current: points `(t, i)` from `t = 0` to `period`,
/// joined by lines. Equal times, or different ends, make jumps.
#[derive(Clone, Debug, PartialEq)]
pub struct PeriodicCurrent {
    pub points: Vec<(f64, f64)>,
}

/// A capacitor and its sampled current transfer.
#[derive(Clone, Debug)]
pub struct Capacitor {
    pub name: String,
    /// `(hertz, branch current per ampere of load)`.
    pub transfer: Samples,
}

/// What one capacitor carries.
#[derive(Clone, Debug, serde::Serialize)]
pub struct CapacitorRipple {
    pub name: String,
    pub rms_a: f64,
    pub dissipation_w: f64,
    /// Harmonics summed.
    pub harmonics: u32,
    /// Part of `rms_a²` from harmonics below the first sample.
    pub below_band: f64,
    /// Part of `rms_a²` from harmonics above the last sample, where the
    /// transfer is assumed to stay at its last value.
    pub above_band: f64,
    pub fit: FitReport,
}

impl PeriodicCurrent {
    fn check(&self) -> Result<f64, String> {
        check_points(&self.points)?;
        let period = self.points[self.points.len() - 1].0;
        if self.points[0].0 != 0.0 || period <= 0.0 {
            return Err("a periodic current runs from t = 0 to its period".into());
        }
        Ok(period)
    }

    /// `c_n` for `n ≥ 0`; `c_0` is the mean.
    ///
    /// # Errors
    /// Points that are not one period starting at 0.
    pub fn coefficient(&self, n: u32) -> Result<Complex64, String> {
        Ok(self.c(n, self.check()?))
    }

    fn c(&self, n: u32, period: f64) -> Complex64 {
        let s = Complex64::new(0.0, -TAU * f64::from(n) / period);
        self.points
            .windows(2)
            .map(|w| {
                let len = w[1].0 - w[0].0;
                let f = phi(s * len);
                (s * w[0].0).exp() * len * (w[0].1 * f.v + w[1].1 * (f.u - f.v))
            })
            .sum::<Complex64>()
            / period
    }

    /// Mean of `(i - mean)²`, exactly.
    fn variance(&self, period: f64) -> f64 {
        let mean = self.c(0, period).re;
        self.points
            .windows(2)
            .map(|w| {
                let (a, b) = (w[0].1 - mean, w[1].1 - mean);
                (w[1].0 - w[0].0) * (a * a + a * b + b * b) / 3.0
            })
            .sum::<f64>()
            / period
    }
}

/// The ripple current of every capacitor for one load's periodic current.
/// `esr(c, f)` is the series resistance of capacitor `c` (its index) at `f`
/// hertz.
///
/// # Errors
/// A bad current, a transfer that cannot be fitted, or an ESR that is
/// negative or not finite, naming the capacitor.
pub fn ripple(
    capacitors: &[Capacitor],
    current: &PeriodicCurrent,
    esr: impl Fn(usize, f64) -> f64,
    opt: &FitOptions,
) -> Result<Vec<CapacitorRipple>, String> {
    let period = current.check()?;
    let mut out = Vec::with_capacity(capacitors.len());
    for (k, c) in capacitors.iter().enumerate() {
        let id = EntryId {
            name: c.name.clone(),
            kind: EntryKind::Transfer,
        };
        let (model, fit) = Model::fit(
            std::slice::from_ref(&id),
            std::slice::from_ref(&c.transfer),
            &[Some(0.0)],
            opt,
        )?;
        let peak = c.transfer.iter().map(|s| s.1.norm()).fold(0.0, f64::max);
        let sum = sum(&model, current, period, PEAK_MARGIN * peak, |f| {
            let r = esr(k, f);
            if r.is_finite() && r >= 0.0 {
                Ok(r)
            } else {
                Err(format!("the ESR at {f:.3e} Hz is {r} ohm"))
            }
        })
        .map_err(|e| format!("capacitor '{}': {e}", c.name))?;
        let part = |x: f64| {
            if sum.square > 0.0 {
                x / sum.square
            } else {
                0.0
            }
        };
        out.push(CapacitorRipple {
            name: c.name.clone(),
            rms_a: sum.square.sqrt(),
            dissipation_w: sum.heat,
            harmonics: sum.count,
            below_band: part(sum.below),
            above_band: part(sum.above),
            fit,
        });
    }
    Ok(out)
}

#[derive(Default)]
struct Sum {
    square: f64,
    heat: f64,
    below: f64,
    above: f64,
    count: u32,
}

fn sum(
    model: &Model,
    current: &PeriodicCurrent,
    period: f64,
    h_max: f64,
    esr: impl Fn(f64) -> Result<f64, String>,
) -> Result<Sum, String> {
    let r = model.entry(0)?;
    let (lo, hi) = model.band_hz;
    let total = current.variance(period);
    let mut rest = total;
    let mut out = Sum::default();
    // rounding of `rest` after subtracting many harmonics
    let nothing = 1e-14 * total;
    for n in 1..=MAX_HARMONICS {
        let f = f64::from(n) / period;
        if rest <= nothing || rest * h_max * h_max <= TAIL * out.square {
            return Ok(out);
        }
        if f > hi {
            let square = rest * r.at(TAU * hi).norm_sqr();
            out.above = square;
            out.square += square;
            out.heat += square * esr(hi)?;
            return Ok(out);
        }
        let power = 2.0 * current.c(n, period).norm_sqr();
        rest -= power;
        let square = power * r.at(TAU * f).norm_sqr();
        if f < lo {
            out.below += square;
        }
        out.square += square;
        out.heat += square * esr(f)?;
        out.count = n;
    }
    Err(format!(
        "the period {period} s needs more than {MAX_HARMONICS} harmonics"
    ))
}
