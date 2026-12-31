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

/// Fraction of a capacitor's own ripple-current variance allowed above the
/// rational-fit upper frequency (summed by `sum` at the upper band edge).
const FIT_BAND_TAIL: f64 = 1e-4;
/// Minimum harmonics kept inside the fitted band.
const MIN_FIT_HARMONICS: u32 = 20;
/// Maximum harmonics fitted into the rational model (higher harmonics carry
/// negligible switching energy and sit in dense high-frequency cavity modes).
const MAX_FIT_HARMONICS: u32 = 500;
/// Minimum samples kept when trimming a transfer to the harmonic bandwidth.
const MIN_FIT_SAMPLES: usize = 32;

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

/// Sampled `|H(f)|^2` at `f` by nearest-neighbour lookup in sorted `transfer`.
fn sample_mag_sq(transfer: &Samples, f: f64) -> f64 {
    let i = transfer.partition_point(|&(fx, _)| fx < f);
    let idx = if i == 0 {
        0
    } else if i >= transfer.len() {
        transfer.len() - 1
    } else if f - transfer[i - 1].0 <= transfer[i].0 - f {
        i - 1
    } else {
        i
    };
    transfer[idx].1.norm_sqr()
}

/// Upper frequency needed to cover all but [`FIT_BAND_TAIL`] of this
/// capacitor's own ripple-current variance (capped at [`MAX_FIT_HARMONICS`]
/// harmonics of `current`).
fn harmonic_band_hz(transfer: &Samples, current: &PeriodicCurrent, period: f64) -> f64 {
    let total = current.variance(period);
    if total <= 0.0 || transfer.is_empty() {
        return f64::from(MIN_FIT_HARMONICS) / period;
    }
    let mut rest = total;
    let mut cap_sq = 0.0f64;
    let mut top = MIN_FIT_HARMONICS;
    for n in 1..=MAX_FIT_HARMONICS {
        let f = f64::from(n) / period;
        let power = 2.0 * current.c(n, period).norm_sqr();
        rest = (rest - power).max(0.0);
        let h2 = sample_mag_sq(transfer, f);
        cap_sq += power * h2;
        top = n;
        if n >= MIN_FIT_HARMONICS
            && (rest <= 1e-14 * total || (cap_sq > 0.0 && rest * h2 <= FIT_BAND_TAIL * cap_sq))
        {
            break;
        }
    }
    f64::from(top) / period
}

/// Samples of `transfer` up to `band_hz`, keeping at least `MIN_FIT_SAMPLES`
/// (and one sample past `band_hz` so the upper harmonic stays inside the band).
fn trim_to_band(transfer: &Samples, band_hz: f64) -> Samples {
    let cut = transfer.partition_point(|&(f, _)| f <= band_hz);
    let keep = (cut + 1).max(MIN_FIT_SAMPLES).min(transfer.len());
    transfer[..keep].to_vec()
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
        let band_hz = harmonic_band_hz(&c.transfer, current, period);
        let samples = trim_to_band(&c.transfer, band_hz);
        let (model, fit) = Model::fit(
            std::slice::from_ref(&id),
            std::slice::from_ref(&samples),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ripple_trims_transfer_to_switching_harmonic_bandwidth() {
        // 500 kHz square wave (period = 2 us) with smooth RLC transfer below
        // 200 MHz and dense unresolved oscillations above 1 GHz.
        let current = PeriodicCurrent {
            points: vec![(0.0, 1.0), (1.0e-6, 1.0), (1.0e-6, 0.0), (2.0e-6, 0.0)],
        };
        let period = 2.0e-6;
        let transfer: Samples = (0..160)
            .map(|k| {
                let f = 1e3 * (2e6_f64).powf(k as f64 / 159.0);
                let s = Complex64::new(0.0, TAU * f);
                let mut h = (s * 1e-6) / (Complex64::new(1.0, 0.0) + s * 1e-6 + s * s * 1e-14);
                if f > 800e6 {
                    // Unresolved high-GHz cavity modes far above switching band.
                    h += Complex64::new(
                        0.05 * (k as f64 * 1.7).sin(),
                        0.05 * (k as f64 * 2.3).cos(),
                    );
                }
                (f, h)
            })
            .collect();
        let band = harmonic_band_hz(&transfer, &current, period);
        assert!(band <= 300e6, "band={band:e}");
        assert!(band >= 20e6, "band={band:e}");
        let cap = Capacitor {
            name: "C1".into(),
            transfer,
        };
        let opt = FitOptions {
            tolerance: 1e-2,
            max_order: 24,
            dc_tolerance: 1e-6,
        };
        let res = ripple(&[cap], &current, |_, _| 5e-3, &opt).expect("ripple fits within band");
        assert!(res[0].rms_a > 0.0);
    }
}
