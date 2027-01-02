//! Rational models of loaded port impedances on common poles.
//!
//! An entry is `Z_vj(s)`: the voltage at victim `v` per ampere drawn at
//! aggressor `j`. All entries of one board share its poles.
//!
//! Self entries (`v = j`) are made passive over the sampled band. Transfer
//! entries only need stable poles: the load is a prescribed current source,
//! so nothing feeds back through them and they cannot make the response
//! grow. (A transfer entry may well have a negative real part.)
//!
//! **Below the first sample.** The response settles to `Z(0) ΔI`, so `Z(0)`
//! matters as much as any sample. A given DC value is met exactly. Without
//! one the fit is extrapolated, but only if the samples show where it goes:
//! a self entry that is still capacitive at its first sample is refused.
//! [`FitReport::low_frequency`] says for each entry what was assumed.

use sim_numerics::Complex64;
use sim_numerics::vfit::{self, Pole, Rational, Samples};
use std::f64::consts::TAU;

/// Pole relocations per order; clean data settles in fewer.
const RELOCATIONS: usize = 10;

/// Most entries used to find the poles. One network's entries share its
/// poles, and the cost of finding them grows with the square of this.
const POLE_ENTRIES: usize = 3;

/// A passive self entry after enforcement may miss the tolerance by this.
const ENFORCED_SLACK: f64 = 10.0;

/// Below the first sample `|Z|` may exceed the larger of its first sample
/// and its DC value by this factor; more is a resonance no sample shows.
const LOW_FREQUENCY_GROWTH: f64 = 2.0;

/// The fit below the first sample is checked on this many decades.
const LOW_FREQUENCY_DECADES: f64 = 4.0;

/// Where the DC value goes when it helps to find the poles, relative to the
/// first sample: low enough that `Z` there is `Z(0)` for a board.
const DC_HINT: f64 = 1e-4;

/// `|e| ω` at the top of the band below this part of `|Z|` is rounding of
/// the fit, not inductance.
const INDUCTANCE_FLOOR: f64 = 1e-6;

/// A fitted peak counts as unresolved when it adds more than this part of
/// `|Z|` and is narrower than the gap between samples.
const UNRESOLVED_PART: f64 = 0.1;

/// Relative magnitude floor for transfer-entry weighting (−80 dB below the
/// entry's peak): prevents deep transmission zeros and floating-point
/// cancellation nulls from dominating the fit while keeping full relative
/// accuracy over the top 80 dB of dynamic range.
const TRANSFER_WEIGHT_FLOOR: f64 = 1e-4;

/// Whether an entry is a port's own impedance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum EntryKind {
    /// Victim and aggressor are the same port: must be passive.
    SelfPort,
    /// Any other transfer: only needs stable poles.
    Transfer,
}

/// Name and kind of one entry.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct EntryId {
    pub name: String,
    pub kind: EntryKind,
}

/// Limits of [`Model::fit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitOptions {
    /// Largest RMS relative error of every entry.
    pub tolerance: f64,
    /// Largest number of poles (a pair counts as two).
    pub max_order: usize,
    /// Largest relative error of a given DC value.
    pub dc_tolerance: f64,
}

/// Where `Z(0)` comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum DcSource {
    /// Given by the caller and met by the fit.
    Given,
    /// Not known: the fit's own extrapolation from the first samples.
    Extrapolated,
}

/// What the model assumes between DC and the first sample.
#[derive(Clone, Debug, serde::Serialize)]
pub struct LowFrequency {
    pub source: DcSource,
    /// First sampled frequency: nothing is known between 0 and here.
    pub first_sample_hz: f64,
    /// `Z(0)` of the model.
    pub dc_ohm: f64,
    /// The first sample is still capacitive, so a resonance with the
    /// regulator below it is **not** in the model and the slow part of the
    /// droop may be too small.
    pub hidden_resonance: bool,
    /// The assumption in one sentence.
    pub note: String,
}

/// Passivity of a self entry over its band.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct Passivity {
    /// Places in the band where `Re Z < 0`, before enforcement.
    pub violations_before: usize,
    /// Most negative `Re Z` in the band before enforcement.
    pub worst_before_ohm: f64,
    pub violations_after: usize,
    /// The residues were changed to make the entry passive.
    pub enforced: bool,
    /// `Re Z < 0` remains somewhere outside the band, where no sample says
    /// what is right. It does not affect the frequencies in the band.
    pub negative_outside_band: bool,
    /// RMS relative error before enforcement.
    pub rms_before: f64,
}

/// How good the fit is and what it assumed. Lists are per entry.
#[derive(Clone, Debug, serde::Serialize)]
pub struct FitReport {
    /// Number of poles (a pair counts as two).
    pub order: usize,
    /// RMS relative error of the final entry.
    pub rms: Vec<f64>,
    /// Largest relative error at one sample.
    pub worst_sample: Vec<f64>,
    /// Relative error at DC where a value was given.
    pub dc_error: Vec<Option<f64>>,
    /// `None` for transfer entries.
    pub passivity: Vec<Option<Passivity>>,
    pub low_frequency: Vec<LowFrequency>,
    /// Peaks the fit places between two samples and narrower than their
    /// distance. They may be real; sample there to be sure.
    pub unresolved_hz: Vec<f64>,
}

/// Entries on common poles.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Model {
    pub names: Vec<String>,
    pub poles: Vec<Pole>,
    /// One per name, all on [`Self::poles`].
    pub entries: Vec<Rational>,
    /// The last of [`Self::poles`] that are of the loads' edges, not the
    /// board's ([`Self::behind_edges`]).
    pub edge_poles: usize,
    /// The sampled band every entry covers.
    pub band_hz: (f64, f64),
}

/// The inputs of one fit.
struct Job<'a> {
    ids: &'a [EntryId],
    samples: &'a [Samples],
    dc: &'a [Option<f64>],
    opt: &'a FitOptions,
}

/// An order that did not work.
struct Miss {
    error: f64,
    why: String,
    /// The poles fit the samples; only the imposed DC value does not.
    dc_only: bool,
}

impl Model {
    /// Fits `samples` (hertz, ohm) with the lowest even order that meets
    /// the tolerance. `dc` holds `Z(0)` where it is known.
    ///
    /// # Errors
    /// Bad input; a self entry that is capacitive at its first sample and
    /// has no DC value; or no order up to `max_order` that meets the
    /// tolerance, the DC values and passivity, with the best one's reason.
    pub fn fit(
        ids: &[EntryId],
        samples: &[Samples],
        dc: &[Option<f64>],
        opt: &FitOptions,
    ) -> Result<(Self, FitReport), String> {
        Self::fit_from(ids, samples, dc, opt, 2)
    }

    /// Like [`Self::fit`], trying even orders from `start_order` up to
    /// `max_order`.
    ///
    /// # Errors
    /// Same as [`Self::fit`].
    pub fn fit_from(
        ids: &[EntryId],
        samples: &[Samples],
        dc: &[Option<f64>],
        opt: &FitOptions,
        start_order: usize,
    ) -> Result<(Self, FitReport), String> {
        let job = Job {
            ids,
            samples,
            dc,
            opt,
        };
        job.check()?;
        let shortest = samples.iter().map(Vec::len).min().unwrap_or(0);
        // finding the poles must have at least two equations per unknown
        let max_order = opt.max_order.min((shortest / 2).saturating_sub(1));
        let mut use_for_poles = job.pole_entries();
        let mut best: Option<Miss> = None;
        let start = (start_order / 2 * 2).clamp(2, max_order.max(2));
        for n in (start..=max_order).step_by(2) {
            match job.attempt(n, &mut use_for_poles) {
                Ok(done) => return Ok(done),
                Err(miss) => {
                    if best.as_ref().is_none_or(|b| miss.error < b.error) {
                        best = Some(miss);
                    }
                }
            }
        }
        Err(best.map_or_else(
            || format!("{shortest} samples are too few to fit, or max_order is below 2"),
            |b| {
                format!(
                    "no fit up to order {max_order} is good enough; the best has {}",
                    b.why
                )
            },
        ))
    }

    /// The model for currents without content above its band: a pole up
    /// there keeps what it adds below, to first order in `s` (a resistance
    /// and an inductance), and no longer rings. No sample shows where such
    /// a pole is or how long it rings; the fit only needs its slope.
    #[must_use]
    pub fn without_ringing_above_band(mut self) -> Self {
        let top = TAU * self.band_hz.1;
        let above = |p: &Pole| match *p {
            Pole::Real(a) => -a > top,
            Pole::Pair(a, b) => a.hypot(b) > top,
        };
        for entry in &mut self.entries {
            let mut c = entry.c.iter().copied();
            let mut kept = Vec::with_capacity(entry.c.len());
            for pole in &self.poles {
                let (p, r, own) = match *pole {
                    Pole::Real(a) => (Complex64::new(a, 0.0), c.next(), None),
                    Pole::Pair(a, b) => (Complex64::new(a, b), c.next(), c.next()),
                };
                if !above(pole) {
                    kept.extend(r.into_iter().chain(own));
                    continue;
                }
                let weight = if own.is_some() { 2.0 } else { 1.0 };
                let r = Complex64::new(r.unwrap_or(0.0), own.unwrap_or(0.0));
                entry.d -= weight * (r / p).re;
                entry.e -= weight * (r / (p * p)).re;
            }
            entry.c = kept;
        }
        self.poles.retain(|p| !above(p));
        for entry in &mut self.entries {
            entry.poles.clone_from(&self.poles);
        }
        self
    }

    /// The rational of entry `i`.
    ///
    /// # Errors
    /// No such entry.
    pub fn entry(&self, i: usize) -> Result<&Rational, String> {
        self.entries
            .get(i)
            .ok_or_else(|| format!("the model has no entry {i}"))
    }

    /// Whether the series inductance `e` of entry `i` is only rounding.
    ///
    /// # Errors
    /// No such entry.
    pub fn inductance_negligible(&self, i: usize) -> Result<bool, String> {
        let r = self.entry(i)?;
        let w = TAU * self.band_hz.1;
        Ok(r.e.abs() * w <= INDUCTANCE_FLOOR * r.at(w).norm())
    }
}

/// Lowest and highest sampled angular frequency.
fn band(s: &Samples) -> (f64, f64) {
    (
        TAU * s.first().map_or(0.0, |p| p.0),
        TAU * s.last().map_or(0.0, |p| p.0),
    )
}

/// More than 45° capacitive.
fn capacitive(z: Complex64) -> bool {
    z.im < -z.re.abs()
}

impl Job<'_> {
    fn check(&self) -> Result<(), String> {
        let n = self.ids.len();
        if n == 0 || self.samples.len() != n || self.dc.len() != n {
            return Err("the fit needs one sample list and one DC value per named entry".into());
        }
        let o = self.opt;
        if !(o.tolerance > 0.0 && o.tolerance < 1.0 && o.dc_tolerance > 0.0) {
            return Err("fit tolerances must be above 0, and the RMS one below 1".into());
        }
        for ((id, s), dc) in self.ids.iter().zip(self.samples).zip(self.dc) {
            check_entry(id, s, *dc).map_err(|e| format!("entry '{}': {e}", id.name))?;
        }
        Ok(())
    }

    /// Entries to start finding poles with: self entries first, since every
    /// resonance a port can feel is in its own impedance.
    fn pole_entries(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.ids.len()).collect();
        order.sort_by_key(|&i| self.ids[i].kind == EntryKind::Transfer);
        order.truncate(POLE_ENTRIES);
        order
    }

    /// Fits order `n`. When only entries left out of the pole search miss
    /// the tolerance, the worst of them replaces the oldest one in it for
    /// the next order.
    fn attempt(
        &self,
        n: usize,
        use_for_poles: &mut Vec<usize>,
    ) -> Result<(Model, FitReport), Miss> {
        match self.on_poles(n, use_for_poles, false) {
            // place the poles again with the DC values among the data
            Err(miss) if miss.dc_only => match self.on_poles(n, use_for_poles, true) {
                Err(second) if second.error >= miss.error => Err(miss),
                other => other,
            },
            other => other,
        }
    }

    /// The samples that place the poles, with the DC values as one more low
    /// sample each when `hint` is set.
    fn pole_data(&self, entries: &[usize], hint: bool) -> Vec<Samples> {
        entries
            .iter()
            .map(|&i| {
                let mut s = self.samples[i].clone();
                if let (true, Some(dc)) = (hint, self.dc[i])
                    && dc != 0.0
                {
                    s.insert(0, (s[0].0 * DC_HINT, Complex64::new(dc, 0.0)));
                }
                s
            })
            .collect()
    }

    /// Weighting floor for entry `i`: zero (pure relative) for self ports,
    /// `TRANSFER_WEIGHT_FLOOR * peak` for transfers with deep nulls.
    fn floor(&self, i: usize) -> f64 {
        if self.ids[i].kind == EntryKind::SelfPort {
            return 1e-30;
        }
        let peak = self.samples[i]
            .iter()
            .map(|s| s.1.norm())
            .fold(0.0f64, f64::max);
        (peak * TRANSFER_WEIGHT_FLOOR).max(1e-30)
    }

    /// Finds `n` poles, then every entry's residues, and judges the result.
    /// `hint` adds the DC values to the data that place the poles.
    fn on_poles(
        &self,
        n: usize,
        use_for_poles: &mut Vec<usize>,
        hint: bool,
    ) -> Result<(Model, FitReport), Miss> {
        let failed = |why: String| Miss {
            error: f64::INFINITY,
            why,
            dc_only: false,
        };
        let data = self.pole_data(use_for_poles, hint);
        let pole_floors: Vec<f64> = use_for_poles.iter().map(|&i| self.floor(i)).collect();
        let poles = vfit::fit_common_floored(&data, &pole_floors, n, RELOCATIONS)
            .map_err(failed)?
            .models
            .swap_remove(0)
            .poles;
        let mut entries = Vec::with_capacity(self.ids.len());
        for (i, (s, dc)) in self.samples.iter().zip(self.dc).enumerate() {
            entries.push(
                vfit::residues_with_dc_floored(&poles, s, *dc, self.floor(i)).map_err(failed)?,
            );
        }
        let rms: Vec<f64> = entries
            .iter()
            .zip(self.samples)
            .enumerate()
            .map(|(i, (r, s))| vfit::rms_floored(r, s, self.floor(i)))
            .collect();
        let (worst, error) =
            rms.iter().enumerate().fold(
                (0, 0.0),
                |b, (i, &e)| if e > b.1 || e.is_nan() { (i, e) } else { b },
            );
        if error.is_nan() || error > self.opt.tolerance {
            if !use_for_poles.contains(&worst) {
                if use_for_poles.len() >= POLE_ENTRIES {
                    use_for_poles.remove(0);
                }
                use_for_poles.push(worst);
            }
            let wfloor = self.floor(worst);
            let free = vfit::residues_with_dc_floored(&poles, &self.samples[worst], None, wfloor);
            let fits = |r: Rational| {
                vfit::rms_floored(&r, &self.samples[worst], wfloor) <= self.opt.tolerance
            };
            return Err(Miss {
                dc_only: self.dc[worst].is_some() && free.is_ok_and(fits),
                error: if error.is_nan() { f64::INFINITY } else { error },
                why: format!(
                    "an RMS relative error of {error:.2e} on entry '{}' (tolerance {:.2e})",
                    self.ids[worst].name, self.opt.tolerance
                ),
            });
        }
        self.judge(entries, poles, &rms).map_err(|why| Miss {
            error,
            why,
            dc_only: false,
        })
    }

    /// Passivity, DC and the low-frequency check of entries that fit.
    fn judge(
        &self,
        mut entries: Vec<Rational>,
        poles: Vec<Pole>,
        rms: &[f64],
    ) -> Result<(Model, FitReport), String> {
        let mut report = FitReport {
            order: entries[0].c.len(),
            rms: Vec::new(),
            worst_sample: Vec::new(),
            dc_error: Vec::new(),
            passivity: Vec::new(),
            low_frequency: Vec::new(),
            unresolved_hz: unresolved(&entries, self.samples),
        };
        for (i, r) in entries.iter_mut().enumerate() {
            let name = |e: String| format!("entry '{}': {e}", self.ids[i].name);
            let s = &self.samples[i];
            let passivity = match self.ids[i].kind {
                EntryKind::Transfer => None,
                EntryKind::SelfPort => {
                    Some(make_passive(r, s, rms[i], self.opt.tolerance).map_err(name)?)
                }
            };
            let z0 = r.eval(Complex64::new(0.0, 0.0)).re;
            let dc_error = self.dc[i].map(|dc| {
                let size = if dc == 0.0 { s[0].1.norm() } else { dc.abs() };
                (z0 - dc).abs() / size
            });
            if let Some(e) = dc_error
                && (e.is_nan() || e > self.opt.dc_tolerance)
            {
                return Err(name(format!(
                    "a DC error of {e:.2e} (tolerance {:.2e})",
                    self.opt.dc_tolerance
                )));
            }
            report
                .low_frequency
                .push(low_frequency(r, s, self.dc[i], self.ids[i].kind).map_err(name)?);
            report.passivity.push(passivity);
            report.dc_error.push(dc_error);
            let floor = self.floor(i);
            report.rms.push(vfit::rms_floored(r, s, floor));
            report.worst_sample.push(worst_sample(r, s, floor));
        }
        let lo = self.samples.iter().map(|s| band(s).0).fold(0.0, f64::max);
        let hi = self
            .samples
            .iter()
            .map(|s| band(s).1)
            .fold(f64::INFINITY, f64::min);
        let model = Model {
            names: self.ids.iter().map(|i| i.name.clone()).collect(),
            poles,
            entries,
            edge_poles: 0,
            band_hz: (lo / TAU, hi / TAU),
        };
        Ok((model, report))
    }
}

fn check_entry(id: &EntryId, s: &Samples, dc: Option<f64>) -> Result<(), String> {
    let Some(first) = s.first() else {
        return Err("no samples".into());
    };
    if let Some((f, z)) = s
        .iter()
        .find(|(f, z)| !f.is_finite() || !z.is_finite() || z.norm() == 0.0)
    {
        return Err(format!(
            "the sample at {f} Hz is {z}, which cannot be fitted"
        ));
    }
    if first.0 <= 0.0 || s.windows(2).any(|w| w[1].0 <= w[0].0) {
        return Err("sample frequencies must be positive and rising".into());
    }
    check_dc(id.kind, *first, dc)
}

fn check_dc(kind: EntryKind, (f1, z1): (f64, Complex64), dc: Option<f64>) -> Result<(), String> {
    let own = kind == EntryKind::SelfPort;
    match dc {
        Some(v) if !v.is_finite() => Err(format!("the DC value {v} is not finite")),
        Some(v) if own && v < 0.0 => Err(format!("the DC resistance {v} ohm is not passive")),
        None if own && capacitive(z1) => Err(format!(
            "the impedance is still capacitive at its first sample ({f1:.3e} Hz), so its DC \
             value cannot be seen: give the DC resistance or sample lower"
        )),
        _ => Ok(()),
    }
}

fn worst_sample(r: &Rational, s: &Samples, floor: f64) -> f64 {
    s.iter()
        .map(|&(f, z)| (r.at(TAU * f) - z).norm() / z.norm().max(floor))
        .fold(0.0, f64::max)
}

/// Makes a self entry passive over its band. Negative resistance outside
/// the band is removed too when that keeps the fit within its tolerance.
fn make_passive(
    r: &mut Rational,
    s: &Samples,
    rms_before: f64,
    tolerance: f64,
) -> Result<Passivity, String> {
    let b = band(s);
    let wide = (b.0 / 100.0, b.1 * 100.0);
    // `violations` also lists d < 0, which lies at infinite frequency
    let in_band = |r: &Rational| {
        let mut v = vfit::violations(r, b);
        v.retain(|v| v.0.is_finite());
        v
    };
    let outside = |r: &Rational| r.e < 0.0 || !vfit::violations(r, wide).is_empty();
    let before = in_band(r);
    let mut out = Passivity {
        violations_before: before.len(),
        worst_before_ohm: before.iter().map(|v| v.1).fold(0.0, f64::min),
        rms_before,
        ..Passivity::default()
    };
    if before.is_empty() && !outside(r) {
        return Ok(out);
    }
    let mut fixed = r.clone();
    vfit::enforce(&mut fixed, s, b)?;
    let rms = vfit::rms(&fixed, s);
    let left = in_band(&fixed).len();
    if before.is_empty() {
        if rms <= tolerance && left == 0 {
            *r = fixed;
            out.enforced = true;
        }
    } else {
        if left > 0 || rms.is_nan() || rms > ENFORCED_SLACK * tolerance {
            return Err(format!(
                "negative resistance between {:.3e} and {:.3e} Hz (worst {:.2e} ohm) that cannot \
                 be repaired: {left} places left, RMS relative error {rms:.2e} (limit {:.2e})",
                b.0 / TAU,
                b.1 / TAU,
                out.worst_before_ohm,
                ENFORCED_SLACK * tolerance
            ));
        }
        *r = fixed;
        out.enforced = true;
    }
    out.negative_outside_band = outside(r);
    Ok(out)
}

/// Checks the model between DC and the first sample and states what it is.
fn low_frequency(
    r: &Rational,
    s: &Samples,
    dc: Option<f64>,
    kind: EntryKind,
) -> Result<LowFrequency, String> {
    let (f1, z1) = s[0];
    let dc_ohm = r.eval(Complex64::new(0.0, 0.0)).re;
    let limit = LOW_FREQUENCY_GROWTH * z1.norm().max(dc.unwrap_or(0.0).abs());
    let points = 200;
    let peak = (0..=points)
        .map(|k| f1 * 10f64.powf(-LOW_FREQUENCY_DECADES * f64::from(k) / f64::from(points)))
        .map(|f| r.at(TAU * f).norm())
        .fold(dc_ohm.abs(), f64::max);
    if peak > limit {
        return Err(format!(
            "an impedance of {peak:.2e} ohm below the first sample ({f1:.3e} Hz), where no \
             sample supports it: sample lower"
        ));
    }
    let is_self = kind == EntryKind::SelfPort;
    if is_self && dc_ohm < 0.0 {
        return Err(format!("a negative DC resistance of {dc_ohm:.2e} ohm"));
    }
    let hidden_resonance = is_self && capacitive(z1);
    let mut note = match dc {
        Some(v) => format!("Z(0) = {v:.4e} given; smooth between DC and {f1:.3e} Hz"),
        None => format!("Z(0) = {dc_ohm:.4e} assumed: the fit extrapolated below {f1:.3e} Hz"),
    };
    if hidden_resonance {
        note.push_str(
            "; still capacitive there, so a resonance with the regulator below it is not modelled",
        );
    }
    Ok(LowFrequency {
        source: dc.map_or(DcSource::Extrapolated, |_| DcSource::Given),
        first_sample_hz: f1,
        dc_ohm,
        hidden_resonance,
        note,
    })
}

/// Pairs in the band whose peak falls between samples (see
/// [`FitReport::unresolved_hz`]).
fn unresolved(entries: &[Rational], samples: &[Samples]) -> Vec<f64> {
    let mut out = Vec::new();
    let mut col = 0;
    for pole in &entries[0].poles {
        let Pole::Pair(a, b) = *pole else {
            col += 1;
            continue;
        };
        let hit = entries.iter().zip(samples).any(|(r, s)| {
            let k = s.partition_point(|p| TAU * p.0 < b);
            let inside = k > 0 && k < s.len();
            let peak = r.c[col].hypot(r.c[col + 1]) / -a;
            inside
                && -2.0 * a < TAU * (s[k].0 - s[k - 1].0)
                && peak > UNRESOLVED_PART * s[k].1.norm().min(s[k - 1].1.norm())
        });
        if hit {
            out.push(b / TAU);
        }
        col += 2;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_entry_with_deep_transmission_zero_fits_without_chasing_null_noise() {
        // Two-pole transfer with a near-exact cancellation null at ~10 MHz
        // plus tiny numerical floor noise (~1e-10 relative to peak).
        let base = Rational {
            poles: vec![Pole::Real(-TAU * 1e5), Pole::Pair(-TAU * 2e6, TAU * 1e7)],
            c: vec![-1e4, 0.0, 2e5],
            d: 1e-2,
            e: 0.0,
        };
        let samples: Samples = (0..120)
            .map(|k| {
                let f = 1e3 * (1e6_f64).powf(k as f64 / 119.0);
                let mut z = base.at(TAU * f);
                if (f - 1e7).abs() < 3e6 {
                    // Simulate a deep transmission zero with 1e-10 rounding floor.
                    z = Complex64::new(1e-10 * if k % 2 == 0 { 1.0 } else { -1.0 }, 1e-10);
                }
                (f, z)
            })
            .collect();
        let id = EntryId {
            name: "0 from 1".into(),
            kind: EntryKind::Transfer,
        };
        let opt = FitOptions {
            tolerance: 1e-2,
            max_order: 20,
            dc_tolerance: 1e-6,
        };
        let (model, rep) = Model::fit(
            std::slice::from_ref(&id),
            std::slice::from_ref(&samples),
            &[None],
            &opt,
        )
        .expect("transfer with deep null fits");
        assert!(rep.rms[0] <= opt.tolerance, "rms={}", rep.rms[0]);
        assert!(model.entries[0].at(TAU * 1e3).norm() > 1e-3);
        let (_, rep_from) = Model::fit_from(&[id], &[samples], &[None], &opt, rep.order)
            .expect("fit_from starting at nominal order fits");
        assert!(rep_from.order >= rep.order);
        assert!(rep_from.rms[0] <= opt.tolerance);
    }
}
