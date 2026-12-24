//! Regulator models at their output site. Every tier
//! is an impedance the analysis attaches to the regulator's port; the
//! extraction is untouched and each tier stands alone. Lifted from the older
//! parts crate with its tests; built here from the setup's `AcDeviceModel`.
//!
//! - **Tier 1, network** (`vrm`): per phase `Z = R0 + jωL_out + (R_flat ∥
//!   jωL_skew)`: `R0` at DC (`L_skew` shorts `R_flat`), `R0 + R_flat + jωL_out`
//!   well above the corner `R_flat / 2πL_skew`. Phases combine in parallel;
//!   each phase's share of the current is recorded and the shares add to 100 %.
//!   An R-L regulator is the one-phase network with `R_flat = L_skew = 0`.
//! - **Tier 2, measured** (`vrm-measured`, one point): the output impedance
//!   from Touchstone (Z, Y or S; a reference impedance overrides the file's),
//!   as [`crate::parts::table::Table`] reads parts. The samples are never
//!   clamped to be passive.
//! - **Tier 3, fitted** (`vrm-measured`, two or more points): every point
//!   vector-fitted on one shared pole set and made passive
//!   ([`sim_numerics::vfit`]); the residues are interpolated linearly in load
//!   current, which keeps passivity.
//! - **Tier 4, adaptive voltage positioning** (`vrm-avp`): not passive in
//!   band, and declared so. Below `f_loop_lo` an ideal source (`Z = 0`), in
//!   `[f_loop_lo, f_loop_hi]` `Z = −R_droop + jωL_out`, above
//!   `jω(L_out + L_skew)`. Every value is the user's: there are no defaults.

use crate::parts::model::Files;
use crate::parts::table::{Mount, Table};
use sim_contracts::{AvpRegulatorModel, MeasuredRegulatorModel, NetworkRegulatorModel};
use sim_numerics::Complex64;
use sim_numerics::vfit::{self, Rational, Samples};

/// Fit of a measured model: RMS relative error aimed for, and the most real
/// parameters.
pub const FIT_TOL: f64 = 1e-3;
pub const FIT_MAX: usize = 24;

/// One phase of the tier-1 network.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct VrmPhase {
    /// Share of the regulator's current, 0–1 (recorded).
    pub share: f64,
    pub r0_ohm: f64,
    pub l_out_h: f64,
    pub r_flat_ohm: f64,
    pub l_skew_h: f64,
}

impl VrmPhase {
    #[must_use]
    pub fn impedance(&self, w: f64) -> Complex64 {
        let jl = Complex64::new(0.0, w * self.l_skew_h);
        let flat = if self.r_flat_ohm <= 0.0 || self.l_skew_h <= 0.0 {
            Complex64::new(0.0, 0.0)
        } else {
            jl * self.r_flat_ohm / (jl + self.r_flat_ohm)
        };
        Complex64::new(self.r0_ohm, w * self.l_out_h) + flat
    }
}

/// Tier 4: the AVP band policy.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Avp {
    pub f_loop_lo_hz: f64,
    pub f_loop_hi_hz: f64,
    pub r_droop_ohm: f64,
    pub l_out_h: f64,
    pub l_skew_h: f64,
}

impl Avp {
    #[must_use]
    pub fn impedance(&self, w: f64) -> Complex64 {
        let f = w / std::f64::consts::TAU;
        if f < self.f_loop_lo_hz {
            Complex64::new(0.0, 0.0)
        } else if f <= self.f_loop_hi_hz {
            Complex64::new(-self.r_droop_ohm, w * self.l_out_h)
        } else {
            Complex64::new(0.0, w * (self.l_out_h + self.l_skew_h))
        }
    }
}

/// Tier 2: measured operating points and the one in use.
#[derive(Debug)]
pub struct Measured {
    /// `(load current, table)`, by current; a single point may have none.
    pub points: Vec<(Option<f64>, Table)>,
    /// The load current interpolated at (several points only).
    pub load_current: Option<f64>,
    /// Tier 3, with two or more points: one rational model per point on a
    /// shared pole set, each made passive ([`sim_numerics::vfit`]).
    pub fitted: Option<Vec<Rational>>,
}

/// Fits every point's samples on one pole set, then makes each passive.
fn fitted(points: &[(Option<f64>, Table)]) -> Result<Vec<Rational>, String> {
    let data: Vec<Samples> = points.iter().map(|p| p.1.samples()).collect();
    let mut models = vfit::fit_auto(&data, FIT_TOL, FIT_MAX)?.models;
    for (m, d) in models.iter_mut().zip(&data) {
        let lo = d.first().map_or(1.0, |x| x.0);
        let hi = d.last().map_or(1.0, |x| x.0);
        let tau = std::f64::consts::TAU;
        vfit::enforce(m, d, (tau * lo, tau * hi))?;
    }
    Ok(models)
}

impl Measured {
    /// The two points around the load current and the weight of the upper.
    fn bracket(&self) -> (usize, usize, f64) {
        let n = self.points.len();
        let Some(i) = self.load_current else {
            return (0, 0, 0.0);
        };
        let cur = |k: usize| self.points[k].0.unwrap_or(0.0);
        let hi = (1..n).find(|&k| cur(k) >= i).unwrap_or(n - 1);
        let lo = hi.saturating_sub(1);
        if hi == lo || cur(hi) <= cur(lo) {
            return (lo, hi, 0.0);
        }
        (
            lo,
            hi,
            ((i - cur(lo)) / (cur(hi) - cur(lo))).clamp(0.0, 1.0),
        )
    }

    #[must_use]
    pub fn impedance(&self, w: f64) -> Complex64 {
        let (lo, hi, t) = self.bracket();
        if let Some(models) = &self.fitted {
            let (a, b) = (&models[lo], &models[hi]);
            return a.at(w) * (1.0 - t) + b.at(w) * t;
        }
        self.points[lo].1.impedance(w) * (1.0 - t) + self.points[hi].1.impedance(w) * t
    }
}

/// A regulator model of any tier.
#[derive(Debug)]
pub enum Vrm {
    Network(Vec<VrmPhase>),
    Measured(Measured),
    Avp(Avp),
}

impl Vrm {
    #[must_use]
    pub fn impedance(&self, w: f64) -> Complex64 {
        match self {
            Self::Network(phases) => match phases.as_slice() {
                [one] => one.impedance(w),
                _ => {
                    1.0 / phases
                        .iter()
                        .map(|p| 1.0 / p.impedance(w))
                        .sum::<Complex64>()
                }
            },
            Self::Measured(m) => m.impedance(w),
            Self::Avp(a) => a.impedance(w),
        }
    }
}

/// Tier 1 from the setup.
///
/// # Errors
/// No phase, a negative or non-finite value, or shares not adding to 100 %.
pub fn network(m: &NetworkRegulatorModel) -> Result<Vrm, String> {
    let phases: Vec<VrmPhase> = m
        .phases
        .iter()
        .map(|p| VrmPhase {
            share: p.percent / 100.0,
            r0_ohm: p.r0_ohm,
            l_out_h: p.l_out_h,
            r_flat_ohm: p.r_flat_ohm,
            l_skew_h: p.l_skew_h,
        })
        .collect();
    if phases.iter().any(|p| {
        [p.r0_ohm, p.l_out_h, p.r_flat_ohm, p.l_skew_h]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.0)
    }) {
        return Err("vrm: values must be finite and not negative".into());
    }
    let total: f64 = phases.iter().map(|p| p.share).sum();
    if phases.is_empty() || (total - 1.0).abs() > 1e-3 {
        return Err(format!("vrm phases add up to {}%, not 100%", total * 100.0));
    }
    Ok(Vrm::Network(phases))
}

/// Tiers 2 and 3 from the setup; files through `files`.
///
/// # Errors
/// An unreadable file, or several points without their load currents.
pub fn measured(m: &MeasuredRegulatorModel, files: &Files<'_>) -> Result<Vrm, String> {
    let read = |file: &str| -> Result<Table, String> {
        let bytes = files(file)?;
        let text = String::from_utf8(bytes).map_err(|_| format!("{file}: not text"))?;
        Table::parse(file, &text, m.reference_impedance_ohm, Mount::ShuntThrough)
    };
    let mut points = m
        .points
        .iter()
        .map(|p| Ok((p.load_current_a, read(&p.file)?)))
        .collect::<Result<Vec<_>, String>>()?;
    if points.is_empty() {
        return Err("vrm-measured without points".into());
    }
    let load_current = if points.len() > 1 {
        if points.iter().any(|p| p.0.is_none()) {
            return Err("vrm-measured points need load_current_a each".into());
        }
        points.sort_by(|a, b| a.0.unwrap_or(0.0).total_cmp(&b.0.unwrap_or(0.0)));
        Some(
            m.load_current_a
                .ok_or("vrm-measured points need the load_current_a to use")?,
        )
    } else {
        None
    };
    let fitted = if points.len() > 1 {
        Some(fitted(&points)?)
    } else {
        None
    };
    Ok(Vrm::Measured(Measured {
        points,
        load_current,
        fitted,
    }))
}

/// Tier 4 from the setup.
///
/// # Errors
/// `f_loop_lo_hz` not below `f_loop_hi_hz`.
pub fn avp(m: &AvpRegulatorModel) -> Result<Vrm, String> {
    let a = Avp {
        f_loop_lo_hz: m.f_loop_lo_hz,
        f_loop_hi_hz: m.f_loop_hi_hz,
        r_droop_ohm: m.r_droop_ohm,
        l_out_h: m.l_out_h,
        l_skew_h: m.l_skew_h,
    };
    if a.f_loop_lo_hz.partial_cmp(&a.f_loop_hi_hz) != Some(std::cmp::Ordering::Less) {
        return Err("vrm-avp: f_loop_lo_hz must be below f_loop_hi_hz".into());
    }
    Ok(Vrm::Avp(a))
}

#[cfg(test)]
mod tests;
