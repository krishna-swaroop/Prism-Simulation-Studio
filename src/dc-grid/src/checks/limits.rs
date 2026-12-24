//! Caller-given limits. Every limit is optional: a missing limit leaves
//! its item [`crate::checks::verdict::Verdict::Unjudged`], never a pass.

use crate::checks::verdict::Verdict;
use std::collections::BTreeMap;

/// Limits for the checks in this crate.
///
/// Every field is given by the caller; the default is no limits at all.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Limits {
    /// Minimum acceptable load voltage, V, keyed by load (or converter) id.
    /// A magnitude: on a negative rail the load's voltage magnitude counts.
    pub min_load_voltage: BTreeMap<String, f64>,
    /// Maximum acceptable source-to-load drop, V, keyed by load, converter or rail
    /// id. A load-specific entry takes precedence over its rail's entry.
    pub max_drop: BTreeMap<String, f64>,
    /// Maximum acceptable copper current density, A/m^2.
    pub max_current_density_a_per_m2: Option<f64>,
    /// Maximum acceptable via current, A, keyed by via class id.
    pub max_via_current_a: BTreeMap<String, f64>,
    /// Maximum acceptable via current when its class has no entry, A.
    pub max_via_current_a_default: Option<f64>,
}

fn check_nonnegative(name: &str, value: f64) -> Result<(), String> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(format!(
            "limit {name} must be finite and non-negative, got {value}"
        ))
    }
}

impl Limits {
    /// Rejects non-finite or negative limit values, naming the item.
    ///
    /// # Errors
    /// Names the first invalid limit.
    pub fn validate(&self) -> Result<(), String> {
        for (load, &value) in &self.min_load_voltage {
            check_nonnegative(&format!("min_load_voltage[{load}]"), value)?;
        }
        for (id, &value) in &self.max_drop {
            check_nonnegative(&format!("max_drop[{id}]"), value)?;
        }
        if let Some(value) = self.max_current_density_a_per_m2 {
            check_nonnegative("max_current_density_a_per_m2", value)?;
        }
        for (class, &value) in &self.max_via_current_a {
            check_nonnegative(&format!("max_via_current_a[{class}]"), value)?;
        }
        if let Some(value) = self.max_via_current_a_default {
            check_nonnegative("max_via_current_a_default", value)?;
        }
        Ok(())
    }

    /// Minimum load voltage for `load`, if given.
    #[must_use]
    pub fn min_voltage(&self, load: &str) -> Option<f64> {
        self.min_load_voltage.get(load).copied()
    }

    /// Maximum drop for a load: the load entry first, then its rail entry.
    #[must_use]
    pub fn max_drop_for(&self, load: &str, rail: &str) -> Option<f64> {
        self.max_drop
            .get(load)
            .or_else(|| self.max_drop.get(rail))
            .copied()
    }

    /// Maximum via current for `class`: its map entry, then the default.
    #[must_use]
    pub fn via_current_limit(&self, class: Option<&str>) -> Option<f64> {
        class
            .and_then(|id| self.max_via_current_a.get(id))
            .copied()
            .or(self.max_via_current_a_default)
    }
}

/// Judges a value that must stay at or below `limit`.
///
/// # Errors
/// `value` is not finite.
pub fn judge_max(value: f64, limit: Option<f64>, item: &str) -> Result<Verdict, String> {
    judge(value, limit, item, |v, l| v <= l)
}

/// Judges a value that must stay at or above `limit`.
///
/// # Errors
/// `value` is not finite.
pub fn judge_min(value: f64, limit: Option<f64>, item: &str) -> Result<Verdict, String> {
    judge(value, limit, item, |v, l| v >= l)
}

fn judge(
    value: f64,
    limit: Option<f64>,
    item: &str,
    within: fn(f64, f64) -> bool,
) -> Result<Verdict, String> {
    if !value.is_finite() {
        return Err(format!("{item} has no finite solved value ({value})"));
    }
    Ok(match limit {
        None => Verdict::Unjudged,
        Some(l) if within(value, l) => Verdict::Pass,
        Some(_) => Verdict::Fail,
    })
}
