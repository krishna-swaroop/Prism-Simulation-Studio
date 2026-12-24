//! The power tree's facts beyond nets and currents (`setup.tsp`): what a
//! rail accepts, how a load steps, a part's heat and ratings, the parts the
//! optimiser may use, and where each value came from.

use crate::{CompactThermalModel, DeviceModelSnapshot, PiTreeTarget};
use serde::{Deserialize, Serialize};

/// `RailLimits`; percentages of the rail's nominal voltage.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct RailLimits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dc_drop_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ripple_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_v: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_v: Option<f64>,
}

/// `LoadStep`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LoadStep {
    pub amplitude_a: f64,
    pub rise_time_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_a: Option<f64>,
}

/// `PartBody`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PartBody {
    pub x_mm: f64,
    pub y_mm: f64,
    pub height_mm: f64,
}

/// `PartFacts`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct PartFacts {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dissipation_w: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<CompactThermalModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<PartBody>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissivity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heat_capacity_j_per_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_junction_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_case_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_voltage_v: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_current_a: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ripple_current_a: Option<f64>,
}

/// `LibraryPart`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct LibraryPart {
    pub id: String,
    pub part: String,
    pub model: DeviceModelSnapshot,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub footprints: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub area_mm2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_voltage_v: Option<f64>,
}

/// `BoardLimits`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct BoardLimits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_density_a_per_mm2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub via_current_a: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board_c: Option<f64>,
}

/// `Provenance`; `source` is `user`, `datasheet`, `measurement`, `project` or
/// `assumed`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Provenance {
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Knee frequency of a ramp of rise time `t`: 0.35 / t, the 3 dB bandwidth of
/// a single-pole edge with that 10 to 90 % rise time.
pub const KNEE: f64 = 0.35;

impl LoadStep {
    /// The current before the step, for a load whose current is `current_a`.
    #[must_use]
    pub fn start_a(&self, current_a: f64) -> f64 {
        self.from_a
            .unwrap_or_else(|| (current_a - self.amplitude_a).max(0.0))
    }

    /// The highest frequency the step's target impedance holds to, hertz.
    #[must_use]
    pub fn knee_hz(&self) -> f64 {
        KNEE / self.rise_time_s
    }
}

impl crate::Rail {
    /// The deviation load steps may cause, volts.
    #[must_use]
    pub fn ripple_v(&self) -> Option<f64> {
        let pct = self.limits.as_ref()?.ripple_pct?;
        Some(self.voltage_v.abs() * pct / 100.0)
    }

    /// The DC drop a load may see, volts: `dc_drop_pct`, else the tolerance
    /// less the ripple limit (the whole tolerance without one).
    #[must_use]
    pub fn dc_drop_v(&self) -> Option<f64> {
        let limits = self.limits.as_ref();
        let pct = limits.and_then(|l| l.dc_drop_pct).or_else(|| {
            let ripple = limits.and_then(|l| l.ripple_pct).unwrap_or(0.0);
            self.tolerance_pct.map(|t| (t - ripple).max(0.0))
        })?;
        Some(self.voltage_v.abs() * pct / 100.0)
    }

    /// The lowest and highest voltage allowed at the load pins, volts: the
    /// absolute limits, else the tolerance band.
    #[must_use]
    pub fn band_v(&self) -> [Option<f64>; 2] {
        let limits = self.limits.as_ref();
        let slack = self.tolerance_pct.map(|t| self.voltage_v.abs() * t / 100.0);
        [
            limits
                .and_then(|l| l.min_v)
                .or_else(|| slack.map(|s| self.voltage_v - s)),
            limits
                .and_then(|l| l.max_v)
                .or_else(|| slack.map(|s| self.voltage_v + s)),
        ]
    }
}

impl crate::SimSetup {
    /// The step of `part` on rail id `rail`: its tree loads and converter
    /// inputs there taken together (they are one part, so they step at once),
    /// amplitudes and start currents added, with the shortest rise time.
    ///
    /// A converter input whose current the tree cannot give (a converter
    /// below has no efficiency) starts its step from zero. That moves the
    /// waveform's level, not the deviation the step is judged by.
    #[must_use]
    pub fn part_step(&self, part: &str, rail: &str) -> Option<LoadStep> {
        let named = |component: Option<&str>| {
            component
                .and_then(crate::split_ref)
                .is_some_and(|(_, refdes)| refdes == part)
        };
        let loads = self
            .loads
            .iter()
            .filter(|l| l.rail == rail && named(l.component.as_deref()))
            .map(|l| (l.step.as_ref(), l.current_a));
        let inputs = self
            .converters
            .iter()
            .filter(|c| c.input_rail == rail && named(Some(&c.component)))
            .map(|c| {
                let current = self.converter_input_a(c).unwrap_or(0.0);
                (c.input_step.as_ref(), current)
            });
        let mut steps = 0;
        let mut out = LoadStep {
            amplitude_a: 0.0,
            rise_time_s: f64::INFINITY,
            from_a: None,
        };
        let mut from_a = 0.0;
        for (step, current_a) in loads.chain(inputs) {
            let Some(step) = step else {
                from_a += current_a;
                continue;
            };
            steps += 1;
            from_a += step.start_a(current_a);
            out.amplitude_a += step.amplitude_a;
            out.rise_time_s = out.rise_time_s.min(step.rise_time_s);
        }
        out.from_a = Some(from_a);
        (steps > 0).then_some(out)
    }

    /// The impedance target the tree gives `part` on rail id `rail`: the
    /// rail's ripple limit over the step's amplitude, up to its knee.
    #[must_use]
    pub fn tree_target(&self, part: &str, rail: &str) -> Option<PiTreeTarget> {
        let step = self.part_step(part, rail)?;
        let ripple_v = self.rail(rail)?.ripple_v()?;
        Some(PiTreeTarget {
            z_ohm: ripple_v / step.amplitude_a,
            f_max_hz: step.knee_hz(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rail;

    fn rail(tolerance_pct: Option<f64>, limits: Option<RailLimits>) -> Rail {
        Rail {
            id: "r".into(),
            net: "main:VDD".into(),
            voltage_v: 2.0,
            tolerance_pct,
            limits,
            inferred: None,
        }
    }

    #[test]
    fn limits_come_from_the_tree_and_never_from_nowhere() {
        let bare = rail(None, None);
        assert_eq!(bare.ripple_v(), None);
        assert_eq!(bare.dc_drop_v(), None);
        assert_eq!(bare.band_v(), [None, None]);
        let r = rail(
            Some(5.0),
            Some(RailLimits {
                ripple_pct: Some(2.0),
                min_v: Some(1.8),
                ..RailLimits::default()
            }),
        );
        assert_eq!(r.ripple_v(), Some(0.04));
        assert!((r.dc_drop_v().unwrap() - 0.06).abs() < 1e-12);
        assert_eq!(r.band_v(), [Some(1.8), Some(2.1)]);
    }

    #[test]
    fn a_step_starts_below_the_dc_current() {
        let step = LoadStep {
            amplitude_a: 3.0,
            rise_time_s: 1e-9,
            from_a: None,
        };
        assert_eq!(step.start_a(4.0), 1.0);
        assert_eq!(step.start_a(2.0), 0.0);
        assert!((step.knee_hz() - 3.5e8).abs() < 1.0);
    }

    #[test]
    fn a_part_with_two_loads_on_a_rail_steps_as_one() {
        let setup: crate::SimSetup = serde_json::from_value(serde_json::json!({
            "schema": "prism.sim.setup", "version": "a0", "name": "t",
            "bundle": {"board_id": "main"},
            "rails": [{"id": "vdd", "net": "main:VDD", "voltage_v": 1.0, "limits": {"ripple_pct": 3}}],
            "loads": [
                {"id": "a", "rail": "vdd", "terminal": "a", "current_a": 5, "distribution": "uniform",
                 "component": "main:U1", "step": {"amplitude_a": 2, "rise_time_s": 1e-9}},
                {"id": "b", "rail": "vdd", "terminal": "b", "current_a": 2, "distribution": "uniform",
                 "component": "main:U1", "step": {"amplitude_a": 1, "rise_time_s": 5e-9, "from_a": 0.5}},
                {"id": "c", "rail": "vdd", "terminal": "c", "current_a": 7, "distribution": "uniform",
                 "component": "main:U10"}
            ],
            "analyses": []
        }))
        .unwrap();
        let step = setup.part_step("U1", "vdd").unwrap();
        assert_eq!(
            (step.amplitude_a, step.rise_time_s, step.from_a),
            (3.0, 1e-9, Some(3.5))
        );
        let target = setup.tree_target("U1", "vdd").unwrap();
        assert!((target.z_ohm - 0.01).abs() < 1e-15);
        assert!(setup.tree_target("U10", "vdd").is_none());
    }

    #[test]
    fn a_converters_input_steps_like_a_load() {
        let setup = |efficiency: Option<f64>| -> crate::SimSetup {
            serde_json::from_value(serde_json::json!({
                "schema": "prism.sim.setup", "version": "a0", "name": "t",
                "bundle": {"board_id": "main"},
                "rails": [
                    {"id": "vin", "net": "main:VIN", "voltage_v": 12.0, "limits": {"ripple_pct": 2}},
                    {"id": "vdd", "net": "main:VDD", "voltage_v": 1.2}
                ],
                "sources": [{"id": "s", "rail": "vdd", "terminal": "o"}],
                "loads": [{"id": "a", "rail": "vdd", "terminal": "a", "current_a": 8,
                           "distribution": "uniform"}],
                "converters": [{"id": "c", "component": "main:U5", "input_rail": "vin",
                    "input_terminal": "i", "output_source": "s", "efficiency": efficiency,
                    "input_step": {"amplitude_a": 0.5, "rise_time_s": 1e-5}}],
                "analyses": []
            }))
            .unwrap()
        };
        // 1.2 V times 8 A over 0.8 over 12 V is 1 A in
        let step = setup(Some(0.8)).part_step("U5", "vin").unwrap();
        assert!((step.from_a.unwrap() - 0.5).abs() < 1e-12);
        let target = setup(Some(0.8)).tree_target("U5", "vin").unwrap();
        assert!((target.z_ohm - 0.48).abs() < 1e-12);
        assert!((target.f_max_hz - 35e3).abs() < 1e-6);
        let unknown = setup(None).part_step("U5", "vin").unwrap();
        assert_eq!((unknown.amplitude_a, unknown.from_a), (0.5, Some(0.0)));
    }
}
