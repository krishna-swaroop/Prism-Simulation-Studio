//! What a switching converter loses: a fixed efficiency, or curves of it
//! against output current as datasheets and vendor tools give them.
//!
//! Between the points of a curve the loss is interpolated, not the
//! efficiency: at light load the loss hardly changes while the efficiency
//! falls away. The loss at a point is taken per volt of output, so that a
//! curve needs no output voltage of its own. Below a curve's first point the
//! loss is the first point's, which it does not exceed; past the last it goes
//! on rising as between the last two. Between the input voltages of two
//! curves the loss is interpolated; outside them the nearest curve holds.

use crate::{Converter, Finding, OperatingPoint, SimSetup, amperes};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// How far the input may be from the voltages the curves were taken at
/// before it is worth saying, as a share.
const INPUT_SLACK: f64 = 0.05;

/// `Converter.efficiency`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Value", untagged)]
pub enum Efficiency {
    Fraction(f64),
    /// By rising input voltage, one at least.
    Curves(Vec<EfficiencyCurve>),
}

/// Efficiency at one input voltage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EfficiencyCurve {
    pub input_v: f64,
    /// By rising current, two at least.
    pub points: Vec<EfficiencyPoint>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EfficiencyPoint {
    pub output_a: f64,
    pub efficiency: f64,
}

fn is_fraction(e: f64) -> bool {
    e > 0.0 && e <= 1.0
}

/// Whether `values` start above zero and rise; false for none.
fn rising(mut values: impl Iterator<Item = f64>) -> bool {
    let mut last = 0.0;
    values.next().is_some_and(|first| {
        last = first;
        first > 0.0
    }) && values.all(|v| v > std::mem::replace(&mut last, v))
}

/// Read from a [`Value`], not an untagged enum: serde's buffering loses numbers
/// when a build has `serde_json/arbitrary_precision`, as the worker's does.
impl TryFrom<Value> for Efficiency {
    type Error = String;

    fn try_from(value: Value) -> Result<Self, String> {
        if let Some(e) = value.as_f64() {
            return if is_fraction(e) {
                Ok(Self::Fraction(e))
            } else {
                Err(format!("an efficiency is above 0 and at most 1, not {e}"))
            };
        }
        let curves: Vec<EfficiencyCurve> = serde_json::from_value(value)
            .map_err(|e| format!("an efficiency is a fraction or curves: {e}"))?;
        if !rising(curves.iter().map(|c| c.input_v)) {
            return Err("efficiency curves come by rising input voltage".into());
        }
        curves.iter().try_for_each(EfficiencyCurve::check)?;
        Ok(Self::Curves(curves))
    }
}

impl EfficiencyPoint {
    /// Loss per volt of output, A.
    fn loss_a(self) -> f64 {
        self.output_a * (1.0 / self.efficiency - 1.0)
    }
}

impl EfficiencyCurve {
    fn check(&self) -> Result<(), String> {
        let wrong = if self.points.len() < 2 || !rising(self.points.iter().map(|p| p.output_a)) {
            "needs two points or more, by rising current"
        } else if !self.points.iter().all(|p| is_fraction(p.efficiency)) {
            "has a point outside 0 to 1"
        } else {
            return Ok(());
        };
        Err(format!(
            "the efficiency curve at {} V {wrong}",
            self.input_v
        ))
    }

    /// Loss per volt of output at `output_a`, A.
    fn loss_a(&self, output_a: f64) -> f64 {
        let next = self.points.partition_point(|p| p.output_a < output_a);
        if next == 0 {
            return self.points[0].loss_a();
        }
        let next = next.min(self.points.len() - 1);
        let [a, b] = [self.points[next - 1], self.points[next]];
        let rise = (b.loss_a() - a.loss_a()) / (b.output_a - a.output_a);
        if output_a > b.output_a {
            return b.loss_a() + rise.max(0.0) * (output_a - b.output_a);
        }
        a.loss_a() + rise * (output_a - a.output_a)
    }

    fn last_a(&self) -> f64 {
        self.points[self.points.len() - 1].output_a
    }
}

/// The curves on either side of `input_v`, and how far it is towards the second.
fn around(curves: &[EfficiencyCurve], input_v: f64) -> (&EfficiencyCurve, &EfficiencyCurve, f64) {
    let last = curves.len() - 1;
    let next = curves.partition_point(|c| c.input_v < input_v);
    if next == 0 || next > last {
        let end = &curves[next.min(last)];
        return (end, end, 0.0);
    }
    let (a, b) = (&curves[next - 1], &curves[next]);
    (a, b, (input_v - a.input_v) / (b.input_v - a.input_v))
}

impl Efficiency {
    /// Heat at `at`, W.
    #[must_use]
    pub fn loss_w(&self, at: &OperatingPoint) -> f64 {
        match self {
            Self::Fraction(e) => at.output_v * at.output_a * (1.0 / e - 1.0),
            Self::Curves(curves) => {
                let (a, b, share) = around(curves, at.input_v);
                let [a, b] = [a, b].map(|c| c.loss_a(at.output_a.abs()));
                at.output_v.abs() * (a + share * (b - a))
            }
        }
    }

    /// Current taken from the input at `at`, A.
    #[must_use]
    pub fn input_a(&self, at: &OperatingPoint) -> f64 {
        match self {
            Self::Fraction(e) => at.output_v * at.output_a / (e * at.input_v),
            Self::Curves(_) => (at.output_v * at.output_a + self.loss_w(at)) / at.input_v,
        }
    }
}

/// A converter working where its efficiency curves do not reach.
#[derive(Clone, Debug, PartialEq)]
pub struct OffCurve {
    pub converter: String,
    /// `board_id:refdes`.
    pub component: String,
    /// The rail it feeds.
    pub rail: Option<String>,
    why: String,
    assumed: Vec<String>,
}

impl OffCurve {
    /// The finding of `check`; `during` names the phase it is in.
    #[must_use]
    pub fn finding(&self, check: &str, during: Option<&str>) -> Finding {
        let part = crate::split_ref(&self.component).map_or(&*self.component, |(_, r)| r);
        let during = during.map_or_else(String::new, |phase| format!("During {phase}, "));
        Finding {
            check: check.into(),
            kind: "converter-off-curve".into(),
            severity: "warn".into(),
            text: format!("{during}{part} {}", self.why),
            rail: self.rail.clone(),
            objects: vec![self.component.clone()],
            assumptions: (!self.assumed.is_empty()).then(|| self.assumed.clone()),
            ..Finding::default()
        }
    }
}

/// How `at` is outside `curves`. Below their first points nothing is said:
/// the loss there is small, and no more than that of the first point.
fn outside(curves: &[EfficiencyCurve], at: &OperatingPoint) -> Option<String> {
    let [low, high] = [&curves[0], &curves[curves.len() - 1]].map(|c| c.input_v);
    let taken_at = if curves.len() == 1 {
        format!("its efficiency curve is for {low} V")
    } else {
        format!("its efficiency curves are for {low} to {high} V")
    };
    let v = at.input_v;
    if v < low * (1.0 - INPUT_SLACK) || v > high * (1.0 + INPUT_SLACK) {
        return Some(format!(
            "runs from {v:.2} V, and {taken_at}: its loss is that of the nearest."
        ));
    }
    let (a, b, _) = around(curves, v);
    let last_a = a.last_a().min(b.last_a());
    (at.output_a > last_a).then(|| {
        format!(
            "gives {}, and its efficiency curve ends at {}: its loss past that is a guess.",
            amperes(at.output_a),
            amperes(last_a)
        )
    })
}

impl SimSetup {
    /// The converters outside their efficiency curves, at the operating points
    /// of `solved` and the rest at [`Self::tree_point`].
    #[must_use]
    pub fn off_curve(&self, solved: &BTreeMap<String, OperatingPoint>) -> Vec<OffCurve> {
        let off = |converter: &Converter| {
            let Some(Efficiency::Curves(curves)) = &converter.efficiency else {
                return None;
            };
            let point = solved.get(&converter.id).copied();
            let point = point.or_else(|| self.tree_point(converter))?;
            let mut facts = self.output_facts(converter);
            facts.push(format!("converters/{}/efficiency", converter.id));
            Some(OffCurve {
                converter: converter.id.clone(),
                component: converter.component.clone(),
                rail: self.output_rail(converter).map(str::to_owned),
                why: outside(curves, &point)?,
                assumed: self.assumed(&facts),
            })
        };
        let switching = self.converters.iter().filter(|c| !c.is_linear());
        switching.filter_map(off).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Loss per output volt: 0.1, 0.25 and 1 A at 5 V; twice that at 12 V.
    fn curves() -> Value {
        json!([
            {"input_v": 5.0, "points": [
                {"output_a": 0.1, "efficiency": 0.5},
                {"output_a": 1.0, "efficiency": 0.8},
                {"output_a": 3.0, "efficiency": 0.75}]},
            {"input_v": 12.0, "points": [
                {"output_a": 0.1, "efficiency": 0.1 / 0.3},
                {"output_a": 1.0, "efficiency": 1.0 / 1.5},
                {"output_a": 3.0, "efficiency": 0.6}]}])
    }

    /// From text, as the worker reads a setup: numbers take another path there.
    fn read(value: Value) -> Result<Efficiency, String> {
        serde_json::from_str(&value.to_string()).map_err(|e| e.to_string())
    }

    fn at(input_v: f64, output_a: f64) -> OperatingPoint {
        OperatingPoint {
            input_v,
            output_v: 2.0,
            output_a,
        }
    }

    #[test]
    fn the_loss_goes_through_the_points_and_straight_between_them() {
        let e = read(curves()).expect("curves");
        for (point, want_w) in [
            (at(5.0, 1.0), 0.5),
            (at(5.0, 3.0), 2.0),
            (at(12.0, 3.0), 4.0),
            // Halfway in current, then halfway in voltage.
            (at(5.0, 2.0), 1.25),
            (at(8.5, 1.0), 0.75),
            // Light load, no load and past the end.
            (at(5.0, 0.01), 0.2),
            (at(5.0, 0.0), 0.2),
            (at(5.0, 4.0), 2.75),
            // The nearest curve outside the voltages.
            (at(3.0, 1.0), 0.5),
            (at(24.0, 1.0), 1.0),
        ] {
            let loss = e.loss_w(&point);
            assert!((loss - want_w).abs() < 1e-12, "{point:?}: {loss}");
            let taken = e.input_a(&point) * point.input_v;
            let given = point.output_v * point.output_a;
            assert!((taken - given - loss).abs() < 1e-12, "{point:?}");
        }
    }

    #[test]
    fn a_flat_curve_is_the_fraction() {
        let point = |a: f64| json!({"output_a": a, "efficiency": 0.9});
        let flat = json!([{"input_v": 12.0, "points": [point(0.5), point(2.0)]}]);
        let [flat, fraction] = [flat, json!(0.9)].map(|v| read(v).expect("efficiency"));
        for a in [0.5, 1.3, 2.0, 5.0] {
            let [x, y] = [&flat, &fraction].map(|e| e.loss_w(&at(12.0, a)));
            assert!((x - y).abs() < 1e-12, "{a} A: {x} {y}");
        }
    }

    #[test]
    fn what_is_no_efficiency_is_refused() {
        let point = |a: f64, e: f64| json!({"output_a": a, "efficiency": e});
        let curve = |points: Vec<Value>| json!([{"input_v": 5.0, "points": points}]);
        for (value, said) in [
            (json!(0.0), "at most 1"),
            (json!(92.0), "at most 1"),
            (json!("0.9"), "a fraction or curves"),
            (json!([]), "rising input voltage"),
            (curve(vec![point(1.0, 0.9)]), "two points"),
            (
                curve(vec![point(1.0, 0.9), point(1.0, 0.8)]),
                "rising current",
            ),
            (
                curve(vec![point(1.0, 0.9), point(2.0, 90.0)]),
                "outside 0 to 1",
            ),
        ] {
            let error = read(value.clone()).expect_err("refused");
            assert!(error.contains(said), "{value}: {error}");
        }
        for value in [json!(0.92), curves()] {
            let read = read(value.clone()).expect("efficiency");
            assert_eq!(serde_json::to_value(read).expect("json"), value);
        }
    }

    #[test]
    fn working_outside_the_curves_is_said() {
        let Ok(Efficiency::Curves(curves)) = read(curves()) else {
            panic!("curves");
        };
        for inside in [at(5.0, 0.0), at(4.8, 3.0), at(12.5, 1.0)] {
            assert_eq!(outside(&curves, &inside), None);
        }
        assert_eq!(
            outside(&curves, &at(24.0, 1.0)).as_deref(),
            Some(
                "runs from 24.00 V, and its efficiency curves are for 5 to 12 V: \
                 its loss is that of the nearest."
            )
        );
        assert_eq!(
            outside(&curves[..1], &at(5.0, 3.5)).as_deref(),
            Some(
                "gives 3.50 A, and its efficiency curve ends at 3.00 A: \
                 its loss past that is a guess."
            )
        );
    }
}
