//! Where each part's heat comes from (sim-adr-0023), beside the tree's other
//! derived facts in [`crate::tree`]: an analysis's explicit source, else
//! `part_facts.dissipation_w`, else its loads (rail voltage times current),
//! else its converters' loss. What the tree cannot say is a [`HeatGap`],
//! never a zero.

use crate::{Converter, HeatSource, OffCurve, OverRated, SimSetup};
use std::collections::{BTreeMap, BTreeSet};

/// `HeatOrigin`: the rule that gave a part's heat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeatOrigin {
    Override,
    Dissipation,
    Loads,
    Converter,
}

impl HeatOrigin {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Override => "override",
            Self::Dissipation => "dissipation",
            Self::Loads => "loads",
            Self::Converter => "converter",
        }
    }
}

/// One part's heat.
#[derive(Clone, Debug, PartialEq)]
pub struct PartHeat {
    /// `board_id:refdes`.
    pub component: String,
    pub power_w: f64,
    pub origin: HeatOrigin,
    /// Provenance keys of the facts the value rests on.
    pub facts: Vec<String>,
}

/// Heat the tree implies but cannot give: `fact` (a provenance-style path) is
/// missing.
#[derive(Clone, Debug, PartialEq)]
pub struct HeatGap {
    /// The part, or the load that names none.
    pub subject: String,
    pub fact: String,
}

/// A converter's operating point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OperatingPoint {
    pub input_v: f64,
    pub output_v: f64,
    pub output_a: f64,
}

/// Heat of the parts, and what is missing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TreeHeat {
    pub parts: Vec<PartHeat>,
    pub gaps: Vec<HeatGap>,
    /// Converters asked for more than they can give.
    pub over_rated: Vec<OverRated>,
    /// Converters working where their efficiency curves do not reach.
    pub off_curve: Vec<OffCurve>,
}

impl Converter {
    pub(crate) fn is_linear(&self) -> bool {
        self.kind.as_deref() == Some("linear")
    }

    /// Heat at `at`, watts. Switching: by its [`crate::Efficiency`]. Linear: the dropped voltage times the output
    /// current, plus the quiescent current times the input voltage. `None`
    /// for a switching converter without an efficiency.
    #[must_use]
    pub fn loss_w(&self, at: &OperatingPoint) -> Option<f64> {
        if self.is_linear() {
            let quiescent = self.quiescent_current_a.unwrap_or(0.0);
            let dropped = (at.input_v.abs() - at.output_v.abs()).max(0.0);
            return Some(dropped * at.output_a.abs() + quiescent * at.input_v.abs());
        }
        Some(self.efficiency.as_ref()?.loss_w(at))
    }

    /// Input current at `at`, amperes; `None` as [`Self::loss_w`].
    fn input_a(&self, at: &OperatingPoint) -> Option<f64> {
        if self.is_linear() {
            return Some(at.output_a + self.quiescent_current_a.unwrap_or(0.0));
        }
        let efficiency = self.efficiency.as_ref()?;
        (at.input_v > 0.0).then(|| efficiency.input_a(at))
    }
}

impl SimSetup {
    /// The rail `converter`'s output holds.
    #[must_use]
    pub fn output_rail(&self, converter: &Converter) -> Option<&str> {
        self.sources
            .iter()
            .find(|s| s.id == converter.output_source)
            .map(|s| s.rail.as_str())
    }

    /// `converter`'s operating point from the tree alone: the rails' nominal
    /// voltages (behind a part that joins two rails, what it leaves of the
    /// first), and the output rail's loads and the inputs of the converters
    /// it feeds, shared equally by the rail's sources. `None` when a rail is
    /// missing, a downstream converter has no efficiency, or the tree loops.
    #[must_use]
    pub fn tree_point(&self, converter: &Converter) -> Option<OperatingPoint> {
        self.point_within(converter, self.converters.len())
    }

    /// The current `converter` takes from its input rail, by
    /// [`Self::tree_point`]; `None` as there, or without an efficiency.
    #[must_use]
    pub fn converter_input_a(&self, converter: &Converter) -> Option<f64> {
        converter.input_a(&self.tree_point(converter)?)
    }

    fn point_within(&self, converter: &Converter, depth: usize) -> Option<OperatingPoint> {
        let rail = self.output_rail(converter)?;
        let mut current = 0.0;
        for load in self.loads.iter().filter(|l| l.rail == rail) {
            current += load.current_a;
        }
        for next in self.converters.iter().filter(|c| c.input_rail == rail) {
            current += next.input_a(&self.point_within(next, depth.checked_sub(1)?)?)?;
        }
        let sources = self.sources.iter().filter(|s| s.rail == rail).count();
        let output_a = current / sources.max(1) as f64;
        let input_v = self.rail(&converter.input_rail)?.voltage_v;
        Some(OperatingPoint {
            input_v,
            output_v: match self.link(converter) {
                Some(link) => input_v - input_v.signum() * link.resistance_ohm * output_a,
                None => self.rail(rail)?.voltage_v,
            },
            output_a,
        })
    }

    /// Provenance keys of what sets `converter`'s output current.
    pub(crate) fn output_facts(&self, converter: &Converter) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(rail) = self.output_rail(converter) {
            self.current_facts(rail, &mut BTreeSet::new(), &mut out);
        }
        out
    }

    /// Provenance keys of the loads on `rail` and below it.
    fn current_facts(&self, rail: &str, seen: &mut BTreeSet<String>, out: &mut Vec<String>) {
        if !seen.insert(rail.to_owned()) {
            return;
        }
        for load in self.loads.iter().filter(|l| l.rail == rail) {
            out.push(format!("loads/{}/current_a", load.id));
        }
        for next in self.converters.iter().filter(|c| c.input_rail == rail) {
            out.push(self.loss_fact(next));
            if let Some(rail) = self.output_rail(next) {
                self.current_facts(rail, seen, out);
            }
        }
    }

    /// The heat of every part the tree or `overrides` gives any. Converters
    /// named in `solved` (a DC solve's operating points) use those; the rest
    /// [`Self::tree_point`].
    #[must_use]
    pub fn part_heat(
        &self,
        overrides: &[HeatSource],
        solved: &BTreeMap<String, OperatingPoint>,
    ) -> TreeHeat {
        let mut out = TreeHeat {
            over_rated: self.over_rated(solved),
            off_curve: self.off_curve(solved),
            ..TreeHeat::default()
        };
        let mut done = BTreeSet::new();
        for source in overrides {
            done.insert(source.component.clone());
            out.parts.push(PartHeat {
                component: source.component.clone(),
                power_w: source.power_w,
                origin: HeatOrigin::Override,
                facts: Vec::new(),
            });
        }
        for (component, facts) in self.part_facts.iter().flatten() {
            let Some(power_w) = facts.dissipation_w else {
                continue;
            };
            if done.insert(component.clone()) {
                out.parts.push(PartHeat {
                    component: component.clone(),
                    power_w,
                    origin: HeatOrigin::Dissipation,
                    facts: vec![format!("part_facts/{component}/dissipation_w")],
                });
            }
        }
        self.load_heat(&mut done, &mut out);
        self.converter_heat(solved, &done, &mut out);
        out
    }

    fn load_heat(&self, done: &mut BTreeSet<String>, out: &mut TreeHeat) {
        let mut sums: BTreeMap<&str, (f64, Vec<String>)> = BTreeMap::new();
        for load in self.loads.iter().filter(|l| l.current_a > 0.0) {
            let Some(component) = load.component.as_deref() else {
                out.gaps.push(HeatGap {
                    subject: load.id.clone(),
                    fact: format!("loads/{}/component", load.id),
                });
                continue;
            };
            let Some(rail) = self.rail(&load.rail) else {
                continue;
            };
            let entry = sums.entry(component).or_default();
            entry.0 += rail.voltage_v.abs() * load.current_a;
            entry.1.push(format!("loads/{}/current_a", load.id));
            let voltage = format!("rails/{}/voltage_v", rail.id);
            if !entry.1.contains(&voltage) {
                entry.1.push(voltage);
            }
        }
        for (component, (power_w, facts)) in sums {
            if done.insert(component.to_owned()) {
                out.parts.push(PartHeat {
                    component: component.to_owned(),
                    power_w,
                    origin: HeatOrigin::Loads,
                    facts,
                });
            }
        }
    }

    fn converter_heat(
        &self,
        solved: &BTreeMap<String, OperatingPoint>,
        done: &BTreeSet<String>,
        out: &mut TreeHeat,
    ) {
        let mut sums: BTreeMap<String, (f64, Vec<String>)> = BTreeMap::new();
        for converter in &self.converters {
            let link = self.link(converter);
            let whole = || vec![(converter.component.clone(), 1.0)];
            let mut parts = link.map_or_else(whole, |l| l.parts);
            parts.retain(|(part, _)| !done.contains(part));
            if parts.is_empty() {
                continue;
            }
            let point = solved
                .get(&converter.id)
                .copied()
                .or_else(|| self.tree_point(converter));
            let Some(loss) = point.and_then(|p| converter.loss_w(&p)) else {
                out.gaps.push(HeatGap {
                    subject: converter.component.clone(),
                    fact: format!("converters/{}/efficiency", converter.id),
                });
                continue;
            };
            for (part, share) in parts {
                let entry = sums.entry(part).or_default();
                entry.0 += loss * share;
                entry.1.push(self.loss_fact(converter));
                entry.1.extend(self.output_facts(converter));
            }
        }
        // A part with one converter unknown is unknown, not part-known.
        for gap in &out.gaps {
            sums.remove(gap.subject.as_str());
        }
        for (component, (power_w, facts)) in sums {
            out.parts.push(PartHeat {
                component,
                power_w,
                origin: HeatOrigin::Converter,
                facts,
            });
        }
    }

    /// The fact a converter's loss rests on besides its load.
    fn loss_fact(&self, converter: &Converter) -> String {
        if self.link(converter).is_some() {
            return format!("components/{}/model", converter.component);
        }
        let field = if converter.is_linear() {
            "quiescent_current_a"
        } else {
            "efficiency"
        };
        format!("converters/{}/{field}", converter.id)
    }

    /// Those of `facts` whose provenance is `assumed`.
    #[must_use]
    pub fn assumed(&self, facts: &[String]) -> Vec<String> {
        let assumed = |key: &&String| {
            self.provenance
                .as_ref()
                .and_then(|p| p.get(*key))
                .is_some_and(|p| p.source == "assumed")
        };
        let mut out: Vec<String> = facts.iter().filter(assumed).cloned().collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// 12 V feeds a 90 % buck to 3.3 V, whose rail feeds U1 and an LDO to
    /// 1.8 V for U2; U1 also draws from 1.8 V.
    fn setup() -> SimSetup {
        serde_json::from_value(json!({
            "schema": "prism.sim.setup", "version": "a0", "name": "heat",
            "bundle": {"board_id": "main"},
            "rails": [
                {"id": "12v", "net": "main:12V", "voltage_v": 12.0},
                {"id": "3v3", "net": "main:3V3", "voltage_v": 3.3},
                {"id": "1v8", "net": "main:1V8", "voltage_v": 1.8}],
            "terminals": [],
            "sources": [
                {"id": "in", "rail": "12v", "terminal": "t"},
                {"id": "buck-out", "rail": "3v3", "terminal": "t"},
                {"id": "ldo-out", "rail": "1v8", "terminal": "t"}],
            "loads": [
                {"id": "u1-io", "rail": "3v3", "terminal": "t", "current_a": 0.5,
                 "distribution": "uniform", "component": "main:U1"},
                {"id": "u1-core", "rail": "1v8", "terminal": "t", "current_a": 0.25,
                 "distribution": "uniform", "component": "main:U1"},
                {"id": "u2", "rail": "1v8", "terminal": "t", "current_a": 0.15,
                 "distribution": "uniform", "component": "main:U2"}],
            "converters": [
                {"id": "buck", "component": "main:U5", "input_rail": "12v",
                 "input_terminal": "t", "output_source": "buck-out", "efficiency": 0.9},
                {"id": "ldo", "component": "main:U6", "input_rail": "3v3", "kind": "linear",
                 "input_terminal": "t", "output_source": "ldo-out",
                 "quiescent_current_a": 0.01}],
            "part_facts": {"main:U2": {"dissipation_w": 0.05}},
            "provenance": {"converters/buck/efficiency": {"source": "assumed"},
                "loads/u2/current_a": {"source": "assumed"},
                "loads/u1-io/current_a": {"source": "datasheet"}},
            "analyses": []
        }))
        .expect("setup")
    }

    fn of<'a>(heat: &'a TreeHeat, part: &str) -> &'a PartHeat {
        heat.parts
            .iter()
            .find(|p| p.component == part)
            .expect("part")
    }

    #[test]
    fn each_rule_gives_the_hand_computed_watts() {
        let s = setup();
        let heat = s.part_heat(&[], &BTreeMap::new());
        assert_eq!(heat.parts.len(), 4);
        assert!(heat.gaps.is_empty());
        let close = |part: &str, w: f64, origin| {
            let p = of(&heat, part);
            assert!((p.power_w - w).abs() < 1e-12, "{part}: {}", p.power_w);
            assert_eq!(p.origin, origin);
        };
        // Stated heat wins over the load's 0.27 W.
        close("main:U2", 0.05, HeatOrigin::Dissipation);
        // 3.3 x 0.5 + 1.8 x 0.25.
        close("main:U1", 2.1, HeatOrigin::Loads);
        // (3.3 - 1.8) x 0.4 + 0.01 x 3.3.
        close("main:U6", 0.633, HeatOrigin::Converter);
        // The buck feeds 0.5 A and the LDO's 0.41 A: 3.003 W x (1/0.9 - 1).
        close("main:U5", 3.003 / 9.0, HeatOrigin::Converter);
        assert_eq!(
            s.assumed(&of(&heat, "main:U5").facts),
            ["converters/buck/efficiency", "loads/u2/current_a"]
        );
        assert!(s.assumed(&of(&heat, "main:U1").facts).is_empty());
    }

    #[test]
    fn a_solved_point_and_an_override_win() {
        let s = setup();
        let solved = BTreeMap::from([(
            "ldo".to_owned(),
            OperatingPoint {
                input_v: 3.2,
                output_v: 1.8,
                output_a: 0.5,
            },
        )]);
        let source = HeatSource {
            component: "main:U1".into(),
            power_w: 7.0,
            compact_model: None,
        };
        let heat = s.part_heat(&[source], &solved);
        assert!((of(&heat, "main:U6").power_w - 0.732).abs() < 1e-12);
        assert_eq!(of(&heat, "main:U1").power_w, 7.0);
        assert_eq!(of(&heat, "main:U1").origin, HeatOrigin::Override);
    }

    #[test]
    fn a_missing_fact_is_a_gap_and_a_loop_ends() {
        let mut s = setup();
        s.converters[0].efficiency = None;
        s.loads[2].component = None;
        s.part_facts = None;
        let heat = s.part_heat(&[], &BTreeMap::new());
        let facts: Vec<&str> = heat.gaps.iter().map(|g| g.fact.as_str()).collect();
        assert_eq!(facts, ["loads/u2/component", "converters/buck/efficiency"]);
        assert!(!heat.parts.iter().any(|p| p.component == "main:U5"));
        // The LDO feeding its own input rail.
        s.sources[2].rail = "3v3".into();
        assert_eq!(s.tree_point(&s.converters[1]), None);
    }

    #[test]
    fn equal_rail_linear_switch_never_produces_negative_heat() {
        let s = setup();
        let ldo = &s.converters[1];
        let at = OperatingPoint {
            input_v: 11.997,
            output_v: 12.0,
            output_a: 1.0,
        };
        let loss = ldo.loss_w(&at).expect("loss");
        assert!(loss >= 0.0, "expected non-negative loss, got {loss}");
    }
}
