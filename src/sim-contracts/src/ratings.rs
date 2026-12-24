//! Converters asked for more output current than they are rated for. What
//! such a converter does, limit its current, fold back or shut down, no
//! engine models, so every answer that rests on it is of a state the board
//! does not get to.

use crate::{Converter, Finding, OperatingPoint, SimSetup};
use std::collections::BTreeMap;

/// A converter over its rating.
#[derive(Clone, Debug, PartialEq)]
pub struct OverRated {
    pub converter: String,
    /// `board_id:refdes`.
    pub component: String,
    /// The rail it feeds.
    pub rail: Option<String>,
    pub output_a: f64,
    pub rated_a: f64,
    /// Those of the facts it rests on that are assumed.
    pub assumed: Vec<String>,
}

/// A current for a text: 25 mA, 0.60 A, 12.0 A.
#[must_use]
pub fn amperes(a: f64) -> String {
    match a.abs() {
        size if size < 0.1 => format!("{:.0} mA", a * 1e3),
        size if size < 10.0 => format!("{a:.2} A"),
        _ => format!("{a:.1} A"),
    }
}

impl OverRated {
    /// The finding of `check`; `during` names the phase it is in, `so` says
    /// what that means for the check's own answers.
    #[must_use]
    pub fn finding(&self, check: &str, during: Option<&str>, so: &str) -> Finding {
        let part = crate::split_ref(&self.component).map_or(&*self.component, |(_, r)| r);
        let during = during.map_or_else(String::new, |phase| format!(" during {phase}"));
        Finding {
            check: check.into(),
            kind: "converter-over-rated".into(),
            severity: "fail".into(),
            text: format!(
                "{part} would have to give {}{during}, over the {} it is rated for. Past \
                 that it may limit its current or shut down, so {so}.",
                amperes(self.output_a),
                amperes(self.rated_a)
            ),
            rail: self.rail.clone(),
            value: Some(self.output_a),
            limit: Some(self.rated_a),
            unit: Some("A".into()),
            margin_pct: Some(100.0 * (self.rated_a - self.output_a) / self.rated_a),
            objects: vec![self.component.clone()],
            assumptions: (!self.assumed.is_empty()).then(|| self.assumed.clone()),
            ..Finding::default()
        }
    }
}

impl SimSetup {
    /// The converters over their rating, at the operating points of `solved`
    /// and the rest at [`Self::tree_point`].
    #[must_use]
    pub fn over_rated(&self, solved: &BTreeMap<String, OperatingPoint>) -> Vec<OverRated> {
        let over = |converter: &Converter| {
            let rated_a = converter.max_output_current_a?;
            let solved = solved.get(&converter.id).copied();
            let output_a = solved.or_else(|| self.tree_point(converter))?.output_a;
            let key = format!("converters/{}/max_output_current_a", converter.id);
            let mut facts = self.output_facts(converter);
            facts.push(key);
            (output_a > rated_a).then(|| OverRated {
                converter: converter.id.clone(),
                component: converter.component.clone(),
                rail: self.output_rail(converter).map(str::to_owned),
                output_a,
                rated_a,
                assumed: self.assumed(&facts),
            })
        };
        self.converters.iter().filter_map(over).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn setup(rated_a: f64) -> SimSetup {
        serde_json::from_value(json!({
            "schema": "prism.sim.setup", "version": "a0", "name": "x",
            "bundle": {"board_id": "main"},
            "rails": [{"id": "in", "net": "main:IN", "voltage_v": 3.3},
                      {"id": "out", "net": "main:OUT", "voltage_v": 1.1}],
            "sources": [{"id": "s", "rail": "in", "terminal": "t"},
                        {"id": "u4", "rail": "out", "terminal": "t"}],
            "loads": [{"id": "core", "rail": "out", "terminal": "t", "current_a": 0.6,
                       "distribution": "uniform"}],
            "converters": [{"id": "ldo", "component": "main:U4", "input_rail": "in",
                            "input_terminal": "t", "output_source": "u4", "kind": "linear",
                            "max_output_current_a": rated_a}],
            "provenance": {"loads/core/current_a": {"source": "assumed"}},
            "analyses": []}))
        .expect("setup")
    }

    #[test]
    fn a_converter_is_over_its_rating_by_the_tree_or_by_a_solve() {
        let none = BTreeMap::new();
        assert!(setup(0.6).over_rated(&none).is_empty());
        let found = setup(0.3).over_rated(&none);
        assert_eq!(found.len(), 1);
        let f = found[0].finding("thermal", Some("overload"), "x is not reached");
        assert_eq!(
            f.text,
            "U4 would have to give 0.60 A during overload, over the 0.30 A it is rated for. \
             Past that it may limit its current or shut down, so x is not reached."
        );
        assert_eq!(f.rail.as_deref(), Some("out"));
        assert_eq!(f.assumptions, Some(vec!["loads/core/current_a".into()]));
        assert!((f.margin_pct.expect("margin") + 100.0).abs() < 1e-9);
        let point = OperatingPoint {
            input_v: 3.3,
            output_v: 1.1,
            output_a: 0.7,
        };
        let solved = BTreeMap::from([("ldo".to_owned(), point)]);
        assert_eq!(setup(0.6).over_rated(&solved).len(), 1);
    }

    #[test]
    fn currents_read_as_people_say_them() {
        let said = [0.025, 0.3, 2.0, 12.0].map(amperes);
        assert_eq!(said, ["25 mA", "0.30 A", "2.00 A", "12.0 A"]);
    }
}
