//! Converters that are only parts joining two rails (a shunt, a 0 Ω
//! resistor, a fuse): a `linear` converter whose parts have a series model.

use crate::{Converter, DeviceModelSnapshot, SimSetup, split_pin_ref};
use std::collections::BTreeSet;

/// The least resistance a part is taken to have, Ω: a net tie's is not
/// nothing, and a run reads its current from the voltage across it.
const LEAST_OHM: f64 = 1e-6;

/// The parts that join a converter's two rails side by side.
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    /// Of all parts in parallel, Ω.
    pub resistance_ohm: f64,
    /// `board_id:refdes` and its share of the current, which is also its
    /// share of the heat.
    pub parts: Vec<(String, f64)>,
}

impl SimSetup {
    /// What joins `converter`'s rails, when only parts do and their
    /// resistance is known; `None` for a regulator.
    #[must_use]
    pub fn link(&self, converter: &Converter) -> Option<Link> {
        if !converter.is_linear() {
            return None;
        }
        let models = self.components().ok()?;
        let siemens = |part: String| {
            let model = models.get(&part)?.model.as_ref()?;
            let ohm = DeviceModelSnapshot::series_resistance(model)?;
            Some((part, 1.0 / ohm.max(LEAST_OHM)))
        };
        let parts: Vec<_> = self
            .across(converter)
            .into_iter()
            .filter_map(siemens)
            .collect();
        let total: f64 = parts.iter().map(|(_, g)| g).sum();
        (total > 0.0).then(|| Link {
            resistance_ohm: 1.0 / total,
            parts: parts.into_iter().map(|(p, g)| (p, g / total)).collect(),
        })
    }

    /// `converter`'s part and those with pads in both its terminals.
    fn across(&self, converter: &Converter) -> BTreeSet<String> {
        let at = |terminal: &str| -> BTreeSet<String> {
            let pins = self.terminal(terminal).map(|t| t.positive.as_slice());
            let part = |pin: &String| {
                let (board, part, _) = split_pin_ref(pin)?;
                Some(format!("{board}:{part}"))
            };
            pins.unwrap_or_default().iter().filter_map(part).collect()
        };
        let source = self
            .sources
            .iter()
            .find(|s| s.id == converter.output_source);
        let after = source.map(|s| at(&s.terminal)).unwrap_or_default();
        let mut out = &at(&converter.input_terminal) & &after;
        out.insert(converter.component.clone());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeMap;

    /// 5 V passes two shunts side by side to a rail that draws 3 A.
    fn setup(sign: f64) -> SimSetup {
        let shunt = |ohm: f64| {
            json!({"source": "override", "model": {"kind": "shunt",
                "ac": {"kind": "series", "resistance_ohm": ohm, "inductance_h": 0.0}}})
        };
        serde_json::from_value(json!({
            "schema": "prism.sim.setup", "version": "a0", "name": "link",
            "bundle": {"board_id": "main"},
            "components": {"main:R1": shunt(0.01), "main:R2": shunt(0.02), "main:R3": shunt(1.0)},
            "rails": [
                {"id": "in", "net": "main:VIN", "voltage_v": 5.0 * sign},
                {"id": "out", "net": "main:VOUT", "voltage_v": 5.0 * sign}],
            "terminals": [
                {"id": "a", "positive": ["main:R1.1", "main:R2.1"], "reference": []},
                {"id": "b", "positive": ["main:R1.2", "main:R2.2", "main:R3.1"], "reference": []}],
            "sources": [
                {"id": "supply", "rail": "in", "terminal": "a"},
                {"id": "behind", "rail": "out", "terminal": "b"}],
            "loads": [{"id": "u1", "rail": "out", "terminal": "b", "current_a": 3.0,
                "distribution": "uniform", "component": "main:U1"}],
            "converters": [{"id": "r1", "component": "main:R1", "input_rail": "in",
                "input_terminal": "a", "output_source": "behind", "kind": "linear"}],
            "analyses": []
        }))
        .expect("setup")
    }

    #[test]
    fn parts_side_by_side_share_the_current_and_the_heat() {
        for sign in [1.0, -1.0] {
            let s = setup(sign);
            let link = s.link(&s.converters[0]).expect("link");
            assert!((link.resistance_ohm - 0.02 / 3.0).abs() < 1e-12);
            let of = |part: &str| link.parts.iter().find(|p| p.0 == part).expect("part").1;
            assert_eq!(link.parts.len(), 2, "R3 is on one rail only");
            assert!((of("main:R1") - 2.0 / 3.0).abs() < 1e-12);
            let heat = s.part_heat(&[], &BTreeMap::new());
            let w = |part: &str| {
                let found = heat.parts.iter().find(|p| p.component == part);
                found.expect("heat").power_w
            };
            // 2 A in 10 mΩ and 1 A in 20 mΩ
            assert!((w("main:R1") - 0.04).abs() < 1e-9, "{}", w("main:R1"));
            assert!((w("main:R2") - 0.02).abs() < 1e-9);
        }
    }

    #[test]
    fn a_regulator_or_an_unmodelled_part_is_no_link() {
        let mut s = setup(1.0);
        s.converters[0].kind = Some("switching".into());
        assert_eq!(s.link(&s.converters[0]), None);
        s.converters[0].kind = Some("linear".into());
        s.other.remove("components");
        assert_eq!(s.link(&s.converters[0]), None);
    }
}
