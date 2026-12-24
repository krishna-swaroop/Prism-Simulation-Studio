//! Currents of a finished `dc-drop` run against the ratings the power tree
//! gives: a converter's output current and where its efficiency curves end, and the current a connector or an
//! output inductor passes on.

use dc_grid::engine::Run;
use sim_contracts::{Finding, OperatingPoint, SimSetup, amperes, split_pin_ref, split_ref};
use std::collections::BTreeMap;

/// Every rating passed, the furthest first, then the curves left.
pub fn findings(run: &Run, setup: &SimSetup) -> Vec<Finding> {
    let points: BTreeMap<String, OperatingPoint> = run
        .solution
        .couplings
        .iter()
        .map(|c| (c.id.clone(), OperatingPoint::from(c)))
        .collect();
    let so = "the drops behind it may not be what the board shows";
    let mut out: Vec<Finding> = setup
        .over_rated(&points)
        .iter()
        // The rest of the tree was not solved here.
        .filter(|o| points.contains_key(&o.converter))
        .map(|o| o.finding("dc", None, so))
        .collect();
    let supplied: BTreeMap<&str, f64> = run
        .supplies
        .iter()
        .zip(&run.solution.supply_current_a)
        .map(|(s, current)| (s.pads.id.as_str(), *current))
        .collect();
    out.extend(carriers(setup, &supplied));
    let margin = |f: &Finding| f.margin_pct.unwrap_or(f64::INFINITY);
    out.sort_by(|a, b| margin(a).total_cmp(&margin(b)));
    let off = setup.off_curve(&points).into_iter();
    let off = off.filter(|o| points.contains_key(&o.converter));
    out.extend(off.map(|o| o.finding("dc", None)));
    out
}

/// The rated parts that pass on more than their rating: what they take in as
/// loads or give out as sources of the rails `supplied` names.
fn carriers(setup: &SimSetup, supplied: &BTreeMap<&str, f64>) -> Vec<Finding> {
    let rated = setup.part_facts.iter().flatten();
    let rated = rated.filter_map(|(part, facts)| Some((part, facts.max_current_a?)));
    let solved = |rail: &str| {
        let mut sources = setup.sources.iter().filter(|s| s.rail == rail);
        sources.any(|s| supplied.contains_key(s.id.as_str()))
    };
    let mut out = Vec::new();
    for (part, limit) in rated {
        let on = |component: Option<&String>, terminal: &str| match component {
            Some(own) if own == part => true,
            _ => setup.terminal(terminal).is_some_and(|t| {
                let mut pins = t.positive.iter().filter_map(|p| split_pin_ref(p));
                pins.any(|(board, refdes, _)| split_ref(part) == Some((board, refdes)))
            }),
        };
        let sources = setup.sources.iter();
        let sources = sources.filter(|s| on(s.component.as_ref(), &s.terminal));
        let given: f64 = sources
            .clone()
            .filter_map(|s| supplied.get(s.id.as_str()))
            .sum();
        let loads = setup.loads.iter().filter(|l| solved(&l.rail));
        let loads = loads.filter(|l| on(l.component.as_ref(), &l.terminal));
        let taken: f64 = loads.clone().map(|l| l.current_a).sum();
        let current = given.max(taken);
        if current > limit {
            let mut rails: Vec<&String> = sources
                .clone()
                .filter(|s| supplied.contains_key(s.id.as_str()))
                .map(|s| &s.rail)
                .chain(loads.map(|l| &l.rail))
                .collect();
            rails.dedup();
            let rail = <[&String; 1]>::try_from(rails).ok().map(|[r]| r.clone());
            out.push(Finding {
                rail,
                ..over(part, current, limit)
            });
        }
    }
    out
}

fn over(part: &str, current: f64, limit: f64) -> Finding {
    let refdes = split_ref(part).map_or(part, |(_, r)| r);
    Finding {
        check: "dc".into(),
        kind: "part-over-current".into(),
        severity: "fail".into(),
        text: format!(
            "{refdes} carries {}; it is rated for {}.",
            amperes(current),
            amperes(limit)
        ),
        value: Some(current),
        limit: Some(limit),
        unit: Some("A".into()),
        margin_pct: Some(100.0 * (limit - current) / limit),
        objects: vec![part.to_owned()],
        ..Finding::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_connector_and_an_inductor_are_held_to_what_they_carry() {
        let setup: SimSetup = serde_json::from_value(json!({
            "schema": "prism.sim.setup", "version": "a0", "name": "x",
            "bundle": {"board_id": "main"},
            "rails": [{"id": "v", "net": "main:V", "voltage_v": 5.0},
                      {"id": "other", "net": "main:O", "voltage_v": 5.0}],
            "terminals": [{"id": "l1", "positive": ["main:L1.2"], "reference": []},
                          {"id": "j2", "positive": ["main:J2.1"], "reference": []}],
            "sources": [{"id": "in", "rail": "v", "terminal": "l1"},
                        {"id": "off", "rail": "other", "terminal": "j2", "component": "main:J2"}],
            "loads": [
                {"id": "a", "rail": "v", "terminal": "j2", "current_a": 1.0,
                 "distribution": "uniform", "component": "main:J2"},
                {"id": "b", "rail": "v", "terminal": "j2", "current_a": 0.5,
                 "distribution": "uniform", "component": "main:J2"},
                {"id": "c", "rail": "other", "terminal": "j2", "current_a": 9.0,
                 "distribution": "uniform", "component": "main:J2"}],
            "part_facts": {"main:J2": {"max_current_a": 1.2}, "main:L1": {"max_current_a": 1.4},
                           "main:L10": {"max_current_a": 0.1}},
            "analyses": []}))
        .expect("setup");
        let found = carriers(&setup, &BTreeMap::from([("in", 1.5)]));
        let said: Vec<&str> = found.iter().map(|f| f.text.as_str()).collect();
        assert_eq!(
            said,
            [
                "J2 carries 1.50 A; it is rated for 1.20 A.",
                "L1 carries 1.50 A; it is rated for 1.40 A."
            ]
        );
        assert_eq!(found[0].rail.as_deref(), Some("v"));
        assert_eq!(carriers(&setup, &BTreeMap::from([("in", 1.0)])).len(), 1);
    }
}
