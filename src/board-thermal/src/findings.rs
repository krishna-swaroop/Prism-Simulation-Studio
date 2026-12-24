//! What a thermal run tells the user: parts and a board over their limits
//! and what heats them, loads that fail only once the copper is hot, and
//! heat that is assumed or missing.

use crate::engine::Solved;
use crate::heating;
use crate::parts::Part;
use crate::record::{Crossing, Record, hottest_of};
use crate::report::{Temperatures, judge};
use sim_contracts::{FieldPoint, Finding, LoadResult, OverRated, SimSetup};
use std::collections::{BTreeMap, BTreeSet};

/// Sources named in a text; the rest are summed.
const NAMED_SOURCES: usize = 3;
/// Share of the rise below which a source is not named.
const NAMED_SHARE: f64 = 0.05;
/// A cycle whose temperatures still move by more than this from one time round
/// to the next has not settled, K.
const SETTLED_K: f64 = 1.0;
/// Where tin-silver-copper solder starts to melt, C.
const SOLDER_MELTS_C: f64 = 217.0;

fn finding(kind: &str, severity: &str, text: String, objects: Vec<String>) -> Finding {
    Finding {
        check: "thermal".into(),
        kind: kind.into(),
        severity: severity.into(),
        text,
        objects,
        ..Finding::default()
    }
}

/// `value` against `limit`, C.
fn measured(mut f: Finding, value: f64, limit: f64) -> Finding {
    f.value = Some(value);
    f.limit = Some(limit);
    f.unit = Some("degC".into());
    if limit != 0.0 {
        f.margin_pct = Some(100.0 * (limit - value) / limit.abs());
    }
    f
}

/// The furthest past its limit first.
fn worst_first(findings: &mut [Finding]) {
    let margin = |f: &Finding| f.margin_pct.unwrap_or(f64::INFINITY);
    findings.sort_by(|a, b| margin(a).total_cmp(&margin(b)));
}

/// Every finding of a solved analysis, the parts at `at`.
#[must_use]
pub fn all(s: &Solved<'_>, at: &[Temperatures]) -> Vec<Finding> {
    let mut hot = Vec::new();
    for (index, (part, t)) in s.parts.iter().zip(at).enumerate() {
        hot.extend(over_limit(s, index, part, t));
    }
    worst_first(&mut hot);
    // What makes the temperatures themselves doubtful comes before them.
    let mut out = over_rated(s);
    out.extend(off_curve(s));
    out.extend(past_solder(s, at));
    out.extend(hot);
    out.push(board(s));
    if let Some(run) = s.over_time {
        out.extend(over_time(&run.record, &run.start));
    }
    if let Some(dc) = s.dc {
        out.extend(hot_loads(s.setup, &dc.cold.loads, &dc.hot.loads));
    }
    out.extend(s.parts.iter().filter_map(|p| assumed(s.setup, p)));
    out.extend(missing(s));
    for (part, t) in s.parts.iter().zip(at) {
        out.extend(no_model(part, t));
    }
    out
}

/// Converters over their rating, each where it is worst: as the setup
/// stands or in a phase.
fn over_rated(s: &Solved<'_>) -> Vec<Finding> {
    let phases = s.over_time.map_or(&[][..], |run| &run.over_rated);
    let stands = s.heat.over_rated.iter().map(|o| (None, o));
    let within = phases.iter().map(|(phase, o)| (Some(&**phase), o));
    let mut worst: BTreeMap<&str, (Option<&str>, &OverRated)> = BTreeMap::new();
    for (phase, own) in stands.chain(within) {
        let known = worst.get(own.converter.as_str());
        if known.is_none_or(|k| own.output_a > k.1.output_a) {
            worst.insert(&own.converter, (phase, own));
        }
    }
    let so = "these temperatures may not be reached";
    let found = worst
        .values()
        .map(|(phase, o)| o.finding("thermal", *phase, so));
    let mut out: Vec<Finding> = found.collect();
    worst_first(&mut out);
    out
}

/// Converters outside their efficiency curves, each once: as the setup stands,
/// else in the first phase it happens in.
fn off_curve(s: &Solved<'_>) -> Vec<Finding> {
    let phases = s.over_time.map_or(&[][..], |run| &run.off_curve);
    let stands = s.heat.off_curve.iter().map(|o| (None, o));
    let within = phases.iter().map(|(phase, o)| (Some(&**phase), o));
    let mut said = BTreeSet::new();
    stands
        .chain(within)
        .filter(|(_, o)| said.insert(&*o.converter))
        .map(|(phase, o)| o.finding("thermal", phase))
        .collect()
}

/// A board hotter than its solder survives: the sign of a wrong load, limit
/// or thermal model more often than of a board that hot.
fn past_solder(s: &Solved<'_>, at: &[Temperatures]) -> Option<Finding> {
    let settled = (s.model.hottest(&s.steady.temperature_c).1, s.parts);
    let run = s.over_time.map(|run| &run.record);
    let timed = run.map(|r| (r.board().0.board_c, &r.parts[..]));
    let timed = timed.filter(|t| t.0 > settled.0);
    let (value, parts) = timed.unwrap_or(settled);
    if value <= SOLDER_MELTS_C {
        return None;
    }
    let peak = |i: usize| match run.filter(|_| timed.is_some()) {
        Some(record) => hottest_of(&record.peak(i).at),
        None => hottest_of(&at[i]),
    };
    let heated = (0..parts.len()).filter(|&i| parts[i].power_w.is_some_and(|p| p > 0.0));
    let hottest = heated.max_by(|&a, &b| peak(a).total_cmp(&peak(b)));
    let check = hottest.map_or_else(String::new, |i| {
        let (name, power) = (&parts[i].refdes, parts[i].power_w.unwrap_or(0.0));
        format!(" {name} is the hottest part, with {power:.2} W: check its load and rating.")
    });
    let text = format!(
        "The board would reach {value:.0} °C, and lead-free solder melts at {SOLDER_MELTS_C:.0} \
         °C.{check}"
    );
    let objects = hottest.map(|i| parts[i].reference.clone());
    let f = finding(
        "past-solder-melting",
        "warn",
        text,
        objects.into_iter().collect(),
    );
    Some(measured(f, value, SOLDER_MELTS_C))
}

/// The place of `node` on the board with `value`.
fn point(s: &Solved<'_>, node: usize, value: f64) -> FieldPoint {
    let model = s.model;
    let (row, cell) = (node / model.net.cells, node % model.net.cells);
    let c = &model.mesh.cells[cell];
    let [x_m, y_m] = model
        .mesh
        .grid
        .at(c.level)
        .cell_centre(c.cell[0], c.cell[1]);
    FieldPoint {
        x_m,
        y_m,
        slice_key: Some(model.mesh.rows[row].slice().to_owned()),
        value: Some(value),
        axis_value: None,
        refs: None,
    }
}

fn over_limit(s: &Solved<'_>, index: usize, part: &Part, t: &Temperatures) -> Option<Finding> {
    let judged = judge(part, t);
    let (what, value, limit) = judged.worst.filter(|_| judged.verdict == "fail")?;
    let placed = &s.model.placed[index];
    let own = match what {
        "junction" => placed.junction,
        _ => placed.case,
    };
    // Without a node of its own the part is at least as hot as the board.
    let bound = if own.is_some() { "" } else { "at least " };
    let node = own.or_else(|| {
        let t = &s.steady.temperature_c;
        let under = placed.footprint.iter().map(|f| f.0);
        under.max_by(|&a, &b| t[a].total_cmp(&t[b]))
    })?;
    let why = heating(s, node, value);
    let text = format!(
        "{}'s {what} reaches {bound}{value:.1} °C, {:.1} °C over its {limit:.0} °C limit.{why}",
        part.refdes,
        value - limit
    );
    let mut f = finding("part-too-hot", "fail", text, vec![part.reference.clone()]);
    let [x0, y0, x1, y1] = placed.footprint_m;
    f.at = Some(FieldPoint {
        x_m: 0.5 * (x0 + x1),
        y_m: 0.5 * (y0 + y1),
        slice_key: Some(s.model.mesh.rows[placed.row].slice().to_owned()),
        value: Some(value),
        axis_value: None,
        refs: None,
    });
    f.assumptions = keys(s.setup.assumed(&part.facts));
    Some(measured(f, value, limit))
}

/// The board's hottest place: a failure over the board limit, else what
/// heats it.
fn board(s: &Solved<'_>) -> Finding {
    let (node, value) = s.model.hottest(&s.steady.temperature_c);
    let limit = s.setup.limits.as_ref().and_then(|l| l.board_c);
    let why = heating(s, node, value);
    let mut f = match limit.filter(|l| value > *l) {
        Some(l) => {
            let text = format!(
                "The board reaches {value:.1} °C, {:.1} °C over its {l:.0} °C limit.{why}",
                value - l
            );
            measured(finding("board-too-hot", "fail", text, Vec::new()), value, l)
        }
        None => {
            let text = format!("The board is hottest at {value:.1} °C.{why}");
            let mut f = finding("board-hottest", "info", text, Vec::new());
            f.value = Some(value);
            f.unit = Some("degC".into());
            f
        }
    };
    f.objects = near(s, node);
    f.at = Some(point(s, node, value));
    f
}

/// A time for a text: 3.3 ms, 4.56 s, 90 s, 6 min, 2.5 h.
fn span(t_s: f64) -> String {
    let (scale, unit) = match t_s {
        t if t > 0.0 && t < 0.1 => (1e-3, "ms"),
        t if t < 120.0 => (1.0, "s"),
        t if t < 7200.0 => (60.0, "min"),
        _ => (3600.0, "h"),
    };
    let t = t_s / scale;
    let digits = if t > 0.0 {
        2 - t.log10().floor() as i32
    } else {
        0
    };
    let text = format!("{t:.*}", usize::try_from(digits).unwrap_or(0));
    let text = match text.contains('.') {
        true => text.trim_end_matches('0').trim_end_matches('.'),
        false => &text,
    };
    format!("{text} {unit}")
}

/// `who` passes `limit` at `over` and gets to `value` at `t_s`.
fn passes(
    record: &Record,
    who: &str,
    over: &Crossing,
    (value, limit, t_s): (f64, f64, f64),
) -> String {
    let phase = &record.names[over.phase];
    let when = if over.t_s > 0.0 {
        format!(
            "passes its {limit:.0} °C limit {} in, during {phase}",
            span(over.t_s)
        )
    } else {
        format!("is over its {limit:.0} °C limit from the start")
    };
    format!(
        "{who} {when}, and peaks at {value:.1} °C after {}.",
        span(t_s)
    )
}

/// What passes its limit on the way through the phases, and when; the
/// board's hottest moment; and a cycle that has not settled.
fn over_time(record: &Record, start: &str) -> Vec<Finding> {
    let mut out = Vec::new();
    for (index, part) in record.parts.iter().enumerate() {
        let peak = record.peak(index);
        let judged = judge(part, &peak.at);
        let (Some(over), Some((what, value, limit))) = (peak.over, judged.worst) else {
            continue;
        };
        let who = format!("{}'s {what}", part.refdes);
        let text = passes(record, &who, &over, (value, limit, peak.t_s));
        let objects = vec![part.reference.clone()];
        let mut f = finding("part-too-hot-over-time", "fail", text, objects);
        f.at_s = Some(over.t_s);
        out.push(measured(f, value, limit));
    }
    worst_first(&mut out);
    let (top, over) = record.board();
    let mut f = match (over, record.limit_c) {
        (Some(over), Some(limit)) => {
            let text = passes(record, "The board", &over, (top.board_c, limit, top.t_s));
            let mut f = finding("board-too-hot-over-time", "fail", text, Vec::new());
            f.at_s = Some(over.t_s);
            measured(f, top.board_c, limit)
        }
        _ => {
            let text = format!(
                "Through the phases the board is hottest at {:.1} °C, after {}, during {}.",
                top.board_c,
                span(top.t_s),
                record.names[top.phase]
            );
            finding("board-hottest-over-time", "info", text, Vec::new())
        }
    };
    if f.value.is_none() {
        f.value = Some(top.board_c);
        f.unit = Some("degC".into());
        f.at_s = Some(top.t_s);
    }
    out.push(f);
    out.extend(record.drift_k().filter(|d| *d > SETTLED_K).map(|drift| {
        let advice = if start == "average" {
            "repeat it more often"
        } else {
            "repeat it more often, or start from the average"
        };
        let text = format!(
            "The cycle has not settled: temperatures moved by {drift:.1} K from the last time \
             round but one to the last; {advice}."
        );
        let mut f = finding("cycle-not-settled", "warn", text, Vec::new());
        f.value = Some(drift);
        f.unit = Some("K".into());
        f
    }));
    out
}

/// The parts over `node`'s column.
fn near(s: &Solved<'_>, node: usize) -> Vec<String> {
    let column = node % s.model.net.cells;
    let over = |i: usize| {
        let mut under = s.model.placed[i].footprint.iter();
        under.any(|f| f.0 % s.model.net.cells == column)
    };
    (0..s.parts.len())
        .filter(|&i| over(i))
        .map(|i| s.parts[i].reference.clone())
        .collect()
}

/// What makes `node` hot, as a sentence: each part's and the copper's share
/// of its rise above ambient.
fn heating(s: &Solved<'_>, node: usize, value: f64) -> String {
    let rise = value - s.environment.ambient_c;
    if rise <= 0.0 {
        return String::new();
    }
    let Some(sources) = heating::of(s, &[node]).and_then(|mut all| all.pop()) else {
        return String::new();
    };
    let own = s.parts.iter().zip(&sources.by_part_k);
    let mut shares: Vec<(String, f64)> = own
        .map(|(part, k)| (format!("{}'s heat", part.refdes), k / rise))
        .collect();
    shares.push(("copper loss".into(), sources.by_copper_k / rise));
    shares.sort_by(|a, b| b.1.total_cmp(&a.1));
    let named: Vec<String> = shares
        .iter()
        .take(NAMED_SOURCES)
        .filter(|x| x.1 >= NAMED_SHARE)
        .map(|(name, share)| format!("{name} {:.0} %", 100.0 * share))
        .collect();
    if named.is_empty() {
        return String::new();
    }
    format!(" Of the rise above ambient: {}.", named.join(", "))
}

/// A load's voltage against its rail: `None` without a limit, else the
/// margin (negative is a violation) and the limit it is to, V.
fn load_margin(setup: &SimSetup, load: &LoadResult) -> Option<(f64, f64, f64)> {
    let rail = setup.rail(load.rail.as_deref()?)?;
    let (low, high) = (load.min_voltage_v, load.max_voltage_v);
    let sign = rail.voltage_v.signum();
    // The end nearer zero is the one the drop has moved.
    let worst = if sign < 0.0 { high } else { low };
    let [min, max] = rail.band_v();
    let drop = rail.dc_drop_v().map(|d| rail.voltage_v - sign * d);
    [
        min.map(|m| (low - m, low, m)),
        max.map(|m| (m - high, high, m)),
        drop.map(|limit| (sign * (worst - limit), worst, limit)),
    ]
    .into_iter()
    .flatten()
    .min_by(|a, b| a.0.total_cmp(&b.0))
}

/// Loads within their rail's limits on cold copper and outside them hot.
fn hot_loads(setup: &SimSetup, cold: &[LoadResult], hot: &[LoadResult]) -> Vec<Finding> {
    let mut out = Vec::new();
    for load in hot {
        let before = cold.iter().find(|c| c.load == load.load);
        let before = before.and_then(|c| load_margin(setup, c));
        let (Some((was, was_v, _)), Some((is, volts, limit))) = (before, load_margin(setup, load))
        else {
            continue;
        };
        if was < 0.0 || is >= 0.0 {
            continue;
        }
        let text = format!(
            "Load {} gets {volts:.4} V once the copper is hot, past its {limit:.4} V limit; at \
             the DC analysis's temperature it gets {was_v:.4} V and passes.",
            load.load
        );
        let part = setup.loads.iter().find(|l| l.id == load.load);
        let part = part.and_then(|l| l.component.clone());
        let mut f = finding("load-fails-hot", "fail", text, part.into_iter().collect());
        f.load = Some(load.load.clone());
        f.rail.clone_from(&load.rail);
        f.value = Some(volts);
        f.limit = Some(limit);
        f.unit = Some("V".into());
        f.margin_pct = (limit != 0.0).then(|| 100.0 * is / limit.abs());
        out.push(f);
    }
    out
}

fn keys(list: Vec<String>) -> Option<Vec<String>> {
    (!list.is_empty()).then_some(list)
}

/// A part whose heat rests on a value marked assumed.
fn assumed(setup: &SimSetup, part: &Part) -> Option<Finding> {
    let power = part.power_w.filter(|p| *p > 0.0)?;
    let facts = keys(setup.assumed(&part.facts))?;
    let text = format!(
        "{}'s heat, {power:.3} W, rests on {} assumed value{}.",
        part.refdes,
        facts.len(),
        if facts.len() == 1 { "" } else { "s" }
    );
    let mut f = finding("heat-assumed", "warn", text, vec![part.reference.clone()]);
    f.value = Some(power);
    f.unit = Some("W".into());
    f.assumptions = Some(facts);
    Some(f)
}

/// Heat the setup does not give: parts the tree or a limit names whose heat
/// is unknown, and loads that name no part.
fn missing(s: &Solved<'_>) -> Vec<Finding> {
    let gap = |subject: &str| s.heat.gaps.iter().find(|g| g.subject == subject);
    let mut out: Vec<Finding> = s
        .parts
        .iter()
        .filter(|p| p.power_w.is_none())
        .map(|p| {
            let fact = gap(&p.reference).map_or_else(
                || format!("part_facts/{}/dissipation_w", p.reference),
                |g| g.fact.clone(),
            );
            let text = format!(
                "How much heat {} gives off is not known, so it was solved with none; give {fact}.",
                p.refdes
            );
            finding("heat-unknown", "warn", text, vec![p.reference.clone()])
        })
        .collect();
    let placed = |subject: &str| s.parts.iter().any(|p| p.reference == subject);
    for g in s.heat.gaps.iter().filter(|g| !placed(&g.subject)) {
        let load = s.setup.loads.iter().find(|l| l.id == g.subject);
        let text = match load {
            Some(load) => format!(
                "Load {} names no part, so its heat is not on the board; give {}.",
                load.id, g.fact
            ),
            None => format!(
                "How much heat {} gives off is not known, so it was solved with none; give {}.",
                g.subject, g.fact
            ),
        };
        let objects = if load.is_some() {
            Vec::new()
        } else {
            vec![g.subject.clone()]
        };
        let mut f = finding("heat-unknown", "warn", text, objects);
        f.load = load.map(|l| l.id.clone());
        out.push(f);
    }
    out
}

/// A part with a limit and heat that cannot be judged for want of a
/// thermal model.
fn no_model(part: &Part, t: &Temperatures) -> Option<Finding> {
    part.power_w.filter(|p| *p > 0.0)?;
    let judged = judge(part, t);
    let (what, value, limit) = judged.worst.filter(|_| judged.verdict == "unjudged")?;
    let text = format!(
        "{}'s {what} cannot be judged: the board under it is at {value:.1} °C, within the \
         {limit:.0} °C limit, but how far the part is above the board needs \
         part_facts/{}/thermal.",
        part.refdes, part.reference
    );
    let f = finding("part-unjudged", "warn", text, vec![part.reference.clone()]);
    Some(measured(f, value, limit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn load(min: f64) -> LoadResult {
        LoadResult {
            load: "core".into(),
            rail: Some("1v".into()),
            min_voltage_v: min,
            max_voltage_v: min,
            max_drop_v: 1.0 - min,
            supply_drop_v: None,
            return_drop_v: None,
        }
    }

    #[test]
    fn times_read_as_people_say_them() {
        let said = [0.0, 0.0033, 0.452, 7.083, 60.0, 360.0, 9000.0].map(span);
        assert_eq!(
            said,
            [
                "0 s", "3.3 ms", "0.452 s", "7.08 s", "60 s", "6 min", "2.5 h"
            ]
        );
    }

    #[test]
    fn a_load_that_passes_cold_and_fails_hot_is_found_and_no_other() {
        let setup: SimSetup = serde_json::from_value(json!({
            "schema": "prism.sim.setup", "version": "a0", "name": "x",
            "bundle": {"board_id": "main"},
            "rails": [{"id": "1v", "net": "main:V", "voltage_v": 1.0,
                       "limits": {"dc_drop_pct": 3.0}}],
            "loads": [{"id": "core", "rail": "1v", "terminal": "t", "current_a": 1.0,
                       "distribution": "uniform", "component": "main:U1"}],
            "analyses": []}))
        .expect("setup");
        let found = hot_loads(&setup, &[load(0.975)], &[load(0.965)]);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].kind, "load-fails-hot");
        assert!((found[0].limit.expect("limit") - 0.97).abs() < 1e-12);
        assert_eq!(found[0].objects, ["main:U1"]);
        assert!(hot_loads(&setup, &[load(0.96)], &[load(0.95)]).is_empty());
        assert!(hot_loads(&setup, &[load(0.99)], &[load(0.98)]).is_empty());
    }
}
