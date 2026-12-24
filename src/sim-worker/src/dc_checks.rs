//! The DC rail checks of a finished `dc-drop` run: `dc_grid::checks` asked with
//! the power tree's limits, written as the contract's `DcChecks`. Only the
//! tree sets limits; what has none is listed and left unjudged.

use dc_grid::checks::budget::{self, Basis, SideBudget};
use dc_grid::checks::fixes::{self, Change, FirstOrderFix, FixOptions};
use dc_grid::checks::hotspots::{self, Hotspot, HotspotOptions, TopPeaks};
use dc_grid::checks::limits::Limits;
use dc_grid::checks::verdict::{self, LoadVerdict, Verdict};
use dc_grid::checks::vias::{self, HoleCheck, ViaGroupOptions};
use dc_grid::engine::Run;
use sim_contracts::{
    DcChecks, DcHotSpot, DcLoadCheck, DcViaCheck, DropBudget, DropShare, FieldPoint, Finding, Fix,
    SimSetup,
};
use std::collections::BTreeMap;

/// Share of the worst drop a proposed fix must save.
const LEAST_SAVING: f64 = 0.05;
/// Hot spots looked for when the board has no density limit.
const TOP_PEAKS: TopPeaks = TopPeaks {
    count: 5,
    floor: 0.5,
};
/// Hot spots and passing vias listed at most; every failing via is listed.
const LISTED: usize = 50;
/// Parts of a drop budget below this share are left out.
const SMALL_SHARE: f64 = 1e-3;
/// Vias closer than this work in parallel, metres.
const PARALLEL_M: f64 = 2e-3;
/// A via with this many times its group's mean current is crowded.
const CROWDED: f64 = 1.5;
/// How much wider a widening fix makes the copper.
const WIDEN: f64 = 1.5;
/// Fixes given with one finding.
const FIXES: usize = 5;
/// A/m² in an A/mm².
const PER_MM2: f64 = 1e6;

const HOTSPOTS: HotspotOptions = HotspotOptions {
    top: Some(TOP_PEAKS),
    skip_under_contacts: true,
};
const GROUPS: ViaGroupOptions = ViaGroupOptions {
    max_distance_m: PARALLEL_M,
    overload_multiple: CROWDED,
};

/// The tree's limits as the checks take them.
fn limits(setup: &SimSetup) -> Limits {
    let board = setup.limits.clone().unwrap_or_default();
    let mut out = Limits {
        max_current_density_a_per_m2: board.current_density_a_per_mm2.map(|j| j * PER_MM2),
        max_via_current_a_default: board.via_current_a,
        ..Limits::default()
    };
    for rail in &setup.rails {
        if let Some(v) = rail.dc_drop_v() {
            out.max_drop.insert(rail.id.clone(), v);
        }
    }
    let draws = setup.loads.iter().map(|l| (&l.id, &l.rail));
    let inputs = setup.converters.iter().map(|c| (&c.id, &c.input_rail));
    for (id, rail) in draws.chain(inputs) {
        let Some(rail) = setup.rail(rail) else {
            continue;
        };
        let [low, high] = rail.band_v();
        // the end of the band nearer 0 V, as a magnitude
        if let Some(v) = if rail.voltage_v < 0.0 { high } else { low } {
            out.min_load_voltage.insert(id.clone(), v.abs());
        }
    }
    out
}

fn verdict_name(v: Verdict) -> String {
    match v {
        Verdict::Pass => "pass",
        Verdict::Fail => "fail",
        Verdict::Unjudged => "unjudged",
    }
    .into()
}

/// A copper slice as the board's layer: `copper.in1` is `In1.Cu`.
fn layer_name(slice: &str) -> String {
    match slice.strip_prefix("copper.") {
        Some("front") => "F.Cu".into(),
        Some("back") => "B.Cu".into(),
        Some(inner) if inner.starts_with("in") => format!("I{}.Cu", &inner[1..]),
        _ => slice.into(),
    }
}

fn point(at_m: [f64; 2], slice: Option<&str>, value: Option<f64>) -> FieldPoint {
    FieldPoint {
        x_m: at_m[0],
        y_m: at_m[1],
        slice_key: slice.map(str::to_owned),
        value,
        axis_value: None,
        refs: None,
    }
}

/// What the checks of one run share.
struct Ctx<'a> {
    run: &'a Run,
    setup: &'a SimSetup,
    limits: Limits,
    board: &'a str,
}

impl Ctx<'_> {
    fn load(&self, v: &LoadVerdict) -> DcLoadCheck {
        DcLoadCheck {
            load: v.load.clone(),
            rail: v.rail.clone(),
            voltage_v: v.worst_pin_voltage_v,
            drop_v: v.worst_pin_drop_v,
            supply_drop_v: v.worst_pin_drop_v - v.return_drop_v,
            return_drop_v: v.return_drop_v,
            limit_drop_v: v.drop.limit,
            min_v: v.voltage.limit,
            margin_v: [v.voltage.margin, v.drop.margin]
                .into_iter()
                .flatten()
                .reduce(f64::min),
            verdict: verdict_name(v.verdict),
            worst_pin: Some(format!("{}:{}", self.board, v.worst_pin)),
        }
    }

    /// The drop budget of `v`, largest part first.
    fn budget(
        &self,
        v: &LoadVerdict,
        holes: &BTreeMap<u32, [f64; 2]>,
    ) -> Result<DropBudget, String> {
        let b = budget::budget(self.run, self.setup, &v.load)?;
        let total = b.mean_drop_v();
        let mut items = self.shares("supply", &b.supply, total, holes);
        if let Some(back) = &b.return_side {
            items.extend(self.shares("return", back, total, holes));
        }
        items.retain(|i| i.share.abs() >= SMALL_SHARE);
        items.sort_by(|a, b| b.share.total_cmp(&a.share));
        Ok(DropBudget {
            rail: b.rail,
            load: Some(b.load),
            items,
        })
    }

    fn shares(
        &self,
        path: &str,
        side: &SideBudget,
        total: f64,
        holes: &BTreeMap<u32, [f64; 2]>,
    ) -> Vec<DropShare> {
        let item = |kind: &str, name: String, volts: f64, at: Option<FieldPoint>| DropShare {
            kind: kind.into(),
            path: path.into(),
            name,
            drop_v: Some(volts),
            share: if total == 0.0 { 0.0 } else { volts / total },
            at,
        };
        let copper = side
            .copper
            .iter()
            .map(|c| item("copper", c.layer.clone(), c.volts_v, None));
        let vias = side.vias.iter().map(|h| {
            let at = holes.get(&h.hole).map(|&p| point(p, None, None));
            item("via", self.hole(h.hole), h.volts_v, at)
        });
        let series = side
            .series
            .iter()
            .map(|s| item("series", s.element.clone(), s.volts_v, None));
        copper.chain(vias).chain(series).collect()
    }

    fn hole(&self, hole: u32) -> String {
        format!("{}:hole-{hole}", self.board)
    }

    fn net(&self, net: &str) -> String {
        format!("{}:{net}", self.board)
    }

    fn fix(&self, f: &FirstOrderFix, before: f64) -> Fix {
        let saved = -f.predicted_change_v * 1e3;
        let whose = match &f.basis {
            Basis::LoadDrop => "about",
            Basis::RailPower { .. } => "on average for the loads sharing this copper, about",
        };
        let (kind, text, objects) = match &f.change {
            Change::Widen { .. } => (
                "widen",
                format!(
                    "Widen {} on {} {:.1} times here: {whose} {saved:.2} mV less drop.",
                    f.net,
                    f.layers
                        .iter()
                        .map(|l| layer_name(l))
                        .collect::<Vec<_>>()
                        .join(", "),
                    f.factor
                ),
                vec![self.net(&f.net)],
            ),
            Change::AddVia { holes } => (
                "add-via",
                format!(
                    "Add a {} via beside the {} here: {whose} {saved:.2} mV less drop.",
                    f.net,
                    if holes.len() == 1 {
                        "one".to_owned()
                    } else {
                        holes.len().to_string()
                    }
                ),
                holes.iter().map(|&h| self.hole(h)).collect(),
            ),
        };
        Fix {
            kind: kind.into(),
            objects,
            text,
            value: Some(before + f.predicted_change_v),
            estimate: true,
        }
    }

    /// Findings on the loads: one per failed limit, and the largest drop
    /// when nothing fails, so its fixes are still given.
    /// The findings on the loads, with the best fixes of the worst; what kept
    /// the fixes from being found goes to `left_out`.
    fn load_findings(&self, loads: &[LoadVerdict], left_out: &mut Vec<String>) -> Vec<Finding> {
        let Some(worst) = fixes::worst_load(loads) else {
            return Vec::new();
        };
        let options = FixOptions {
            widen_factor: WIDEN,
            hotspot: HOTSPOTS,
            via_groups: GROUPS,
        };
        // fixes look at the highest peaks, not only copper over a limit
        let no_density = Limits {
            max_current_density_a_per_m2: None,
            ..self.limits.clone()
        };
        let mut best = fixes::fixes(self.run, self.setup, &no_density, &options)
            .map(|found| found.fixes)
            .unwrap_or_else(|why| {
                left_out.push(why);
                Vec::new()
            });
        let least = LEAST_SAVING * worst.worst_pin_drop_v.abs();
        best.retain(|f| -f.predicted_change_v > least);
        best.truncate(FIXES);
        let mut out = Vec::new();
        for v in loads {
            let own = if v.load == worst.load { &best[..] } else { &[] };
            out.extend(self.failed(v, own));
        }
        if !loads.iter().any(|v| v.verdict == Verdict::Fail) {
            out.push(self.drop_finding(worst, "largest-drop", "info", &best));
        }
        out
    }

    fn failed(&self, v: &LoadVerdict, best: &[FirstOrderFix]) -> Vec<Finding> {
        let mut out = Vec::new();
        if v.drop.verdict == Verdict::Fail {
            out.push(self.drop_finding(v, "drop-over-limit", "fail", best));
        }
        if v.voltage.verdict == Verdict::Fail {
            let min = v.voltage.limit.unwrap_or_default();
            out.push(Finding {
                kind: "load-under-voltage".into(),
                severity: "fail".into(),
                text: format!(
                    "{} gets {:.4} V, below its minimum of {min:.4} V.",
                    v.worst_pin, v.worst_pin_voltage_v
                ),
                value: Some(v.worst_pin_voltage_v),
                limit: v.voltage.limit,
                margin_pct: v.voltage.margin_pct,
                ..self.about(v)
            });
        }
        out
    }

    fn drop_finding(
        &self,
        v: &LoadVerdict,
        kind: &str,
        severity: &str,
        best: &[FirstOrderFix],
    ) -> Finding {
        let drop = v.worst_pin_drop_v;
        let against = v.drop.limit.map_or_else(
            || "it has no limit".to_owned(),
            |l| format!("its limit is {:.1} mV", l * 1e3),
        );
        Finding {
            kind: kind.into(),
            severity: severity.into(),
            text: format!(
                "{} loses {:.1} mV on the way from its supply; {against}.",
                v.worst_pin,
                drop * 1e3,
            ),
            value: Some(drop),
            limit: v.drop.limit,
            margin_pct: v.drop.margin_pct,
            fixes: best.iter().map(|f| self.fix(f, drop)).collect(),
            ..self.about(v)
        }
    }

    /// A finding on `v`, its text and values still to fill in.
    fn about(&self, v: &LoadVerdict) -> Finding {
        Finding {
            check: "dc".into(),
            rail: Some(v.rail.clone()),
            load: Some(v.load.clone()),
            unit: Some("V".into()),
            objects: vec![format!("{}:{}", self.board, v.worst_pin)],
            ..Finding::default()
        }
    }

    fn hot_spot(&self, h: &Hotspot) -> DcHotSpot {
        DcHotSpot {
            net: self.net(&h.net),
            slice_key: h.layer.clone(),
            peak_a_per_mm2: h.peak_density_a_per_m2 / PER_MM2,
            mean_a_per_mm2: h.mean_density_a_per_m2 / PER_MM2,
            area_mm2: h.area_m2 * PER_MM2,
            width_mm: h.width_estimate_m * 1e3,
            current_a: h.current_a,
            at: point(h.peak_at_m, Some(&h.layer), None),
            limit_a_per_mm2: self
                .limits
                .max_current_density_a_per_m2
                .map(|j| j / PER_MM2),
            verdict: verdict_name(h.verdict),
        }
    }

    fn hot_finding(&self, h: &DcHotSpot) -> Finding {
        let limit = h.limit_a_per_mm2;
        let net = crate::pi_engine::net(&h.net);
        let fix = limit.filter(|&l| l > 0.0).map(|l| {
            let width = h.width_mm * h.peak_a_per_mm2 / l;
            Fix {
                kind: "widen".into(),
                objects: vec![h.net.clone()],
                text: format!("Widen {net} here to about {width:.2} mm of copper."),
                value: Some(l),
                estimate: true,
            }
        });
        Finding {
            check: "dc".into(),
            kind: "current-density-over-limit".into(),
            severity: "fail".into(),
            text: format!(
                "{} on {} carries {:.2} A through about {:.2} mm of copper: {:.1} A/mm² against a \
                 limit of {:.1}.",
                net,
                layer_name(&h.slice_key),
                h.current_a,
                h.width_mm,
                h.peak_a_per_mm2,
                limit.unwrap_or_default()
            ),
            value: Some(h.peak_a_per_mm2),
            limit,
            unit: Some("A/mm²".into()),
            margin_pct: margin_pct(h.peak_a_per_mm2, limit),
            at: Some(h.at.clone()),
            objects: vec![h.net.clone()],
            fixes: fix.into_iter().collect(),
            ..Finding::default()
        }
    }

    /// The vias whose current is known: every failing one, then the
    /// busiest.
    fn vias(&self, holes: &[HoleCheck]) -> Result<Vec<DcViaCheck>, String> {
        let crowding: BTreeMap<u32, f64> = vias::parallel_groups(self.run, &GROUPS)?
            .iter()
            .filter(|g| g.holes.len() > 1 && g.mean_current_a > 0.0)
            .flat_map(|g| {
                let mean = g.mean_current_a;
                g.holes.iter().map(move |h| (h.hole, h.current_a / mean))
            })
            .collect();
        let mut out: Vec<DcViaCheck> = holes
            .iter()
            .filter_map(|h| {
                Some(DcViaCheck {
                    operation_index: h.hole,
                    net: self.net(&h.net),
                    at: point(h.position_m?, None, None),
                    current_a: h.current_a.filter(|&i| i > 0.0)?,
                    limit_a: h.current.limit,
                    crowding: crowding.get(&h.hole).copied(),
                    verdict: verdict_name(h.current.verdict),
                })
            })
            .collect();
        out.sort_by(|a, b| {
            let failed = |v: &DcViaCheck| v.verdict != "fail";
            failed(a)
                .cmp(&failed(b))
                .then(b.current_a.total_cmp(&a.current_a))
        });
        let failing = out.iter().filter(|v| v.verdict == "fail").count();
        out.truncate(failing.max(LISTED));
        Ok(out)
    }

    fn via_finding(&self, v: &DcViaCheck) -> Finding {
        let hole = self.hole(v.operation_index);
        // enough equal vias to share the current within the limit
        let more = v
            .limit_a
            .filter(|&l| l > 0.0)
            .map(|l| (v.current_a / l).ceil() - 1.0);
        let fix = more.map(|n| Fix {
            kind: "add-via".into(),
            objects: vec![hole.clone()],
            text: format!("Add {n:.0} more like it beside it."),
            value: Some(v.current_a / (n + 1.0)),
            estimate: true,
        });
        Finding {
            check: "dc".into(),
            kind: "via-over-current".into(),
            severity: "fail".into(),
            text: format!(
                "A via of {} carries {:.2} A; the limit is {:.2} A.",
                crate::pi_engine::net(&v.net),
                v.current_a,
                v.limit_a.unwrap_or_default()
            ),
            value: Some(v.current_a),
            limit: v.limit_a,
            unit: Some("A".into()),
            margin_pct: margin_pct(v.current_a, v.limit_a),
            at: Some(v.at.clone()),
            objects: vec![hole, v.net.clone()],
            fixes: fix.into_iter().collect(),
            ..Finding::default()
        }
    }
}

/// Distance of `value` to the most it may be, percent of that.
fn margin_pct(value: f64, limit: Option<f64>) -> Option<f64> {
    limit.filter(|&l| l > 0.0).map(|l| 100.0 * (l - value) / l)
}

/// Judges `run` by the setup's power tree; with the checks, what was left out
/// of them and why: a drop that cannot be divided is still judged.
///
/// # Errors
/// What a check could not do, in words.
pub fn checks(run: &Run, setup: &SimSetup) -> Result<(DcChecks, Vec<String>), String> {
    let ctx = Ctx {
        run,
        setup,
        limits: limits(setup),
        board: &setup.bundle.board_id,
    };
    let verdicts = verdict::verdicts(run, setup, &ctx.limits)?;
    let holes = vias::hole_checks(run, &ctx.limits)?;
    let at: BTreeMap<u32, [f64; 2]> = holes
        .iter()
        .filter_map(|h| Some((h.hole, h.position_m?)))
        .collect();
    let (mut budgets, mut left_out) = (Vec::new(), Vec::new());
    for rail in &setup.rails {
        let on: Vec<LoadVerdict> = verdicts
            .iter()
            .filter(|v| v.rail == rail.id)
            .cloned()
            .collect();
        if let Some(worst) = fixes::worst_load(&on) {
            match ctx.budget(worst, &at) {
                Ok(budget) => budgets.push(budget),
                Err(why) => left_out.push(why),
            }
        }
    }
    let mut spots = hotspots::hotspots(run, &ctx.limits, &HOTSPOTS)?;
    spots.truncate(LISTED);
    let hot_spots: Vec<DcHotSpot> = spots.iter().map(|h| ctx.hot_spot(h)).collect();
    let vias = ctx.vias(&holes)?;
    let mut findings = ctx.load_findings(&verdicts, &mut left_out);
    let failed = |v: &str| v == "fail";
    findings.extend(
        hot_spots
            .iter()
            .filter(|h| failed(&h.verdict))
            .map(|h| ctx.hot_finding(h)),
    );
    findings.extend(
        vias.iter()
            .filter(|v| failed(&v.verdict))
            .map(|v| ctx.via_finding(v)),
    );
    findings.extend(crate::dc_ratings::findings(run, setup));
    left_out.sort_unstable();
    left_out.dedup();
    let checks = DcChecks {
        loads: verdicts.iter().map(|v| ctx.load(v)).collect(),
        budgets,
        hot_spots,
        vias,
        findings,
    };
    Ok((checks, left_out))
}

#[cfg(test)]
mod tests {
    use super::layer_name;

    #[test]
    fn copper_slices_go_by_the_boards_layer_names() {
        let names = ["copper.front", "copper.in12", "copper.back", "dielectric.1"].map(layer_name);
        assert_eq!(names, ["F.Cu", "In12.Cu", "B.Cu", "dielectric.1"]);
    }
}
