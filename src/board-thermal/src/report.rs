//! The result contract's summary of a solved analysis.

use crate::engine::Solved;
use crate::findings;
use crate::heating;
use crate::model::{self, Model};
use crate::mounts;
use crate::network::Face;
use crate::parts::Part;
use board_model::poly::Region;
use sim_contracts::{
    ComponentTemperature, EnergyBalance, FaceCoefficients, NetTemperature, SinkHeat,
    ThermalCoupling, ThermalSummary,
};
use std::collections::BTreeMap;

/// A part against its limits.
#[derive(Clone, Debug, PartialEq)]
pub struct Judged {
    /// The limit nearest to being passed (or passed most): what it is on,
    /// the temperature there, and the limit, C.
    pub worst: Option<(&'static str, f64, f64)>,
    /// `pass`, `fail` or `unjudged`.
    pub verdict: &'static str,
}

/// A part's temperatures, C.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Temperatures {
    pub junction: Option<f64>,
    pub case: Option<f64>,
    pub board: f64,
}

impl Temperatures {
    /// Of placed part `index` of `model` at node temperatures `t`.
    #[must_use]
    pub fn of(model: &Model, index: usize, t: &[f64]) -> Self {
        let placed = &model.placed[index];
        Self {
            junction: placed.junction.map(|n| t[n]),
            case: placed.case.map(|n| t[n]),
            board: model::under(placed, t),
        }
    }
}

/// Judges `part` at `t`. Each limited temperature is known between a lower
/// and an upper bound: exactly for a node of the part's model; for a part
/// without one, at least the board under it, and no more than that only when
/// it gives off no heat. Over a limit at the lower bound fails; within it at
/// the upper bound passes; anything else is unjudged.
#[must_use]
pub fn judge(part: &Part, t: &Temperatures) -> Judged {
    let known = part.power_w.is_some();
    let still = part.power_w == Some(0.0);
    let bounds = |own: Option<f64>, upper: Option<f64>| {
        let low = own.unwrap_or(t.board);
        let high = own.or(upper).or(still.then_some(t.board));
        (low, high.filter(|_| known).unwrap_or(f64::INFINITY))
    };
    let limits = [
        (
            "junction",
            part.limits.max_junction_c,
            bounds(t.junction, None),
        ),
        // Heat leaves through the case, so it is no hotter than the junction.
        ("case", part.limits.max_case_c, bounds(t.case, t.junction)),
    ];
    let mut worst: Option<(&'static str, f64, f64)> = None;
    let (mut over, mut within) = (false, true);
    for (what, limit, (low, high)) in limits {
        let Some(limit) = limit else { continue };
        over |= low > limit;
        within &= high <= limit;
        if worst.is_none_or(|(_, at, l)| limit - low < l - at) {
            worst = Some((what, low, limit));
        }
    }
    let verdict = match worst {
        Some(_) if over => "fail",
        Some(_) if within => "pass",
        _ => "unjudged",
    };
    Judged { worst, verdict }
}

fn component(part: &Part, t: &Temperatures) -> ComponentTemperature {
    let judged = judge(part, t);
    ComponentTemperature {
        component: part.reference.clone(),
        model: part.model_name().into(),
        case_c: t.case,
        junction_c: t.junction,
        board_c: Some(t.board),
        power_w: part.power_w,
        heat_from: part.origin.map(|o| o.as_str().to_owned()),
        margin_k: judged.worst.map(|(_, at, limit)| limit - at),
        verdict: Some(judged.verdict.into()),
    }
}

/// Mean coefficients over each face of the board, by area; faces that lose
/// no heat are left out.
fn faces(s: &Solved<'_>) -> Vec<FaceCoefficients> {
    let net = &s.model.net.network;
    let mut sums: BTreeMap<&str, (f64, f64, f64)> = BTreeMap::new();
    for (surface, &(hc, hr)) in net.surfaces.iter().zip(&s.steady.coefficients) {
        let name = match surface.face {
            Face::Top => "top",
            Face::Bottom => "bottom",
            Face::Edge if s.environment.edges.is_live() => "edges",
            Face::Edge | Face::Case | Face::CaseBottom => continue,
        };
        let entry = sums.entry(name).or_default();
        entry.0 += surface.area_m2;
        entry.1 += surface.area_m2 * hc;
        entry.2 += surface.area_m2 * hr;
    }
    ["top", "bottom", "edges"]
        .iter()
        .filter_map(|&face| {
            let &(area, hc, hr) = sums.get(face)?;
            (area > 0.0).then(|| FaceCoefficients {
                face: face.into(),
                convection_w_per_m2k: hc / area,
                radiation_w_per_m2k: hr / area,
            })
        })
        .collect()
}

/// The heat out through each mount and heatsink; `None` without any.
fn sinks(s: &Solved<'_>) -> Option<Vec<SinkHeat>> {
    let name = |refdes: &str| {
        let part = s.parts.iter().find(|p| p.refdes == refdes);
        part.map_or_else(|| refdes.to_owned(), |p| p.reference.clone())
    };
    let all = mounts::heat(s.model, &s.steady.temperature_c, &name);
    (!all.is_empty()).then_some(all)
}

/// The highest temperature on each net's copper.
fn nets(model: &Model, t: &[f64]) -> Vec<NetTemperature> {
    let mut out: BTreeMap<&str, f64> = BTreeMap::new();
    for (row, net, region) in &model.board.nets {
        let Some(max) = hottest_under(model, (*row, region), t) else {
            continue;
        };
        let entry = out.entry(net).or_insert(f64::MIN);
        *entry = entry.max(max);
    }
    out.into_iter()
        .map(|(net, max_temperature_c)| NetTemperature {
            net: net.to_owned(),
            max_temperature_c,
        })
        .collect()
}

fn hottest_under(model: &Model, (row, region): (usize, &Region), t: &[f64]) -> Option<f64> {
    let cells = crate::components::areas(&model.mesh, region).ok()?;
    cells
        .iter()
        .map(|c| t[model.net.node(row, c.0)])
        .reduce(f64::max)
}

/// The summary, with its findings.
#[must_use]
pub fn summary(s: &Solved<'_>) -> ThermalSummary {
    let t = &s.steady.temperature_c;
    let max_temperature_c = s.model.hottest(t).1;
    let limit = s.setup.limits.as_ref().and_then(|l| l.board_c);
    let balance = &s.steady.balance;
    let at: Vec<Temperatures> = (0..s.parts.len())
        .map(|i| Temperatures::of(s.model, i, t))
        .collect();
    ThermalSummary {
        kind: "thermal".into(),
        ambient_c: s.environment.ambient_c,
        max_temperature_c,
        margin_k: limit.map(|l| l - max_temperature_c),
        verdict: Some(
            match limit {
                Some(l) if max_temperature_c > l => "fail",
                Some(_) => "pass",
                None => "unjudged",
            }
            .into(),
        ),
        energy_balance: EnergyBalance {
            sources_w: balance.source_w,
            losses_w: balance.tie_w + balance.convection_w + balance.radiation_w,
            convection_w: balance.convection_w,
            radiation_w: balance.radiation_w,
            conduction_w: balance.tie_w,
            relative_error: balance.relative_error(),
        },
        components: s
            .parts
            .iter()
            .zip(&at)
            .map(|(p, t)| component(p, t))
            .collect(),
        heating: heating::parts(s),
        nets: Some(nets(s.model, t)),
        faces: faces(s),
        sinks: sinks(s),
        coupling: s.dc.map(|dc| ThermalCoupling {
            iterations: u32::try_from(dc.passes).unwrap_or(u32::MAX),
            converged: true,
            dc: dc.hot.clone(),
        }),
        over_time: s.over_time.map(|r| r.record.summary(&r.start)),
        findings: Some(findings::all(s, &at)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::CompactModel;
    use sim_contracts::PartFacts;

    fn part(power_w: Option<f64>, junction: Option<f64>, case: Option<f64>) -> Part {
        Part {
            reference: "main:U1".into(),
            refdes: "U1".into(),
            power_w,
            origin: None,
            facts: Vec::new(),
            model: CompactModel::Uniform,
            limits: PartFacts {
                max_junction_c: junction,
                max_case_c: case,
                ..PartFacts::default()
            },
        }
    }

    fn at(junction: Option<f64>, case: Option<f64>, board: f64) -> Temperatures {
        Temperatures {
            junction,
            case,
            board,
        }
    }

    #[test]
    fn only_a_known_temperature_within_a_limit_passes() {
        let verdict = |p: &Part, t: &Temperatures| judge(p, t).verdict;
        let exact = at(Some(90.0), Some(80.0), 70.0);
        let limited = |j, c| part(Some(1.0), j, c);
        assert_eq!(verdict(&limited(Some(100.0), None), &exact), "pass");
        assert_eq!(verdict(&limited(Some(85.0), None), &exact), "fail");
        assert_eq!(verdict(&limited(None, None), &exact), "unjudged");
        // The nearer of two limits gives the margin.
        let both = judge(&limited(Some(100.0), Some(85.0)), &exact);
        assert_eq!(both.worst, Some(("case", 80.0, 85.0)));
        // No model: the board is a lower bound only.
        let bare = at(None, None, 70.0);
        assert_eq!(verdict(&limited(Some(100.0), None), &bare), "unjudged");
        assert_eq!(verdict(&limited(Some(65.0), None), &bare), "fail");
        // Without heat of its own the part is at the board's temperature.
        assert_eq!(verdict(&part(Some(0.0), Some(100.0), None), &bare), "pass");
        // Heat unknown: never a pass.
        assert_eq!(verdict(&part(None, Some(100.0), None), &exact), "unjudged");
        assert_eq!(verdict(&part(None, Some(85.0), None), &exact), "fail");
        // A pad-resolved part's case is below its junction.
        let pads = at(Some(90.0), None, 70.0);
        assert_eq!(verdict(&limited(None, Some(95.0)), &pads), "pass");
        assert_eq!(verdict(&limited(None, Some(85.0)), &pads), "unjudged");
    }
}
