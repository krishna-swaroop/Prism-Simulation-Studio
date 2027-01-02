//! The pi-ac result: the summary (loads, parts, modes, couplings,
//! findings) and the curves as series fields.

use crate::Produced;
use crate::pi_engine::{Plan, extraction_summary, load_worst, re_im};
use crate::pi_extract::Extracted;
use pdn::impedance::evaluate::Evaluation;
use pdn::impedance::findings::{Finding, Load, Severity};
use pdn::impedance::modes::{Coupling, Mode};
use pdn::parts::Part;
use sim_contracts::{
    AnalysisSummary, Axis, ComplexSeriesValues, FrequencyBand, PiAcSummary, PiCoupling, PiFinding,
    PiFix, PiLoadSummary, PiMode, PiPartSummary, PiRemoval, Quantity, ResultField, ResultWarning,
    SeriesField, SeriesValues,
};

/// What the summary reads besides the evaluations.
pub(crate) struct Ctx<'a> {
    pub pl: &'a Plan,
    pub ex: &'a Extracted,
    /// Observed ports' names (loads, then probes).
    pub names: &'a [String],
    pub loads: &'a [Load],
    /// Modelled ports' parts, in the evaluation's site order.
    pub site_names: &'a [String],
    pub models: &'a [Option<Part>],
    pub setup: &'a sim_contracts::SimSetup,
}

pub(crate) fn series(
    id: String,
    refs: Vec<String>,
    freqs: &[f64],
    z: &[(f64, pdn::impedance::Complex64)],
) -> ResultField {
    let (re, im) = re_im(z);
    ResultField::Series(SeriesField {
        id,
        quantity: Quantity {
            name: "impedance_ohm".into(),
            unit: "ohm".into(),
        },
        axes: vec![Axis {
            name: "frequency".into(),
            unit: "Hz".into(),
            values: freqs.to_vec(),
        }],
        refs: Some(refs),
        values: SeriesValues::Complex(ComplexSeriesValues { re, im }),
    })
}

/// The curves: per load with parts, bare, and without derating; transfer
/// between every pair of observed ports.
fn fields(
    c: &Ctx<'_>,
    (loaded, bare, nominal): (&Evaluation, &Evaluation, Option<&Evaluation>),
) -> Vec<ResultField> {
    let f = &loaded.freqs;
    let mut out = Vec::new();
    for (k, name) in c.names.iter().enumerate() {
        out.push(series(
            format!("z-{name}"),
            vec![name.clone()],
            f,
            &loaded.curve(k, k),
        ));
        out.push(series(
            format!("z-{name}-bare"),
            vec![name.clone()],
            f,
            &bare.curve(k, k),
        ));
        if let Some(n) = nominal {
            out.push(series(
                format!("z-{name}-nominal"),
                vec![name.clone()],
                f,
                &n.curve(k, k),
            ));
        }
    }
    for a in 0..c.names.len() {
        for b in a + 1..c.names.len() {
            let id = format!("zt-{}-{}", c.names[a], c.names[b]);
            out.push(series(
                id,
                vec![c.names[a].clone(), c.names[b].clone()],
                f,
                &loaded.curve(a, b),
            ));
        }
    }
    out
}

fn band(c: &Ctx<'_>) -> [f64; 2] {
    [c.pl.s.f_min_hz, c.pl.s.f_max_hz.min(c.ex.validity_hz)]
}

fn loads(c: &Ctx<'_>, loaded: &Evaluation) -> Vec<PiLoadSummary> {
    c.pl.a
        .loads
        .iter()
        .map(|l| {
            let judged = c.loads.iter().find(|j| j.name == l.id);
            let held = [c.pl.judged_from(c.models), band(c)[1]];
            let w = judged.and_then(|j| load_worst(loaded, j, held));
            let verdict = match w {
                Some((m, _)) if m < 0.0 => "fail",
                Some(_) => "pass",
                None => "unjudged",
            };
            PiLoadSummary {
                id: l.id.clone(),
                part: l.part.clone(),
                rail: l.rail.clone(),
                target: l.target.clone(),
                tree_target: match l.target {
                    Some(_) => None,
                    None => c.setup.tree_target(&l.part, &l.rail),
                },
                worst_margin_db: w.map(|x| x.0),
                worst_f_hz: w.map(|x| x.1),
                verdict: verdict.into(),
            }
        })
        .collect()
}

fn parts(c: &Ctx<'_>, loaded: &Evaluation) -> Vec<PiPartSummary> {
    let removed: Vec<Vec<Option<(f64, f64)>>> = c
        .loads
        .iter()
        .map(|l| loaded.if_removed(l.port, &l.target, band(c)))
        .collect();
    c.pl.ports
        .iter()
        .zip(c.models)
        .filter(|(p, m)| p.site() || m.is_some())
        .map(|(p, m)| {
            let j = c.site_names.iter().position(|s| *s == p.part);
            PiPartSummary {
                part: p.part.clone(),
                site: p.part.clone(),
                model_id: m.as_ref().map(|m| m.id.clone()),
                derates: m.as_ref().is_some_and(Part::derates),
                if_removed: j.map_or_else(Vec::new, |j| {
                    c.loads
                        .iter()
                        .zip(&removed)
                        .map(|(l, r)| PiRemoval {
                            load: l.name.clone(),
                            worst_margin_db: r[j].map(|x| x.0),
                        })
                        .collect()
                }),
            }
        })
        .collect()
}

fn finding(f: Finding) -> PiFinding {
    PiFinding {
        check: f.check.into(),
        kind: f.kind.into(),
        severity: match f.severity {
            Severity::Fail => "fail",
            Severity::Warn => "warn",
            Severity::Info => "info",
        }
        .into(),
        load: f.load,
        at_hz: f.at_hz,
        band_hz: f.band_hz.map(|b| b.to_vec()),
        value_ohm: f.value_ohm,
        limit_ohm: f.limit_ohm,
        margin_db: f.margin_db,
        objects: f.objects,
        fixes: f
            .fixes
            .into_iter()
            .map(|x| PiFix {
                kind: x.kind.into(),
                site: x.site,
                predicted_margin_db: x.predicted_margin_db,
            })
            .collect(),
    }
}

/// What the engine warned of while it solved.
pub(crate) fn engine_warnings(ex: &Extracted) -> Vec<ResultWarning> {
    ex.warnings
        .iter()
        .map(|w| ResultWarning {
            code: "engine".into(),
            message: w.clone(),
            refs: None,
        })
        .collect()
}

/// The run's output.
pub(crate) fn output(
    c: &Ctx<'_>,
    evals: (&Evaluation, &Evaluation, Option<&Evaluation>),
    (modes, couplings, found): (&[Mode], &[Coupling], Vec<Finding>),
) -> Produced {
    let loaded = evals.0;
    let summary = PiAcSummary {
        kind: "pi-ac".into(),
        band: FrequencyBand {
            f_min_hz: c.pl.s.f_min_hz,
            f_max_hz: c.pl.s.f_max_hz,
        },
        validity_limit_hz: c.ex.validity_hz,
        extraction: extraction_summary(c.ex),
        loads: loads(c, loaded),
        parts: parts(c, loaded),
        modes: modes
            .iter()
            .map(|m| PiMode {
                f_hz: m.f_hz,
                q: m.q,
                port: c.names[m.port].clone(),
                z_ohm: m.z_ohm,
                antinodes: m
                    .antinodes()
                    .into_iter()
                    .map(|a| c.names[a].clone())
                    .collect(),
            })
            .collect(),
        couplings: couplings
            .iter()
            .map(|x| PiCoupling {
                a: c.names[x.a].clone(),
                b: c.names[x.b].clone(),
                z_ohm: x.z_ohm,
                f_hz: x.f_hz,
            })
            .collect(),
        findings: found.into_iter().map(finding).collect(),
        field: None,
        network: None,
        tolerances: None,
    };
    Produced {
        summary: AnalysisSummary::PiAc(summary),
        realization: Some(c.pl.realization(c.ex)),
        warnings: engine_warnings(c.ex),
        artifacts: Vec::new(),
        fields: fields(c, evals),
    }
}
