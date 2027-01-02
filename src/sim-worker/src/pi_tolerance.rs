//! Worst-case part tolerance analysis for `pi-ac` (and shared tolerance
//! extraction for `pdn-transient`).
//!
//! Uses only tolerances stated on the setup (`DeviceModelSnapshot.tolerance`
//! and `Converter.tolerance`); never invents defaults. Parts without stated
//! tolerances stay nominal and are listed in `unvaried_parts`.

use crate::output::Failure;
use crate::pi_engine::{Plan, load_target, net, observed, rail_v};
use crate::pi_extract::{Extracted, PortSpec, Role};
use crate::pi_regulator::step_down;
use crate::pi_summary::series;
use crate::staging::Staged;
use pdn::impedance::evaluate::{Site, evaluate};
use pdn::impedance::extraction::Extraction;
use pdn::impedance::target::Target;
use pdn::impedance::tolerance::{End, Param, SearchSpec, SiteModel, extract_params, search_load};
use pdn::parts::{Part, PartScale};
use sim_contracts::{
    ConverterTolerance, PartTolerance, PiFinding, PiLoadTolerance, PiToleranceSummary, ResultField,
    SimSetup, ToleranceCornerParam, ToleranceDriver,
};

/// Step for smooth bare-board frequency densification before algebraic part
/// attachment (same as `pi-decoupling`).
pub(crate) const FINER_STEP: f64 = 0.01;

/// Extracted tolerance parameters and unvaried modelled parts for a set of sites.
pub(crate) struct ExtractedTolerances {
    pub params: Vec<Param>,
    pub unvaried_parts: Vec<String>,
}

/// Looks up stated `PartTolerance` and `ConverterTolerance` for `port`.
fn stated_tolerances<'a>(
    setup: &'a SimSetup,
    comps: &'a std::collections::BTreeMap<String, sim_contracts::ComponentAssignment>,
    port: &PortSpec,
) -> (Option<&'a PartTolerance>, Option<&'a ConverterTolerance>) {
    let part_tol = comps
        .iter()
        .find(|(k, _)| net(k) == port.component())
        .and_then(|(_, c)| c.model.as_ref())
        .and_then(|m| m.tolerance.as_ref());
    let conv_tol = if port.role == Role::Regulator {
        step_down(setup, port).and_then(|c| c.tolerance.as_ref())
    } else {
        None
    };
    (part_tol, conv_tol)
}

/// Extracts stated tolerance parameters across `sites` (indexed 0..sites.len()).
///
/// # Errors
/// Invalid or inapplicable tolerance ranges in the setup.
pub(crate) fn collect_tolerances(
    staged: &Staged,
    ports: &[&PortSpec],
    parts: &[&Part],
    impedance_only: bool,
) -> Result<ExtractedTolerances, Failure> {
    let comps = staged
        .setup
        .components()
        .map_err(|e| Failure::new("setup-unreadable", e))?;
    let mut params = Vec::new();
    let mut unvaried_parts = Vec::new();
    for (site, (&port, &part)) in ports.iter().zip(parts).enumerate() {
        let (pt, ct) = stated_tolerances(&staged.setup, &comps, port);
        let found = extract_params(site, &port.part, part, pt, ct)
            .map_err(|e| Failure::new("tolerance-invalid", e))?;
        let kept: Vec<Param> = if impedance_only {
            found
                .into_iter()
                .filter(|p| p.kind.affects_impedance())
                .collect()
        } else {
            found
        };
        if kept.is_empty() {
            unvaried_parts.push(port.part.clone());
        } else {
            params.extend(kept);
        }
    }
    Ok(ExtractedTolerances {
        params,
        unvaried_parts,
    })
}

/// Converts an internal corner into contract [`ToleranceCornerParam`] entries,
/// skipping any zero-deviation end.
pub(crate) fn corner_params(params: &[Param], corner: &[Option<End>]) -> Vec<ToleranceCornerParam> {
    params
        .iter()
        .zip(corner)
        .filter_map(|(p, end)| {
            let end = (*end)?;
            let pct = p.pct(end);
            (pct != 0.0).then(|| ToleranceCornerParam {
                part: p.part.clone(),
                parameter: p.kind.as_str().into(),
                end: end.as_str().into(),
                pct,
            })
        })
        .collect()
}

/// Builds `SiteModel`s for every modelled non-watched port of `pl` on `x`.
pub(crate) fn site_models<'a>(
    staged: &Staged,
    pl: &'a Plan,
    models: &'a [Option<Part>],
    x: &Extraction,
    derate: bool,
) -> (Vec<&'a PortSpec>, Vec<SiteModel<'a>>) {
    let mut port_specs = Vec::new();
    let mut sites = Vec::new();
    for (i, (p, m)) in pl.ports.iter().zip(models).enumerate() {
        if p.watched() {
            continue;
        }
        let Some(part) = m.as_ref() else { continue };
        let Some(at) = pl.seat(x, i) else { continue };
        let mut conditions = pl.conditions(rail_v(staged, &p.rail));
        conditions.derate = derate;
        port_specs.push(p);
        sites.push(SiteModel {
            at,
            part,
            conditions,
            name: p.part.clone(),
        });
    }
    (port_specs, sites)
}

/// Evaluates `sites` at nominal on `x` for `observed`.
///
/// # Errors
/// Singular loaded system.
pub(crate) fn nominal_sites(freqs: &[f64], sites: &[SiteModel<'_>]) -> Vec<Site> {
    let nom = PartScale::default();
    sites.iter().map(|s| s.site_at(freqs, &nom)).collect()
}

/// Runs worst-case tolerance search for `pi-ac` on the densified bare
/// extraction, returning the tolerance summary, extra worst-case curve fields,
/// and tolerance findings.
///
/// # Errors
/// Invalid tolerances or singular loaded matrix.
pub(crate) fn run_pi_ac(
    staged: &Staged,
    pl: &Plan,
    ex: &Extracted,
    models: &[Option<Part>],
) -> Result<(PiToleranceSummary, Vec<ResultField>, Vec<PiFinding>), Failure> {
    let (fine, gaps) = ex.x.finer_with_gaps(FINER_STEP);
    let obs = observed(pl, &fine)?;
    let idx: Vec<usize> = obs.iter().map(|o| o.1).collect();
    let (port_specs, sites) = site_models(staged, pl, models, &fine, pl.s.derate);
    let loaded = evaluate(&fine, &idx, &nominal_sites(&fine.freqs, &sites))
        .map_err(|e| Failure::new("evaluate-failed", e))?;
    let parts: Vec<&Part> = sites.iter().map(|s| s.part).collect();
    let tol = collect_tolerances(staged, &port_specs, &parts, true)?;
    let spec = SearchSpec {
        extraction: &fine,
        observed: &idx,
        sites: &sites,
        params: &tol.params,
        nominal: &loaded,
    };
    let band = [pl.judged_from(models), pl.s.f_max_hz.min(ex.validity_hz)];
    let mut load_out = Vec::with_capacity(pl.a.loads.len());
    let mut fields = Vec::new();
    let mut findings = Vec::new();
    let mut total_evals = 0usize;
    for (k, load) in pl.a.loads.iter().enumerate() {
        let (summary, field, load_findings, evals) =
            eval_load(staged, &spec, &tol.params, (k, load), (band, &gaps))?;
        total_evals += evals;
        fields.push(field);
        findings.extend(load_findings);
        load_out.push(summary);
    }
    if !tol.unvaried_parts.is_empty() {
        findings.push(no_tolerance_finding(tol.unvaried_parts.clone()));
    }
    Ok((
        PiToleranceSummary {
            loads: load_out,
            unvaried_parts: tol.unvaried_parts,
            evaluations: u32::try_from(total_evals).unwrap_or(u32::MAX),
        },
        fields,
        findings,
    ))
}

fn eval_load(
    staged: &Staged,
    spec: &SearchSpec<'_>,
    params: &[Param],
    (k, load): (usize, &sim_contracts::PiAcLoad),
    (band, gaps): ([f64; 2], &[[f64; 2]]),
) -> Result<(PiLoadTolerance, ResultField, Vec<PiFinding>, usize), Failure> {
    let target = load_target(staged, load);
    let res = search_load(spec, k, target.as_ref(), band)
        .map_err(|e| Failure::new("tolerance-failed", e))?;
    let unit = if target.is_some() { "dB" } else { "ohm" };
    let drivers: Vec<ToleranceDriver> = res
        .drivers
        .iter()
        .map(|d| ToleranceDriver {
            part: d.part.clone(),
            margin_impact: d.impact,
            unit: unit.into(),
        })
        .collect();
    let verdict = match res.worst.margin_db {
        Some(m) if m < 0.0 => "fail",
        Some(_) => "pass",
        None => "unjudged",
    };
    let mut findings = Vec::new();
    if let Some(m) = res.worst.margin_db.filter(|&m| m < 0.0) {
        let limit = target.as_ref().and_then(|t| t.at(res.worst.f_hz));
        findings.push(over_target_finding(load, &res.worst, (m, limit), &drivers));
    }
    if let Some(f) = coarse_grid_finding(load, target.as_ref(), band, gaps, res.worst.f_hz) {
        findings.push(f);
    }
    let field = series(
        format!("z-{}-worst", load.id),
        vec![load.id.clone()],
        &spec.extraction.freqs,
        &res.worst_curve,
    );
    let summary = PiLoadTolerance {
        load: load.id.clone(),
        nominal_margin_db: res.nominal.margin_db,
        worst_margin_db: res.worst.margin_db,
        worst_f_hz: (res.worst.f_hz > 0.0).then_some(res.worst.f_hz),
        worst_z_ohm: res.worst.z_ohm,
        verdict: verdict.into(),
        drivers,
        corner: corner_params(params, &res.corner),
    };
    Ok((summary, field, findings, res.evaluations))
}

fn judged_band(target: Option<&Target>, band: [f64; 2]) -> [f64; 2] {
    match target {
        None => band,
        Some(Target::Flat { f_max_hz, .. }) => [band[0], band[1].min(*f_max_hz)],
        Some(Target::Mask { points }) => {
            let first = points.first().map_or(band[0], |p| p[0]);
            let last = points.last().map_or(band[1], |p| p[0]);
            [band[0].max(first), band[1].min(last)]
        }
    }
}

/// Returns an informational finding when `gaps` (bare-board intervals where
/// `finer` did not interpolate) overlap `load`'s judged band or `worst_f_hz`.
fn coarse_grid_finding(
    load: &sim_contracts::PiAcLoad,
    target: Option<&Target>,
    band: [f64; 2],
    gaps: &[[f64; 2]],
    worst_f_hz: f64,
) -> Option<PiFinding> {
    let [lo, hi] = judged_band(target, band);
    let worst_in_gap = gaps
        .iter()
        .any(|&[g0, g1]| worst_f_hz >= g0 && worst_f_hz <= g1);
    let span = gaps
        .iter()
        .filter(|&&[g0, g1]| lo <= hi && g1 >= lo && g0 <= hi)
        .fold(None::<[f64; 2]>, |acc, &[g0, g1]| {
            let (c0, c1) = (g0.max(lo), g1.min(hi));
            Some(acc.map_or([c0, c1], |[s0, s1]| [s0.min(c0), s1.max(c1)]))
        });
    if span.is_none() && !worst_in_gap {
        return None;
    }
    Some(PiFinding {
        check: "impedance".into(),
        kind: "tolerance_coarse_grid".into(),
        severity: "info".into(),
        load: Some(load.id.clone()),
        at_hz: worst_in_gap.then_some(worst_f_hz),
        band_hz: span.map(|[a, b]| vec![a, b]),
        value_ohm: None,
        limit_ohm: None,
        margin_db: None,
        objects: vec![load.part.clone()],
        fixes: Vec::new(),
    })
}

fn over_target_finding(
    load: &sim_contracts::PiAcLoad,
    worst: &pdn::impedance::tolerance::CornerScore,
    (margin_db, limit_ohm): (f64, Option<f64>),
    drivers: &[ToleranceDriver],
) -> PiFinding {
    let objects: Vec<String> = drivers
        .iter()
        .take(3)
        .filter(|d| d.margin_impact > 0.0)
        .map(|d| d.part.clone())
        .collect();
    PiFinding {
        check: "impedance".into(),
        kind: "tolerance_over_target".into(),
        severity: "fail".into(),
        load: Some(load.id.clone()),
        at_hz: Some(worst.f_hz),
        band_hz: None,
        value_ohm: Some(worst.z_ohm),
        limit_ohm,
        margin_db: Some(margin_db),
        objects: if objects.is_empty() {
            vec![load.part.clone()]
        } else {
            objects
        },
        fixes: Vec::new(),
    }
}

fn no_tolerance_finding(unvaried: Vec<String>) -> PiFinding {
    PiFinding {
        check: "impedance".into(),
        kind: "no_part_tolerance".into(),
        severity: "info".into(),
        load: None,
        at_hz: None,
        band_hz: None,
        value_ohm: None,
        limit_ohm: None,
        margin_db: None,
        objects: unvaried,
        fixes: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarse_grid_finding_tracks_judged_band_and_worst_point() {
        let load = sim_contracts::PiAcLoad {
            id: "u1".into(),
            rail: "vdd".into(),
            part: "U1".into(),
            target: None,
        };
        let gaps = [[4e8, 8e8]];
        let low_target = Target::Flat {
            z_ohm: 0.1,
            f_max_hz: 1e8,
        };
        assert!(coarse_grid_finding(&load, Some(&low_target), [1e3, 1e9], &gaps, 5e7).is_none());
        let high_target = Target::Flat {
            z_ohm: 0.1,
            f_max_hz: 1e9,
        };
        let f = coarse_grid_finding(&load, Some(&high_target), [1e3, 1e9], &gaps, 5e8).unwrap();
        assert_eq!(f.kind, "tolerance_coarse_grid");
        assert_eq!(f.at_hz, Some(5e8));
        assert_eq!(f.band_hz, Some(vec![4e8, 8e8]));
        let unjudged = coarse_grid_finding(&load, None, [1e3, 1e9], &gaps, 1e7).unwrap();
        assert_eq!(unjudged.at_hz, None);
        assert_eq!(unjudged.band_hz, Some(vec![4e8, 8e8]));
    }
}
