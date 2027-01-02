//! Worst-case part tolerance analysis for `pdn-transient`, combined with the
//! existing worst load pattern ([`pdn::transient::worst`]) on the single bare
//! board extraction.

use super::converters::Ports;
use super::drawn::Drawn;
use super::{Fit, Run, Settings, counted};
use crate::output::Failure;
use crate::pi_network::{Fitted, Network};
use crate::pi_tolerance::{collect_tolerances, corner_params};
use crate::staging::Staged;
use pdn::impedance::evaluate::{Evaluation, Site, evaluate};
use pdn::impedance::tolerance::{
    Corner, End, Param, SearchSpec, SiteModel, droop_candidates, scales_for,
};
use pdn::parts::Part;
use sim_contracts::{
    DroopExtreme, DroopLoadSummary, DroopLoadTolerance, DroopToleranceSummary, Finding,
    ToleranceDriver,
};
use std::collections::BTreeMap;

/// Maximum top sensitive parameters checked with direct transient single-flips.
const TOP_REFINE_PARAMS: usize = 3;
/// Maximum direct transient coordinate-ascent steps per load.
const MAX_REFINE_STEPS: usize = 2;
/// Maximum parts evaluated for driver attribution when many parts carry tolerances.
const MAX_DRIVER_PARTS: usize = 5;

/// Worst extreme of one load's droop answer (smallest margin, else largest swing).
fn worst_extreme(s: &DroopLoadSummary) -> Option<DroopExtreme> {
    let all = [&s.worst_case, &s.step, &s.release];
    all.into_iter()
        .flatten()
        .max_by(|a, b| badness(a).total_cmp(&badness(b)))
        .cloned()
}

/// Scalar badness of a droop extreme (higher = worse).
fn badness(e: &DroopExtreme) -> f64 {
    match e.margin_v {
        Some(m) => -m,
        None => e.droop_v.max(e.overshoot_v),
    }
}

/// Cached full-transient evaluations by corner key (shared across loads).
struct Cache<'a> {
    staged: &'a Staged,
    net: &'a Network,
    fitted: &'a [Fitted<'a>],
    load_ports: &'a [usize],
    drawn: &'a [Drawn],
    top_hz: f64,
    settings: &'a Settings,
    params: &'a [Param],
    sites: &'a [SiteModel<'a>],
    done: BTreeMap<Vec<u8>, Option<Vec<DroopLoadSummary>>>,
    oscillated: Vec<(String, Corner)>,
    unfitted: usize,
    evaluations: usize,
}

fn key_of(c: &[Option<End>]) -> Vec<u8> {
    c.iter()
        .map(|e| match e {
            None => 0,
            Some(End::Low) => 1,
            Some(End::High) => 2,
        })
        .collect()
}

impl Cache<'_> {
    fn eval(&mut self, corner: &[Option<End>]) -> Result<Option<&[DroopLoadSummary]>, Failure> {
        let key = key_of(corner);
        if self.done.contains_key(&key) {
            return Ok(self.done.get(&key).and_then(Option::as_deref));
        }
        self.evaluations += 1;
        let scales = scales_for(self.sites.len(), self.params, corner);
        let ports = Ports::new_scaled(self.load_ports.to_vec(), self.fitted, &scales);
        let sites: Vec<Site> = self
            .sites
            .iter()
            .zip(&scales)
            .map(|(s, sc)| s.site_at(&self.net.ex.x.freqs, sc))
            .collect();
        let e = evaluate(&self.net.ex.x, &ports.at, &sites)
            .map_err(|err| Failure::new("evaluate-failed", err))?;
        if let Err(err) = ports.judged(&self.staged.setup, (&e, self.fitted)) {
            if err.code == "regulator-oscillates" {
                self.oscillated.push((err.message, corner.to_vec()));
                self.done.insert(key, None);
                return Ok(None);
            }
            return Err(err);
        }
        let fit = match Fit::new(&ports, &e, self.top_hz, &self.settings.fits) {
            Ok(f) => f,
            Err(_) => {
                self.unfitted += 1;
                self.done.insert(key, None);
                return Ok(None);
            }
        };
        let run = Run {
            staged: self.staged,
            ports,
            links: &self.net.plan.links,
            loads: &self.net.plan.a.loads,
            drawn: self.drawn.to_vec(),
            fit,
            settings: self.settings.clone(),
        };
        let mut summaries = Vec::with_capacity(self.net.plan.a.loads.len());
        for k in 0..self.net.plan.a.loads.len() {
            summaries.push(run.answer(k)?.summary);
        }
        self.done.insert(key.clone(), Some(summaries));
        Ok(self.done.get(&key).and_then(Option::as_deref))
    }

    fn eval_load(
        &mut self,
        corner: &[Option<End>],
        k: usize,
    ) -> Result<Option<DroopExtreme>, Failure> {
        Ok(self.eval(corner)?.and_then(|all| worst_extreme(&all[k])))
    }
}

/// Runs worst-case tolerance search for `pdn-transient`, returning the
/// tolerance summary and extra findings.
///
/// # Errors
/// Invalid tolerances, singular system, or fit failure.
pub(super) fn run(
    staged: &Staged,
    net: &Network,
    fitted: &[Fitted<'_>],
    (load_ports, nominal_eval, nominal_loads): (&[usize], &Evaluation, &[DroopLoadSummary]),
    (drawn, top_hz, settings): (&[Drawn], f64, &Settings),
) -> Result<(DroopToleranceSummary, Vec<Finding>), Failure> {
    let port_specs: Vec<&_> = fitted.iter().map(|f| f.port).collect();
    let parts: Vec<&Part> = fitted.iter().map(|f| f.part).collect();
    let tol = collect_tolerances(staged, &port_specs, &parts, false)?;
    let sites: Vec<SiteModel<'_>> = fitted
        .iter()
        .map(|f| SiteModel {
            at: f.site.at,
            part: f.part,
            conditions: f.conditions,
            name: f.port.part.clone(),
        })
        .collect();
    let mut cache = Cache {
        staged,
        net,
        fitted,
        load_ports,
        drawn,
        top_hz,
        settings,
        params: &tol.params,
        sites: &sites,
        done: BTreeMap::new(),
        oscillated: Vec::new(),
        unfitted: 0,
        evaluations: 0,
    };
    let spec = SearchSpec {
        extraction: &net.ex.x,
        observed: load_ports,
        sites: &sites,
        params: &tol.params,
        nominal: nominal_eval,
    };
    let mut out_loads = Vec::with_capacity(nominal_loads.len());
    let mut findings = Vec::new();
    let f0 = net.ex.x.freqs.first().copied().unwrap_or(1e3);
    for (k, nom_load) in nominal_loads.iter().enumerate() {
        let (sum, finding) = search_one_load(&mut cache, &spec, (k, nom_load), [f0, top_hz])?;
        out_loads.push(sum);
        findings.extend(finding);
    }
    findings.extend(extra_findings(
        &staged.setup.bundle.board_id,
        &cache.oscillated,
        cache.unfitted,
        &tol.unvaried_parts,
    ));
    let unfitted_corners =
        (cache.unfitted > 0).then(|| u32::try_from(cache.unfitted).unwrap_or(u32::MAX));
    Ok((
        DroopToleranceSummary {
            loads: out_loads,
            unvaried_parts: tol.unvaried_parts,
            evaluations: u32::try_from(cache.evaluations).unwrap_or(u32::MAX),
            unfitted_corners,
        },
        findings,
    ))
}

fn search_one_load(
    cache: &mut Cache<'_>,
    spec: &SearchSpec<'_>,
    (k, nom_load): (usize, &DroopLoadSummary),
    band: [f64; 2],
) -> Result<(DroopLoadTolerance, Option<Finding>), Failure> {
    let nom_ext = worst_extreme(nom_load).unwrap_or(DroopExtreme {
        min_v: nom_load.start_v,
        max_v: nom_load.start_v,
        droop_v: 0.0,
        overshoot_v: 0.0,
        t_min_s: None,
        t_max_s: None,
        margin_v: None,
        converter_limited_s: None,
    });
    if cache.params.is_empty() {
        return Ok((
            DroopLoadTolerance {
                load: nom_load.id.clone(),
                nominal_margin_v: nom_ext.margin_v,
                worst_case: nom_ext,
                verdict: nom_load.verdict.clone(),
                drivers: Vec::new(),
                corner: Vec::new(),
            },
            None,
        ));
    }
    let edge = cache.drawn[k].bounds_edge.or(cache.drawn[k].edge);
    let (cands, ranked) = droop_candidates(spec, k, band, |f| edge.map_or(1.0, |e| e.gain_at(f)))
        .map_err(|e| Failure::new("tolerance-failed", e))?;
    let mut best_corner: Corner = vec![None; cache.params.len()];
    let mut best_ext = nom_ext.clone();
    for c in cands {
        if let Some(ext) = cache.eval_load(&c, k)?
            && badness(&ext) > badness(&best_ext)
        {
            best_corner = c;
            best_ext = ext;
        }
    }
    refine_transient(cache, k, &ranked, (&mut best_corner, &mut best_ext))?;
    let drivers = droop_drivers(cache, k, &ranked, (&best_corner, &best_ext))?;
    let verdict = match best_ext.margin_v {
        None => "unjudged",
        Some(m) if m < 0.0 => "fail",
        Some(_) => "pass",
    };
    let finding = best_ext
        .margin_v
        .filter(|&m| m < 0.0)
        .map(|m| droop_tol_finding(cache.staged, nom_load, &best_ext, m, &drivers));
    Ok((
        DroopLoadTolerance {
            load: nom_load.id.clone(),
            nominal_margin_v: nom_ext.margin_v,
            worst_case: best_ext,
            verdict: verdict.into(),
            drivers,
            corner: corner_params(cache.params, &best_corner),
        },
        finding,
    ))
}

fn extra_findings(
    board: &str,
    oscillated: &[(String, Corner)],
    unfitted: usize,
    unvaried: &[String],
) -> Vec<Finding> {
    let mut out = Vec::new();
    for (msg, _) in oscillated {
        out.push(Finding {
            check: "droop".into(),
            kind: "tolerance-regulator-oscillates".into(),
            severity: "fail".into(),
            text: msg.clone(),
            ..Finding::default()
        });
    }
    if unfitted > 0 {
        out.push(Finding {
            check: "droop".into(),
            kind: "tolerance-corners-unfitted".into(),
            severity: "warn".into(),
            text: format!(
                "{} could not be fitted in the droop tolerance search and were skipped.",
                counted(unfitted, "corner")
            ),
            ..Finding::default()
        });
    }
    if !unvaried.is_empty() {
        out.push(Finding {
            check: "droop".into(),
            kind: "parts-without-tolerance".into(),
            severity: "info".into(),
            text: format!(
                "No tolerance given for {} on these rails: held nominal.",
                counted(unvaried.len(), "part")
            ),
            objects: unvaried.iter().map(|p| format!("{board}:{p}")).collect(),
            ..Finding::default()
        });
    }
    out
}

fn refine_transient(
    cache: &mut Cache<'_>,
    k: usize,
    ranked: &[usize],
    (best_corner, best_ext): (&mut Corner, &mut DroopExtreme),
) -> Result<(), Failure> {
    let check_params: Vec<usize> = ranked.iter().copied().take(TOP_REFINE_PARAMS).collect();
    for _ in 0..MAX_REFINE_STEPS {
        let mut improved = false;
        for &m in &check_params {
            let mut cand = best_corner.clone();
            cand[m] = Some(cand[m].unwrap_or(End::Low).flip());
            if let Some(ext) = cache.eval_load(&cand, k)?
                && badness(&ext) > badness(best_ext) + 1e-9
            {
                *best_corner = cand;
                *best_ext = ext;
                improved = true;
                break;
            }
        }
        if !improved {
            break;
        }
    }
    Ok(())
}

fn droop_drivers(
    cache: &mut Cache<'_>,
    k: usize,
    ranked: &[usize],
    (corner, worst): (&[Option<End>], &DroopExtreme),
) -> Result<Vec<ToleranceDriver>, Failure> {
    let mut sites: Vec<usize> = Vec::new();
    for &m in ranked {
        if corner[m].is_none() {
            continue;
        }
        let s = cache.params[m].site;
        if !sites.contains(&s) {
            sites.push(s);
            if sites.len() >= MAX_DRIVER_PARTS {
                break;
            }
        }
    }
    let mut out = Vec::with_capacity(sites.len());
    for s in sites {
        let mut cand = corner.to_vec();
        for (m, p) in cache.params.iter().enumerate() {
            if p.site == s {
                cand[m] = None;
            }
        }
        let impact = if let Some(ext) = cache.eval_load(&cand, k)? {
            badness(worst) - badness(&ext)
        } else {
            0.0
        };
        out.push(ToleranceDriver {
            part: cache.sites[s].name.clone(),
            margin_impact: impact,
            unit: "V".into(),
        });
    }
    out.sort_by(|a, b| b.margin_impact.total_cmp(&a.margin_impact));
    Ok(out)
}

fn droop_tol_finding(
    staged: &Staged,
    load: &DroopLoadSummary,
    ext: &DroopExtreme,
    margin_v: f64,
    drivers: &[ToleranceDriver],
) -> Finding {
    let board = &staged.setup.bundle.board_id;
    let dips = ext.droop_v >= ext.overshoot_v;
    let value = if dips { ext.droop_v } else { ext.overshoot_v };
    let top: Vec<String> = drivers
        .iter()
        .take(3)
        .filter(|d| d.margin_impact > 0.0)
        .map(|d| d.part.clone())
        .collect();
    let by = if top.is_empty() {
        String::new()
    } else {
        format!(" Driven by {}.", top.join(", "))
    };
    let mut objects = vec![format!("{board}:{}", load.part)];
    objects.extend(top.into_iter().map(|p| format!("{board}:{p}")));
    Finding {
        check: "droop".into(),
        kind: "tolerance-droop-over-limit".into(),
        severity: "fail".into(),
        text: format!(
            "{} {} {:.1} mV at worst part tolerances, {:.1} mV past its limit.{by}",
            load.part,
            if dips { "dips" } else { "rises" },
            value * 1e3,
            -margin_v * 1e3
        ),
        rail: Some(load.rail.clone()),
        load: Some(load.id.clone()),
        value: Some(value),
        unit: Some("V".into()),
        objects,
        ..Finding::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unfitted_corners_emit_warning_without_failing() {
        let none = extra_findings("board", &[], 0, &[]);
        assert!(none.is_empty());
        let some = extra_findings("board", &[], 2, &["C3".into()]);
        assert_eq!(some.len(), 2);
        assert_eq!(some[0].kind, "tolerance-corners-unfitted");
        assert_eq!(some[0].severity, "warn");
        assert!(some[0].text.contains("2 corners"));
        assert_eq!(some[1].kind, "parts-without-tolerance");
        assert_eq!(some[1].objects, vec!["board:C3"]);
    }
}
