//! Worst-case part tolerance analysis for `pdn-transient`, combined with the
//! existing worst load pattern ([`pdn::transient::worst`]) on the single bare
//! board extraction.

use super::converters::Ports;
use super::drawn::Drawn;
use super::limits::{Limits, Swing};
use super::{Case, Fit, Run, Settings, counted};
use crate::output::Failure;
use crate::pi_network::{Fitted, Network};
use crate::pi_tolerance::{collect_tolerances, corner_params};
use crate::staging::Staged;
use pdn::impedance::evaluate::{Evaluation, Site, evaluate};
use pdn::impedance::tolerance::{
    Corner, End, Param, SearchSpec, SiteModel, droop_candidates, scales_for,
};
use pdn::parts::Part;
use pdn::transient::response::{Step, Stimulus};
use sim_contracts::{
    DroopExtreme, DroopLoadSummary, DroopLoadTolerance, DroopToleranceSummary, Finding,
    ToleranceDriver,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Maximum top sensitive parameters checked with direct transient single-flips.
const TOP_REFINE_PARAMS: usize = 3;
/// Maximum direct transient coordinate-ascent steps per load.
const MAX_REFINE_STEPS: usize = 2;
/// Maximum parts evaluated for driver attribution when many parts carry tolerances.
const MAX_DRIVER_PARTS: usize = 5;
/// Cap on concurrent corner-fitting worker threads (small RAM per fit).
const MAX_FIT_THREADS: usize = 8;

/// Worst extreme of one load's droop answer (smallest margin, else largest swing).
fn worst_extreme(s: &DroopLoadSummary) -> Option<DroopExtreme> {
    let all = [&s.worst_case, &s.step, &s.release];
    all.into_iter()
        .flatten()
        .max_by(|a, b| badness(a).total_cmp(&badness(b)))
        .cloned()
}

fn default_extreme(nom_load: &DroopLoadSummary) -> DroopExtreme {
    worst_extreme(nom_load).unwrap_or(DroopExtreme {
        min_v: nom_load.start_v,
        max_v: nom_load.start_v,
        droop_v: 0.0,
        overshoot_v: 0.0,
        t_min_s: None,
        t_max_s: None,
        margin_v: None,
        converter_limited_s: None,
    })
}

/// Scalar badness of a droop extreme (higher = worse).
fn badness(e: &DroopExtreme) -> f64 {
    match e.margin_v {
        Some(m) => -m,
        None => e.droop_v.max(e.overshoot_v),
    }
}

fn step_within(s: &Step, lo: f64, hi: f64) -> bool {
    s.rise == 0.0 && lo <= s.i0 && s.i0 <= hi && lo <= s.i1 && s.i1 <= hi
}

fn drawn_within_bounds(d: &Drawn) -> bool {
    if d.stimulus.is_none() && d.release.is_none() {
        return true;
    }
    let Some((lo, hi)) = d.bounds.filter(|_| d.edge == d.bounds_edge) else {
        return false;
    };
    let stim_ok = match &d.stimulus {
        None => true,
        Some(Stimulus::Step(s)) => step_within(s, lo, hi),
        Some(Stimulus::Pwl(_)) => false,
    };
    stim_ok && d.release.as_ref().is_none_or(|s| step_within(s, lo, hi))
}

impl Run<'_> {
    fn worst_dominates_steps(&self) -> bool {
        self.settings.worst_case
            && self.drawn.iter().any(|d| d.bounds.is_some())
            && self.drawn.iter().all(drawn_within_bounds)
    }

    /// Worst-case [`DroopExtreme`] at load `k` for tolerance evaluation: skips
    /// waveform fields, findings, and redundant PWL playback when no converter
    /// slew limit is active.
    fn extreme_only(&self, k: usize) -> Result<Option<DroopExtreme>, Failure> {
        let load = &self.loads[k];
        let rail =
            self.staged.setup.rail(&load.rail).ok_or_else(|| {
                Failure::new("setup-unreadable", format!("no rail {}", load.rail))
            })?;
        let limits = Limits::new(rail);
        let idle = self.settled(k, |d| d.start_a)?;
        if self.ports.held.is_empty() && self.worst_dominates_steps() {
            let model = self.behind(k, |d| d.bounds_edge);
            if let Some(w) = self.worst(k, &model)? {
                return Ok(Some(limits.extreme(&Swing {
                    dip: w.droop_v + w.tail_v - idle,
                    rise: idle + w.rise_v + w.tail_v,
                    ..Swing::default()
                })));
            }
        }
        self.extreme_with_steps(k, (&limits, idle))
    }

    fn extreme_with_steps(
        &self,
        k: usize,
        (limits, idle): (&Limits, f64),
    ) -> Result<Option<DroopExtreme>, Failure> {
        let loaded = self.settled(k, |d| d.release.as_ref().map_or(d.start_a, |s| s.i0))?;
        let stepped = self.behind(k, |d| d.edge);
        let step_case = Case {
            tag: "",
            drives: self.drives(|d| d.stimulus.clone()),
            model: stepped.clone(),
            edge: self.drawn[k].edge,
            before: idle,
        };
        let rel_case = Case {
            tag: "-release",
            drives: self.drives(|d| d.release.map(Stimulus::Step)),
            model: stepped,
            edge: self.drawn[k].edge,
            before: loaded,
        };
        let step = self.swing_only(k, &step_case, idle)?;
        let release = self.swing_only(k, &rel_case, idle)?;
        let worst =
            self.worst_extreme_only(k, (limits, idle), [step.as_ref(), release.as_ref()])?;
        let all = [
            worst,
            step.as_ref().map(|s| limits.extreme(s)),
            release.as_ref().map(|s| limits.extreme(s)),
        ];
        Ok(all
            .into_iter()
            .flatten()
            .max_by(|a, b| badness(a).total_cmp(&badness(b))))
    }

    fn worst_extreme_only(
        &self,
        k: usize,
        (limits, idle): (&Limits, f64),
        seen: [Option<&Swing>; 2],
    ) -> Result<Option<DroopExtreme>, Failure> {
        let model = self.behind(k, |d| d.bounds_edge);
        let Some(worst) = self.worst(k, &model)? else {
            return Ok(None);
        };
        let (mut dip, mut rise, mut limited_s) = (0.0f64, 0.0f64, None);
        if !self.ports.held.is_empty() {
            let mut case = Case {
                tag: "-worst",
                drives: self.pattern(k, &worst, false),
                model,
                edge: self.drawn[k].bounds_edge,
                before: idle,
            };
            let drawn = self.swing_only(k, &case, idle)?.unwrap_or_default();
            (dip, rise, limited_s) = (drawn.dip, drawn.rise, drawn.limited_s);
            if limited_s.is_some() {
                case.drives = self.pattern(k, &worst, true);
                case.before = self.settled(k, |d| d.bounds.map_or(d.start_a, |b| b.1))?;
                let turned = self.swing_only(k, &case, idle)?.unwrap_or_default();
                dip = dip.max(turned.dip);
                rise = rise.max(turned.rise);
            }
        }
        for s in seen.into_iter().flatten() {
            (dip, rise) = (dip.max(s.dip), rise.max(s.rise));
        }
        Ok(Some(limits.extreme(&Swing {
            dip: dip.max(worst.droop_v + worst.tail_v - idle),
            rise: rise.max(idle + worst.rise_v + worst.tail_v),
            limited_s,
            ..Swing::default()
        })))
    }
}

/// Read-only context shared by parallel corner fits.
struct FitCtx<'a> {
    staged: &'a Staged,
    net: &'a Network,
    fitted: &'a [Fitted<'a>],
    load_ports: &'a [usize],
    drawn: &'a [Drawn],
    top_hz: f64,
    start_order: usize,
    settings: &'a Settings,
    params: &'a [Param],
    sites: &'a [SiteModel<'a>],
}

enum FitOutcome<'a> {
    Fitted(Box<CachedCorner<'a>>),
    Oscillated(String),
    Unfitted,
}

/// Fitted corner cached across loads; each load's extreme is evaluated lazily.
struct CachedCorner<'a> {
    run: Run<'a>,
    loads: Vec<Option<Option<DroopExtreme>>>,
}

/// Cached full-transient evaluations by corner key (shared across loads).
struct Cache<'a> {
    ctx: FitCtx<'a>,
    done: BTreeMap<Vec<u8>, Option<CachedCorner<'a>>>,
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

fn fit_corner<'a>(ctx: &FitCtx<'a>, corner: &[Option<End>]) -> Result<FitOutcome<'a>, Failure> {
    let scales = scales_for(ctx.sites.len(), ctx.params, corner);
    let ports = Ports::new_scaled(ctx.load_ports.to_vec(), ctx.fitted, &scales);
    let sites: Vec<Site> = ctx
        .sites
        .iter()
        .zip(&scales)
        .map(|(s, sc)| s.site_at(&ctx.net.ex.x.freqs, sc))
        .collect();
    let e = evaluate(&ctx.net.ex.x, &ports.at, &sites)
        .map_err(|err| Failure::new("evaluate-failed", err))?;
    if let Err(err) = ports.judged(&ctx.staged.setup, (&e, ctx.fitted)) {
        if err.code == "regulator-oscillates" {
            return Ok(FitOutcome::Oscillated(err.message));
        }
        return Err(err);
    }
    let fit = match Fit::new_from(&ports, &e, ctx.top_hz, &ctx.settings.fits, ctx.start_order) {
        Ok(f) => f,
        Err(_) => return Ok(FitOutcome::Unfitted),
    };
    let n_loads = ctx.net.plan.a.loads.len();
    let run = Run {
        staged: ctx.staged,
        ports,
        links: &ctx.net.plan.links,
        loads: &ctx.net.plan.a.loads,
        drawn: ctx.drawn.to_vec(),
        fit,
        settings: ctx.settings.clone(),
    };
    Ok(FitOutcome::Fitted(Box::new(CachedCorner {
        run,
        loads: vec![None; n_loads],
    })))
}

impl<'a> Cache<'a> {
    fn commit(&mut self, key: Vec<u8>, corner: Corner, outcome: FitOutcome<'a>) {
        self.evaluations += 1;
        match outcome {
            FitOutcome::Fitted(c) => {
                self.done.insert(key, Some(*c));
            }
            FitOutcome::Oscillated(msg) => {
                self.oscillated.push((msg, corner));
                self.done.insert(key, None);
            }
            FitOutcome::Unfitted => {
                self.unfitted += 1;
                self.done.insert(key, None);
            }
        }
    }

    /// Fits all unfitted corners in `corners` concurrently and inserts them
    /// into the cache in deterministic first-seen order.
    fn prefetch(&mut self, corners: &[Corner]) -> Result<(), Failure> {
        let mut seen = BTreeSet::new();
        let mut todo: Vec<(Vec<u8>, Corner)> = Vec::new();
        for c in corners {
            let key = key_of(c);
            if !self.done.contains_key(&key) && seen.insert(key.clone()) {
                todo.push((key, c.clone()));
            }
        }
        if todo.is_empty() {
            return Ok(());
        }
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_FIT_THREADS)
            .min(todo.len());
        let results = run_fit_batch(&self.ctx, &todo, workers)?;
        for ((key, corner), outcome) in todo.into_iter().zip(results) {
            self.commit(key, corner, outcome);
        }
        Ok(())
    }

    fn eval_load(
        &mut self,
        corner: &[Option<End>],
        k: usize,
    ) -> Result<Option<DroopExtreme>, Failure> {
        let key = key_of(corner);
        if !self.done.contains_key(&key) {
            let outcome = fit_corner(&self.ctx, corner)?;
            self.commit(key.clone(), corner.to_vec(), outcome);
        }
        let Some(Some(cached)) = self.done.get_mut(&key) else {
            return Ok(None);
        };
        if let Some(ext) = &cached.loads[k] {
            return Ok(ext.clone());
        }
        let ext = cached.run.extreme_only(k)?;
        cached.loads[k] = Some(ext.clone());
        Ok(ext)
    }
}

fn run_fit_batch<'a>(
    ctx: &FitCtx<'a>,
    todo: &[(Vec<u8>, Corner)],
    workers: usize,
) -> Result<Vec<FitOutcome<'a>>, Failure> {
    if workers <= 1 {
        return todo.iter().map(|(_, c)| fit_corner(ctx, c)).collect();
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<Result<FitOutcome<'a>, Failure>>>> =
        (0..todo.len()).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((_, c)) = todo.get(i) else {
                        break;
                    };
                    let res = fit_corner(ctx, c);
                    *slots[i]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(res);
                }
            });
        }
    });
    let mut out = Vec::with_capacity(todo.len());
    for slot in slots {
        let res = slot
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ok_or_else(|| Failure::new("tolerance-failed", "missing parallel fit result"))?;
        out.push(res?);
    }
    Ok(out)
}

struct LoadState {
    nom_ext: DroopExtreme,
    cands: Vec<Corner>,
    ranked: Vec<usize>,
    best_corner: Corner,
    best_ext: DroopExtreme,
    active: bool,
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
    (drawn, top_hz, nominal_fit_order, settings): (&[Drawn], f64, usize, &Settings),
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
        ctx: FitCtx {
            staged,
            net,
            fitted,
            load_ports,
            drawn,
            top_hz,
            start_order: nominal_fit_order.saturating_sub(4).max(2),
            settings,
            params: &tol.params,
            sites: &sites,
        },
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
    let f0 = net.ex.x.freqs.first().copied().unwrap_or(1e3);
    let mut states = stage1_all(&mut cache, &spec, nominal_loads, [f0, top_hz])?;
    refine_all(&mut cache, &mut states)?;
    let (out_loads, mut findings) = finalize_all(&mut cache, nominal_loads, &states)?;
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

type Stage1Load = (Vec<Corner>, Vec<usize>);

fn stage1_candidates(
    spec: &SearchSpec<'_>,
    drawn: &[Drawn],
    band: [f64; 2],
) -> Result<Vec<Stage1Load>, Failure> {
    if spec.params.is_empty() {
        return Ok(vec![(Vec::new(), Vec::new()); drawn.len()]);
    }
    let one = |k: usize| {
        let edge = drawn[k].bounds_edge.or(drawn[k].edge);
        droop_candidates(spec, k, band, |f| edge.map_or(1.0, |e| e.gain_at(f)))
            .map_err(|e| Failure::new("tolerance-failed", e))
    };
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(MAX_FIT_THREADS)
        .min(drawn.len());
    if workers <= 1 {
        return (0..drawn.len()).map(one).collect();
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<Result<Stage1Load, Failure>>>> =
        (0..drawn.len()).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= drawn.len() {
                        break;
                    }
                    *slots[k]
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(one(k));
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .ok_or_else(|| Failure::new("tolerance-failed", "missing stage1 result"))?
        })
        .collect()
}

fn stage1_all(
    cache: &mut Cache<'_>,
    spec: &SearchSpec<'_>,
    nominal_loads: &[DroopLoadSummary],
    band: [f64; 2],
) -> Result<Vec<LoadState>, Failure> {
    let per_load = stage1_candidates(spec, cache.ctx.drawn, band)?;
    let mut states = Vec::with_capacity(nominal_loads.len());
    let mut all_cands = Vec::new();
    for (nom_load, (cands, ranked)) in nominal_loads.iter().zip(per_load) {
        let nom_ext = default_extreme(nom_load);
        all_cands.extend(cands.iter().cloned());
        states.push(LoadState {
            best_corner: vec![None; cache.ctx.params.len()],
            best_ext: nom_ext.clone(),
            nom_ext,
            cands,
            ranked,
            active: !cache.ctx.params.is_empty(),
        });
    }
    cache.prefetch(&all_cands)?;
    for (k, st) in states.iter_mut().enumerate() {
        for c in &st.cands {
            if let Some(ext) = cache.eval_load(c, k)?
                && badness(&ext) > badness(&st.best_ext)
            {
                st.best_corner = c.clone();
                st.best_ext = ext;
            }
        }
    }
    Ok(states)
}

fn refine_all(cache: &mut Cache<'_>, states: &mut [LoadState]) -> Result<(), Failure> {
    for _ in 0..MAX_REFINE_STEPS {
        let mut batch = Vec::new();
        for st in states.iter().filter(|s| s.active) {
            for &m in st.ranked.iter().take(TOP_REFINE_PARAMS) {
                let mut cand = st.best_corner.clone();
                cand[m] = Some(cand[m].unwrap_or(End::Low).flip());
                batch.push(cand);
            }
        }
        if batch.is_empty() {
            break;
        }
        cache.prefetch(&batch)?;
        for (k, st) in states.iter_mut().enumerate() {
            if !st.active {
                continue;
            }
            let mut improved = false;
            for &m in st.ranked.iter().take(TOP_REFINE_PARAMS) {
                let mut cand = st.best_corner.clone();
                cand[m] = Some(cand[m].unwrap_or(End::Low).flip());
                if let Some(ext) = cache.eval_load(&cand, k)?
                    && badness(&ext) > badness(&st.best_ext) + 1e-9
                {
                    st.best_corner = cand;
                    st.best_ext = ext;
                    improved = true;
                    break;
                }
            }
            st.active = improved;
        }
    }
    Ok(())
}

fn driver_sites(params: &[Param], ranked: &[usize], corner: &[Option<End>]) -> Vec<usize> {
    let mut sites = Vec::new();
    for &m in ranked {
        if corner[m].is_none() {
            continue;
        }
        let s = params[m].site;
        if !sites.contains(&s) {
            sites.push(s);
            if sites.len() >= MAX_DRIVER_PARTS {
                break;
            }
        }
    }
    sites
}

fn without_site(params: &[Param], corner: &[Option<End>], site: usize) -> Corner {
    corner
        .iter()
        .enumerate()
        .map(|(m, &e)| if params[m].site == site { None } else { e })
        .collect()
}

fn finalize_all(
    cache: &mut Cache<'_>,
    nominal_loads: &[DroopLoadSummary],
    states: &[LoadState],
) -> Result<(Vec<DroopLoadTolerance>, Vec<Finding>), Failure> {
    let per_load_sites: Vec<Vec<usize>> = states
        .iter()
        .map(|st| driver_sites(cache.ctx.params, &st.ranked, &st.best_corner))
        .collect();
    let mut driver_batch = Vec::new();
    for (st, sites) in states.iter().zip(&per_load_sites) {
        for &s in sites {
            driver_batch.push(without_site(cache.ctx.params, &st.best_corner, s));
        }
    }
    cache.prefetch(&driver_batch)?;
    let mut out_loads = Vec::with_capacity(nominal_loads.len());
    let mut findings = Vec::new();
    for (k, (nom_load, (st, sites))) in nominal_loads
        .iter()
        .zip(states.iter().zip(&per_load_sites))
        .enumerate()
    {
        let mut drivers = Vec::with_capacity(sites.len());
        for &s in sites {
            let cand = without_site(cache.ctx.params, &st.best_corner, s);
            let impact = cache
                .eval_load(&cand, k)?
                .map_or(0.0, |ext| badness(&st.best_ext) - badness(&ext));
            drivers.push(ToleranceDriver {
                part: cache.ctx.sites[s].name.clone(),
                margin_impact: impact,
                unit: "V".into(),
            });
        }
        drivers.sort_by(|a, b| b.margin_impact.total_cmp(&a.margin_impact));
        let verdict = match st.best_ext.margin_v {
            None => "unjudged",
            Some(m) if m < 0.0 => "fail",
            Some(_) => "pass",
        };
        if let Some(m) = st.best_ext.margin_v.filter(|&m| m < 0.0) {
            findings.push(droop_tol_finding(
                cache.ctx.staged,
                nom_load,
                &st.best_ext,
                m,
                &drivers,
            ));
        }
        out_loads.push(DroopLoadTolerance {
            load: nom_load.id.clone(),
            nominal_margin_v: st.nom_ext.margin_v,
            worst_case: st.best_ext.clone(),
            verdict: verdict.into(),
            drivers,
            corner: corner_params(cache.ctx.params, &st.best_corner),
        });
    }
    Ok((out_loads, findings))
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

    #[test]
    fn drawn_within_bounds_guards_fast_analytic_path() {
        use pdn::transient::edge::Edge;
        use pdn::transient::response::Pwl;
        let edge = Some(Edge::new(10e-9).unwrap());
        let step = Step {
            i0: 0.5,
            i1: 2.0,
            t_start: 0.0,
            rise: 0.0,
        };
        let mut tree = Drawn::default();
        tree.stimulus = Some(Stimulus::Step(step));
        tree.release = Some(Step {
            i0: 2.0,
            i1: 0.5,
            t_start: 0.0,
            rise: 0.0,
        });
        tree.edge = edge;
        tree.bounds = Some((0.5, 2.0));
        tree.bounds_edge = edge;
        tree.start_a = 0.5;
        assert!(drawn_within_bounds(&tree));
        // PWL stimulus is not assumed dominated by bounds.
        let mut pwl = tree.clone();
        pwl.stimulus = Some(Stimulus::Pwl(Pwl(vec![(0.0, 0.5), (1e-6, 2.0)])));
        assert!(!drawn_within_bounds(&pwl));
        // Different edge on step vs bounds must take the full step+release path.
        let mut diff_edge = tree.clone();
        diff_edge.edge = Some(Edge::new(2e-9).unwrap());
        assert!(!drawn_within_bounds(&diff_edge));
        // Step outside bounds must take the full step+release path.
        let mut wider = tree;
        wider.stimulus = Some(Stimulus::Step(Step { i1: 2.5, ..step }));
        assert!(!drawn_within_bounds(&wider));
    }
}
