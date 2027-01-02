//! Worst-case search over stated part tolerances on a stored extraction.
//!
//! Parts are attached algebraically to the single bare-board extraction
//! (sim-adr-0024). Single-part changes use exact rank-1 Woodbury updates
//! ([`crate::impedance::attach::Attached::self_with_delta`]) for O(F) flip
//! evaluation without matrix inversion; multi-part corners use full
//! [`evaluate`]. See sim-adr-0030 for the search strategy and what it can miss.

use crate::impedance::attach::Seat;
use crate::impedance::evaluate::{Evaluation, Site, evaluate, mags};
use crate::impedance::extraction::Extraction;
use crate::impedance::peaks::peaks;
use crate::impedance::target::{Target, margin_db};
use crate::parts::vrm::Vrm;
use crate::parts::{Conditions, Model, Part, PartScale};
use sim_contracts::{ConverterTolerance, PartTolerance, ToleranceRange};
use sim_numerics::Complex64;
use std::f64::consts::TAU;

/// Maximum peak frequencies seeded with single-frequency adjoint corners.
const MAX_SEED_FREQS: usize = 10;
/// Number of best seed corners refined by coordinate ascent.
const TOP_STARTS: usize = 4;
/// Top sensitive parameters checked for simultaneous pair flips (2-opt).
const TOP_PAIR_PARAMS: usize = 8;
/// Maximum pair-escape rounds per start.
const MAX_PAIR_ROUNDS: usize = 2;
/// Minimum score improvement to accept a flip (dB).
const MIN_IMPROVE: f64 = 1e-9;

/// Which physical parameter of a part carries a tolerance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParamKind {
    Capacitance,
    Esr,
    Esl,
    Resistance,
    Inductance,
    Impedance,
    OutputInductance,
    ControlBandwidth,
}

impl ParamKind {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Capacitance => "capacitance",
            Self::Esr => "esr",
            Self::Esl => "esl",
            Self::Resistance => "resistance",
            Self::Inductance => "inductance",
            Self::Impedance => "impedance",
            Self::OutputInductance => "output_inductance",
            Self::ControlBandwidth => "control_bandwidth",
        }
    }

    pub fn apply(self, scale: &mut PartScale, factor: f64) {
        match self {
            Self::Capacitance => scale.capacitance = factor,
            Self::Esr => scale.esr = factor,
            Self::Esl => scale.esl = factor,
            Self::Resistance => scale.resistance = factor,
            Self::Inductance => scale.inductance = factor,
            Self::Impedance => scale.impedance = factor,
            Self::OutputInductance => scale.output_inductance = factor,
            Self::ControlBandwidth => scale.control_bandwidth = factor,
        }
    }

    /// Whether this parameter changes small-signal impedance `Z(f)`.
    #[must_use]
    pub fn affects_impedance(self) -> bool {
        !matches!(self, Self::OutputInductance)
    }

    /// Heuristic high-Q resonance corner end (low C/ESR/bw, high L/R/Z).
    #[must_use]
    pub fn worst_q_end(self) -> End {
        match self {
            Self::Capacitance | Self::Esr | Self::ControlBandwidth => End::Low,
            Self::Esl
            | Self::Resistance
            | Self::Inductance
            | Self::Impedance
            | Self::OutputInductance => End::High,
        }
    }

    /// Heuristic broadband high-impedance corner end (low C/bw, high ESR/L/R/Z).
    #[must_use]
    pub fn worst_r_end(self) -> End {
        match self {
            Self::Capacitance | Self::ControlBandwidth => End::Low,
            Self::Esr
            | Self::Esl
            | Self::Resistance
            | Self::Inductance
            | Self::Impedance
            | Self::OutputInductance => End::High,
        }
    }
}

/// Which end of a tolerance band is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum End {
    Low,
    High,
}

impl End {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
        }
    }

    #[must_use]
    pub fn flip(self) -> Self {
        match self {
            Self::Low => Self::High,
            Self::High => Self::Low,
        }
    }
}

/// One toleranced parameter of a mounted part or converter.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub site: usize,
    pub part: String,
    pub kind: ParamKind,
    pub low_pct: f64,
    pub high_pct: f64,
}

impl Param {
    #[must_use]
    pub fn pct(&self, end: End) -> f64 {
        match end {
            End::Low => self.low_pct,
            End::High => self.high_pct,
        }
    }

    #[must_use]
    pub fn factor(&self, end: End) -> f64 {
        1.0 + self.pct(end) / 100.0
    }
}

/// An assignment of tolerance ends, one per [`Param`] (`None` = nominal).
pub type Corner = Vec<Option<End>>;

/// Validates a stated tolerance range.
///
/// # Errors
/// Out-of-bounds, non-finite, or zero-width tolerance range.
pub fn check_range(label: &str, r: ToleranceRange) -> Result<(), String> {
    let ok = r.low_pct.is_finite()
        && r.high_pct.is_finite()
        && r.low_pct > -100.0
        && r.low_pct <= 0.0
        && r.high_pct >= 0.0
        && (r.low_pct < 0.0 || r.high_pct > 0.0);
    if ok {
        Ok(())
    } else {
        Err(format!(
            "{label}: tolerance [{}, {}]% must have low_pct in (-100, 0], high_pct >= 0, and non-zero width",
            r.low_pct, r.high_pct
        ))
    }
}

/// Extracts stated tolerance parameters for one mounted part or converter.
///
/// # Errors
/// An invalid tolerance range or a field that does not apply to the part's model.
pub fn extract_params(
    site: usize,
    part_name: &str,
    part: &Part,
    tol: Option<&PartTolerance>,
    conv_tol: Option<&ConverterTolerance>,
) -> Result<Vec<Param>, String> {
    let mut out = Vec::new();
    let mut push = |kind: ParamKind, range: Option<ToleranceRange>| -> Result<(), String> {
        let Some(r) = range else { return Ok(()) };
        check_range(&format!("{part_name}.{}", kind.as_str()), r)?;
        out.push(Param {
            site,
            part: part_name.to_owned(),
            kind,
            low_pct: r.low_pct,
            high_pct: r.high_pct,
        });
        Ok(())
    };
    if let Some(t) = tol {
        extract_part_tol(part_name, &part.model, t, &mut push)?;
    }
    if let Some(ct) = conv_tol {
        if !matches!(part.model, Model::Buck(_)) {
            return Err(format!(
                "{part_name}: converter tolerance given for a non-buck model"
            ));
        }
        push(ParamKind::OutputInductance, ct.output_inductance)?;
        push(ParamKind::ControlBandwidth, ct.control_bandwidth)?;
    }
    Ok(out)
}

fn extract_part_tol(
    name: &str,
    model: &Model,
    t: &PartTolerance,
    push: &mut impl FnMut(ParamKind, Option<ToleranceRange>) -> Result<(), String>,
) -> Result<(), String> {
    let reject = |field: &str, has: bool| -> Result<(), String> {
        if has {
            Err(format!(
                "{name}: {field} tolerance does not apply to this model"
            ))
        } else {
            Ok(())
        }
    };
    match model {
        Model::Rlc(r) if r.c_f > 0.0 => {
            reject("resistance", t.resistance.is_some())?;
            reject("inductance", t.inductance.is_some())?;
            push(ParamKind::Capacitance, t.capacitance)?;
            push(ParamKind::Esr, t.esr)?;
            push(ParamKind::Esl, t.esl)?;
            push(ParamKind::Impedance, t.impedance)?;
        }
        Model::Rlc(_) | Model::Vrm(Vrm::Network(_) | Vrm::Avp(_)) => {
            reject("capacitance", t.capacitance.is_some())?;
            reject("esr", t.esr.is_some())?;
            reject("esl", t.esl.is_some())?;
            push(ParamKind::Resistance, t.resistance)?;
            push(ParamKind::Inductance, t.inductance)?;
            push(ParamKind::Impedance, t.impedance)?;
        }
        Model::Table(_) | Model::Spice(_) | Model::Vrm(Vrm::Measured(_)) | Model::Buck(_) => {
            reject("capacitance", t.capacitance.is_some())?;
            reject("esr", t.esr.is_some())?;
            reject("esl", t.esl.is_some())?;
            reject("resistance", t.resistance.is_some())?;
            reject("inductance", t.inductance.is_some())?;
            push(ParamKind::Impedance, t.impedance)?;
        }
    }
    Ok(())
}

/// Builds per-site [`PartScale`]s for `corner`.
#[must_use]
pub fn scales_for(site_count: usize, params: &[Param], corner: &[Option<End>]) -> Vec<PartScale> {
    let mut scales = vec![PartScale::default(); site_count];
    for (p, end) in params.iter().zip(corner) {
        if let Some(end) = *end {
            p.kind.apply(&mut scales[p.site], p.factor(end));
        }
    }
    scales
}

/// A mounted site with its part model and operating conditions.
pub struct SiteModel<'a> {
    pub at: Seat,
    pub part: &'a Part,
    pub conditions: Conditions,
    pub name: String,
}

impl SiteModel<'_> {
    /// Site impedance over `freqs` under `scale`.
    #[must_use]
    pub fn site_at(&self, freqs: &[f64], scale: &PartScale) -> Site {
        let z = freqs
            .iter()
            .map(|&f| self.part.impedance_scaled(TAU * f, &self.conditions, scale))
            .collect();
        Site { at: self.at, z }
    }

    fn z_at(&self, f: f64, scale: &PartScale) -> Complex64 {
        self.part.impedance_scaled(TAU * f, &self.conditions, scale)
    }
}

/// Evaluated badness of one corner at one load (higher `score` = worse).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CornerScore {
    pub score: f64,
    pub margin_db: Option<f64>,
    pub f_hz: f64,
    pub z_ohm: f64,
}

/// One part's margin impact at the winning worst corner.
#[derive(Clone, Debug, PartialEq)]
pub struct DriverImpact {
    pub part: String,
    pub impact: f64,
}

/// Worst-case tolerance result for one load.
#[derive(Clone, Debug)]
pub struct LoadResult {
    pub nominal: CornerScore,
    pub worst: CornerScore,
    pub corner: Corner,
    pub worst_curve: Vec<(f64, Complex64)>,
    pub drivers: Vec<DriverImpact>,
    pub evaluations: usize,
}

/// Shared inputs for tolerance search on one extraction.
pub struct SearchSpec<'a> {
    pub extraction: &'a Extraction,
    pub observed: &'a [usize],
    pub sites: &'a [SiteModel<'a>],
    pub params: &'a [Param],
    pub nominal: &'a Evaluation,
}

/// Per-frequency scoring context for one load.
struct Judged {
    port: usize,
    indices: Vec<usize>,
    /// Target limit at each index in `indices`, `None` when unjudged.
    limits: Vec<Option<f64>>,
    has_target: bool,
}

impl Judged {
    fn new(freqs: &[f64], port: usize, target: Option<&Target>, band: [f64; 2]) -> Self {
        let mut indices = Vec::new();
        let mut limits = Vec::new();
        for (i, &f) in freqs.iter().enumerate() {
            if f < band[0] || f > band[1] {
                continue;
            }
            match target {
                Some(t) => {
                    if let Some(lim) = t.at(f) {
                        indices.push(i);
                        limits.push(Some(lim));
                    }
                }
                None => {
                    indices.push(i);
                    limits.push(None);
                }
            }
        }
        Self {
            port,
            indices,
            limits,
            has_target: target.is_some(),
        }
    }

    fn point_score(&self, pos: usize, z_mag: f64) -> (f64, Option<f64>) {
        match self.limits[pos] {
            Some(lim) => {
                let m = margin_db(lim, z_mag);
                (-m, Some(m))
            }
            None => (20.0 * z_mag.max(1e-30).log10(), None),
        }
    }

    fn score_eval(&self, e: &Evaluation) -> CornerScore {
        let mut best = CornerScore {
            score: f64::NEG_INFINITY,
            margin_db: None,
            f_hz: 0.0,
            z_ohm: 0.0,
        };
        let k = e.observed.len();
        for (pos, &i) in self.indices.iter().enumerate() {
            let z_mag = e.points[i].z[self.port * k + self.port].norm();
            let (score, m) = self.point_score(pos, z_mag);
            if score > best.score {
                best = CornerScore {
                    score,
                    margin_db: m,
                    f_hz: e.freqs[i],
                    z_ohm: z_mag,
                };
            }
        }
        best
    }

    /// Exact score when site `site` changes from `cur_scale` to `alt_scale`,
    /// using rank-1 Woodbury updates on `e`.
    fn score_site_change(
        &self,
        e: &Evaluation,
        site_idx: usize,
        model: &SiteModel<'_>,
        (cur, alt): (&PartScale, &PartScale),
    ) -> CornerScore {
        let mut best = CornerScore {
            score: f64::NEG_INFINITY,
            margin_db: None,
            f_hz: 0.0,
            z_ohm: 0.0,
        };
        for (pos, &i) in self.indices.iter().enumerate() {
            let f = e.freqs[i];
            let dz = model.z_at(f, alt) - model.z_at(f, cur);
            let z_mag = e.points[i].self_with_delta(self.port, site_idx, dz).norm();
            let (score, m) = self.point_score(pos, z_mag);
            if score > best.score {
                best = CornerScore {
                    score,
                    margin_db: m,
                    f_hz: f,
                    z_ohm: z_mag,
                };
            }
        }
        best
    }
}

/// Evaluates `corner` on `spec` and increments `evals`.
fn eval_corner(
    spec: &SearchSpec<'_>,
    corner: &[Option<End>],
    evals: &mut usize,
) -> Result<Evaluation, String> {
    *evals += 1;
    let scales = scales_for(spec.sites.len(), spec.params, corner);
    let sites: Vec<Site> = spec
        .sites
        .iter()
        .zip(&scales)
        .map(|(s, sc)| s.site_at(&spec.extraction.freqs, sc))
        .collect();
    evaluate(spec.extraction, spec.observed, &sites)
}

/// Corner where each parameter is set to the end maximizing `|Z_port(f_idx)|`
/// via exact single-part rank-1 update from `base_eval` at `base_corner`.
fn greedy_at_freq(
    spec: &SearchSpec<'_>,
    (base_eval, base_corner): (&Evaluation, &[Option<End>]),
    port: usize,
    f_idx: usize,
) -> Corner {
    let f = base_eval.freqs[f_idx];
    let pt = &base_eval.points[f_idx];
    let base_scales = scales_for(spec.sites.len(), spec.params, base_corner);
    spec.params
        .iter()
        .map(|p| {
            let cur = base_scales[p.site];
            let z_cur = spec.sites[p.site].z_at(f, &cur);
            let mag = |end: End| {
                let mut sc = cur;
                p.kind.apply(&mut sc, p.factor(end));
                let dz = spec.sites[p.site].z_at(f, &sc) - z_cur;
                pt.self_with_delta(port, p.site, dz).norm()
            };
            Some(if mag(End::High) >= mag(End::Low) {
                End::High
            } else {
                End::Low
            })
        })
        .collect()
}

/// Key judged frequency indices to seed adjoint corners from `e`.
fn seed_freq_indices(e: &Evaluation, judged: &Judged) -> Vec<usize> {
    let curve = mags(&e.curve(judged.port, judged.port));
    let mut ranked: Vec<(usize, f64)> = Vec::new();
    let score_of = |idx: usize| -> Option<f64> {
        let pos = judged.indices.iter().position(|&i| i == idx)?;
        Some(judged.point_score(pos, curve[idx].1).0)
    };
    for p in peaks(&curve, 2.0) {
        if let Some(s) = score_of(p.index) {
            ranked.push((p.index, s));
        }
    }
    if let Some((best_i, best_s)) = judged
        .indices
        .iter()
        .enumerate()
        .map(|(pos, &i)| (i, judged.point_score(pos, curve[i].1).0))
        .max_by(|a, b| a.1.total_cmp(&b.1))
    {
        ranked.push((best_i, best_s));
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut out: Vec<usize> = Vec::new();
    for (idx, _) in ranked {
        let f = e.freqs[idx];
        let close = out.iter().any(|&o| (f / e.freqs[o] - 1.0).abs() < 0.03);
        if !close {
            out.push(idx);
            if out.len() >= MAX_SEED_FREQS {
                break;
            }
        }
    }
    out
}

fn push_unique_corner(dst: &mut Vec<Corner>, c: Corner) {
    if !dst.contains(&c) {
        dst.push(c);
    }
}

/// Builds global and frequency-seeded initial corners.
fn seed_corners(spec: &SearchSpec<'_>, judged: &Judged) -> Vec<Corner> {
    let mut seeds = Vec::new();
    let n = spec.params.len();
    let nom = vec![None; n];
    push_unique_corner(&mut seeds, vec![Some(End::Low); n]);
    push_unique_corner(&mut seeds, vec![Some(End::High); n]);
    push_unique_corner(
        &mut seeds,
        spec.params
            .iter()
            .map(|p| Some(p.kind.worst_q_end()))
            .collect(),
    );
    push_unique_corner(
        &mut seeds,
        spec.params
            .iter()
            .map(|p| Some(p.kind.worst_r_end()))
            .collect(),
    );
    for f_idx in seed_freq_indices(spec.nominal, judged) {
        let c = greedy_at_freq(spec, (spec.nominal, &nom), judged.port, f_idx);
        push_unique_corner(&mut seeds, c);
    }
    seeds
}

/// Steepest single-parameter coordinate ascent using exact rank-1 Woodbury flips.
fn coordinate_ascent(
    spec: &SearchSpec<'_>,
    judged: &Judged,
    state: &mut (Corner, Evaluation, CornerScore),
    evals: &mut usize,
) -> Result<(), String> {
    let max_steps = 4 * spec.params.len().max(8);
    for _ in 0..max_steps {
        let scales = scales_for(spec.sites.len(), spec.params, &state.0);
        let mut best_flip: Option<(usize, End, f64)> = None;
        for (m, p) in spec.params.iter().enumerate() {
            let cur_end = state.0[m].unwrap_or(End::Low);
            let next_end = cur_end.flip();
            let mut alt = scales[p.site];
            p.kind.apply(&mut alt, p.factor(next_end));
            let sc = judged.score_site_change(
                &state.1,
                p.site,
                &spec.sites[p.site],
                (&scales[p.site], &alt),
            );
            let better = best_flip.is_none_or(|b| sc.score > b.2);
            if sc.score > state.2.score + MIN_IMPROVE && better {
                best_flip = Some((m, next_end, sc.score));
            }
        }
        let Some((m, next_end, _)) = best_flip else {
            break;
        };
        state.0[m] = Some(next_end);
        state.1 = eval_corner(spec, &state.0, evals)?;
        state.2 = judged.score_eval(&state.1);
    }
    Ok(())
}

/// Ranks parameters by sensitivity at `state` (top `TOP_PAIR_PARAMS` indices).
fn top_sensitive_params(
    spec: &SearchSpec<'_>,
    judged: &Judged,
    state: &(Corner, Evaluation, CornerScore),
) -> Vec<usize> {
    let scales = scales_for(spec.sites.len(), spec.params, &state.0);
    let mut ranked: Vec<(usize, f64)> = spec
        .params
        .iter()
        .enumerate()
        .map(|(m, p)| {
            let cur_end = state.0[m].unwrap_or(End::Low);
            let mut alt = scales[p.site];
            p.kind.apply(&mut alt, p.factor(cur_end.flip()));
            let sc = judged.score_site_change(
                &state.1,
                p.site,
                &spec.sites[p.site],
                (&scales[p.site], &alt),
            );
            (m, (state.2.score - sc.score).abs())
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
        .into_iter()
        .take(TOP_PAIR_PARAMS)
        .map(|(m, _)| m)
        .collect()
}

/// Tries simultaneous 2-parameter flips among the top sensitive parameters.
fn pair_escape(
    spec: &SearchSpec<'_>,
    judged: &Judged,
    state: &mut (Corner, Evaluation, CornerScore),
    evals: &mut usize,
) -> Result<bool, String> {
    let top = top_sensitive_params(spec, judged, state);
    let mut best: Option<(Corner, Evaluation, CornerScore)> = None;
    for a in 0..top.len() {
        for b in (a + 1)..top.len() {
            let (ma, mb) = (top[a], top[b]);
            let mut cand = state.0.clone();
            cand[ma] = Some(cand[ma].unwrap_or(End::Low).flip());
            cand[mb] = Some(cand[mb].unwrap_or(End::Low).flip());
            let e = eval_corner(spec, &cand, evals)?;
            let sc = judged.score_eval(&e);
            let beats = best.as_ref().map_or(state.2.score, |x| x.2.score);
            if sc.score > beats + MIN_IMPROVE {
                best = Some((cand, e, sc));
            }
        }
    }
    if let Some(found) = best {
        *state = found;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Per-part margin recovery when each toleranced part alone returns to nominal.
fn drivers(
    spec: &SearchSpec<'_>,
    judged: &Judged,
    (corner, eval, worst): (&[Option<End>], &Evaluation, CornerScore),
) -> Vec<DriverImpact> {
    let scales = scales_for(spec.sites.len(), spec.params, corner);
    let mut seen_sites: Vec<usize> = Vec::new();
    for p in spec.params {
        if !seen_sites.contains(&p.site) {
            seen_sites.push(p.site);
        }
    }
    let nom = PartScale::default();
    let mut out: Vec<DriverImpact> = seen_sites
        .into_iter()
        .map(|s| {
            let recovered = judged.score_site_change(eval, s, &spec.sites[s], (&scales[s], &nom));
            let impact = if judged.has_target {
                recovered.margin_db.unwrap_or(0.0) - worst.margin_db.unwrap_or(0.0)
            } else {
                worst.z_ohm - recovered.z_ohm
            };
            DriverImpact {
                part: spec.sites[s].name.clone(),
                impact,
            }
        })
        .collect();
    out.sort_by(|a, b| b.impact.total_cmp(&a.impact));
    out
}

fn refine_start(
    spec: &SearchSpec<'_>,
    judged: &Judged,
    state: &mut (Corner, Evaluation, CornerScore),
    evals: &mut usize,
) -> Result<(), String> {
    if let Some(f_idx) = state.1.freqs.iter().position(|&f| f == state.2.f_hz) {
        let iter_c = greedy_at_freq(spec, (&state.1, &state.0), judged.port, f_idx);
        if iter_c != state.0 {
            let iter_e = eval_corner(spec, &iter_c, evals)?;
            let iter_s = judged.score_eval(&iter_e);
            if iter_s.score > state.2.score + MIN_IMPROVE {
                *state = (iter_c, iter_e, iter_s);
            }
        }
    }
    coordinate_ascent(spec, judged, state, evals)
}

/// Searches for the worst-case tolerance corner for observed port `port`.
///
/// # Errors
/// A singular loaded matrix at any evaluated corner.
pub fn search_load(
    spec: &SearchSpec<'_>,
    port: usize,
    target: Option<&Target>,
    band: [f64; 2],
) -> Result<LoadResult, String> {
    let judged = Judged::new(&spec.extraction.freqs, port, target, band);
    let nominal_score = judged.score_eval(spec.nominal);
    if spec.params.is_empty() || judged.indices.is_empty() {
        return Ok(LoadResult {
            nominal: nominal_score,
            worst: nominal_score,
            corner: vec![None; spec.params.len()],
            worst_curve: spec.nominal.curve(port, port),
            drivers: Vec::new(),
            evaluations: 0,
        });
    }
    let mut evals = 0usize;
    let seeds = seed_corners(spec, &judged);
    let mut evaluated: Vec<(Corner, Evaluation, CornerScore)> = Vec::with_capacity(seeds.len());
    for c in seeds {
        let e = eval_corner(spec, &c, &mut evals)?;
        let sc = judged.score_eval(&e);
        evaluated.push((c, e, sc));
    }
    evaluated.sort_by(|a, b| b.2.score.total_cmp(&a.2.score));
    let mut best = (
        vec![None; spec.params.len()],
        spec.nominal.clone(),
        nominal_score,
    );
    for mut state in evaluated.into_iter().take(TOP_STARTS) {
        refine_start(spec, &judged, &mut state, &mut evals)?;
        if state.2.score > best.2.score {
            best = state;
        }
    }
    for _ in 0..MAX_PAIR_ROUNDS {
        if !pair_escape(spec, &judged, &mut best, &mut evals)? {
            break;
        }
        coordinate_ascent(spec, &judged, &mut best, &mut evals)?;
    }
    let driver_list = drivers(spec, &judged, (&best.0, &best.1, best.2));
    Ok(LoadResult {
        nominal: nominal_score,
        worst: best.2,
        corner: best.0,
        worst_curve: best.1.curve(port, port),
        drivers: driver_list,
        evaluations: evals,
    })
}

/// Exhaustive enumeration over all `2^N` endpoint corners (for small cases and
/// verification of [`search_load`]).
///
/// # Errors
/// More than 16 parameters, or a singular loaded matrix.
pub fn exhaustive_load(
    spec: &SearchSpec<'_>,
    port: usize,
    target: Option<&Target>,
    band: [f64; 2],
) -> Result<LoadResult, String> {
    let n = spec.params.len();
    if n > 16 {
        return Err(format!(
            "exhaustive search supports at most 16 params, got {n}"
        ));
    }
    let judged = Judged::new(&spec.extraction.freqs, port, target, band);
    let nominal_score = judged.score_eval(spec.nominal);
    let mut best = (
        vec![None; n],
        spec.nominal.clone(),
        CornerScore {
            score: f64::NEG_INFINITY,
            ..nominal_score
        },
    );
    let mut evals = 0usize;
    for mask in 0usize..(1usize << n) {
        let corner: Corner = (0..n)
            .map(|b| {
                Some(if (mask >> b) & 1 == 1 {
                    End::High
                } else {
                    End::Low
                })
            })
            .collect();
        let e = eval_corner(spec, &corner, &mut evals)?;
        let sc = judged.score_eval(&e);
        if sc.score > best.2.score {
            best = (corner, e, sc);
        }
    }
    let driver_list = drivers(spec, &judged, (&best.0, &best.1, best.2));
    Ok(LoadResult {
        nominal: nominal_score,
        worst: best.2,
        corner: best.0,
        worst_curve: best.1.curve(port, port),
        drivers: driver_list,
        evaluations: evals,
    })
}

mod droop;
pub use droop::droop_candidates;

#[cfg(test)]
mod tests;
