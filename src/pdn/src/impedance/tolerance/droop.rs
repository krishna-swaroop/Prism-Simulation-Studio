//! Frequency-domain surrogate candidate generation for `pdn-transient`
//! worst-case part tolerance search.

use super::{
    Corner, End, ParamKind, SearchSpec, SiteModel, eval_corner, greedy_at_freq, push_unique_corner,
    scales_for, search_load,
};
use crate::impedance::evaluate::Evaluation;
use crate::impedance::target::Target;
use crate::parts::PartScale;

/// Candidate corners and sensitivity-ranked parameter indices for droop
/// tolerance search (`pdn-transient`), using frequency-domain surrogates
/// weighted by the load's edge transfer `edge_weight(f)`.
///
/// # Errors
/// A singular loaded matrix at any evaluated surrogate corner.
pub fn droop_candidates(
    spec: &SearchSpec<'_>,
    port: usize,
    band: [f64; 2],
    edge_weight: impl Fn(f64) -> f64,
) -> Result<(Vec<Corner>, Vec<usize>), String> {
    let n = spec.params.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let weights: Vec<f64> = spec
        .extraction
        .freqs
        .iter()
        .map(|&f| {
            if f >= band[0] && f <= band[1] {
                edge_weight(f)
            } else {
                0.0
            }
        })
        .collect();
    let mut cands = base_droop_corners(spec);
    let peak = edge_peak_corner(spec, port, band, &weights)?;
    if let Some(c) = &peak {
        add_with_inductor(&mut cands, spec, c.clone());
    }
    if let Some(f0) = spec
        .extraction
        .freqs
        .iter()
        .position(|&f| f >= band[0] && f <= band[1])
    {
        let nom = vec![None; n];
        let dc = greedy_at_freq(spec, (spec.nominal, &nom), port, f0);
        add_with_inductor(&mut cands, spec, dc);
    }
    let l2 = l2_energy_corner(spec, port, &weights)?;
    add_with_inductor(&mut cands, spec, l2);
    if let Some(mut c) = peak
        && spec
            .params
            .iter()
            .any(|p| p.kind == ParamKind::OutputInductance)
    {
        for (m, p) in spec.params.iter().enumerate() {
            if p.kind == ParamKind::OutputInductance {
                c[m] = Some(End::Low);
            }
        }
        push_unique_corner(&mut cands, c);
    }
    let ranked = rank_params_by_l2(spec, port, &weights);
    Ok((cands, ranked))
}

fn add_with_inductor(cands: &mut Vec<Corner>, spec: &SearchSpec<'_>, mut c: Corner) {
    for (m, p) in spec.params.iter().enumerate() {
        if p.kind == ParamKind::OutputInductance {
            c[m] = Some(End::High);
        }
    }
    push_unique_corner(cands, c);
}

fn base_droop_corners(spec: &SearchSpec<'_>) -> Vec<Corner> {
    let n = spec.params.len();
    let mut cands = Vec::new();
    add_with_inductor(&mut cands, spec, vec![Some(End::Low); n]);
    add_with_inductor(&mut cands, spec, vec![Some(End::High); n]);
    add_with_inductor(
        &mut cands,
        spec,
        spec.params
            .iter()
            .map(|p| Some(p.kind.worst_q_end()))
            .collect(),
    );
    add_with_inductor(
        &mut cands,
        spec,
        spec.params
            .iter()
            .map(|p| Some(p.kind.worst_r_end()))
            .collect(),
    );
    cands
}

fn edge_peak_corner(
    spec: &SearchSpec<'_>,
    port: usize,
    band: [f64; 2],
    weights: &[f64],
) -> Result<Option<Corner>, String> {
    let mask_pts: Vec<[f64; 2]> = spec
        .extraction
        .freqs
        .iter()
        .zip(weights)
        .filter(|(_, w)| **w > 1e-4)
        .map(|(&f, &w)| [f, 1.0 / w])
        .collect();
    if mask_pts.len() < 2 {
        return Ok(None);
    }
    let target = Target::Mask { points: mask_pts };
    Ok(Some(search_load(spec, port, Some(&target), band)?.corner))
}

fn log_step(freqs: &[f64], i: usize) -> f64 {
    if i + 1 < freqs.len() {
        (freqs[i + 1] / freqs[i]).ln()
    } else if i > 0 {
        (freqs[i] / freqs[i - 1]).ln()
    } else {
        1.0
    }
}

/// Weighted L2 score `Σ w(f)^2 |Z(f)|^2 d(ln f)`.
fn l2_score(e: &Evaluation, port: usize, weights: &[f64]) -> f64 {
    let k = e.observed.len();
    let mut sum = 0.0;
    for (i, &w) in weights.iter().enumerate().take(e.freqs.len()) {
        if w <= 0.0 {
            continue;
        }
        let df = log_step(&e.freqs, i);
        let z = e.points[i].z[port * k + port].norm();
        sum += (w * z).powi(2) * df;
    }
    sum
}

fn l2_score_delta(
    e: &Evaluation,
    port: usize,
    site_idx: usize,
    model: &SiteModel<'_>,
    (cur, alt): (&PartScale, &PartScale),
    weights: &[f64],
) -> f64 {
    let mut sum = 0.0;
    for (i, &w) in weights.iter().enumerate().take(e.freqs.len()) {
        if w <= 0.0 {
            continue;
        }
        let df = log_step(&e.freqs, i);
        let f = e.freqs[i];
        let dz = model.z_at(f, alt) - model.z_at(f, cur);
        let z = e.points[i].self_with_delta(port, site_idx, dz).norm();
        sum += (w * z).powi(2) * df;
    }
    sum
}

fn l2_energy_corner(spec: &SearchSpec<'_>, port: usize, weights: &[f64]) -> Result<Corner, String> {
    let mut corner: Corner = spec
        .params
        .iter()
        .map(|p| Some(p.kind.worst_r_end()))
        .collect();
    let mut evals = 0usize;
    let mut e = eval_corner(spec, &corner, &mut evals)?;
    let mut cur_score = l2_score(&e, port, weights);
    for _ in 0..(2 * spec.params.len().max(4)) {
        let scales = scales_for(spec.sites.len(), spec.params, &corner);
        let mut best: Option<(usize, End, f64)> = None;
        for (m, p) in spec.params.iter().enumerate() {
            if !p.kind.affects_impedance() {
                continue;
            }
            let next_end = corner[m].unwrap_or(End::Low).flip();
            let mut alt = scales[p.site];
            p.kind.apply(&mut alt, p.factor(next_end));
            let s = l2_score_delta(
                &e,
                port,
                p.site,
                &spec.sites[p.site],
                (&scales[p.site], &alt),
                weights,
            );
            if s > cur_score * (1.0 + 1e-9) && best.is_none_or(|b| s > b.2) {
                best = Some((m, next_end, s));
            }
        }
        let Some((m, next_end, _)) = best else {
            break;
        };
        corner[m] = Some(next_end);
        e = eval_corner(spec, &corner, &mut evals)?;
        cur_score = l2_score(&e, port, weights);
    }
    Ok(corner)
}

fn rank_params_by_l2(spec: &SearchSpec<'_>, port: usize, weights: &[f64]) -> Vec<usize> {
    let nom = PartScale::default();
    let base = l2_score(spec.nominal, port, weights);
    let mut ranked: Vec<(usize, f64)> = spec
        .params
        .iter()
        .enumerate()
        .map(|(m, p)| {
            if !p.kind.affects_impedance() {
                return (m, f64::INFINITY);
            }
            let mut best = 0.0f64;
            for end in [End::Low, End::High] {
                let mut alt = nom;
                p.kind.apply(&mut alt, p.factor(end));
                let s = l2_score_delta(
                    spec.nominal,
                    port,
                    p.site,
                    &spec.sites[p.site],
                    (&nom, &alt),
                    weights,
                );
                best = best.max((s - base).abs());
            }
            (m, best)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.into_iter().map(|(m, _)| m).collect()
}
