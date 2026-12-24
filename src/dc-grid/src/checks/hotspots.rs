//! Connected copper regions of high current density.
//!
//! Peaks depend on the mesh: at an inside corner of the copper the exact
//! density is unbounded, so the peak grows, and the width estimate made from
//! it shrinks, as the mesh is refined.

use crate::checks::limits::{Limits, judge_max};
use crate::checks::verdict::Verdict;
use crate::cutcell::NM_PER_M;
use crate::engine::Run;

/// How hot spots are chosen when there is no density limit: the `count`
/// highest separate peaks. A spot is the connected copper around its peak at
/// or above `floor` of the peak; a lesser peak joined to a spot by copper
/// above its own floor belongs to that spot and is not listed. Fewer than
/// `count` come back when the rest of the copper is idle.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TopPeaks {
    pub count: usize,
    /// Fraction of the peak, above 0 and at most 1.
    pub floor: f64,
}

/// How hot spots are selected.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HotspotOptions {
    /// Used only when [`Limits::max_current_density_a_per_m2`] is not given,
    /// and required then.
    pub top: Option<TopPeaks>,
    /// Leave out fragments under pads and via contacts.
    pub skip_under_contacts: bool,
}

/// One connected group of dense fragments on one net and layer.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Hotspot {
    pub net: String,
    pub layer: String,
    pub peak_density_a_per_m2: f64,
    /// Where the peak is, metres.
    pub peak_at_m: [f64; 2],
    /// Area-weighted mean density.
    pub mean_density_a_per_m2: f64,
    pub area_m2: f64,
    /// `[min_x, min_y, max_x, max_y]`, metres.
    pub bounding_box_m: [f64; 4],
    /// Area centroid, metres.
    pub centroid_m: [f64; 2],
    /// Current through the group, A: the most that crosses any one voltage
    /// level in it. Current runs downhill and crosses each level once, so
    /// this never exceeds what the copper carries.
    pub current_a: f64,
    /// Copper thickness of the layer, metres.
    pub thickness_m: f64,
    /// `current / (peak density * thickness)`, metres: about the narrowest
    /// width when the current is even across it, less when it crowds.
    pub width_estimate_m: f64,
    /// Peak over the limit, or the peak itself without one.
    pub severity: f64,
    /// `Fail` with a density limit (only copper above it is listed),
    /// `Unjudged` without.
    pub verdict: Verdict,
    /// Mesh fragments of the group, ascending.
    pub fragments: Vec<u32>,
}

const NONE: u32 = u32::MAX;

/// Peaks below this share of the highest are not listed: idle copper holds
/// rounding currents, and the solver itself accepts errors of 1e-6 of the
/// carried current.
const PEAK_NOISE: f64 = 1e-6;

fn validate(options: &HotspotOptions, limit: Option<f64>) -> Result<(), String> {
    match (limit, options.top) {
        (Some(_), _) => Ok(()),
        (None, None) => Err("hot spots need a current density limit or a number of peaks".into()),
        (None, Some(top)) if top.count == 0 => Err("hot spot count must be at least 1".into()),
        (None, Some(top)) if !(top.floor > 0.0 && top.floor <= 1.0) => Err(format!(
            "hot spot floor must be above 0 and at most 1, got {}",
            top.floor
        )),
        _ => Ok(()),
    }
}

/// Densities the search may use; zero where a fragment is left out.
fn densities(run: &Run, skip_contacts: bool) -> Result<Vec<f64>, String> {
    let field = &run.fields.current_density_a_per_m2;
    if field.len() != run.mesh.fragments.len() {
        return Err(format!(
            "current density has {} values for {} fragments",
            field.len(),
            run.mesh.fragments.len()
        ));
    }
    let skipped = |i: usize| {
        skip_contacts
            && (run.mesh.pad_feature_m[i].is_finite() || run.mesh.via_feature_m[i].is_finite())
    };
    Ok(field
        .iter()
        .enumerate()
        .map(|(i, &j)| if j.is_finite() && !skipped(i) { j } else { 0.0 })
        .collect())
}

/// Fragments joined to `start` through copper `keep` accepts, not going on
/// from fragments `mark` already holds; and whether it met any of those.
fn flood(
    run: &Run,
    start: u32,
    mark: &mut [u32],
    label: u32,
    keep: impl Fn(u32) -> bool,
) -> (Vec<u32>, bool) {
    mark[start as usize] = label;
    let (mut found, mut next, mut met) = (vec![start], 0, false);
    while let Some(&i) = found.get(next) {
        next += 1;
        for n in &run.mesh.neighbours[i as usize] {
            let seen = mark[n.other as usize];
            if !keep(n.other) || seen == label {
                continue;
            }
            if seen == NONE {
                mark[n.other as usize] = label;
                found.push(n.other);
            } else {
                met = true;
            }
        }
    }
    found.sort_unstable();
    (found, met)
}

fn above_limit(run: &Run, density: &[f64], limit: f64) -> Vec<Vec<u32>> {
    let mut mark = vec![NONE; density.len()];
    let mut out = Vec::new();
    for i in 0..run.mesh.fragments.len() {
        if density[i] > limit && mark[i] == NONE {
            let label = out.len() as u32;
            let keep = |k: u32| density[k as usize] > limit;
            out.push(flood(run, i as u32, &mut mark, label, keep).0);
        }
    }
    out
}

/// The highest separate peaks. Seeds go from the densest down, and every
/// flood marks what it covers, so each fragment is visited once.
fn top_peaks(run: &Run, density: &[f64], top: TopPeaks) -> Vec<Vec<u32>> {
    let noise = PEAK_NOISE * density.iter().copied().fold(0.0, f64::max);
    let mut order: Vec<u32> = (0..density.len() as u32)
        .filter(|&i| density[i as usize] > noise)
        .collect();
    order.sort_by(|&a, &b| {
        density[b as usize]
            .total_cmp(&density[a as usize])
            .then(a.cmp(&b))
    });
    let mut mark = vec![NONE; density.len()];
    let mut out = Vec::new();
    for (label, &seed) in order.iter().enumerate() {
        if out.len() == top.count {
            break;
        }
        if mark[seed as usize] != NONE {
            continue;
        }
        let floor = top.floor * density[seed as usize];
        let keep = |k: u32| density[k as usize] >= floor;
        let (members, met) = flood(run, seed, &mut mark, label as u32, keep);
        if !met {
            out.push(members);
        }
    }
    out
}

/// Calls `each(i, j, g)` with the fragments every solved link joins and its
/// conductance, in the solver's order: mesh links, then the (negative)
/// hanging-face corrections.
fn each_link(run: &Run, mut each: impl FnMut(u32, u32, f64)) -> Result<(), String> {
    let mesh = &run.mesh;
    let mut branches = run.solution.branches.iter();
    let mut visit = |i: u32, j: u32| -> Result<(), String> {
        let (a, b) = (mesh.unknown_of[i as usize], mesh.unknown_of[j as usize]);
        if a == b {
            return Ok(());
        }
        let branch = branches
            .next()
            .filter(|s| (s.a, s.b) == (a, b))
            .ok_or("the solved branches do not line up with the mesh links")?;
        each(i, j, branch.conductance_s);
        Ok(())
    };
    for (i, neighbours) in mesh.neighbours.iter().enumerate() {
        for n in neighbours.iter().filter(|n| n.other as usize > i) {
            visit(i as u32, n.other)?;
        }
    }
    for face in &mesh.hanging {
        for (k, &(a, _)) in face.fine.iter().enumerate() {
            for &(b, _) in &face.fine[k + 1..] {
                visit(a, b)?;
            }
        }
    }
    Ok(())
}

/// Current through each group: the largest, over all voltage levels, of the
/// current its links (those with an end in the group) carry across the
/// level.
fn group_currents(run: &Run, groups: &[Vec<u32>]) -> Result<Vec<f64>, String> {
    let mut group_of = vec![NONE; run.mesh.fragments.len()];
    for (g, members) in groups.iter().enumerate() {
        for &i in members {
            group_of[i as usize] = g as u32;
        }
    }
    let volts = &run.fields.voltage_v;
    // Per group, the voltage where each link's current starts and ends.
    let mut ends: Vec<Vec<(f64, f64)>> = vec![Vec::new(); groups.len()];
    each_link(run, |i, j, g| {
        let (vi, vj) = (volts[i as usize], volts[j as usize]);
        let current = g * (vi - vj).abs();
        // Copper dropped as floating has no voltage and carries nothing.
        if !current.is_finite() {
            return;
        }
        let (gi, gj) = (group_of[i as usize], group_of[j as usize]);
        for group in [Some(gi), (gj != gi).then_some(gj)].into_iter().flatten() {
            if group != NONE {
                ends[group as usize].push((vi.max(vj), current));
                ends[group as usize].push((vi.min(vj), -current));
            }
        }
    })?;
    Ok(ends.into_iter().map(highest_crossing).collect())
}

/// Largest running sum of the changes, going down in voltage.
fn highest_crossing(mut ends: Vec<(f64, f64)>) -> f64 {
    ends.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.total_cmp(&b.1)));
    let (mut now, mut most) = (0.0_f64, 0.0_f64);
    for level in ends.chunk_by(|a, b| a.0 == b.0) {
        now += level.iter().map(|e| e.1).sum::<f64>();
        most = most.max(now);
    }
    most
}

fn bounds(run: &Run, i: u32) -> [f64; 4] {
    let fragment = &run.mesh.fragments[i as usize];
    match fragment
        .outline
        .as_ref()
        .and_then(board_model::poly::polygon_bounds)
    {
        Some(b) => [b.min_x, b.min_y, b.max_x, b.max_y].map(|v| v / NM_PER_M),
        None => {
            let [lo, hi] = fragment.corners(&run.mesh.grid);
            [lo[0], lo[1], hi[0], hi[1]]
        }
    }
}

fn describe(
    run: &Run,
    fragments: Vec<u32>,
    current_a: f64,
    limit: Option<f64>,
) -> Result<Hotspot, String> {
    let density = &run.fields.current_density_a_per_m2;
    let (mut area, mut mean, mut centroid) = (0.0, 0.0, [0.0; 2]);
    let mut bounding_box_m = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut peak = (0.0, [0.0; 2], 0);
    for &i in &fragments {
        let f = &run.mesh.fragments[i as usize];
        let j = density[i as usize];
        area += f.area_m2;
        mean += j * f.area_m2;
        centroid[0] += f.centroid_m[0] * f.area_m2;
        centroid[1] += f.centroid_m[1] * f.area_m2;
        let b = bounds(run, i);
        for k in 0..2 {
            bounding_box_m[k] = bounding_box_m[k].min(b[k]);
            bounding_box_m[k + 2] = bounding_box_m[k + 2].max(b[k + 2]);
        }
        if j > peak.0 {
            peak = (j, f.centroid_m, f.plane);
        }
    }
    let plane = &run.model.planes[peak.2 as usize];
    let thickness_m = run
        .conductors
        .iter()
        .find(|c| c.slice_key == plane.slice_key)
        .map(|c| c.thickness_m)
        .filter(|t| *t > 0.0)
        .ok_or_else(|| format!("layer {} has no copper thickness", plane.slice_key))?;
    let item = format!("current density on {} {}", plane.net_key, plane.slice_key);
    Ok(Hotspot {
        net: plane.net_key.clone(),
        layer: plane.slice_key.clone(),
        peak_density_a_per_m2: peak.0,
        peak_at_m: peak.1,
        mean_density_a_per_m2: mean / area,
        area_m2: area,
        bounding_box_m,
        centroid_m: centroid.map(|c| c / area),
        current_a,
        thickness_m,
        width_estimate_m: current_a / (peak.0 * thickness_m),
        severity: limit.filter(|l| *l > 0.0).map_or(peak.0, |l| peak.0 / l),
        verdict: judge_max(peak.0, limit, &item)?,
        fragments,
    })
}

/// Hot spots, most severe first: every connected group above the current
/// density limit or, without a limit, the highest peaks `options` asks for.
/// With a limit, an empty list means no copper is above it.
///
/// # Errors
/// Invalid limits, neither a limit nor a number of peaks, a layer without a
/// thickness, or solved branches that do not line up with the mesh.
pub fn hotspots(
    run: &Run,
    limits: &Limits,
    options: &HotspotOptions,
) -> Result<Vec<Hotspot>, String> {
    limits.validate()?;
    let limit = limits.max_current_density_a_per_m2;
    validate(options, limit)?;
    let density = densities(run, options.skip_under_contacts)?;
    let groups = match (limit, options.top) {
        (Some(limit), _) => above_limit(run, &density, limit),
        (None, Some(top)) => top_peaks(run, &density, top),
        (None, None) => Vec::new(),
    };
    let currents = group_currents(run, &groups)?;
    let mut out = groups
        .into_iter()
        .zip(currents)
        .map(|(members, current)| describe(run, members, current, limit))
        .collect::<Result<Vec<_>, _>>()?;
    out.sort_by(|a, b| {
        b.severity
            .total_cmp(&a.severity)
            .then_with(|| a.fragments.cmp(&b.fragments))
    });
    Ok(out)
}
