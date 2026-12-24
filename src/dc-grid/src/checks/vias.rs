//! Plated holes: each one's current against its limit, and how groups of
//! parallel holes share theirs.

use crate::checks::limits::Limits;
use crate::checks::verdict::{Judged, Verdict};
use crate::cutcell::NM_PER_M;
use crate::engine::Run;
use crate::report;
use board_model::model::{Barrel, ContactKind, HoleSource};
use board_model::poly::Rect;
use std::collections::{BTreeMap, BTreeSet};

/// One plated hole's current and density against its limit.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HoleCheck {
    /// Hole operation index.
    pub hole: u32,
    pub net: String,
    /// Via class the setup gave it.
    pub class: Option<String>,
    /// The hole of a through-hole pad, not a via.
    pub is_pad: bool,
    /// Layers where it meets solved copper, in stack order.
    pub layers: Vec<String>,
    /// Centre, metres; `None` when the hole has no contact shape.
    pub position_m: Option<[f64; 2]>,
    /// Largest current in any stretch of the barrel, A. `None` when the
    /// solve joined all its layers into one node, as an ideal pad does, so
    /// the barrel's current is not known.
    pub current_a: Option<f64>,
    /// Some stretch of the barrel was joined that way: `current_a` is the
    /// largest of the others, and the hole can fail but not pass.
    pub partly_unsolved: bool,
    /// Largest current density in the plating, A/m^2.
    pub density_a_per_m2: Option<f64>,
    /// Current against the class's limit, or the default one, A.
    pub current: Judged,
}

/// How holes are grouped.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ViaGroupOptions {
    /// Holes this near, centre to centre, are parallel, metres. A chain of
    /// such neighbours is one group.
    pub max_distance_m: f64,
    /// A hole above this multiple (at least 1) of its group's mean current
    /// is flagged.
    pub overload_multiple: f64,
}

/// One hole of a group.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ViaGroupHole {
    pub hole: u32,
    pub current_a: f64,
    /// Fraction of the group's current.
    pub share: f64,
    /// Over the caller's multiple of the group's mean.
    pub overloaded: bool,
}

/// Holes in parallel: one net, the same layers, near each other.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ViaGroup {
    pub net: String,
    pub layers: Vec<String>,
    /// Holes of through-hole pads, not vias.
    pub is_pad: bool,
    /// Mean of the hole centres, metres.
    pub centre_m: [f64; 2],
    /// Sum of the holes' largest currents, A.
    pub total_current_a: f64,
    pub mean_current_a: f64,
    /// By hole index.
    pub holes: Vec<ViaGroupHole>,
}

fn centre(b: &Rect) -> [f64; 2] {
    [
        0.5 * (b.min_x + b.max_x) / NM_PER_M,
        0.5 * (b.min_y + b.max_y) / NM_PER_M,
    ]
}

/// Hole centres: the drill wall's, else a land's.
fn positions(run: &Run) -> BTreeMap<u32, [f64; 2]> {
    let mut out = BTreeMap::new();
    for barrel in &run.model.barrels {
        if let Some(wall) = &barrel.wall {
            out.insert(barrel.hole, centre(&wall.bounds));
        }
    }
    for contact in run.model.planes.iter().flat_map(|p| &p.contacts) {
        if let ContactKind::Via(hole) = contact.kind {
            out.entry(hole).or_insert_with(|| centre(&contact.bounds));
        }
    }
    out
}

fn layers(run: &Run, barrel: &Barrel) -> Vec<String> {
    let meets = |slice: &String| {
        run.mesh
            .via_contacts
            .contains_key(&(barrel.hole, slice.clone()))
    };
    barrel.slices.iter().filter(|s| meets(s)).cloned().collect()
}

/// Barrels in hole order, one per hole.
fn barrels(run: &Run) -> BTreeMap<u32, &Barrel> {
    run.model.barrels.iter().map(|b| (b.hole, b)).collect()
}

fn check_classes(run: &Run, limits: &Limits) -> Result<(), String> {
    let known: BTreeSet<&str> = run
        .vias
        .classes
        .iter()
        .map(|c| c.id.as_str())
        .chain(
            run.model
                .barrels
                .iter()
                .filter_map(|b| b.electrics.as_ref())
                .map(|e| e.class.as_str()),
        )
        .collect();
    match limits
        .max_via_current_a
        .keys()
        .find(|c| !known.contains(c.as_str()))
    {
        Some(class) => Err(format!(
            "limit max_via_current_a[{class}]: no such via class"
        )),
        None => Ok(()),
    }
}

/// A hole's current against `limit`: unjudged when it is not known, or when
/// it is only a lower bound that does not already fail.
fn judge_hole(
    hole: u32,
    current_a: Option<f64>,
    lower_bound: bool,
    limit: Option<f64>,
) -> Result<Judged, String> {
    if let Some(amps) = current_a {
        let judged = Judged::below(amps, limit, &format!("hole {hole} current"))?;
        if !lower_bound || judged.verdict == Verdict::Fail {
            return Ok(judged);
        }
    }
    Ok(Judged {
        limit,
        margin: None,
        margin_pct: None,
        verdict: Verdict::Unjudged,
    })
}

/// Every plated hole, by hole index.
///
/// # Errors
/// Invalid limits, or one for a via class the run does not have.
pub fn hole_checks(run: &Run, limits: &Limits) -> Result<Vec<HoleCheck>, String> {
    limits.validate()?;
    check_classes(run, limits)?;
    let currents = report::via_currents(run);
    let (densities, _) = report::via_densities(run);
    let positions = positions(run);
    let mut solved: BTreeMap<u32, usize> = BTreeMap::new();
    for segment in &run.solution.barrels {
        *solved.entry(segment.hole).or_insert(0) += 1;
    }
    barrels(run)
        .into_iter()
        .map(|(hole, barrel)| {
            let layers = layers(run, barrel);
            let stretches = layers.len().saturating_sub(1);
            let found = solved.get(&hole).copied().unwrap_or(0);
            let partly_unsolved = found < stretches;
            // A hole meeting one layer or none joins nothing: 0 A is exact.
            let known = found > 0 || stretches == 0;
            let of =
                |map: &BTreeMap<u32, f64>| known.then(|| map.get(&hole).copied().unwrap_or(0.0));
            let class = barrel.electrics.as_ref().map(|e| e.class.clone());
            let limit = limits.via_current_limit(class.as_deref());
            let current_a = of(&currents);
            let current = judge_hole(hole, current_a, partly_unsolved, limit)?;
            Ok(HoleCheck {
                hole,
                net: barrel.net_key.clone(),
                class,
                is_pad: barrel.source == HoleSource::Pad,
                layers,
                position_m: positions.get(&hole).copied(),
                current_a,
                partly_unsolved: partly_unsolved && known,
                density_a_per_m2: of(&densities),
                current,
            })
        })
        .collect()
}

struct Node {
    hole: u32,
    at: [f64; 2],
    current_a: f64,
}

type Key = (String, Vec<String>, bool);

/// Holes that join layers with a solved current, by what they join.
fn nodes(run: &Run) -> Result<BTreeMap<Key, Vec<Node>>, String> {
    let mut out: BTreeMap<Key, Vec<Node>> = BTreeMap::new();
    for check in hole_checks(run, &Limits::default())? {
        let Some(current_a) = check.current_a else {
            continue;
        };
        if check.layers.len() < 2 {
            continue;
        }
        let at = check
            .position_m
            .ok_or_else(|| format!("hole {} has no position", check.hole))?;
        out.entry((check.net, check.layers, check.is_pad))
            .or_default()
            .push(Node {
                hole: check.hole,
                at,
                current_a,
            });
    }
    Ok(out)
}

/// Splits `nodes` into chains of neighbours within `reach`.
fn chains(mut nodes: Vec<Node>, reach: f64) -> Vec<Vec<Node>> {
    let mut out = Vec::new();
    while !nodes.is_empty() {
        let mut chain = vec![nodes.remove(0)];
        let mut next = 0;
        while next < chain.len() {
            let from = chain[next].at;
            let near = |n: &Node| (n.at[0] - from[0]).hypot(n.at[1] - from[1]) <= reach;
            let (joined, left) = nodes.into_iter().partition::<Vec<_>, _>(near);
            nodes = left;
            chain.extend(joined);
            next += 1;
        }
        chain.sort_by_key(|n| n.hole);
        out.push(chain);
    }
    out
}

fn group((net, layers, is_pad): &Key, chain: &[Node], multiple: f64) -> ViaGroup {
    let count = chain.len() as f64;
    let total: f64 = chain.iter().map(|n| n.current_a).sum();
    let mean = total / count;
    let mid = |k: usize| chain.iter().map(|n| n.at[k]).sum::<f64>() / count;
    ViaGroup {
        net: net.clone(),
        layers: layers.clone(),
        is_pad: *is_pad,
        centre_m: [mid(0), mid(1)],
        total_current_a: total,
        mean_current_a: mean,
        holes: chain
            .iter()
            .map(|n| ViaGroupHole {
                hole: n.hole,
                current_a: n.current_a,
                share: if total > 0.0 {
                    n.current_a / total
                } else {
                    0.0
                },
                overloaded: n.current_a > multiple * mean,
            })
            .collect(),
    }
}

/// Groups of parallel holes, by their first hole. A hole on its own is a
/// group of one. Holes whose current the solve does not give are left out.
///
/// # Errors
/// Invalid options, or a hole without a position.
pub fn parallel_groups(run: &Run, options: &ViaGroupOptions) -> Result<Vec<ViaGroup>, String> {
    if !(options.max_distance_m.is_finite() && options.max_distance_m >= 0.0) {
        return Err(format!(
            "via group max_distance_m must be finite and non-negative, got {}",
            options.max_distance_m
        ));
    }
    if !(options.overload_multiple.is_finite() && options.overload_multiple >= 1.0) {
        return Err(format!(
            "via group overload_multiple must be finite and at least 1, got {}",
            options.overload_multiple
        ));
    }
    let mut out = Vec::new();
    for (key, nodes) in nodes(run)? {
        for chain in chains(nodes, options.max_distance_m) {
            out.push(group(&key, &chain, options.overload_multiple));
        }
    }
    out.sort_by_key(|g| g.holes.first().map(|h| h.hole));
    Ok(out)
}
