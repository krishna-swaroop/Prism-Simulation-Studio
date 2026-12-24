//! Which change helps the worst load most, estimated from the solved losses
//! without solving again.
//!
//! With the load currents held, scaling an element's resistance by
//! `1/factor` changes the current-weighted mean drop of the loads that
//! share its copper by `-share * (1 - 1/factor)` to first order, where
//! `share` is its loss over their current. The estimate leaves out that
//! current moves towards the improved element, and that a new via needs
//! copper to reach it. Estimates of separate fixes do not simply add up.

use crate::checks::budget::{Basis, PathSide, basis, fragment_loss};
use crate::checks::circuit::{Islands, Side, find_draw, sides};
use crate::checks::hotspots::{self, HotspotOptions};
use crate::checks::limits::Limits;
use crate::checks::verdict::{self, LoadVerdict};
use crate::checks::vias::{self, ViaGroupOptions};
use crate::engine::Run;
use sim_contracts::SimSetup;
use std::collections::BTreeMap;

/// Inputs for ranking fixes.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FixOptions {
    /// Factor above 1 by which a hot spot's copper is widened.
    pub widen_factor: f64,
    pub hotspot: HotspotOptions,
    pub via_groups: ViaGroupOptions,
}

/// The change a fix makes.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Change {
    /// Widen the copper in the box `[min_x, min_y, max_x, max_y]`, metres.
    Widen { bounding_box_m: [f64; 4] },
    /// Add one via in parallel with these holes.
    AddVia { holes: Vec<u32> },
}

/// One proposal with its first-order estimate; not a solved result.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FirstOrderFix {
    pub change: Change,
    pub side: PathSide,
    pub net: String,
    pub layers: Vec<String>,
    /// Hot spot's peak or via group's centre, metres.
    pub at_m: [f64; 2],
    /// Conductance gain: the widening, or `(n + 1) / n` for a via added to
    /// `n`.
    pub factor: f64,
    /// Volts the element takes of the drop `basis` names.
    pub share_v: f64,
    /// `-share_v (1 - 1/factor)`, V; negative lowers the drop.
    pub predicted_change_v: f64,
    /// Whether the change is of the worst load's own drop, or of the mean
    /// drop of the loads that share the copper.
    pub basis: Basis,
}

/// Fixes for the worst load, best first.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Fixes {
    pub load: String,
    pub rail: String,
    pub worst_pin: String,
    /// The worst pin's solved drop, V.
    pub worst_pin_drop_v: f64,
    pub fixes: Vec<FirstOrderFix>,
}

/// Smallest margin of a load's judged checks, percent of the limit.
fn margin(load: &LoadVerdict) -> Option<f64> {
    [load.voltage.margin_pct, load.drop.margin_pct]
        .into_iter()
        .flatten()
        .reduce(f64::min)
}

/// The worst load that draws current: the one with the smallest margin, in
/// percent of its limit; when none has a limit, the one with the largest
/// drop as a share of its source's voltage. The first of equals.
#[must_use]
pub fn worst_load(loads: &[LoadVerdict]) -> Option<&LoadVerdict> {
    let drawing = || loads.iter().filter(|l| l.current_a > 0.0);
    let least = |a: (f64, _), b: (f64, _)| if b.0 < a.0 { b } else { a };
    drawing()
        .filter_map(|l| Some((margin(l)?, l)))
        .reduce(least)
        .or_else(|| {
            drawing()
                .map(|l| (-l.worst_pin_drop_v / l.source_voltage_v.abs(), l))
                .filter(|(key, _)| key.is_finite())
                .reduce(least)
        })
        .map(|(_, l)| l)
}

/// The worst load's copper, to place a net's elements on.
struct Path {
    parts: Vec<(PathSide, Side, f64, Basis)>,
    islands: Islands,
}

impl Path {
    fn new(run: &Run, setup: &SimSetup, id: &str) -> Result<Self, String> {
        let islands = Islands::new(run);
        let sides = sides(run, &islands, &find_draw(run, setup, id)?)?;
        let mut parts = Vec::new();
        for (name, side) in [
            (PathSide::Supply, Some(sides.supply)),
            (PathSide::Return, sides.back),
        ] {
            if let Some(side) = side {
                let current = side.check_one_way(run, id)?.abs();
                let basis = basis(run, &side, id);
                parts.push((name, side, current, basis));
            }
        }
        Ok(Self { parts, islands })
    }

    /// A fix of an element at `unknown` that loses `power_w`; `None` when it
    /// is not on the load's copper.
    fn fix(&self, unknown: u32, power_w: f64, factor: f64, what: What) -> Option<FirstOrderFix> {
        let island = self.islands.of(unknown);
        let (side, _, current, basis) = self
            .parts
            .iter()
            .find(|(_, s, _, _)| s.islands.contains(&island))?;
        let share_v = power_w / current;
        Some(FirstOrderFix {
            change: what.change,
            side: *side,
            net: what.net,
            layers: what.layers,
            at_m: what.at_m,
            factor,
            share_v,
            predicted_change_v: -share_v * (1.0 - 1.0 / factor),
            basis: basis.clone(),
        })
    }
}

struct What {
    change: Change,
    net: String,
    layers: Vec<String>,
    at_m: [f64; 2],
}

fn widenings(
    run: &Run,
    limits: &Limits,
    options: &FixOptions,
    path: &Path,
) -> Result<Vec<FirstOrderFix>, String> {
    let loss = fragment_loss(run)?;
    let mut out = Vec::new();
    for spot in hotspots::hotspots(run, limits, &options.hotspot)? {
        let Some(&first) = spot.fragments.first() else {
            continue;
        };
        let power: f64 = spot.fragments.iter().map(|&i| loss[i as usize]).sum();
        out.extend(path.fix(
            run.mesh.unknown_of[first as usize],
            power,
            options.widen_factor,
            What {
                change: Change::Widen {
                    bounding_box_m: spot.bounding_box_m,
                },
                net: spot.net,
                layers: vec![spot.layer],
                at_m: spot.peak_at_m,
            },
        ));
    }
    Ok(out)
}

fn added_vias(run: &Run, options: &FixOptions, path: &Path) -> Result<Vec<FirstOrderFix>, String> {
    let loss = crate::report::via_power(run);
    let node: BTreeMap<u32, u32> = run
        .solution
        .barrels
        .iter()
        .map(|s| (s.hole, s.branch.a))
        .collect();
    let mut out = Vec::new();
    for group in vias::parallel_groups(run, &options.via_groups)? {
        let holes: Vec<u32> = group.holes.iter().map(|h| h.hole).collect();
        let Some(&unknown) = holes.first().and_then(|h| node.get(h)) else {
            continue;
        };
        let power: f64 = holes.iter().filter_map(|h| loss.get(h)).sum();
        // A pin of a part cannot be added; idle holes gain nothing.
        if group.is_pad || power.is_nan() || power <= 0.0 {
            continue;
        }
        let count = holes.len() as f64;
        out.extend(path.fix(
            unknown,
            power,
            (count + 1.0) / count,
            What {
                change: Change::AddVia { holes },
                net: group.net,
                layers: group.layers,
                at_m: group.centre_m,
            },
        ));
    }
    Ok(out)
}

/// First-order fixes on the copper of the worst load ([`worst_load`]),
/// largest predicted improvement first.
///
/// # Errors
/// Invalid options or limits, no load that draws current, or what
/// [`crate::checks::budget::budget`] refuses.
pub fn fixes(
    run: &Run,
    setup: &SimSetup,
    limits: &Limits,
    options: &FixOptions,
) -> Result<Fixes, String> {
    if !(options.widen_factor.is_finite() && options.widen_factor > 1.0) {
        return Err(format!(
            "fix widen_factor must be finite and above 1, got {}",
            options.widen_factor
        ));
    }
    let loads = verdict::verdicts(run, setup, limits)?;
    let worst = worst_load(&loads).ok_or("no solved load draws current")?;
    let path = Path::new(run, setup, &worst.load)?;
    let mut fixes = widenings(run, limits, options, &path)?;
    fixes.extend(added_vias(run, options, &path)?);
    // Stable: equals keep hot spots first, then via groups by hole.
    fixes.sort_by(|a, b| a.predicted_change_v.total_cmp(&b.predicted_change_v));
    Ok(Fixes {
        load: worst.load.clone(),
        rail: worst.rail.clone(),
        worst_pin: worst.worst_pin.clone(),
        worst_pin_drop_v: worst.worst_pin_drop_v,
        fixes,
    })
}
