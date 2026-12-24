//! Where the drop between the source and one load is spent, by the energy
//! method: an element's dissipated power over the current is its volts.
//!
//! Supply and return copper are budgeted apart, because other loads may
//! share one and not the other (a ground plane under several rails). On
//! copper only this load uses, the volts of the elements add up to the
//! load's drop on that side ([`Basis::LoadDrop`]). On shared copper the
//! power is every load's, and the volts add up to the current-weighted mean
//! drop of the loads that share it ([`Basis::RailPower`]); how much of one
//! load's drop an element takes cannot be read from the loss alone.

use crate::checks::circuit::{Islands, Side, SideSource, find_draw, level, sides, supply_id};
use crate::engine::Run;
use sim_contracts::SimSetup;
use std::collections::BTreeMap;

/// Supply or return copper of a load.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PathSide {
    Supply,
    Return,
}

/// What the volts and shares of a side are parts of.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    /// Only this load uses the copper: the volts are parts of its drop.
    LoadDrop,
    /// These loads and converter inputs share the copper: the volts are
    /// parts of their current-weighted mean drop, not of one load's.
    RailPower { loads: Vec<String> },
}

/// Loss of the copper on one layer.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LayerShare {
    pub net: String,
    pub layer: String,
    pub power_w: f64,
    /// Fraction of the side's loss.
    pub share: f64,
    /// `power_w` over the side's current, V.
    pub volts_v: f64,
}

/// Loss of one plated hole's barrel.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ViaShare {
    pub hole: u32,
    pub power_w: f64,
    pub share: f64,
    pub volts_v: f64,
}

/// Loss of a series element: a source's contact resistance.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SeriesShare {
    /// `source-contact:<source id>`.
    pub element: String,
    pub power_w: f64,
    pub share: f64,
    pub volts_v: f64,
}

/// The budget of one side. What the parts add up to is in `basis`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SideBudget {
    pub basis: Basis,
    /// Current of all the loads using this copper, A.
    pub current_a: f64,
    /// Power lost on this side, W.
    pub power_w: f64,
    /// Drop from the terminal voltages, weighted over the loads by current,
    /// V. With one load it is that load's drop.
    pub mean_drop_v: f64,
    /// `mean_drop_v` less the sum of the parts, V: the solve's rounding.
    pub unaccounted_v: f64,
    /// By net and layer.
    pub copper: Vec<LayerShare>,
    /// By hole.
    pub vias: Vec<ViaShare>,
    pub series: Vec<SeriesShare>,
}

impl SideBudget {
    /// Sum of the parts, V.
    #[must_use]
    pub fn volts_sum(&self) -> f64 {
        self.copper.iter().map(|e| e.volts_v).sum::<f64>()
            + self.vias.iter().map(|e| e.volts_v).sum::<f64>()
            + self.series.iter().map(|e| e.volts_v).sum::<f64>()
    }
}

/// The drop budget of one load.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Budget {
    pub load: String,
    pub rail: String,
    /// This load's voltage over its return pads, V.
    pub load_voltage_v: f64,
    pub supply: SideBudget,
    /// `None` when the load has no return pads: the return is ideal and not
    /// part of the solve.
    pub return_side: Option<SideBudget>,
}

impl Budget {
    /// Both sides' mean drops together, V; this load's own drop when both
    /// have the basis [`Basis::LoadDrop`].
    #[must_use]
    pub fn mean_drop_v(&self) -> f64 {
        self.supply.mean_drop_v + self.return_side.as_ref().map_or(0.0, |r| r.mean_drop_v)
    }
}

/// Loss of every fragment, W; an error when it would not add up.
pub(crate) fn fragment_loss(run: &Run) -> Result<&[f64], String> {
    run.fields.branch_joule_w.as_deref().ok_or_else(|| {
        "the solved branches do not line up with the mesh, so the copper loss cannot be divided"
            .to_owned()
    })
}

fn copper_loss(
    run: &Run,
    islands: &Islands,
    side: &Side,
) -> Result<BTreeMap<(String, String), f64>, String> {
    let loss = fragment_loss(run)?;
    let mut out = BTreeMap::new();
    for ((fragment, &unknown), &power) in run
        .mesh
        .fragments
        .iter()
        .zip(&run.mesh.unknown_of)
        .zip(loss)
    {
        if side.islands.contains(&islands.of(unknown)) {
            let plane = &run.model.planes[fragment.plane as usize];
            *out.entry((plane.net_key.clone(), plane.slice_key.clone()))
                .or_insert(0.0) += power;
        }
    }
    Ok(out)
}

fn barrel_loss(run: &Run, islands: &Islands, side: &Side) -> BTreeMap<u32, f64> {
    let mut out = BTreeMap::new();
    for segment in &run.solution.barrels {
        if side.islands.contains(&islands.of(segment.branch.a)) {
            *out.entry(segment.hole).or_insert(0.0) += run.solution.segment_power_w(segment);
        }
    }
    out
}

/// What the parts of `side` add up to for the load `id`.
pub(crate) fn basis(run: &Run, side: &Side, id: &str) -> Basis {
    let loads = side.drawing(run);
    if matches!(loads.as_slice(), [only] if only == id) {
        Basis::LoadDrop
    } else {
        Basis::RailPower { loads }
    }
}

fn side_budget(run: &Run, islands: &Islands, side: &Side, id: &str) -> Result<SideBudget, String> {
    let total = side.check_one_way(run, id)?;
    let current_a = total.abs();
    let copper = copper_loss(run, islands, side)?;
    let vias = barrel_loss(run, islands, side);
    let contacts: Vec<(&usize, &SideSource)> = side
        .sources
        .iter()
        .filter(|(_, s)| s.contact_w > 0.0)
        .collect();
    let power_w = copper.values().sum::<f64>()
        + vias.values().sum::<f64>()
        + contacts.iter().map(|c| c.1.contact_w).sum::<f64>();
    // Voltages are counted from one source's level: a source's current is
    // read through its stiff contact, and its rounding times a whole rail
    // voltage would swamp a drop of millivolts.
    let origin = side
        .sources
        .values()
        .find(|s| s.current_a != 0.0)
        .map_or(0.0, |s| s.level_power_w / s.current_a);
    let fed: f64 = side
        .sources
        .values()
        .map(|s| s.level_power_w - origin * s.current_a)
        .sum();
    let drawn: f64 = side.draws.values().map(|d| d.1 - origin * d.0).sum();
    let share = |p: f64| if power_w > 0.0 { p / power_w } else { 0.0 };
    let mut out = SideBudget {
        basis: basis(run, side, id),
        current_a,
        power_w,
        mean_drop_v: (fed - drawn) / current_a,
        unaccounted_v: 0.0,
        copper: copper
            .into_iter()
            .map(|((net, layer), p)| LayerShare {
                net,
                layer,
                power_w: p,
                share: share(p),
                volts_v: p / current_a,
            })
            .collect(),
        vias: vias
            .into_iter()
            .map(|(hole, p)| ViaShare {
                hole,
                power_w: p,
                share: share(p),
                volts_v: p / current_a,
            })
            .collect(),
        series: contacts
            .into_iter()
            .map(|(&k, s)| SeriesShare {
                element: format!("source-contact:{}", supply_id(run, k)),
                power_w: s.contact_w,
                share: share(s.contact_w),
                volts_v: s.contact_w / current_a,
            })
            .collect(),
    };
    out.unaccounted_v = out.mean_drop_v - out.volts_sum();
    Ok(out)
}

/// The drop budget of the load or converter `load_id`.
///
/// # Errors
/// The load is not solved; its copper carries no load current, or current
/// in both directions (a back-fed source), so no division is meaningful.
pub fn budget(run: &Run, setup: &SimSetup, load_id: &str) -> Result<Budget, String> {
    let named = find_draw(run, setup, load_id)?;
    let islands = Islands::new(run);
    let sides = sides(run, &islands, &named)?;
    let (_, feed, _) = sides.supply.reference_source(load_id)?;
    let low = match &named.draw.reference {
        Some(set) => level(run, set)?,
        None => feed.base_v(),
    };
    let return_side = match &sides.back {
        Some(side) => Some(side_budget(run, &islands, side, load_id)?),
        None => None,
    };
    Ok(Budget {
        load: load_id.to_owned(),
        rail: named.rail.clone(),
        load_voltage_v: level(run, &named.draw.pads)? - low,
        supply: side_budget(run, &islands, &sides.supply, load_id)?,
        return_side,
    })
}
