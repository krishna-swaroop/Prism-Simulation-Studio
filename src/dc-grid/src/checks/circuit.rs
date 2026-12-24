//! Readers of the solved circuit: which copper is joined, what feeds it and
//! what draws from it.
//!
//! An island is a set of unknowns joined by copper and barrels, without the
//! sources. For any union of islands, with every current counted into the
//! copper, `sum(i_source L_source) - sum(i_draw V_draw)` is the power lost
//! in its copper, barrels and source contacts, where `L` is the voltage
//! behind the source's contact resistance. All side budgets rest on this.

use crate::circuit::{Coupling, Draw, PadSet};
use crate::engine::Run;
use crate::sources;
use sim_contracts::SimSetup;
use std::collections::{BTreeMap, BTreeSet};

/// A current smaller than this share of the side's total is rounding: the
/// solver itself accepts Kirchhoff errors of 1e-6 of the carried current.
const CURRENT_NOISE: f64 = 1e-6;

/// Copper island of every unknown.
pub(crate) struct Islands(Vec<u32>);

fn root(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

impl Islands {
    pub(crate) fn new(run: &Run) -> Self {
        let mut parent: Vec<u32> = (0..run.mesh.unknowns).collect();
        for b in &run.solution.branches {
            let (x, y) = (root(&mut parent, b.a), root(&mut parent, b.b));
            parent[x.max(y) as usize] = x.min(y);
        }
        Self(
            (0..run.mesh.unknowns)
                .map(|u| root(&mut parent, u))
                .collect(),
        )
    }

    pub(crate) fn of(&self, unknown: u32) -> u32 {
        self.0[unknown as usize]
    }

    fn of_pads(&self, run: &Run, set: &PadSet) -> Result<BTreeSet<u32>, String> {
        Ok(crate::circuit::unknowns(&run.mesh, set)
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|(u, _)| self.of(u))
            .collect())
    }
}

/// Solved voltage of an unknown; an error naming `what` when it has none.
pub(crate) fn voltage(run: &Run, unknown: u32, what: &str) -> Result<f64, String> {
    match run.solution.voltages.get(unknown as usize) {
        Some(v) if v.is_finite() => Ok(*v),
        _ => Err(format!("{what} is on copper without a solved voltage")),
    }
}

/// Mean voltage of a pad set, each pad counting equally.
pub(crate) fn level(run: &Run, set: &PadSet) -> Result<f64, String> {
    let v = sources::level(&run.mesh, set, &run.solution.voltages).map_err(|e| e.to_string())?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("the pads of {} have no solved voltage", set.id))
    }
}

/// What a draw is in the setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrawKind {
    Load,
    ConverterInput,
}

/// A draw with its place in the setup.
pub(crate) struct NamedDraw<'a> {
    pub index: usize,
    pub draw: &'a Draw,
    pub kind: DrawKind,
    pub rail: String,
}

pub(crate) fn named_draw<'a>(
    run: &'a Run,
    setup: &SimSetup,
    index: usize,
) -> Result<NamedDraw<'a>, String> {
    let draw = run
        .draws
        .get(index)
        .ok_or_else(|| format!("draw {index} is not in the run"))?;
    let id = &draw.pads.id;
    let (kind, rail) = if run.couplings.iter().any(|c| c.draw == index) {
        let found = setup.converters.iter().find(|c| c.id == *id);
        (
            DrawKind::ConverterInput,
            found.map(|c| c.input_rail.clone()),
        )
    } else {
        let found = setup.loads.iter().find(|l| l.id == *id);
        (DrawKind::Load, found.map(|l| l.rail.clone()))
    };
    let rail = rail.ok_or_else(|| format!("solved draw {id} is not in the setup"))?;
    Ok(NamedDraw {
        index,
        draw,
        kind,
        rail,
    })
}

/// The draw of a load or converter id.
pub(crate) fn find_draw<'a>(
    run: &'a Run,
    setup: &SimSetup,
    id: &str,
) -> Result<NamedDraw<'a>, String> {
    let index = run
        .draws
        .iter()
        .position(|d| d.pads.id == id)
        .ok_or_else(|| format!("load {id} is not among the solved draws"))?;
    named_draw(run, setup, index)
}

/// Current the solve took at a draw, A, at a converter's settled input.
pub(crate) fn draw_current(run: &Run, index: usize) -> f64 {
    if let Some(c) = run.couplings.iter().position(|c| c.draw == index) {
        return run.solution.couplings[c].input_current_a.abs();
    }
    let total: f64 = run
        .solution
        .injections
        .iter()
        .filter(|i| i.load == index)
        .map(|i| i.current_a.abs())
        .sum();
    // The return pads inject the same current back.
    match run.draws.get(index).and_then(|d| d.reference.as_ref()) {
        Some(_) => 0.5 * total,
        None => total,
    }
}

/// One source's contact with a side.
#[derive(Clone, Debug, Default)]
pub(crate) struct SideSource {
    /// Current it drives into the side's copper, A (negative on a return).
    pub current_a: f64,
    /// Sum of current times the level behind the contact resistance, W.
    pub level_power_w: f64,
    /// Loss in the contact resistance, W.
    pub contact_w: f64,
    /// Its EMF; `None` where the source only takes return current.
    pub emf_v: Option<f64>,
    weight: f64,
    base_sum: f64,
}

impl SideSource {
    fn add(&mut self, current: f64, level: f64, contact_w: f64) {
        self.current_a += current;
        self.level_power_w += current * level;
        self.contact_w += contact_w;
    }

    /// Mean voltage of the source's own return, V (0 for an ideal return).
    pub(crate) fn base_v(&self) -> f64 {
        if self.weight > 0.0 {
            self.base_sum / self.weight
        } else {
            0.0
        }
    }
}

/// Signed current each draw takes out of a piece of copper, and that current
/// times its voltage, by index into `Run::draws`.
type Draws = BTreeMap<usize, (f64, f64)>;

/// The copper one group of a draw's pads lies on, and all that meets it.
pub(crate) struct Side {
    pub islands: BTreeSet<u32>,
    /// Sources by index into `Run::supplies`.
    pub sources: BTreeMap<usize, SideSource>,
    pub draws: Draws,
}

fn side(run: &Run, islands: &Islands, set: &PadSet) -> Result<Side, String> {
    let on: BTreeSet<u32> = islands.of_pads(run, set)?;
    let holds = |u: u32| on.contains(&islands.of(u));
    let mut draws = Draws::new();
    for i in run.solution.injections.iter().filter(|i| holds(i.unknown)) {
        let v = voltage(run, i.unknown, "a load pad")?;
        let slot = draws.entry(i.load).or_insert((0.0, 0.0));
        slot.0 += i.current_a;
        slot.1 += i.current_a * v;
    }
    let mut sources = BTreeMap::new();
    add_shunts(run, &holds, &mut sources)?;
    add_anchors(run, &holds, (&mut sources, &mut draws))?;
    add_floating(run, &holds, &mut sources)?;
    for c in run.couplings.iter().filter(|c| c.links()) {
        add_link(run, islands, (c, &holds), (&mut sources, &mut draws))?;
    }
    Ok(Side {
        islands: on,
        sources,
        draws,
    })
}

/// Sources without return pads.
fn add_shunts(
    run: &Run,
    holds: &impl Fn(u32) -> bool,
    sources: &mut BTreeMap<usize, SideSource>,
) -> Result<(), String> {
    let shunts = &run.solution.sources.shunts;
    for s in shunts.iter().filter(|s| holds(s.unknown)) {
        let across = s.voltage_v - voltage(run, s.unknown, "a source pad")?;
        let current = s.conductance_s * across;
        let slot = sources.entry(s.source).or_default();
        slot.add(current, s.voltage_v, current * across);
        slot.emf_v = Some(s.voltage_v);
    }
    Ok(())
}

/// The anchor of the return, at one source's return pads. The current of
/// loads without return pads comes back there: it is those loads', by the
/// current each draws, and not one the source takes.
fn add_anchors(
    run: &Run,
    holds: &impl Fn(u32) -> bool,
    (sources, draws): (&mut BTreeMap<usize, SideSource>, &mut Draws),
) -> Result<(), String> {
    let mut open: BTreeMap<usize, f64> = BTreeMap::new();
    for i in &run.solution.injections {
        if run.draws.get(i.load).is_some_and(|d| d.reference.is_none()) {
            *open.entry(i.load).or_default() += i.current_a;
        }
    }
    let total: f64 = open.values().sum();
    let anchors = &run.solution.sources.anchors;
    for s in anchors.iter().filter(|s| holds(s.unknown)) {
        let across = s.voltage_v - voltage(run, s.unknown, "a source pad")?;
        let current = s.conductance_s * across;
        let slot = sources.entry(s.source).or_default();
        if current * total <= 0.0 {
            slot.add(current, s.voltage_v, current * across);
            continue;
        }
        slot.contact_w += current * across;
        for (&load, own) in &open {
            let back = current * own / total;
            let slot = draws.entry(load).or_insert((0.0, 0.0));
            slot.0 -= back;
            slot.1 -= back * s.voltage_v;
        }
    }
    Ok(())
}

/// Sources between their pads and their return pads. The contact
/// resistance is all counted on the supply side.
fn add_floating(
    run: &Run,
    holds: &impl Fn(u32) -> bool,
    sources: &mut BTreeMap<usize, SideSource>,
) -> Result<(), String> {
    let links = |source: usize| {
        run.couplings
            .iter()
            .any(|c| c.supply == source && c.links())
    };
    let branches = run.solution.sources.branches.iter();
    for s in branches.filter(|s| !links(s.source)) {
        let (on_a, on_b) = (holds(s.branch.a), holds(s.branch.b));
        if !(on_a || on_b) {
            continue;
        }
        let va = voltage(run, s.branch.a, "a source pad")?;
        let vb = voltage(run, s.branch.b, "a source return pad")?;
        let g = s.branch.conductance_s;
        let current = g * (s.emf_v - (va - vb));
        let slot = sources.entry(s.source).or_default();
        if on_a {
            slot.add(current, vb + s.emf_v, current * current / g);
            slot.emf_v = Some(s.emf_v);
            slot.weight += g;
            slot.base_sum += g * vb;
        }
        if on_b {
            slot.add(-current, vb, 0.0);
        }
    }
    Ok(())
}

/// A link between two rails: a draw on the copper before it, and behind it
/// a source at the level before it, whose drop counts from its rail's own
/// voltage. Its resistance is all counted behind it.
fn add_link(
    run: &Run,
    islands: &Islands,
    (c, holds): (&Coupling, &impl Fn(u32) -> bool),
    (sources, draws): (&mut BTreeMap<usize, SideSource>, &mut Draws),
) -> Result<(), String> {
    let branches = run.solution.sources.branches.iter();
    for s in branches.filter(|s| s.source == c.supply) {
        let (after, before) = (holds(s.branch.a), holds(s.branch.b));
        if !(after || before) {
            continue;
        }
        let vb = voltage(run, s.branch.b, "a pad before a link")?;
        let va = voltage(run, s.branch.a, "a pad behind a link")?;
        let current = s.branch.conductance_s * (vb - va);
        if after {
            let slot = sources.entry(s.source).or_default();
            slot.add(current, vb, current * (vb - va));
            slot.emf_v = run.supplies.get(s.source).map(|r| r.voltage_v);
        }
        if before {
            let slot = draws.entry(c.draw).or_insert((0.0, 0.0));
            slot.0 += current;
            slot.1 += current * vb;
        }
    }
    if let Some(slot) = sources.get_mut(&c.supply) {
        slot.weight = 1.0;
        slot.base_sum = base_behind(run, islands, c, run.couplings.len())?;
    }
    Ok(())
}

/// The return level of the supply that feeds link `c`, through at most
/// `links` more of them.
fn base_behind(run: &Run, islands: &Islands, c: &Coupling, links: usize) -> Result<f64, String> {
    let Some(draw) = run.draws.get(c.draw).filter(|_| links > 0) else {
        return Ok(0.0);
    };
    let on = islands.of_pads(run, &draw.pads)?;
    for (k, supply) in run.supplies.iter().enumerate() {
        if k == c.supply || islands.of_pads(run, &supply.pads)?.is_disjoint(&on) {
            continue;
        }
        let own = run.couplings.iter().find(|c| c.supply == k && c.links());
        return match (own, &supply.reference) {
            (Some(next), _) => base_behind(run, islands, next, links - 1),
            (None, Some(back)) => level(run, back),
            (None, None) => Ok(0.0),
        };
    }
    Ok(0.0)
}

impl Side {
    /// Current the draws take out of this copper, A, signed.
    pub(crate) fn total_a(&self) -> f64 {
        self.draws.values().map(|d| d.0).sum()
    }

    /// The feeding source of highest EMF: the level a drop is counted from.
    pub(crate) fn reference_source(&self, id: &str) -> Result<(usize, &SideSource, f64), String> {
        self.sources
            .iter()
            .filter_map(|(&k, s)| Some((k, s, s.emf_v?)))
            .reduce(|a, b| if b.2.abs() > a.2.abs() { b } else { a })
            .ok_or_else(|| format!("no source feeds the copper of load {id}"))
    }

    /// Errors unless every source drives, and every draw takes, current of
    /// one direction: only then do shares of the loss divide a drop.
    pub(crate) fn check_one_way(&self, run: &Run, id: &str) -> Result<f64, String> {
        let total = self.total_a();
        let scale: f64 = self.draws.values().map(|d| d.0.abs()).sum();
        if total.is_nan() || total.abs() <= CURRENT_NOISE * scale || scale <= 0.0 {
            return Err(format!(
                "load {id}: its copper carries no net load current, so its drop cannot be divided"
            ));
        }
        let against = |i: f64| i * total.signum() < -CURRENT_NOISE * scale;
        if let Some((&k, _)) = self.sources.iter().find(|(_, s)| against(s.current_a)) {
            return Err(format!(
                "load {id}: source {} takes current from the copper it should feed, so the drop cannot be divided",
                supply_id(run, k)
            ));
        }
        if let Some((&k, _)) = self.draws.iter().find(|(_, d)| against(d.0)) {
            return Err(format!(
                "load {id}: load {} drives current the other way through the same copper, so the drop cannot be divided",
                draw_id(run, k)
            ));
        }
        Ok(total)
    }

    /// Ids of the draws that carry current here.
    pub(crate) fn drawing(&self, run: &Run) -> Vec<String> {
        let scale: f64 = self.draws.values().map(|d| d.0.abs()).sum();
        self.draws
            .iter()
            .filter(|(_, d)| d.0.abs() > CURRENT_NOISE * scale)
            .map(|(&k, _)| draw_id(run, k))
            .collect()
    }
}

pub(crate) fn supply_id(run: &Run, index: usize) -> String {
    run.supplies
        .get(index)
        .map_or_else(|| format!("#{index}"), |s| s.pads.id.clone())
}

fn draw_id(run: &Run, index: usize) -> String {
    run.draws
        .get(index)
        .map_or_else(|| format!("#{index}"), |d| d.pads.id.clone())
}

/// A draw's supply copper and, when it has return pads, its return copper.
pub(crate) struct Sides {
    pub supply: Side,
    pub back: Option<Side>,
}

pub(crate) fn sides(run: &Run, islands: &Islands, named: &NamedDraw<'_>) -> Result<Sides, String> {
    let id = &named.draw.pads.id;
    let supply = side(run, islands, &named.draw.pads)?;
    let back = match &named.draw.reference {
        Some(set) => Some(side(run, islands, set)?),
        None => None,
    };
    if back
        .as_ref()
        .is_some_and(|b| !b.islands.is_disjoint(&supply.islands))
    {
        return Err(format!(
            "load {id} has supply and return pads on the same copper"
        ));
    }
    let (_, _, emf) = supply.reference_source(id)?;
    let own = supply.draws.get(&named.index).map_or(0.0, |d| d.0);
    if own * emf < 0.0 {
        return Err(format!(
            "load {id} was solved driving current into its {emf} V rail (rails of both polarities in one solve); its voltages are not usable"
        ));
    }
    Ok(Sides { supply, back })
}
