//! `pi-decoupling`: which capacitors of the named impedance check matter,
//! the best next change, and the cheapest set that meets the targets, on
//! the check's own extraction. Targets, voltages, models, ratings and the
//! parts to choose from are the power tree's.

use crate::Produced;
use crate::output::Failure;
use crate::pi_decoupling_out as out;
use crate::pi_engine::{build_part, load_target, net as bare, rail_v};
use crate::pi_extract::Role;
use crate::pi_network::{Network, network};
use crate::progress::Progress;
use crate::staging::Staged;
use pdn::decoupling::optimise::{
    CostTerm, Existing, Limits, Objective, Outcome, optimise, suggest,
};
use pdn::decoupling::problem::{Observed, Part as Choice, Problem, Site, State};
use pdn::decoupling::rank::{RankOptions, rank};
use pdn::decoupling::score::{Score, score};
use pdn::parts::{Conditions, Part};
use sim_contracts::{
    Analysis, AnalysisRealization, AnalysisSpec, ComponentAssignment, DecouplingOptimiser,
    DecouplingSettings, Defaults, LibraryPart, SiteChange,
};
use std::collections::BTreeMap;

pub const ENGINE_ID: &str = "pi-decoupling";

/// A part acts on a load where it takes at least this share of its current.
const ACTING_SHARE: f64 = 0.1;
/// Loop inductances are read near this frequency: above the planes'
/// charging, below their first resonance on most boards.
const INDUCTANCE_HZ: f64 = 1e8;
/// Largest step between the judged frequencies, as a part of them: a peak of
/// quality 10 between two is read within 0.04 dB.
const STEP: f64 = 0.01;
/// Share of the violation a proposed change must take off.
const LEAST_GAIN: f64 = 0.01;
/// Impedance of a part that is as good as a short.
const PERFECT_OHM: f64 = 1e-6;
/// Moves one search may make; a rail has far fewer sites.
const MOST_MOVES: usize = 1000;

/// Where a kind of capacitor comes from, as a change names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Origin {
    /// A part of the tree's library, by id.
    Library(String),
    /// A part on the board, by its designator.
    Like(String),
}

/// A kind of capacitor: a model with what says where it may go.
pub(crate) struct Kind {
    pub origin: Origin,
    pub part: Part,
    /// Footprints it fits; `None` for any.
    footprints: Option<Vec<String>>,
    pub max_voltage_v: Option<f64>,
    cost: Option<f64>,
    area_m2: Option<f64>,
    /// May be proposed; a fitted part outside the library may not.
    offered: bool,
}

impl Kind {
    fn fits(&self, footprint: Option<&String>, rail_v: f64) -> bool {
        let size = match (&self.footprints, footprint) {
            (None, _) => true,
            (Some(own), Some(site)) => own.contains(site),
            (Some(_), None) => false,
        };
        size && self.max_voltage_v.is_none_or(|v| v >= rail_v.abs())
    }
}

/// One rail's kinds follow another's in the problem's parts, since the DC
/// bias of the rail is in the impedance; locked parts come last.
pub(crate) struct Case<'a> {
    pub staged: &'a Staged,
    pub net: &'a Network,
    pub kinds: Vec<Kind>,
    pub problem: Problem<'a>,
    /// The board as fitted, or with the settings' changes.
    pub state: State,
    /// Loads with a target, by their place in the check.
    pub judged: Vec<usize>,
}

impl Case<'_> {
    /// The kind of the problem's part `p`; `None` for a locked part.
    pub fn kind(&self, p: usize) -> Option<&Kind> {
        let rails = self.net.plan.rails.len();
        (p < rails * self.kinds.len()).then(|| &self.kinds[p % self.kinds.len()])
    }

    /// Part `p` at site `s`, or nothing there, as a change of the setup.
    pub fn change(&self, s: usize, p: Option<usize>) -> SiteChange {
        let origin = p.and_then(|p| self.kind(p)).map(|k| &k.origin);
        let (part, like) = match origin {
            Some(Origin::Library(id)) => (Some(id.clone()), None),
            Some(Origin::Like(r)) => (None, Some(r.clone())),
            None => (None, None),
        };
        SiteChange {
            site: self.problem.sites[s].name.clone(),
            part,
            like,
        }
    }

    /// What turns state `from` into `to`, by site.
    pub fn changes(&self, from: &State, to: &State) -> Vec<SiteChange> {
        let pairs = from.0.iter().zip(&to.0).enumerate();
        pairs
            .filter(|(_, (a, b))| a != b)
            .map(|(s, (_, b))| self.change(s, *b))
            .collect()
    }

    /// The conditions on rail `rail` (a net) of the check.
    pub fn conditions(&self, rail: &str) -> Conditions {
        conditions(self.staged, self.net, rail)
    }
}

fn conditions(staged: &Staged, net: &Network, rail: &str) -> Conditions {
    net.plan.conditions(rail_v(staged, rail))
}

type Components = BTreeMap<String, ComponentAssignment>;

fn assignment<'c>(components: &'c Components, part: &str) -> Option<&'c ComponentAssignment> {
    let mut all = components.iter();
    all.find(|(k, _)| bare(k) == part).map(|(_, c)| c)
}

fn capacitor(components: &Components, part: &str) -> bool {
    let model = assignment(components, part).and_then(|c| c.model.as_ref());
    model.is_some_and(|m| m.kind == "capacitor")
}

fn library_kind(staged: &Staged, l: &LibraryPart, offered: bool) -> Result<Kind, Failure> {
    let part = build_part(staged, &l.model)
        .map_err(|e| Failure::new("model-invalid", format!("library part {}: {e}", l.id)))?
        .ok_or_else(|| {
            let what = format!("library part {} has no impedance model", l.id);
            Failure::new("model-invalid", what)
        })?;
    Ok(Kind {
        origin: Origin::Library(l.id.clone()),
        part,
        footprints: l.footprints.clone(),
        max_voltage_v: l.max_voltage_v,
        cost: l.cost,
        area_m2: l.area_mm2.map(|a| a * 1e-6),
        offered,
    })
}

/// The library, then every distinct model fitted on the board that is not
/// in it. Without a library the fitted parts are what there is to propose,
/// each on the footprints it already sits on.
fn kinds(
    staged: &Staged,
    net: &Network,
    components: &Components,
    footprints: &BTreeMap<String, String>,
    only: Option<&Vec<String>>,
) -> Result<Vec<Kind>, Failure> {
    let library = staged.setup.library.as_deref().unwrap_or_default();
    if let Some(id) = only
        .into_iter()
        .flatten()
        .find(|id| !library.iter().any(|l| l.id == **id))
    {
        let what = format!("no library part {id}");
        return Err(Failure::new("unknown-part", what));
    }
    let offered = |l: &LibraryPart| only.is_none_or(|ids| ids.contains(&l.id));
    let mut out = library
        .iter()
        .map(|l| library_kind(staged, l, offered(l)))
        .collect::<Result<Vec<_>, _>>()?;
    let board = &staged.setup.bundle.board_id;
    let facts = staged.setup.part_facts.as_ref();
    for port in net.plan.ports.iter().filter(|p| p.role == Role::Site) {
        let snapshot = assignment(components, &port.part).and_then(|c| c.model.as_ref());
        let Some(snapshot) = snapshot.filter(|m| m.kind == "capacitor") else {
            continue;
        };
        let part = build_part(staged, snapshot)
            .map_err(|e| Failure::new("model-invalid", format!("{}: {e}", port.part)))?;
        let Some(part) = part else { continue };
        let own = footprints.get(&port.part);
        if let Some(known) = out.iter_mut().find(|k| k.part.id == part.id) {
            if let (Origin::Like(_), Some(all), Some(f)) =
                (&known.origin, &mut known.footprints, own)
                && !all.contains(f)
            {
                all.push(f.clone());
            }
            continue;
        }
        let rating = facts.and_then(|f| f.get(&format!("{board}:{}", port.part)));
        out.push(Kind {
            origin: Origin::Like(port.part.clone()),
            part,
            footprints: Some(own.into_iter().cloned().collect()),
            max_voltage_v: rating.and_then(|r| r.max_voltage_v),
            cost: None,
            area_m2: None,
            offered: library.is_empty(),
        });
    }
    Ok(out)
}

/// The problem's sites with what is on them: capacitors and unpopulated
/// footprints to choose for, everything else that is modelled locked.
struct Sites {
    sites: Vec<Site>,
    placed: Vec<Option<usize>>,
    locked: Vec<Choice>,
}

fn sites(
    (staged, net): (&Staged, &Network),
    kinds: &[Kind],
    components: &Components,
    footprints: &BTreeMap<String, String>,
    use_unpopulated: bool,
) -> Sites {
    let first_locked = net.plan.rails.len() * kinds.len();
    let mut out = Sites {
        sites: Vec::new(),
        placed: Vec::new(),
        locked: Vec::new(),
    };
    for (i, (spec, model)) in net.plan.ports.iter().zip(&net.models).enumerate() {
        let seat = net.plan.seat(&net.ex.x, i);
        let Some(seat) = seat.filter(|_| !spec.watched()) else {
            continue;
        };
        let rail = net.plan.rails.iter().position(|r| *r == spec.rail);
        let base = rail.unwrap_or(0) * kinds.len();
        let source = assignment(components, &spec.part).map(|c| c.source.as_str());
        let empty = spec.site() && source == Some("ignored");
        let movable = spec.site() && capacitor(components, &spec.part);
        let (placed, locked) = match model {
            Some(m) if movable => {
                let k = kinds.iter().position(|k| k.part.id == m.id);
                (k.map(|k| base + k), false)
            }
            Some(m) => {
                let c = conditions(staged, net, &spec.rail);
                out.locked.push(Choice {
                    id: spec.part.clone(),
                    z: curve(m, &net.ex.x.freqs, &c),
                    cost: None,
                    area_m2: None,
                });
                (Some(first_locked + out.locked.len() - 1), true)
            }
            None if empty && use_unpopulated => (None, false),
            // fitted without a model: open, and reported as a gap
            None => continue,
        };
        let volts = rail_v(staged, &spec.rail);
        let footprint = footprints.get(&spec.part);
        let fit = kinds.iter().enumerate();
        let allowed = fit
            .filter(|(_, k)| k.offered && k.fits(footprint, volts))
            .map(|(k, _)| base + k)
            .collect();
        out.sites.push(Site {
            name: spec.part.clone(),
            port: seat.port,
            sense: Some(seat.sense).filter(|&s| s != seat.port),
            allowed: if locked { Vec::new() } else { allowed },
            locked,
        });
        out.placed.push(placed);
    }
    out
}

fn curve(part: &Part, freqs: &[f64], c: &Conditions) -> Vec<pdn::impedance::Complex64> {
    let z = |f: &f64| part.impedance(std::f64::consts::TAU * f, c);
    freqs.iter().map(z).collect()
}

/// The setup's changes on `state`.
fn changed(case: &Case<'_>, changes: &[SiteChange]) -> Result<State, Failure> {
    let mut state = case.state.clone();
    let rails = &case.net.plan.rails;
    for c in changes {
        let name = bare(&c.site);
        let site = case.problem.sites.iter().position(|s| s.name == name);
        let s = site
            .filter(|&s| !case.problem.sites[s].locked)
            .ok_or_else(|| {
                let what = format!("{name} is not a capacitor site of these rails");
                Failure::new("unknown-site", what)
            })?;
        let wanted = match (&c.part, &c.like) {
            (Some(id), _) => Origin::Library(id.clone()),
            (None, Some(like)) => Origin::Like(bare(like).to_owned()),
            (None, None) => {
                state.0[s] = None;
                continue;
            }
        };
        let kind = case.kinds.iter().position(|k| k.origin == wanted);
        let kind = kind.or_else(|| fitted_like(case, &wanted)).ok_or_else(|| {
            let what = format!("no {wanted} to put on {name}");
            Failure::new("unknown-part", what)
        })?;
        let spec = case.net.plan.ports.iter().find(|p| p.part == name);
        let rail = spec.and_then(|p| rails.iter().position(|r| *r == p.rail));
        state.0[s] = Some(rail.unwrap_or(0) * case.kinds.len() + kind);
    }
    Ok(state)
}

/// The kind of the fitted part a change copies, when another part of the
/// same kind stands for it.
fn fitted_like(case: &Case<'_>, wanted: &Origin) -> Option<usize> {
    let Origin::Like(part) = wanted else {
        return None;
    };
    let s = case.problem.sites.iter().position(|s| s.name == *part)?;
    let p = case.state.0[s]?;
    case.kind(p).map(|_| p % case.kinds.len())
}

fn objective(o: &DecouplingOptimiser) -> Result<Objective, Failure> {
    let refuse = |what: String| Failure::new("setup-unreadable", what);
    if o.objective.as_deref() == Some("min-violation") {
        let count = o
            .count
            .ok_or_else(|| refuse("min-violation needs a part count".into()))?;
        return Ok(Objective::MinViolation {
            count: count as usize,
        });
    }
    let names = o.priority.as_deref().unwrap_or_default();
    let term = |n: &String| match n.as_str() {
        "count" => Ok(CostTerm::Count),
        "bom-lines" => Ok(CostTerm::BomLines),
        "area" => Ok(CostTerm::Area),
        "cost" => Ok(CostTerm::Cost),
        other => Err(refuse(format!("unknown cost term {other}"))),
    };
    let priority = names.iter().map(term).collect::<Result<Vec<_>, _>>()?;
    Ok(Objective::MinCost { priority })
}

fn search(case: &Case<'_>, o: &DecouplingOptimiser) -> Result<Outcome, Failure> {
    let limits = Limits {
        max_count: o.max_count.map(|n| n as usize),
        max_bom_lines: o.max_bom_lines.map(|n| n as usize),
        existing: match o.existing.as_deref() {
            Some("fixed") => Existing::Fixed,
            Some("swappable") => Existing::Swappable,
            _ => Existing::Removable,
        },
        max_moves: MOST_MOVES,
    };
    optimise(&case.problem, &case.state, &objective(o)?, &limits).map_err(failed)
}

fn failed(e: String) -> Failure {
    Failure::new("decoupling-failed", e)
}

/// The loads of the check with a target in `band`, as the problem observes them.
fn observed(
    staged: &Staged,
    net: &Network,
    band: [f64; 2],
) -> Result<(Vec<usize>, Vec<Observed>), Failure> {
    let freqs = net.ex.x.freqs.iter().copied();
    let freqs: Vec<f64> = freqs.filter(|f| *f >= band[0] && *f <= band[1]).collect();
    let mut below = None;
    let ports = net.load_ports()?;
    let loads = net.plan.a.loads.iter().zip(ports).enumerate();
    let (judged, observed): (Vec<_>, Vec<_>) = loads
        .filter_map(|(k, (l, port))| {
            let name = l.id.clone();
            let target = load_target(staged, l)?;
            if freqs.iter().all(|&f| target.at(f).is_none()) {
                below = Some(name);
                return None;
            }
            Some((k, Observed { name, port, target }))
        })
        .unzip();
    let regulators = net.plan.unregulated(&net.models).join(", ");
    if let (true, Some(load), false) = (observed.is_empty(), below, regulators.is_empty()) {
        let what = format!(
            "{regulators} has no output impedance, and the target of {load} ends where a \
             regulator and not the capacitors holds the rail: give it one on the power tree"
        );
        return Err(Failure::new("regulator-unmodelled", what));
    }
    if observed.is_empty() {
        return Err(Failure::new(
            "no-target",
            "no load of these rails has a target impedance: give the loads and converter inputs a \
             current step and \
             their rail a ripple limit on the power tree",
        ));
    }
    Ok((judged, observed))
}

/// The settings a run reads, each the setup's or the contract's default.
struct Used {
    guard_db: f64,
    idle_db: f64,
    suggestions: u32,
    unpopulated: bool,
}

impl Used {
    /// Fills in what `s` leaves out, the optimiser's too, recording it.
    fn of(s: &mut DecouplingSettings, d: &mut Defaults) -> Self {
        if let Some(o) = &mut s.optimiser {
            let objective = d.fill("/optimiser/objective", &mut o.objective, "min-cost".into());
            d.fill("/optimiser/existing", &mut o.existing, "removable".into());
            if objective == "min-cost" {
                let first = vec!["count".into(), "bom-lines".into()];
                d.fill("/optimiser/priority", &mut o.priority, first);
            }
        }
        Self {
            guard_db: d.fill("/guard_db", &mut s.guard_db, 0.0),
            idle_db: d.fill("/idle_db", &mut s.idle_db, 0.5),
            suggestions: d.fill("/suggestions", &mut s.suggestions, 5),
            unpopulated: d.fill("/use_unpopulated", &mut s.use_unpopulated, true),
        }
    }
}

fn case<'a>(
    staged: &'a Staged,
    net: &'a Network,
    geometry: &prism_geometry::Geometry<'_>,
    (s, used): (&DecouplingSettings, &Used),
) -> Result<Case<'a>, Failure> {
    let components = staged
        .setup
        .components()
        .map_err(|e| Failure::new("setup-unreadable", e))?;
    let placed = geometry.components().iter();
    let footprints: BTreeMap<String, String> = placed
        .map(|c| (c.refdes.clone(), c.footprint.clone()))
        .collect();
    let top = net.plan.s.f_max_hz.min(net.ex.validity_hz);
    let band = [net.plan.judged_from(&net.models), top];
    let (judged, observed) = observed(staged, net, band)?;
    let only = s.optimiser.as_ref().and_then(|o| o.parts.as_ref());
    let kinds = kinds(staged, net, &components, &footprints, only)?;
    let at = sites(
        (staged, net),
        &kinds,
        &components,
        &footprints,
        used.unpopulated,
    );
    let mut parts = Vec::new();
    for rail in &net.plan.rails {
        let c = conditions(staged, net, rail);
        parts.extend(kinds.iter().map(|k| Choice {
            id: match &k.origin {
                Origin::Library(id) => id.clone(),
                Origin::Like(_) => k.part.id.clone(),
            },
            z: curve(&k.part, &net.ex.x.freqs, &c),
            cost: k.cost,
            area_m2: k.area_m2,
        }));
    }
    parts.extend(at.locked);
    let mut case = Case {
        staged,
        net,
        kinds,
        problem: Problem {
            x: &net.ex.x,
            observed,
            sites: at.sites,
            parts,
            band,
            guard_db: used.guard_db,
        },
        state: State(at.placed),
        judged,
    };
    case.state = changed(&case, s.changes.as_deref().unwrap_or_default())?;
    Ok(case)
}

/// Runs the decoupling analysis of the staged job.
///
/// # Errors
/// A [`Failure`] with a stable code: `no-target` names what the power tree
/// lacks, `regulator-unmodelled` the regulator every target depends on,
/// `unknown-site` and `unknown-part` a change that cannot be made.
pub fn run(
    staged: &Staged,
    analysis: &Analysis,
    geometry: &prism_geometry::Geometry<'_>,
    progress: &mut Progress,
) -> Result<Produced, Failure> {
    let spec = analysis
        .spec()
        .map_err(|e| Failure::new("setup-unreadable", e))?;
    let Some(AnalysisSpec::Decoupling(mut a)) = spec else {
        let what = format!("{} is not decoupling", analysis.id);
        return Err(Failure::new("wrong-analysis", what));
    };
    let mut defaults = Defaults::default();
    let s = a.settings.get_or_insert_default();
    let used = Used::of(s, &mut defaults);
    let s = &*s;
    let mut net = network(staged, &a.impedance, geometry, progress)?;
    net.ex.x = net.ex.x.finer(STEP);
    let case = case(staged, &net, geometry, (s, &used))?;
    progress.stage("evaluate");
    let now = score(&case.problem, &case.state).map_err(failed)?;
    let near = |f: &&f64| (f.min(case.problem.band[1]) / INDUCTANCE_HZ).ln().abs();
    let grid = net.ex.x.freqs.iter();
    let inductance_hz = grid.min_by(|a, b| near(a).total_cmp(&near(b)));
    let ranked = rank(
        &case.problem,
        &case.state,
        &RankOptions {
            idle_db: used.idle_db,
            inductance_hz: inductance_hz.copied().unwrap_or(INDUCTANCE_HZ),
            share: ACTING_SHARE,
        },
    )
    .map_err(failed)?;
    let mut suggestions = suggest(&case.problem, &case.state, usize::MAX).map_err(failed)?;
    suggestions.retain(|x| worthwhile(&now, &x.score));
    suggestions.truncate(used.suggestions as usize);
    let best = match &s.optimiser {
        Some(o) => {
            progress.stage("optimise");
            Some((o, search(&case, o)?))
        }
        None => None,
    };
    let found = out::Found {
        now,
        perfect: perfect(&case)?,
        ranked,
        suggestions,
        best,
    };
    let mut out = out::output(&case, &found)?;
    let ran = net.ex.realization("decoupling", s.clone(), defaults);
    out.realization = Some(AnalysisRealization::Decoupling(ran));
    Ok(out)
}

/// Whether a change is worth proposing: where a target is missed, one that
/// takes off part of the violation; where all are met, one that saves a
/// part or its cost.
fn worthwhile(now: &Score, after: &Score) -> bool {
    if now.met {
        return after.count < now.count
            || matches!((now.cost, after.cost), (Some(a), Some(b)) if b < a);
    }
    after.violation_db_decades < now.violation_db_decades * (1.0 - LEAST_GAIN)
}

/// The score with a part of no impedance on every site that may change: no
/// choice of parts does better where the connections to them are the limit.
fn perfect(case: &Case<'_>) -> Result<Score, Failure> {
    let mut problem = case.problem.clone();
    let z = vec![pdn::impedance::Complex64::new(PERFECT_OHM, 0.0); problem.x.freqs.len()];
    problem.parts.push(Choice {
        id: "perfect".into(),
        z,
        cost: None,
        area_m2: None,
    });
    let last = problem.parts.len() - 1;
    let at = |(s, now): (&Site, &Option<usize>)| if s.locked { *now } else { Some(last) };
    let state = State(problem.sites.iter().zip(&case.state.0).map(at).collect());
    score(&problem, &state).map_err(failed)
}
