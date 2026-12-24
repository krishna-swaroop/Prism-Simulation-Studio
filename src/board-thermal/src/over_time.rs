//! An analysis's phases (`ThermalAnalysis.over_time`): the setup as each one
//! changes it, the heat and surroundings that gives, and the run through them.
//!
//! The steady state of the setup as it stands is solved first; its mesh and
//! its copper temperatures serve the phases too. A phase's copper loss is one
//! DC solve at those temperatures, and follows each place's own temperature
//! from there: the current through a place hardly changes as copper warms.

use crate::error::ThermalError;
use crate::model::Model;
use crate::mounts::Holder;
use crate::network::{Network, Solver};
use crate::parts::{self, Heat, Part};
use crate::record::{Record, Recorder};
use crate::steady::{self, Environment, SteadyOptions};
use crate::transient::{self, Copper, Counts, Phase, Problem};
use dc_grid::circuit::Solution;
use sim_contracts::{
    HeatSource, OffCurve, OverRated, PartHeat, PhaseHold, ResultWarning, SimSetup, ThermalAnalysis,
    ThermalOverTime, ThermalPhase, TreeHeat, split_ref,
};
use std::collections::{BTreeMap, BTreeSet};

/// Shorter phases than this are over before heat has crossed the outermost
/// laminate row (`model::FIRST_ROW_M`), s: what happens in them is not
/// resolved.
pub const SHORTEST_S: f64 = 0.1;
/// Solves for the average start, each at the copper temperatures of the one
/// before.
const AVERAGE_PASSES: usize = 4;

/// The setup during one phase.
#[derive(Clone, Debug)]
struct State {
    spec: ThermalPhase,
    /// With the phase's load currents.
    setup: SimSetup,
    /// With the phase's part powers.
    overrides: Vec<HeatSource>,
    environment: Environment,
}

impl State {
    /// Each part's heat, the converters at `solution`'s operating points.
    fn heat(&self, solution: Option<&Solution>) -> TreeHeat {
        let heat = Heat {
            setup: &self.setup,
            overrides: &self.overrides,
        };
        heat.at(solution)
    }

    fn new(
        (setup, spec): (&SimSetup, &ThermalAnalysis),
        phase: &ThermalPhase,
        environment: &Environment,
    ) -> Result<Self, ThermalError> {
        let wrong = |what: String| ThermalError::Input(format!("phase {}: {what}", phase.id));
        let mut setup = setup.clone();
        for change in phase.loads.iter().flatten() {
            let load = setup.loads.iter_mut().find(|l| l.id == change.load);
            let load = load.ok_or_else(|| wrong(format!("no load {}", change.load)))?;
            load.current_a = change.current_a;
        }
        let mut overrides = spec.heat_sources.clone().unwrap_or_default();
        for change in phase.part_power.iter().flatten() {
            match overrides
                .iter_mut()
                .find(|o| o.component == change.component)
            {
                Some(own) => own.power_w = change.power_w,
                None => overrides.push(HeatSource {
                    component: change.component.clone(),
                    power_w: change.power_w,
                    compact_model: None,
                }),
            }
        }
        let given = setup.thermal_environment.as_ref();
        for hold in phase.held.iter().flatten() {
            let mounts = given.and_then(|g| g.mounts.as_ref()).into_iter().flatten();
            let straps = given.and_then(|g| g.attachments.as_ref());
            let known = match (&hold.mount, &hold.component) {
                (Some(id), None) => mounts.into_iter().any(|m| m.id == *id),
                (None, Some(part)) => straps.into_iter().flatten().any(|a| a.component == *part),
                _ => return Err(wrong("held names either a mount or a component".into())),
            };
            if !known {
                let name = hold.mount.as_ref().or(hold.component.as_ref());
                return Err(wrong(format!(
                    "nothing in thermal_environment holds {}",
                    name.map_or("", String::as_str)
                )));
            }
        }
        let ambient_c = phase.ambient_c.unwrap_or(environment.ambient_c);
        let surroundings = given.and_then(|g| g.surroundings_c);
        Ok(Self {
            environment: Environment {
                ambient_c,
                surroundings_c: phase.surroundings_c.or(surroundings).unwrap_or(ambient_c),
                ..*environment
            },
            spec: phase.clone(),
            setup,
            overrides,
        })
    }

    /// Parts whose load changes in this phase while their stated heat stays.
    fn stated(&self, base: &SimSetup) -> Vec<String> {
        let changed = self.setup.loads.iter().zip(&base.loads);
        let changed = changed.filter(|(now, was)| now.current_a != was.current_a);
        let own = |part: &String| {
            let named = self.spec.part_power.iter().flatten();
            let facts = self.setup.part_facts.as_ref().and_then(|f| f.get(part));
            let stated = facts.is_some_and(|f| f.dissipation_w.is_some())
                || self.overrides.iter().any(|o| o.component == *part);
            stated && !named.into_iter().any(|p| p.component == *part)
        };
        changed
            .filter_map(|(now, _)| now.component.clone())
            .filter(own)
            .collect()
    }

    /// What each tie of `model` is held at.
    fn held(&self, model: &Model) -> Vec<f64> {
        let ties = &model.net.network.ties;
        let mut out: Vec<f64> = ties.iter().map(|t| t.temperature_c).collect();
        for held in &model.held {
            let same = |h: &&PhaseHold| match &held.by {
                Holder::Mount(id) => h.mount.as_ref() == Some(id),
                Holder::Part(part) => {
                    let named = h.component.as_deref();
                    named.is_some_and(|c| split_ref(c).map_or(c, |(_, r)| r) == part)
                }
            };
            let to = if held.to_air {
                Some(self.environment.ambient_c)
            } else {
                let own = self.spec.held.iter().flatten().find(same);
                own.map(|h| h.temperature_c)
            };
            if let Some(to) = to {
                out[held.ties.clone()].fill(to);
            }
        }
        out
    }
}

/// The phases of an analysis.
#[derive(Clone, Debug, Default)]
pub struct OverTime {
    start: String,
    repeat: usize,
    states: Vec<State>,
}

impl OverTime {
    /// The phases of `spec`, an analysis of `setup`; it may have none.
    ///
    /// # Errors
    /// A phase that names a load, mount or heatsink the setup does not have,
    /// or two phases of one name.
    pub fn new(
        setup: &SimSetup,
        spec: &ThermalAnalysis,
        environment: &Environment,
        warnings: &mut Vec<ResultWarning>,
    ) -> Result<Self, ThermalError> {
        let Some(ThermalOverTime {
            start,
            phases,
            repeat,
        }) = &spec.over_time
        else {
            return Ok(Self::default());
        };
        let mut names = BTreeSet::new();
        if let Some(twice) = phases.iter().find(|p| !names.insert(p.id.as_str())) {
            return Err(ThermalError::Input(format!(
                "over_time has two phases {}",
                twice.id
            )));
        }
        let states = phases
            .iter()
            .map(|p| State::new((setup, spec), p, environment))
            .collect::<Result<Vec<State>, _>>()?;
        let out = Self {
            start: start.clone().unwrap_or_else(|| "ambient".into()),
            repeat: repeat.map_or(1, |r| r.max(1) as usize),
            states,
        };
        out.warn(setup, warnings);
        Ok(out)
    }

    /// The setups with each phase's loads.
    #[must_use]
    pub fn setups(&self) -> Vec<&SimSetup> {
        self.states.iter().map(|s| &s.setup).collect()
    }

    /// Each phase's part heat, the converters at the operating points of its
    /// own of `solutions`, or without any at the tree's.
    #[must_use]
    pub fn heats(&self, solutions: &[Solution]) -> Vec<TreeHeat> {
        let states = self.states.iter().enumerate();
        states.map(|(i, s)| s.heat(solutions.get(i))).collect()
    }

    fn warn(&self, setup: &SimSetup, warnings: &mut Vec<ResultWarning>) {
        let stated: BTreeSet<String> = self.states.iter().flat_map(|s| s.stated(setup)).collect();
        if !stated.is_empty() {
            warnings.push(ResultWarning {
                code: "phase-heat-stated".into(),
                message: "a phase changes the current of these parts but not their heat, which \
                          the setup states; give it in the phase's part_power"
                    .into(),
                refs: Some(stated.into_iter().collect()),
            });
        }
        let short = self
            .states
            .iter()
            .filter(|s| s.spec.duration_s < SHORTEST_S);
        let short: Vec<&str> = short.map(|s| s.spec.id.as_str()).collect();
        if !short.is_empty() {
            warnings.push(ResultWarning {
                code: "phase-too-short".into(),
                message: format!(
                    "phases {} are shorter than {SHORTEST_S} s: the peaks in them are not \
                     resolved, only what they leave behind",
                    short.join(", ")
                ),
                refs: None,
            });
        }
    }
}

/// The parts of `parts` that heat up without a stated heat capacity: those it
/// was worked out for from their size, and those with none.
#[must_use]
pub fn no_capacity(parts: &[Part]) -> Vec<ResultWarning> {
    let bare = parts.iter().filter(|p| p.origin.is_some());
    let bare = bare.filter(|p| p.limits.heat_capacity_j_per_k.is_none());
    let (sized, unsized_): (Vec<_>, Vec<_>) = bare.partition(|p| parts::by_size(p).is_some());
    let told = [
        (
            sized,
            "part-heat-capacity-assumed",
            "the heat these parts take to warm up was worked out from the size of their bodies",
        ),
        (
            unsized_,
            "part-heat-capacity-unknown",
            "these parts were taken to need no heat to warm up themselves, only the board under \
             them, so they read hot in short phases; give their size (body) or \
             heat_capacity_j_per_k in part_facts",
        ),
    ];
    let told = told.into_iter().filter(|t| !t.0.is_empty());
    told.map(|(parts, code, message)| ResultWarning {
        code: code.into(),
        message: message.into(),
        refs: Some(parts.iter().map(|p| p.reference.clone()).collect()),
    })
    .collect()
}

/// `base` with every part that gives off heat only in one of `phases`, at
/// none, and every fact only a phase misses.
#[must_use]
pub fn widen(mut base: TreeHeat, phases: &[TreeHeat]) -> TreeHeat {
    for own in phases {
        for part in &own.parts {
            if !base.parts.iter().any(|p| p.component == part.component) {
                base.parts.push(PartHeat {
                    power_w: 0.0,
                    ..part.clone()
                });
            }
        }
        for gap in &own.gaps {
            if !base.gaps.contains(gap) {
                base.gaps.push(gap.clone());
            }
        }
    }
    base
}

/// The solved setup the phases start from.
pub struct Base<'a> {
    pub model: &'a Model,
    pub parts: &'a [Part],
    pub steady_c: &'a [f64],
    pub options: SteadyOptions,
    pub copper: Copper,
    /// Highest board temperature allowed.
    pub limit_c: Option<f64>,
    pub tolerance_k: f64,
}

/// The run through the phases.
pub struct Run {
    pub start: String,
    pub record: Record,
    /// Converters over their rating in a phase, each in its worst.
    pub over_rated: Vec<(String, OverRated)>,
    /// Converters outside their efficiency curves, by phase.
    pub off_curve: Vec<(String, OffCurve)>,
    pub counts: Counts,
}

impl OverTime {
    fn over_rated(&self, heats: &[(TreeHeat, Vec<f64>)]) -> Vec<(String, OverRated)> {
        let mut worst: BTreeMap<&str, (String, &OverRated)> = BTreeMap::new();
        for (state, (heat, _)) in self.states.iter().zip(heats) {
            for own in &heat.over_rated {
                let known = worst.get(own.converter.as_str());
                if known.is_none_or(|k| own.output_a > k.1.output_a) {
                    worst.insert(&own.converter, (state.spec.id.clone(), own));
                }
            }
        }
        let owned = worst.into_values();
        owned.map(|(phase, own)| (phase, own.clone())).collect()
    }

    /// Runs through the phases, of which there is one at least, from `base`;
    /// `heats` are their part heat and copper loss per node.
    ///
    /// # Errors
    /// As [`transient::solve`].
    pub fn run(
        &self,
        base: &Base<'_>,
        heats: Vec<(TreeHeat, Vec<f64>)>,
    ) -> Result<Run, ThermalError> {
        let net = &base.model.net.network;
        let over_rated = self.over_rated(&heats);
        let named = self
            .states
            .iter()
            .zip(&heats)
            .flat_map(|(state, (heat, _))| {
                let phase = &state.spec.id;
                heat.off_curve.iter().map(|o| (phase.clone(), o.clone()))
            });
        let off_curve = named.collect();
        let powers: Vec<Vec<f64>> = heats
            .iter()
            .map(|h| parts::powers(base.parts, &h.0))
            .collect();
        let phases: Vec<Phase> = self
            .states
            .iter()
            .zip(heats)
            .zip(&powers)
            .map(|((state, (_, copper_w)), powers)| Phase {
                duration_s: state.spec.duration_s,
                heat_w: parts::node_heat(net.nodes, &base.model.placed, powers),
                copper_w,
                environment: state.environment,
                held_c: state.held(base.model),
            })
            .collect();
        let start_c = match self.start.as_str() {
            "steady" => base.steady_c.to_vec(),
            "average" => average(net, &phases, base)?,
            _ => vec![base.model.ambient_c; net.nodes],
        };
        // A part is judged as giving off the most it does in any phase.
        let mut parts = base.parts.to_vec();
        for (index, part) in parts.iter_mut().enumerate() {
            let most = powers.iter().map(|p| p[index]).fold(0.0, f64::max);
            part.power_w = part.power_w.map(|_| most);
        }
        let mut recorder = Recorder::new((base.model, &phases), self.repeat);
        let problem = Problem {
            net,
            phases: &phases,
            repeat: self.repeat,
            copper: &base.copper,
            start_c: &start_c,
            tolerance_k: base.tolerance_k,
            fixed: None,
        };
        let (_, counts) = transient::solve(&problem, &mut recorder)?;
        let names = self.states.iter().map(|s| s.spec.id.clone()).collect();
        Ok(Run {
            start: self.start.clone(),
            record: recorder.finish(parts, names, (&base.copper, base.limit_c)),
            over_rated,
            off_curve,
            counts,
        })
    }
}

/// The steady state of the phases' mean heat and surroundings.
fn average(net: &Network, phases: &[Phase], base: &Base<'_>) -> Result<Vec<f64>, ThermalError> {
    let whole: f64 = phases.iter().map(|p| p.duration_s).sum();
    let mean = |of: &dyn Fn(&Phase) -> f64| -> f64 {
        phases.iter().map(|p| of(p) * p.duration_s / whole).sum()
    };
    let environment = Environment {
        ambient_c: mean(&|p| p.environment.ambient_c),
        surroundings_c: mean(&|p| p.environment.surroundings_c),
        ..phases[0].environment
    };
    let mut net = net.clone();
    for (i, tie) in net.ties.iter_mut().enumerate() {
        tie.temperature_c = mean(&|p| p.held_c[i]);
    }
    let parts: Vec<f64> = (0..net.nodes).map(|n| mean(&|p| p.heat_w[n])).collect();
    let loss: Vec<f64> = (0..net.nodes)
        .map(|n| mean(&|p| p.copper_w.get(n).copied().unwrap_or(0.0)))
        .collect();
    let mut t = base.steady_c.to_vec();
    let mut kept: Option<Solver> = None;
    for _ in 0..AVERAGE_PASSES {
        let hot = |n: usize| match loss[n] {
            0.0 => 0.0,
            w => w * base.copper.factor(n, t[n]),
        };
        let heat_w: Vec<f64> = parts.iter().enumerate().map(|(n, w)| w + hot(n)).collect();
        let from = (Some(t.as_slice()), &mut kept);
        t = steady::solve_with(&net, &environment, &heat_w, from, &base.options)?.temperature_c;
    }
    Ok(t)
}
