//! Electro-thermal coupling (sim-adr-0013): DC with resistivity at
//! the current temperature map, Joule heat into the thermal network, a
//! steady thermal solve, element temperatures back into the DC solve, until
//! both the temperature change and the voltage change are within the
//! setup's tolerances. Reaching the iteration limit is an error, never a
//! partial result.
//!
//! The DC mesh is built once at the board temperature the DC settings give
//! and reused on every pass; only the per-element resistivity factors
//! change. One-way coupling stops after the first thermal solve.
//!
//! The tolerances, relaxation and limit are the setup's
//! (`CouplingSettings`); [`crate::settings`] fills and records what it
//! leaves out.

use crate::assemble::BoardNetwork;
use crate::board::ThermalBoard;
use crate::dcmap::{self, DcMap};
use crate::error::ThermalError;
use crate::mesh::ThermalMesh;
use crate::network::Solver;
use crate::steady::{self, Environment, Steady, SteadyOptions};
use dc_grid::circuit::{BarrelSegment, Draw, Solution};
use dc_grid::engine::{self, BudgetRecord, Observer, Prepared, Run};
use dc_grid::mesh::Mesh;
use prism_geometry::Geometry;
use sim_contracts::{Analysis, SimSetup};
use std::collections::BTreeMap;

/// Outer loop settings (the setup's `CouplingSettings`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CouplingOptions {
    /// `false`: DC once, then thermal; resistivity is not updated.
    pub two_way: bool,
    /// Element temperature relaxation, halved when the change grows.
    pub relaxation: f64,
    /// Stop when no DC element's temperature moves more than this, K.
    pub tolerance_k: f64,
    /// ... and no node voltage moves more than this share of the largest.
    pub voltage_tolerance: f64,
    pub max_iterations: usize,
}

/// The thermal half of the problem.
pub struct ThermalSide<'a> {
    pub board: &'a ThermalBoard,
    pub mesh: &'a ThermalMesh,
    /// The board network with the component sources placed.
    pub net: &'a BoardNetwork,
    pub environment: &'a Environment,
    pub steady: SteadyOptions,
}

/// One outer pass.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Pass {
    pub iteration: usize,
    /// Copper and barrel Joule loss of this pass's DC solve, W.
    pub joule_w: f64,
    /// Joule power that found no thermal node, W.
    pub unmapped_w: f64,
    pub max_temperature_c: f64,
    /// Largest element temperature change, K.
    pub max_change_k: f64,
    /// Largest relative node-voltage change from the previous pass.
    pub max_voltage_change: f64,
    pub relaxation: f64,
}

/// A converged coupled solution.
pub struct Coupled {
    pub run: Run,
    /// The first pass's DC solution, on copper at the DC settings' board
    /// temperature: what the DC analysis alone gives.
    pub cold: Solution,
    pub thermal: Steady,
    /// Node heat of the last thermal solve, W.
    pub heat_w: Vec<f64>,
    pub passes: Vec<Pass>,
    /// The thermal network's last factorisation.
    pub solver: Option<Solver>,
    /// The other states' loss, copper as hot as in `thermal`.
    pub others: Vec<OtherLoss>,
    /// How copper follows its temperature.
    pub copper: CopperLaw,
}

/// The copper loss with other load currents.
pub struct OtherLoss {
    pub solution: Solution,
    /// Per thermal node, W.
    pub node_w: Vec<f64>,
}

/// The DC half, prepared and meshed once.
pub struct Electric {
    analysis: Analysis,
    prepared: Prepared,
    mesh: Mesh,
    budget: BudgetRecord,
}

impl Electric {
    /// Prepares and meshes the DC analysis `analysis` of `setup`.
    ///
    /// # Errors
    /// As the DC engine.
    pub fn new(
        setup: &SimSetup,
        analysis: &Analysis,
        geometry: &Geometry<'_>,
        observer: &mut dyn Observer,
    ) -> Result<Self, ThermalError> {
        let prepared = engine::prepare(setup, analysis, geometry, observer)?;
        observer.stage("mesh");
        let (mesh, budget) = match prepared.resolved.adaptive {
            Some(settings) => {
                let (mesh, _, budget) = engine::adaptive_mesh(&prepared, settings, observer)?;
                (mesh, budget)
            }
            None => engine::mesh_for(&prepared.model, &prepared.resolved, observer)?,
        };
        Ok(Self {
            analysis: analysis.clone(),
            prepared,
            mesh,
            budget,
        })
    }

    /// The DC solution on copper at the DC settings' board temperature.
    ///
    /// # Errors
    /// As the DC engine.
    pub fn solve(&self) -> Result<Solution, ThermalError> {
        Ok(self.prepared.solve(&self.mesh)?)
    }

    /// The DC solution with the load currents of each of `setups`, else the
    /// same as the one this was made from, whose solution is `base`; on copper
    /// as it is now. Currents met before are not solved again.
    ///
    /// # Errors
    /// As the DC engine.
    pub fn solve_each(
        &mut self,
        base: &Solution,
        setups: &[&SimSetup],
    ) -> Result<Vec<Solution>, ThermalError> {
        let amperes = |draws: &[Draw]| draws.iter().map(|d| d.current_a).collect::<Vec<f64>>();
        let mut met: Vec<(Vec<f64>, usize)> = Vec::new();
        let mut out: Vec<Solution> = Vec::with_capacity(setups.len());
        let own = amperes(&self.prepared.draws);
        for setup in setups {
            let draws = dc_grid::rails::circuit_of(setup, &self.analysis)?.draws;
            let now = amperes(&draws);
            let solution = if now == own {
                base.clone()
            } else if let Some((_, same)) = met.iter().find(|m| m.0 == now) {
                out[*same].clone()
            } else {
                let kept = std::mem::replace(&mut self.prepared.draws, draws);
                let solution = self.solve();
                self.prepared.draws = kept;
                met.push((now, out.len()));
                solution?
            };
            out.push(solution);
        }
        Ok(out)
    }

    /// The setup's barrel plating thickness, metres.
    #[must_use]
    pub fn plating_m(&self) -> Option<f64> {
        self.prepared.resolved.plating_m
    }

    /// The weights between this DC mesh and `thermal`'s network.
    ///
    /// # Errors
    /// As [`dcmap::build`].
    pub fn map(&self, thermal: &ThermalSide<'_>) -> Result<DcMap, ThermalError> {
        dcmap::build(
            thermal.board,
            thermal.mesh,
            thermal.net,
            (&self.mesh, &self.prepared.model),
        )
    }

    /// The copper loss of `solution` as heat on `nodes` thermal nodes, W.
    #[must_use]
    pub fn joule(&self, solution: &Solution, map: &DcMap, nodes: usize) -> Joule {
        let p = &self.prepared;
        let fields = engine::fields(&self.mesh, solution, &p.electrics, p.scale.as_ref());
        let fragment_w = fields.branch_joule_w.unwrap_or(fields.joule_w);
        let barrels = barrel_powers(solution);
        let total_w = fragment_w.iter().sum::<f64>() + barrels.iter().map(|b| b.1).sum::<f64>();
        let (node_w, unmapped_w) = map.heat(nodes, &fragment_w, &barrels);
        Joule {
            node_w,
            total_w,
            unmapped_w,
        }
    }
}

/// Copper and barrel loss on the thermal nodes.
pub struct Joule {
    pub node_w: Vec<f64>,
    pub total_w: f64,
    /// Loss that found no thermal node.
    pub unmapped_w: f64,
}

/// Node heat of the parts at a DC solution, W, for parts whose heat follows
/// it (converters).
pub type PartHeat<'a> = &'a dyn Fn(&Solution) -> Vec<f64>;

/// Minimum relaxation factor after repeated damping steps.
const MIN_RELAXATION: f64 = 0.0625;

/// Runs the prepared DC half coupled to `thermal`, whose parts give off
/// `parts`, and at the temperatures reached solves for the load currents of
/// each of `others`.
///
/// # Errors
/// DC or thermal failures; [`ThermalError::NotConverged`] at the iteration
/// limit; [`ThermalError::Runaway`] when temperature and loss keep rising.
pub fn couple(
    mut electric: Electric,
    thermal: &ThermalSide<'_>,
    (parts, others): (PartHeat<'_>, &[&SimSetup]),
    options: &CouplingOptions,
    observer: &mut dyn Observer,
) -> Result<Coupled, ThermalError> {
    let map = electric.map(thermal)?;
    let copper = copper_law(&electric.prepared);
    let mut state = State {
        fragment_c: vec![copper.run_c; electric.mesh.fragments.len()],
        run_c: copper.run_c,
        relaxation: options.relaxation,
        ..State::default()
    };
    for iteration in 1..=options.max_iterations.max(1) {
        observer.stage("electro-thermal pass");
        let (solution, outputs) = electric.prepared.solve_with_ports(&electric.mesh)?;
        let outcome = pass(&electric, &solution, (&map, thermal, parts), &mut state)?;
        let pass = state.record(iteration, &solution, outcome);
        let within = iteration > 1
            && pass.max_change_k < options.tolerance_k
            && pass.max_voltage_change < options.voltage_tolerance;
        let done = !options.two_way || within;
        let cold = state.cold.get_or_insert_with(|| solution.clone()).clone();
        if done {
            let nodes = thermal.net.network.nodes;
            for solution in electric.solve_each(&solution, others)? {
                let node_w = electric.joule(&solution, &map, nodes).node_w;
                state.others.push(OtherLoss { solution, node_w });
            }
            let run = engine::finish(
                electric.prepared,
                (electric.mesh, solution, electric.budget),
                (false, outputs),
                observer,
            )?;
            let copper = CopperLaw {
                coefficient_per_k: if options.two_way {
                    copper.coefficient_per_k
                } else {
                    0.0
                },
                ..copper
            };
            return Ok(state.finish((run, cold), copper));
        }
        state.check_runaway()?;
        electric.prepared.scale = Some(dcmap::scale(
            (&state.fragment_c, &state.barrel_c),
            copper.coefficient_per_k,
            copper.reference_c,
            copper.run_c,
        ));
    }
    Err(ThermalError::NotConverged {
        what: "electro-thermal coupling",
        iterations: options.max_iterations,
        last_change_k: state.passes.last().map_or(f64::NAN, |p| p.max_change_k),
    })
}

/// The copper law the DC run's slices hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopperLaw {
    /// Zero for a run that leaves copper at the DC analysis's temperature.
    pub coefficient_per_k: f64,
    pub reference_c: f64,
    /// The DC analysis's own temperature.
    pub run_c: f64,
}

fn copper_law(prepared: &Prepared) -> CopperLaw {
    prepared.conductors.first().map_or(
        CopperLaw {
            coefficient_per_k: dc_grid::material::DEFAULT_TEMPERATURE_COEFFICIENT_PER_K,
            reference_c: dc_grid::material::DEFAULT_REFERENCE_TEMPERATURE_C,
            run_c: dc_grid::material::DEFAULT_REFERENCE_TEMPERATURE_C,
        },
        |c| CopperLaw {
            coefficient_per_k: c.temperature_coefficient_per_k,
            reference_c: c.reference_temperature_c,
            run_c: c.board_temperature_c,
        },
    )
}

#[derive(Default)]
struct State {
    fragment_c: Vec<f64>,
    barrel_c: BTreeMap<u32, f64>,
    prev_delta: Vec<f64>,
    run_c: f64,
    node_c: Option<Vec<f64>>,
    voltages: Option<Vec<f64>>,
    relaxation: f64,
    passes: Vec<Pass>,
    last: Option<(Steady, Vec<f64>)>,
    /// The thermal network's factorisation, for the passes after the first.
    kept: Option<Solver>,
    cold: Option<Solution>,
    others: Vec<OtherLoss>,
}

/// Applies damped fixed-point relaxation to fragment and barrel temperatures.
///
/// Halves `relaxation` (down to [`MIN_RELAXATION`]) before stepping when the
/// residual vector reverses direction against the previous pass (a 2-cycle
/// oscillation) or grows after the second pass. Returns the largest unrelaxed
/// temperature residual across fragments and barrels, K.
fn relax_temperatures(state: &mut State, target: &[f64], barrel_target: BTreeMap<u32, f64>) -> f64 {
    let raw: Vec<f64> = state
        .fragment_c
        .iter()
        .zip(target)
        .map(|(&old, &new)| new - old)
        .collect();
    let max_frag = raw.iter().fold(0.0f64, |m, &d| m.max(d.abs()));
    let max_barrel = barrel_target
        .iter()
        .map(|(h, &new)| (new - state.barrel_c.get(h).copied().unwrap_or(state.run_c)).abs())
        .fold(0.0f64, f64::max);
    let change_k = max_frag.max(max_barrel);
    let flipped = state.prev_delta.len() == raw.len()
        && state
            .prev_delta
            .iter()
            .zip(&raw)
            .map(|(a, b)| a * b)
            .sum::<f64>()
            < 0.0;
    let grew = state.passes.len() >= 2
        && state
            .passes
            .last()
            .is_some_and(|prev| change_k > prev.max_change_k);
    if flipped || grew {
        state.relaxation = (state.relaxation * 0.5).max(MIN_RELAXATION);
    }
    let w = state.relaxation;
    for (old, &d) in state.fragment_c.iter_mut().zip(&raw) {
        *old += w * d;
    }
    for (hole, new) in barrel_target {
        let old = state.barrel_c.entry(hole).or_insert(state.run_c);
        *old += w * (new - *old);
    }
    state.prev_delta = raw;
    change_k
}

/// What one pass produced before bookkeeping.
struct Outcome {
    joule_w: f64,
    unmapped_w: f64,
    steady: Steady,
    heat_w: Vec<f64>,
    change_k: f64,
}

/// DC fields to node heat, thermal solve, relaxed element temperatures.
fn pass(
    electric: &Electric,
    solution: &Solution,
    (map, thermal, parts): (&DcMap, &ThermalSide<'_>, PartHeat<'_>),
    state: &mut State,
) -> Result<Outcome, ThermalError> {
    let net = &thermal.net.network;
    let joule = electric.joule(solution, map, net.nodes);
    let mut heat_w = parts(solution);
    heat_w
        .iter_mut()
        .zip(&joule.node_w)
        .for_each(|(a, b)| *a += b);
    let steady = steady::solve_with(
        net,
        thermal.environment,
        &heat_w,
        (state.node_c.as_deref(), &mut state.kept),
        &thermal.steady,
    )?;
    let (target, barrel_c) = map.temperatures(&steady.temperature_c, thermal.environment.ambient_c);
    let change_k = relax_temperatures(state, &target, barrel_c);
    state.node_c = Some(steady.temperature_c.clone());
    Ok(Outcome {
        joule_w: joule.total_w,
        unmapped_w: joule.unmapped_w,
        steady,
        heat_w,
        change_k,
    })
}

/// Each barrel segment with its loss `g dV^2`, W.
fn barrel_powers(solution: &Solution) -> Vec<(BarrelSegment, f64)> {
    solution
        .barrels
        .iter()
        .map(|s| {
            let dv =
                solution.voltages[s.branch.a as usize] - solution.voltages[s.branch.b as usize];
            let p = s.branch.conductance_s * dv * dv;
            (s.clone(), if p.is_finite() { p } else { 0.0 })
        })
        .collect()
}

impl State {
    fn record(&mut self, iteration: usize, solution: &Solution, outcome: Outcome) -> Pass {
        let dv = self.voltages.as_ref().map_or(f64::INFINITY, |old| {
            relative_change(old, &solution.voltages)
        });
        self.voltages = Some(solution.voltages.clone());
        let pass = Pass {
            iteration,
            joule_w: outcome.joule_w,
            unmapped_w: outcome.unmapped_w,
            max_temperature_c: outcome
                .steady
                .temperature_c
                .iter()
                .copied()
                .fold(f64::MIN, f64::max),
            max_change_k: outcome.change_k,
            max_voltage_change: dv,
            relaxation: self.relaxation,
        };
        self.passes.push(pass);
        self.last = Some((outcome.steady, outcome.heat_w));
        pass
    }

    /// Temperature and loss rising over the last three passes while the
    /// change grows: the loop is running away, not converging.
    fn check_runaway(&self) -> Result<(), ThermalError> {
        let n = self.passes.len();
        if n < 4 {
            return Ok(());
        }
        let last = &self.passes[n - 3..];
        let rising = last.windows(2).all(|p| {
            p[1].max_temperature_c > p[0].max_temperature_c
                && p[1].joule_w > p[0].joule_w
                && p[1].max_change_k >= p[0].max_change_k
        });
        if rising {
            return Err(ThermalError::Runaway(last[2].max_temperature_c));
        }
        Ok(())
    }

    fn finish(self, (run, cold): (Run, Solution), copper: CopperLaw) -> Coupled {
        let (thermal, heat_w) = self.last.unwrap_or_else(|| {
            (
                Steady {
                    temperature_c: Vec::new(),
                    iterations: 0,
                    history_k: Vec::new(),
                    balance: steady::Balance::default(),
                    coefficients: Vec::new(),
                },
                Vec::new(),
            )
        });
        Coupled {
            run,
            cold,
            thermal,
            heat_w,
            passes: self.passes,
            solver: self.kept,
            others: self.others,
            copper,
        }
    }
}

/// Largest `|b - a|` over finite entries, as a share of the largest
/// `|b|`: node voltages near 0 V (the return) do not dominate.
fn relative_change(a: &[f64], b: &[f64]) -> f64 {
    let finite = || {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.is_finite() && y.is_finite())
    };
    let scale = finite().fold(0.0f64, |m, (_, y)| m.max(y.abs()));
    if scale <= 0.0 {
        return 0.0;
    }
    finite().fold(0.0f64, |m, (x, y)| m.max((y - x).abs())) / scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_flip_damping_converges_oscillating_two_cycle_and_relaxes_barrels() {
        // Slowly damped 2-cycle fixed point F(T) = 100 - 0.94 * (T - 100):
        // without sign-flip damping it needs >100 passes to drop below 0.05 K.
        let mut state = State {
            fragment_c: vec![25.0, 25.0],
            run_c: 25.0,
            relaxation: 1.0,
            ..State::default()
        };
        let mut settled = None;
        for iter in 1..=20 {
            let target: Vec<f64> = state
                .fragment_c
                .iter()
                .map(|&t| 100.0 - 0.94 * (t - 100.0))
                .collect();
            let b_old = state.barrel_c.get(&1).copied().unwrap_or(state.run_c);
            let barrels = BTreeMap::from([(1u32, 100.0 - 0.94 * (b_old - 100.0))]);
            let change_k = relax_temperatures(&mut state, &target, barrels);
            if iter > 1 && change_k < 0.05 {
                settled = Some(iter);
                break;
            }
        }
        let iters = settled.expect("oscillating loop should converge within 20 passes");
        assert!(iters <= 8, "expected rapid convergence, took {iters}");
        assert!((state.fragment_c[0] - 100.0).abs() < 0.05);
        assert!((state.barrel_c[&1] - 100.0).abs() < 0.05);
        assert!(state.relaxation < 1.0);
    }
}
