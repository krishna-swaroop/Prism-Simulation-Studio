//! `board-thermal`: runs one `thermal` analysis of a setup on a bundle's
//! geometry. Heat comes from the power tree ([`crate::parts`]) and, with a
//! DC analysis, from its copper loss, solved to and fro with the
//! temperature ([`crate::electro`]). An analysis with phases then runs through
//! them ([`crate::over_time`]).

use crate::board::ThermalBoard;
use crate::electro::{self, Coupled, Electric, ThermalSide};
use crate::environment;
use crate::error::ThermalError;
use crate::materials::{self, SliceMaterials};
use crate::model::{self, FIRST_ROW_M, Inputs, Model, ROW_GROWTH, Refined};
use crate::network::Solver;
use crate::over_time::{self, OverTime};
use crate::parts::{self, Heat, Part};
use crate::record::Record;
use crate::report;
use crate::settings::{self, Resolved};
use crate::steady::{self, Environment, Steady};
use crate::transient::{Copper, Counts};
use dc_grid::circuit::Solution;
use dc_grid::engine::Observer;
use dc_grid::settings::DEFAULT_CHORD_TOLERANCE_UM;
use prism_geometry::Geometry;
use sim_contracts::{
    Analysis, AnalysisSpec, DcDropSummary, HeatSource, ResultWarning, SimSetup, ThermalAnalysis,
    ThermalMeshRealization, ThermalOverTimeRealization, ThermalRealization, ThermalSummary,
    TreeHeat,
};

pub const ENGINE_ID: &str = "board-thermal";

/// A solved analysis.
pub struct Run {
    pub summary: ThermalSummary,
    pub realization: ThermalRealization,
    pub warnings: Vec<ResultWarning>,
    pub model: Model,
    /// Node temperatures of [`Self::model`], C.
    pub temperature_c: Vec<f64>,
    /// The run through the analysis's phases.
    pub over_time: Option<Record>,
}

/// The coupled DC result: the summary at temperature, and the loads as the
/// DC analysis alone gives them.
pub struct DcSide {
    pub hot: DcDropSummary,
    pub cold: DcDropSummary,
    pub passes: usize,
}

/// What the report is made from.
pub struct Solved<'a> {
    pub setup: &'a SimSetup,
    pub environment: &'a Environment,
    pub model: &'a Model,
    pub steady: &'a Steady,
    /// Node heat, W, and the parts' share of it by part.
    pub heat_w: &'a [f64],
    pub parts: &'a [Part],
    pub heat: &'a TreeHeat,
    pub dc: Option<&'a DcSide>,
    pub solver: Option<&'a Solver>,
    pub over_time: Option<&'a over_time::Run>,
}

fn spec(analysis: &Analysis) -> Result<ThermalAnalysis, ThermalError> {
    match analysis.spec() {
        Ok(Some(AnalysisSpec::Thermal(spec))) => Ok(*spec),
        Ok(_) => Err(ThermalError::Input(format!(
            "analysis {} is not a thermal analysis",
            analysis.id
        ))),
        Err(error) => Err(ThermalError::Input(error.to_string())),
    }
}

/// The DC half of the run, when the analysis names one.
fn electric(
    setup: &SimSetup,
    dc: Option<&str>,
    geometry: &Geometry<'_>,
    observer: &mut dyn Observer,
) -> Result<Option<(Electric, Solution)>, ThermalError> {
    let Some(id) = dc else {
        return Ok(None);
    };
    let analysis = setup
        .analysis(id)
        .filter(|a| a.kind == "dc-drop")
        .ok_or_else(|| ThermalError::NoDcAnalysis(id.to_owned()))?;
    let electric = Electric::new(setup, analysis, geometry, observer)?;
    observer.stage("dc-solve");
    let solution = electric.solve()?;
    Ok(Some((electric, solution)))
}

/// Everything fixed before the first thermal mesh.
struct Stage {
    settings: Resolved,
    environment: Environment,
    whole: ThermalBoard,
    split: ThermalBoard,
    materials: SliceMaterials,
    warnings: Vec<ResultWarning>,
}

fn stage(
    setup: &SimSetup,
    spec: &ThermalAnalysis,
    geometry: &Geometry<'_>,
    plating_m: Option<f64>,
) -> Result<Stage, ThermalError> {
    let settings = settings::resolve(spec.settings.clone())?;
    let given = setup.thermal_environment.as_ref();
    let given = given.ok_or(ThermalError::NoEnvironment)?;
    let mut whole = ThermalBoard::from_geometry(geometry, DEFAULT_CHORD_TOLERANCE_UM * 1e3)?;
    let materials = materials::resolve(&mut whole, setup, plating_m)?;
    let mut warnings = settings.warnings.clone();
    warnings.extend(materials.warnings.iter().cloned());
    let environment = environment::resolve(given, &whole, materials.emissivity, &mut warnings)?;
    Ok(Stage {
        settings,
        environment,
        split: whole.split_graded(FIRST_ROW_M, ROW_GROWTH),
        whole,
        materials,
        warnings,
    })
}

/// Runs `analysis` of `setup` on `geometry`.
///
/// # Errors
/// A setup without an environment or with one that lets no heat out, a part
/// or mount the board does not have, a solve that fails or does not settle.
pub fn run(
    setup: &SimSetup,
    analysis: &Analysis,
    geometry: &Geometry<'_>,
    observer: &mut dyn Observer,
) -> Result<Run, ThermalError> {
    let spec = spec(analysis)?;
    let (mut electric, cold) = electric(setup, spec.dc.as_deref(), geometry, observer)?.unzip();
    observer.stage("build-board");
    let plating_m = electric.as_ref().and_then(Electric::plating_m);
    let mut stage = stage(setup, &spec, geometry, plating_m)?;
    let phases = OverTime::new(setup, &spec, &stage.environment, &mut stage.warnings)?;
    let none: Vec<HeatSource> = Vec::new();
    let heat = Heat {
        setup,
        overrides: spec.heat_sources.as_ref().unwrap_or(&none),
    };
    let others = match (&mut electric, &cold) {
        (Some(electric), Some(cold)) => electric.solve_each(cold, &phases.setups())?,
        _ => Vec::new(),
    };
    let heats = phases.heats(&others);
    let first = heat.at(cold.as_ref());
    let widened = over_time::widen(first.clone(), &heats);
    let parts = heat.parts(&stage.split, &widened, &mut stage.warnings)?;
    observer.stage("thermal-mesh");
    // One mesh serves the steady state and every phase.
    let mut loads = vec![(parts::powers(&parts, &first), cold.as_ref())];
    for (index, own) in heats.iter().enumerate() {
        loads.push((parts::powers(&parts, own), others.get(index)));
    }
    let Meshed { model, mesh, pass } =
        meshed(&mut stage, (setup, &parts), electric.as_ref(), &loads)?;
    let settled = match electric {
        Some(electric) => {
            observer.stage("electro-thermal");
            let c = coupled(electric, &model, (&heat, &parts, &phases), &stage, observer)?;
            finish_dc(setup, c, (&heat, &phases), &mut stage.warnings)
        }
        None => {
            let pass = if heats.is_empty() {
                pass
            } else {
                one_pass(&model, None, &loads[..1], &stage)?
            };
            let phases = heats.into_iter().map(|h| (h, Vec::new())).collect();
            Settled::of(pass, first, phases)
        }
    };
    finish(
        (setup, &heat),
        stage,
        (model, mesh),
        &phases,
        settled,
        observer,
    )
}

/// The refined mesh and the solution on it.
struct Meshed {
    model: Model,
    mesh: ThermalMeshRealization,
    pass: Pass,
}

/// Refines until the temperatures of the mean of `loads` settle.
fn meshed(
    stage: &mut Stage,
    (setup, parts): (&SimSetup, &[Part]),
    electric: Option<&Electric>,
    loads: &[Load<'_>],
) -> Result<Meshed, ThermalError> {
    let given = setup.thermal_environment.as_ref();
    let materials = stage.materials.on(&stage.split);
    let sources = parts::sources(parts);
    let inputs = Inputs {
        board: &stage.split,
        materials: &materials,
        sources: &sources,
        given: given.ok_or(ThermalError::NoEnvironment)?,
    };
    let mut last = (Vec::new(), None);
    let mut solve = |model: &Model| {
        let (steady, heat_w, solver) = one_pass(model, electric, loads, stage)?;
        last = (heat_w.clone(), solver);
        Ok((steady, heat_w))
    };
    let refined = model::refine(&inputs, &stage.settings, &stage.environment, &mut solve)?;
    let mesh = mesh_realization(&refined);
    let unsettled = (!refined.converged).then(|| unsettled(&refined));
    stage.warnings.extend(unsettled);
    Ok(Meshed {
        model: refined.model,
        mesh,
        pass: (refined.steady, last.0, last.1),
    })
}

/// The setup as it stands, solved, and what the phases need of it.
struct Settled {
    pass: Pass,
    tree: TreeHeat,
    dc: Option<DcSide>,
    /// Each phase's part heat and copper loss per node.
    phases: Vec<(TreeHeat, Vec<f64>)>,
    copper: Copper,
}

impl Settled {
    fn of(pass: Pass, tree: TreeHeat, phases: Vec<(TreeHeat, Vec<f64>)>) -> Self {
        Self {
            pass,
            tree,
            dc: None,
            phases,
            copper: Copper::default(),
        }
    }
}

/// Runs through the phases and writes the report.
fn finish(
    (setup, heat): (&SimSetup, &Heat<'_>),
    mut stage: Stage,
    (model, mesh): (Model, ThermalMeshRealization),
    phases: &OverTime,
    settled: Settled,
    observer: &mut dyn Observer,
) -> Result<Run, ThermalError> {
    let own: Vec<TreeHeat> = settled.phases.iter().map(|p| p.0.clone()).collect();
    let tree = over_time::widen(settled.tree, &own);
    let parts = heat.parts(&stage.split, &tree, &mut Vec::new())?;
    let (steady, heat_w, solver) = settled.pass;
    let over_time = if own.is_empty() {
        None
    } else {
        observer.stage("over-time");
        stage.warnings.extend(over_time::no_capacity(&parts));
        let base = over_time::Base {
            model: &model,
            parts: &parts,
            steady_c: &steady.temperature_c,
            options: stage.settings.steady,
            copper: settled.copper,
            limit_c: setup.limits.as_ref().and_then(|l| l.board_c),
            tolerance_k: stage.settings.step_tolerance_k(),
        };
        Some(phases.run(&base, settled.phases)?)
    };
    observer.stage("report");
    let summary = report::summary(&Solved {
        setup,
        environment: &stage.environment,
        model: &model,
        steady: &steady,
        heat_w: &heat_w,
        parts: &parts,
        heat: &tree,
        dc: settled.dc.as_ref(),
        solver: solver.as_ref(),
        over_time: over_time.as_ref(),
    });
    let mut defaults = stage.settings.defaults.0;
    defaults.extend(stage.materials.defaults.0.iter().cloned());
    Ok(Run {
        summary,
        realization: ThermalRealization {
            kind: "thermal".into(),
            settings: stage.settings.settings,
            defaults,
            slices: stage.materials.realized(&stage.whole, &stage.split),
            mesh,
            over_time: over_time.as_ref().map(|r| steps(&r.counts)),
        },
        warnings: stage.warnings,
        temperature_c: steady.temperature_c,
        model,
        over_time: over_time.map(|r| r.record),
    })
}

fn steps(counts: &Counts) -> ThermalOverTimeRealization {
    let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    ThermalOverTimeRealization {
        steps: count(counts.accepted),
        rejected: count(counts.rejected),
        factorizations: count(counts.factorizations),
    }
}

type Pass = (Steady, Vec<f64>, Option<Solver>);

/// The parts' power and, with DC, the solution whose copper loss goes with
/// it.
type Load<'a> = (Vec<f64>, Option<&'a Solution>);

/// The steady temperature of `model` under the mean of `loads`, each brought
/// to the total of the first that has any: a mesh fine enough for that is
/// fine enough for each.
fn one_pass(
    model: &Model,
    electric: Option<&Electric>,
    loads: &[Load<'_>],
    stage: &Stage,
) -> Result<Pass, ThermalError> {
    let net = &model.net.network;
    let map = electric.map(|e| e.map(&side(model, stage))).transpose()?;
    let node_heat = |(powers, solution): &Load<'_>| {
        let mut heat_w = parts::node_heat(net.nodes, &model.placed, powers);
        if let (Some(electric), Some(map), Some(solution)) = (electric, &map, solution) {
            let joule = electric.joule(solution, map, net.nodes);
            heat_w
                .iter_mut()
                .zip(&joule.node_w)
                .for_each(|(a, b)| *a += b);
        }
        heat_w
    };
    let heat_w = match loads {
        [only] => node_heat(only),
        all => mean(&all.iter().map(node_heat).collect::<Vec<_>>()),
    };
    let mut kept = None;
    let steady = steady::solve_with(
        net,
        &stage.environment,
        &heat_w,
        (None, &mut kept),
        &stage.settings.steady,
    )?;
    Ok((steady, heat_w, kept))
}

/// The mean of the heats with any, each scaled to the total of the first.
fn mean(heats: &[Vec<f64>]) -> Vec<f64> {
    let total = |h: &Vec<f64>| h.iter().sum::<f64>();
    let live: Vec<(&Vec<f64>, f64)> = heats.iter().map(|h| (h, total(h))).collect();
    let live: Vec<(&Vec<f64>, f64)> = live.into_iter().filter(|h| h.1 > 0.0).collect();
    let mut out = vec![0.0; heats.first().map_or(0, Vec::len)];
    for (heat, own) in &live {
        let scale = live[0].1 / own / live.len() as f64;
        out.iter_mut().zip(*heat).for_each(|(a, b)| *a += scale * b);
    }
    out
}

fn side<'a>(model: &'a Model, stage: &'a Stage) -> ThermalSide<'a> {
    ThermalSide {
        board: &model.board,
        mesh: &model.mesh,
        net: &model.net,
        environment: &stage.environment,
        steady: stage.settings.steady,
    }
}

/// The two-way iteration, the converters' loss following the DC solution.
fn coupled(
    electric: Electric,
    model: &Model,
    (heat, parts, phases): (&Heat<'_>, &[Part], &OverTime),
    stage: &Stage,
    observer: &mut dyn Observer,
) -> Result<Coupled, ThermalError> {
    let nodes = model.net.network.nodes;
    let of = |solution: &Solution| {
        let powers = parts::powers(parts, &heat.at(Some(solution)));
        parts::node_heat(nodes, &model.placed, &powers)
    };
    electro::couple(
        electric,
        &side(model, stage),
        (&of, &phases.setups()),
        &stage.settings.coupling,
        observer,
    )
}

/// The coupled solution with its DC summaries hot and cold, and the heat at
/// the last solutions.
fn finish_dc(
    setup: &SimSetup,
    mut c: Coupled,
    (heat, phases): (&Heat<'_>, &OverTime),
    warnings: &mut Vec<ResultWarning>,
) -> Settled {
    warnings.append(&mut c.run.warnings);
    let last = c.passes.last().copied();
    let (joule_w, unmapped_w) = last.map_or((0.0, 0.0), |p| (p.joule_w, p.unmapped_w));
    if unmapped_w.abs() > 1e-6 * joule_w {
        warnings.push(ResultWarning {
            code: "copper-loss-off-the-board".into(),
            message: format!(
                "{unmapped_w:.3e} W of copper loss lies outside the board outline and heats \
                 nothing"
            ),
            refs: None,
        });
    }
    let tree = heat.at(Some(&c.run.solution));
    let hot = dc_grid::report::summary(&c.run, setup);
    std::mem::swap(&mut c.run.solution, &mut c.cold);
    let cold = dc_grid::report::summary(&c.run, setup);
    let (solutions, losses): (Vec<Solution>, Vec<Vec<f64>>) =
        c.others.into_iter().map(|o| (o.solution, o.node_w)).unzip();
    let copper = Copper {
        at_c: c.thermal.temperature_c.clone(),
        coefficient_per_k: c.copper.coefficient_per_k,
        reference_c: c.copper.reference_c,
    };
    let phases = phases.heats(&solutions).into_iter().zip(losses).collect();
    Settled {
        dc: Some(DcSide {
            hot,
            cold,
            passes: c.passes.len(),
        }),
        copper,
        ..Settled::of((c.thermal, c.heat_w, c.solver), tree, phases)
    }
}

fn mesh_realization(r: &Refined) -> ThermalMeshRealization {
    let mesh = &r.model.mesh;
    let deepest = mesh.cells.iter().map(|c| c.level).max().unwrap_or(0);
    let size = |level: u8| {
        let g = mesh.grid.at(level);
        g.dx_m.max(g.dy_m)
    };
    ThermalMeshRealization {
        cells: u32::try_from(mesh.cells.len()).unwrap_or(u32::MAX),
        rows: u32::try_from(mesh.rows.len()).unwrap_or(u32::MAX),
        pitch_m: size(0),
        smallest_cell_m: size(deepest),
        passes: r.passes.clone(),
        converged: r.converged,
    }
}

fn unsettled(r: &Refined) -> ResultWarning {
    ResultWarning {
        code: "thermal-mesh-not-settled".into(),
        message: format!(
            "the mesh reached its size limit ({} cells) while temperatures still moved by {:.2} K \
             in the last refinement; take that as their uncertainty",
            r.model.mesh.cells.len(),
            r.last_change_k
        ),
        refs: None,
    }
}
