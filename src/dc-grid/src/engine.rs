//! `dc-drop-grid`: runs one `dc-drop` analysis of a setup on a bundle's
//! materialization.

use crate::adapt::{self, Pass, Stop};
use crate::budget;
use crate::circuit::{
    self, Coupling, Draw, PlaneElectrics, Plating, Problem, ResistivityScale, Solution, Supply,
};
use crate::cutcell::NM_PER_M;
use crate::error::EngineError;
use crate::material::{self, Conductor, SetupMaterials, SliceInput};
use crate::mesh::{self, Mesh, MeshOptions};
use crate::ports::{self, DcPort, PortOutputs};
use crate::post;
use crate::rails::{self, Circuit};
use crate::settings::{self, Resolved};
use crate::solve;
use crate::sources;
use crate::vias::{self, Classified};
use board_model::model::BoardModel;
use board_model::planes::{self, PlaneNotes};
use prism_geometry::Geometry;
use prism_geometry::gaps::Assumptions;
use sim_contracts::{Analysis, ResultWarning, SimSetup, split_ref};
use std::collections::BTreeSet;

pub const ENGINE_ID: &str = "dc-drop-grid";

/// Receives progress as the engine runs.
pub trait Observer {
    fn stage(&mut self, stage: &str);
    fn fraction(&mut self, fraction: f64, message: &str);
    /// Each solved adaptive pass, with its mesh and solution (mesh-pack
    /// export steps through them). Nothing by default.
    fn pass(&mut self, _mesh: &Mesh, _solution: &Solution, _pass: &Pass) {}
}

/// The mesh's cell budget.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BudgetRecord {
    pub target: u64,
    pub final_budget: u64,
    /// Present when the mesh was refined adaptively.
    pub adaptive: Option<AdaptiveRecord>,
}

/// The adaptive loop's limits and passes.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AdaptiveRecord {
    pub start_budget: u64,
    pub max_unknowns: u64,
    pub max_passes: u32,
    pub target_error: Option<f64>,
    pub convergence_tolerance: f64,
    pub max_jump: u8,
    pub merge: bool,
    pub passes: Vec<Pass>,
    pub stop: Stop,
}

/// The adaptive loop starts from this fraction of the budget the mode
/// chooses. 1/64 reached 1 % on a ten-layer board with a third of the unknowns 1/16
/// needed, and no later than it on the exact cases.
pub const ADAPTIVE_START_DIVISOR: u64 = 64;

/// Per-fragment fields of the solved mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct Fields {
    pub voltage_v: Vec<f64>,
    pub current_density_a_per_m2: Vec<f64>,
    /// The current density's in-plane components, `-grad V / rho`, in the
    /// board frame (A/m^2): each fragment's own, unsmoothed.
    pub current_density_xy_a_per_m2: Vec<[f64; 2]>,
    pub power_density_w_per_m3: Vec<f64>,
    pub joule_w: Vec<f64>,
    /// Joule power per fragment apportioned from the solved branches
    /// ([`post::branch_joule_by_fragment`]): with the barrels' it sums to the copper
    /// loss. `None` when the branches did not line up with the mesh.
    pub branch_joule_w: Option<Vec<f64>>,
}

/// Everything a run produced, before it is written out.
pub struct Run {
    pub resolved: Resolved,
    pub model: BoardModel,
    pub notes: PlaneNotes,
    pub mesh: Mesh,
    pub budget: BudgetRecord,
    pub conductors: Vec<Conductor>,
    pub plating: Plating,
    pub vias: Classified,
    pub supplies: Vec<Supply>,
    pub draws: Vec<Draw>,
    pub couplings: Vec<Coupling>,
    pub solution: Solution,
    pub fields: Fields,
    pub warnings: Vec<ResultWarning>,
    /// The mesh was an earlier run's ([`crate::cache`]), not built here.
    pub reused_mesh: bool,
    /// The ports the analysis lists, and what they report.
    pub ports: Vec<DcPort>,
    pub port_outputs: Option<PortOutputs>,
}

fn warning(code: &str, message: String, refs: Vec<String>) -> ResultWarning {
    ResultWarning {
        code: code.into(),
        message,
        refs: (!refs.is_empty()).then_some(refs),
    }
}

/// Net keys of the analysis's rails.
fn solved_nets(
    setup: &SimSetup,
    analysis: &Analysis,
    geometry: &Geometry<'_>,
) -> Result<BTreeSet<String>, EngineError> {
    let mut nets = BTreeSet::new();
    for rail_id in &analysis.rails {
        let rail = setup
            .rail(rail_id)
            .ok_or_else(|| EngineError::UnknownRail(rail_id.clone()))?;
        let name = split_ref(&rail.net).map_or(rail.net.as_str(), |(_, name)| name);
        let net = geometry
            .nets()
            .iter()
            .find(|net| net.name == name || net.key == name)
            .ok_or_else(|| EngineError::UnknownNet(name.to_owned()))?;
        nets.insert(net.key.clone());
    }
    Ok(nets)
}

/// Meshes at the accuracy level's budget.
pub fn mesh_for(
    model: &BoardModel,
    resolved: &Resolved,
    observer: &mut dyn Observer,
) -> Result<(Mesh, BudgetRecord), EngineError> {
    let target = budget::cell_budget(resolved.accuracy_level);
    observer.fraction(0.2, &format!("meshing at budget {target}"));
    let mesh = mesh::build(
        model,
        &MeshOptions {
            budget: target,
            accuracy_level: resolved.accuracy_level,
            pads: resolved.pads,
            vias: resolved.vias,
            contact: resolved.contact,
        },
    )?;
    let record = BudgetRecord {
        target,
        final_budget: target,
        adaptive: None,
    };
    Ok((mesh, record))
}

/// Adaptive refinement: from a coarse grid up to the accuracy
/// level's budget of unknowns. Returns the final mesh, its solution and the record.
pub fn adaptive_mesh(
    prepared: &Prepared,
    settings: settings::Adaptive,
    observer: &mut dyn Observer,
) -> Result<(Mesh, Solution, BudgetRecord), EngineError> {
    let resolved = &prepared.resolved;
    let max_unknowns = budget::cell_budget(resolved.accuracy_level);
    let start_budget = (max_unknowns / ADAPTIVE_START_DIVISOR).max(1);
    let options = adapt::Options {
        target_error: settings.target_error,
        convergence_tolerance: Some(settings.convergence_tolerance),
        refine_near_vias: settings.refine_near_vias,
        refine_near_pads: settings.refine_near_terminals,
        ..adapt::Options::new(
            MeshOptions {
                budget: start_budget,
                accuracy_level: resolved.accuracy_level,
                pads: resolved.pads,
                vias: resolved.vias,
                contact: resolved.contact,
            },
            max_unknowns,
            settings.max_passes,
        )
    };
    let mut on_pass = |mesh: &Mesh, solution: &Solution, pass: &Pass| {
        observer.pass(mesh, solution, pass);
        observer.fraction(
            (0.2 + 0.05 * pass.max_level as f64).min(0.8),
            &match pass.max_drop_change {
                Some(change) => format!(
                    "adaptive pass: {} unknowns, drops moved {:.1} %",
                    pass.unknowns,
                    100.0 * change
                ),
                None => format!("adaptive pass: {} unknowns", pass.unknowns),
            },
        );
    };
    // A draw that has no voltage on this pass (all its copper dropped)
    // counts as no drop rather than poisoning the comparison.
    let drops = |mesh: &Mesh, solution: &Solution| {
        prepared
            .draws
            .iter()
            .zip(&prepared.draw_rail_v)
            .map(|(d, rail)| {
                sources::across(mesh, &d.pads, d.reference.as_ref(), &solution.voltages)
                    .map_or(0.0, |v| if v.is_finite() { rail - v } else { 0.0 })
            })
            .collect()
    };
    let adapted = adapt::run(
        &prepared.model,
        &options,
        &prepared.electrics.sheet_ohm_per_sq,
        &|mesh| prepared.solve(mesh),
        &drops,
        &mut on_pass,
    )?;
    let record = BudgetRecord {
        target: max_unknowns,
        final_budget: start_budget,
        adaptive: Some(AdaptiveRecord {
            start_budget,
            max_unknowns,
            max_passes: settings.max_passes,
            target_error: settings.target_error,
            convergence_tolerance: settings.convergence_tolerance,
            max_jump: options.max_jump,
            merge: options.coarsen,
            passes: adapted.passes,
            stop: adapted.stop,
        }),
    };
    Ok((adapted.mesh, adapted.solution, record))
}

/// Conductors of the planes' slices, and per-plane electrics.
fn materials(
    setup: &SimSetup,
    model: &BoardModel,
    resolved: &mut Resolved,
    assumptions: &mut Assumptions,
) -> Result<(Vec<Conductor>, PlaneElectrics), EngineError> {
    let parsed: SetupMaterials = setup
        .other
        .get("materials")
        .and_then(|m| serde_json::from_value(m.clone()).ok())
        .unwrap_or_default();
    let board_c = match resolved.board_temperature_c {
        Some(c) => c,
        None => {
            resolved.defaults.note(
                "/temperature/board_c",
                material::DEFAULT_REFERENCE_TEMPERATURE_C,
            );
            if let Some(t) = resolved.settings.temperature.as_mut() {
                t.board_c = Some(material::DEFAULT_REFERENCE_TEMPERATURE_C);
            }
            material::DEFAULT_REFERENCE_TEMPERATURE_C
        }
    };
    let used: BTreeSet<&str> = model.planes.iter().map(|p| p.slice_key.as_str()).collect();
    let mut conductors = Vec::new();
    for slice in model
        .conductors
        .iter()
        .filter(|c| used.contains(c.key.as_str()))
    {
        let setup_key = parsed
            .slices
            .keys()
            .find(|k| split_ref(k).is_some_and(|(_, s)| s == slice.key))
            .cloned();
        let entry = setup_key.as_ref().and_then(|k| parsed.slices.get(k));
        if entry.is_some_and(|m| m.material.is_some() && m.conductor.is_none()) {
            resolved.warnings.push(warning(
                "material-library-not-resolved",
                format!("slice {}: material library references are not read by this engine; engine-default copper was used", slice.key),
                vec![slice.key.clone()],
            ));
        }
        conductors.push(material::resolve(
            &SliceInput {
                slice_key: &slice.key,
                stack_thickness_m: slice.thickness_m,
                setup: entry,
                board_temperature_c: board_c,
            },
            assumptions,
        )?);
    }
    let of = |plane: &board_model::model::Plane| {
        conductors.iter().find(|c| c.slice_key == plane.slice_key)
    };
    let mut electrics = PlaneElectrics {
        sheet_ohm_per_sq: Vec::new(),
        resistivity_ohm_m: Vec::new(),
        thickness_m: Vec::new(),
    };
    for plane in &model.planes {
        let conductor =
            of(plane).ok_or_else(|| material::MissingThickness(plane.slice_key.clone()))?;
        electrics
            .sheet_ohm_per_sq
            .push(conductor.sheet_resistance_ohm_per_sq());
        electrics
            .resistivity_ohm_m
            .push(conductor.effective_resistivity_ohm_m);
        electrics.thickness_m.push(conductor.thickness_m);
    }
    Ok((conductors, electrics))
}

/// Net names by key, so via classes may name nets either way.
fn net_names(geometry: &Geometry<'_>) -> std::collections::BTreeMap<String, String> {
    geometry
        .nets()
        .iter()
        .map(|n| (n.key.clone(), n.name.clone()))
        .collect()
}

/// Run-wide plating: the setup's thickness or the engine default, and the
/// engine-default copper at the board's temperature.
fn plating_for(
    resolved: &mut Resolved,
    board_c: f64,
    assumptions: &mut Assumptions,
) -> Result<Plating, EngineError> {
    if resolved.plating_m.is_none() {
        resolved
            .defaults
            .note("/vias/plating_um", settings::DEFAULT_PLATING_UM);
    }
    let (conductivity, coefficient, reference) = material::default_copper(assumptions)?;
    let factor = material::temperature_factor(coefficient, board_c, reference);
    Ok(Plating {
        default_thickness_m: settings::DEFAULT_PLATING_UM * 1e-6,
        override_thickness_m: resolved.plating_m,
        resistivity_ohm_m: factor / conductivity,
    })
}

/// Records every value `assumptions` made in the realization's defaults,
/// once each (sim-adr-0016).
fn record_assumed(resolved: &mut Resolved, assumptions: &Assumptions) {
    for assumed in assumptions.made() {
        resolved.defaults.note(assumed.path(), assumed.value);
    }
}

/// Per-fragment fields from the solution, with per-element resistivity
/// factors applied.
#[must_use]
pub fn fields(
    mesh: &Mesh,
    solution: &Solution,
    electrics: &PlaneElectrics,
    scale: Option<&ResistivityScale>,
) -> Fields {
    let factor = scale.map(|s| s.fragment.as_slice());
    let sheets = crate::network::fragment_sheets(mesh, &electrics.sheet_ohm_per_sq, factor);
    let voltage_v: Vec<f64> = mesh
        .unknown_of
        .iter()
        .map(|&u| solution.voltages[u as usize])
        .collect();
    let resistivity: Vec<f64> = mesh
        .fragments
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let rho = electrics.resistivity_ohm_m[f.plane as usize];
            factor.and_then(|k| k.get(i)).map_or(rho, |k| rho * k)
        })
        .collect();
    let gradients = post::gradients(mesh, &voltage_v);
    let joule_w = post::joule_power_by_fragment(mesh, &voltage_v, &sheets);
    let branch_joule_w = post::branch_joule_by_fragment(
        mesh,
        &solution.voltages,
        &sheets,
        (&solution.branches, solution.barrels.len()),
    );
    Fields {
        branch_joule_w,
        current_density_a_per_m2: post::current_density(mesh, &gradients, &resistivity),
        current_density_xy_a_per_m2: gradients
            .iter()
            .zip(&resistivity)
            .map(|(g, rho)| [-g[0] / rho, -g[1] / rho])
            .collect(),
        power_density_w_per_m3: post::power_density(mesh, &joule_w, &electrics.thickness_m),
        joule_w,
        voltage_v,
    }
}

fn mesh_warnings(run_mesh: &Mesh, notes: &PlaneNotes, warnings: &mut Vec<ResultWarning>) {
    if run_mesh.clamped_factors > 0 {
        warnings.push(warning(
            "geometry-factor-clamped",
            format!(
                "{} geometry factors were raised to {}",
                run_mesh.clamped_factors,
                mesh::ALPHA_FLOOR
            ),
            Vec::new(),
        ));
    }
    if !notes.unplaced_backdrills.is_empty() {
        warnings.push(warning(
            "backdrill-not-placed",
            format!(
                "{} back-drill(s) have no end layer and were modelled with full-length plating",
                notes.unplaced_backdrills.len()
            ),
            notes
                .unplaced_backdrills
                .iter()
                .map(|h| format!("hole:{h}"))
                .collect(),
        ));
    }
}

fn via_warnings(classified: &Classified, warnings: &mut Vec<ResultWarning>) {
    if !classified.fill_unknown.is_empty() {
        warnings.push(warning(
            "via-fill-not-modelled",
            format!(
                "{} filled hole(s) carry no fill current: no via class gives their fill",
                classified.fill_unknown.len()
            ),
            classified
                .fill_unknown
                .iter()
                .map(|h| format!("hole:{h}"))
                .collect(),
        ));
    }
}

/// Everything fixed before meshing: settings, board model, circuit, materials.
pub struct Prepared {
    pub resolved: Resolved,
    pub model: BoardModel,
    pub notes: PlaneNotes,
    pub supplies: Vec<Supply>,
    pub draws: Vec<Draw>,
    pub couplings: Vec<Coupling>,
    /// Each draw's rail setting, V.
    pub draw_rail_v: Vec<f64>,
    pub conductors: Vec<Conductor>,
    pub electrics: PlaneElectrics,
    pub plating: Plating,
    pub vias: Classified,
    pub warnings: Vec<ResultWarning>,
    pub ports: Vec<DcPort>,
    /// Electro-thermal resistivity factors on the mesh the run solves;
    /// `None` for a plain DC run.
    pub scale: Option<ResistivityScale>,
}

/// Resolves settings, builds the board model and the circuit.
pub fn prepare(
    setup: &SimSetup,
    analysis: &Analysis,
    geometry: &Geometry<'_>,
    observer: &mut dyn Observer,
) -> Result<Prepared, EngineError> {
    let mut resolved = settings::resolve(analysis.settings.as_ref())?;
    let mut warnings = Vec::new();
    let Circuit {
        supplies,
        draws,
        couplings,
        draw_rail_v,
    } = rails::circuit_of(setup, analysis)?;
    observer.stage("build-planes");
    let mut nets = solved_nets(setup, analysis, geometry)?;
    let returns = rails::return_nets(
        &Circuit {
            supplies: supplies.clone(),
            draws: draws.clone(),
            couplings: Vec::new(),
            draw_rail_v: Vec::new(),
        },
        geometry,
    );
    nets.extend(returns);
    let (mut model, notes) = planes::build(geometry, &nets, resolved.chord_tolerance_m * NM_PER_M)?;
    resolved.missing = geometry
        .missing()
        .into_iter()
        .map(|m| (m.subject, m.field.to_owned()))
        .collect();
    let copper = copper(setup, &model, &mut resolved)?;
    let vias = vias::apply(
        &mut model,
        &resolved.via_classes,
        &net_names(geometry),
        &copper.plating,
        copper.factor,
    )?;
    via_warnings(&vias, &mut warnings);
    let mut prepared = assemble(
        resolved,
        (model, notes, vias),
        Circuit {
            supplies,
            draws,
            couplings,
            draw_rail_v,
        },
        copper,
        warnings,
    );
    prepared.ports = ports::resolve(setup, analysis)?;
    Ok(prepared)
}

/// Slice conductors, plane electrics and via plating at the board's
/// temperature.
struct Copper {
    conductors: Vec<Conductor>,
    electrics: PlaneElectrics,
    plating: Plating,
    factor: f64,
}

fn copper(
    setup: &SimSetup,
    model: &BoardModel,
    resolved: &mut Resolved,
) -> Result<Copper, EngineError> {
    let mut assumptions = Assumptions::new(
        resolved
            .missing
            .iter()
            .map(|(s, f)| (s.as_str(), f.as_str())),
    );
    let (conductors, electrics) = materials(setup, model, resolved, &mut assumptions)?;
    let board_c = conductors
        .first()
        .map_or(material::DEFAULT_REFERENCE_TEMPERATURE_C, |c| {
            c.board_temperature_c
        });
    let plating = plating_for(resolved, board_c, &mut assumptions)?;
    let (_, coefficient, reference) = material::default_copper(&mut assumptions)?;
    let factor = material::temperature_factor(coefficient, board_c, reference);
    record_assumed(resolved, &assumptions);
    Ok(Copper {
        conductors,
        electrics,
        plating,
        factor,
    })
}

fn assemble(
    resolved: Resolved,
    (model, notes, vias): (BoardModel, PlaneNotes, Classified),
    circuit: Circuit,
    copper: Copper,
    warnings: Vec<ResultWarning>,
) -> Prepared {
    Prepared {
        resolved,
        model,
        notes,
        supplies: circuit.supplies,
        draws: circuit.draws,
        couplings: circuit.couplings,
        draw_rail_v: circuit.draw_rail_v,
        conductors: copper.conductors,
        electrics: copper.electrics,
        plating: copper.plating,
        vias,
        warnings,
        ports: Vec::new(),
        scale: None,
    }
}

/// Settings and the circuit from `setup`, on the board model and vias a
/// stored mesh was built with. The vias are already applied to the model.
fn reprepare(
    setup: &SimSetup,
    analysis: &Analysis,
    (model, notes, vias): (BoardModel, PlaneNotes, Classified),
    missing: Vec<(String, String)>,
) -> Result<Prepared, EngineError> {
    let mut resolved = settings::resolve(analysis.settings.as_ref())?;
    resolved.missing = missing;
    let circuit = rails::circuit_of(setup, analysis)?;
    let copper = copper(setup, &model, &mut resolved)?;
    let mut warnings = Vec::new();
    via_warnings(&vias, &mut warnings);
    let mut prepared = assemble(resolved, (model, notes, vias), circuit, copper, warnings);
    prepared.ports = ports::resolve(setup, analysis)?;
    Ok(prepared)
}

impl Prepared {
    /// Solves the circuit on `mesh`.
    pub fn solve(&self, mesh: &Mesh) -> Result<Solution, EngineError> {
        let backend = solve::backend(&self.resolved.backend)?;
        circuit::solve(&self.problem(mesh), backend.as_ref())
    }

    /// Solves the circuit on `mesh` and, when the analysis lists ports,
    /// their voltages and `R_dc` on the same factorization.
    ///
    /// # Errors
    /// As [`Self::solve`]; a port pad off the solved copper.
    pub fn solve_with_ports(
        &self,
        mesh: &Mesh,
    ) -> Result<(Solution, Option<PortOutputs>), EngineError> {
        if self.ports.is_empty() {
            return Ok((self.solve(mesh)?, None));
        }
        let backend = solve::backend(&self.resolved.backend)?;
        let (excitations, plan) = ports::excitations(mesh, &self.ports)?;
        let (solution, responses) =
            circuit::solve_with_responses(&self.problem(mesh), backend.as_ref(), &excitations)?;
        let voltages_v = ports::voltages(mesh, &self.ports, &solution.voltages)?;
        if let Some((port, _)) = self
            .ports
            .iter()
            .zip(&voltages_v)
            .find(|(_, v)| !v.is_finite())
        {
            return Err(EngineError::PadNotOnCopper {
                terminal: port.id.clone(),
                pad: port.positive.pads.join(", "),
            });
        }
        let (r_ohm, asymmetry) = ports::matrix(&plan, &responses)?;
        Ok((
            solution,
            Some(PortOutputs {
                voltages_v,
                r_ohm,
                asymmetry,
            }),
        ))
    }

    fn problem<'a>(&'a self, mesh: &'a Mesh) -> Problem<'a> {
        Problem {
            model: &self.model,
            mesh,
            electrics: &self.electrics,
            plating: self.plating,
            supplies: &self.supplies,
            draws: &self.draws,
            couplings: &self.couplings,
            pin_resistance_ohm: self.resolved.source_pin_resistance_ohm,
            drop_floating_islands: self.resolved.drop_floating_islands,
            scale: self.scale.as_ref(),
        }
    }
}

/// Runs `analysis` of `setup` on `geometry`.
pub fn run(
    setup: &SimSetup,
    analysis: &Analysis,
    geometry: &Geometry<'_>,
    observer: &mut dyn Observer,
) -> Result<Run, EngineError> {
    let prepared = prepare(setup, analysis, geometry, observer)?;
    observer.stage("mesh");
    let (mesh, solution, outputs, budget) = match prepared.resolved.adaptive {
        Some(settings) => {
            let (mesh, solution, budget) = adaptive_mesh(&prepared, settings, observer)?;
            // The ports need the final mesh's factorization: solve it once
            // more (the same deterministic solve) to keep it.
            let (solution, outputs) = if prepared.ports.is_empty() {
                (solution, None)
            } else {
                prepared.solve_with_ports(&mesh)?
            };
            (mesh, solution, outputs, budget)
        }
        None => {
            let (mesh, budget) = mesh_for(&prepared.model, &prepared.resolved, observer)?;
            observer.stage("solve");
            let (solution, outputs) = prepared.solve_with_ports(&mesh)?;
            (mesh, solution, outputs, budget)
        }
    };
    finish(
        prepared,
        (mesh, solution, budget),
        (false, outputs),
        observer,
    )
}

/// Runs `analysis` of `setup` on the mesh `stored` keeps: one solve, with
/// the currents, efficiencies and voltages `setup` gives now.
///
/// # Errors
/// As [`run`], less the errors of building planes and meshing.
pub fn rerun(
    setup: &SimSetup,
    analysis: &Analysis,
    stored: crate::cache::Stored,
    observer: &mut dyn Observer,
) -> Result<Run, EngineError> {
    let prepared = reprepare(
        setup,
        analysis,
        (stored.model, stored.notes, stored.vias),
        stored.missing,
    )?;
    observer.stage("solve");
    let (solution, outputs) = prepared.solve_with_ports(&stored.mesh)?;
    finish(
        prepared,
        (stored.mesh, solution, stored.budget),
        (true, outputs),
        observer,
    )
}

fn joule_warning(fields: &Fields, resolved: &Resolved, warnings: &mut Vec<ResultWarning>) {
    if fields.branch_joule_w.is_none() && resolved.fields.iter().any(|f| f == "joule-loss") {
        warnings.push(warning(
            "joule-field-approximate",
            "the solved branches did not line up with the mesh links; the Joule field uses the link formula and may not sum to the copper loss".into(),
            Vec::new(),
        ));
    }
}

fn sense_warning(solution: &Solution, supplies: &[Supply], warnings: &mut Vec<ResultWarning>) {
    let held = |i: usize| solution.regulations.iter().any(|r| r.supply == i);
    let lost: Vec<String> = (0..supplies.len())
        .filter(|&i| supplies[i].sense.is_some() && !held(i))
        .map(|i| supplies[i].pads.id.clone())
        .collect();
    if !lost.is_empty() {
        warnings.push(warning(
            "sense-ignored",
            "the sense terminal stands on copper no source reaches; the source holds the rail voltage at its output".into(),
            lost,
        ));
    }
}

/// What the solve had to give up on or assume.
fn solution_warnings(
    solution: &Solution,
    backend: &str,
    couplings: &[Coupling],
    warnings: &mut Vec<ResultWarning>,
) {
    let unsettled: Vec<String> = solution
        .couplings
        .iter()
        .filter(|c| !c.converged)
        .map(|c| c.id.clone())
        .collect();
    if !unsettled.is_empty() {
        warnings.push(warning(
            "converters-not-settled",
            format!(
                "converter input currents still moved after {} coupled solves",
                circuit::MAX_COUPLING_ITERATIONS
            ),
            unsettled,
        ));
    }
    if solution.factorization != backend {
        warnings.push(warning(
            "factorization-fallback",
            format!(
                "{} could not factor the system (not positive definite in floating point); {} solved it",
                backend, solution.factorization
            ),
            Vec::new(),
        ));
    }
    if solution.hanging_share < crate::network::HANGING_CORRECTION_SHARE {
        warnings.push(warning(
            "hanging-corrections-reduced",
            format!(
                "the refined mesh's hanging-face corrections made the conductance matrix indefinite, so they were cut to {:.1} % of their cap; the solve is first-order accurate at refinement boundaries",
                100.0 * solution.hanging_share / crate::network::HANGING_CORRECTION_SHARE
            ),
            Vec::new(),
        ));
    }
    if solution.dropped_islands > 0 {
        warnings.push(warning(
            "floating-copper-dropped",
            format!(
                "{} copper island(s) with no source or load were removed before the solve",
                solution.dropped_islands
            ),
            Vec::new(),
        ));
    }
    if let Some(c) = solution
        .sources
        .anchors
        .first()
        .and_then(|a| couplings.iter().find(|c| c.supply == a.source))
    {
        warnings.push(warning(
            "return-anchored-at-converter",
            format!(
                "no source outside a converter has return pads, so the return is held at 0 V at converter {}'s return pads; ground drop between the main source and that point is not modelled (give the main source return pads to include it)",
                c.id
            ),
            vec![c.id.clone()],
        ));
    }
}

fn adaptive_warning(budget: &BudgetRecord, warnings: &mut Vec<ResultWarning>) {
    let Some(ad) = &budget.adaptive else {
        return;
    };
    let last_pct = ad
        .passes
        .last()
        .and_then(|p| p.max_drop_change)
        .map_or_else(String::new, |c| {
            format!(
                " (last drop change {:.1} %, tolerance {:.1} %)",
                100.0 * c,
                100.0 * ad.convergence_tolerance
            )
        });
    match ad.stop {
        Stop::UnknownBudget => warnings.push(warning(
            "mesh-not-converged",
            format!(
                "adaptive refinement reached the {}-unknown budget before load drops settled{last_pct}; raise /mesh/accuracy_level for a finer mesh",
                ad.max_unknowns
            ),
            vec!["/mesh/accuracy_level".into()],
        )),
        Stop::MaxPasses => warnings.push(warning(
            "mesh-not-converged",
            format!(
                "adaptive refinement reached the {}-pass limit before load drops settled{last_pct}",
                ad.max_passes
            ),
            vec!["/mesh/max_adaptive_passes".into()],
        )),
        Stop::TargetError | Stop::Converged | Stop::NothingToRefine => {}
    }
}

/// Fields and warnings of a solved mesh: the [`Run`] of `prepared` on
/// `mesh` with `solution`.
///
/// # Errors
/// None today; kept fallible with the rest of the run.
pub fn finish(
    prepared: Prepared,
    (mesh, solution, budget): (Mesh, Solution, BudgetRecord),
    (reused_mesh, port_outputs): (bool, Option<PortOutputs>),
    observer: &mut dyn Observer,
) -> Result<Run, EngineError> {
    observer.stage("post-process");
    let fields = fields(
        &mesh,
        &solution,
        &prepared.electrics,
        prepared.scale.as_ref(),
    );
    let Prepared {
        mut resolved,
        model,
        notes,
        supplies,
        draws,
        couplings,
        conductors,
        plating,
        vias,
        mut warnings,
        ports,
        ..
    } = prepared;
    mesh_warnings(&mesh, &notes, &mut warnings);
    adaptive_warning(&budget, &mut warnings);
    joule_warning(&fields, &resolved, &mut warnings);
    solution_warnings(&solution, &resolved.backend, &couplings, &mut warnings);
    sense_warning(&solution, &supplies, &mut warnings);
    warnings.splice(0..0, resolved.warnings.drain(..));
    Ok(Run {
        resolved,
        model,
        notes,
        mesh,
        budget,
        conductors,
        plating,
        vias,
        supplies,
        draws,
        couplings,
        solution,
        fields,
        warnings,
        reused_mesh,
        ports,
        port_outputs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(stop: Stop) -> BudgetRecord {
        BudgetRecord {
            target: 200_000,
            final_budget: 3_125,
            adaptive: Some(AdaptiveRecord {
                start_budget: 3_125,
                max_unknowns: 200_000,
                max_passes: 40,
                target_error: None,
                convergence_tolerance: 0.01,
                max_jump: 1,
                merge: false,
                passes: vec![Pass {
                    unknowns: 200_000,
                    fragments: 200_000,
                    max_level: 8,
                    relative_estimate: 0.4,
                    split_cells: 0,
                    merged_cells: 0,
                    max_drop_change: Some(0.025),
                }],
                stop,
            }),
        }
    }

    #[test]
    fn budget_and_pass_limit_stops_emit_mesh_not_converged_warning() {
        for stop in [Stop::UnknownBudget, Stop::MaxPasses] {
            let mut warnings = Vec::new();
            adaptive_warning(&record(stop), &mut warnings);
            assert_eq!(warnings.len(), 1);
            assert_eq!(warnings[0].code, "mesh-not-converged");
        }
        for stop in [Stop::Converged, Stop::TargetError, Stop::NothingToRefine] {
            let mut warnings = Vec::new();
            adaptive_warning(&record(stop), &mut warnings);
            assert!(warnings.is_empty(), "{stop:?} should not warn");
        }
    }
}
