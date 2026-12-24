//! The board's thermal model at one mesh, and the refinement that takes the
//! mesh to where the temperatures stop moving.

use crate::adaptive::{self, AdaptSettings, Solved};
use crate::assemble::{self, BoardNetwork, Materials};
use crate::board::ThermalBoard;
use crate::components::{self, HeatSource, Placed};
use crate::error::ThermalError;
use crate::mesh::{self, ThermalMesh};
use crate::mounts::{self, Held};
use crate::settings::Resolved;
use crate::steady::{Environment, Steady};
use board_model::NM_PER_M;
use board_model::poly;
use dc_grid::grid::{self, Descriptor};
use dc_grid::refine::Refinement;
use sim_contracts::{ThermalEnvironment, ThermalMeshPass};
use std::collections::BTreeSet;

/// Outermost laminate row at most this thick, m: with [`ROW_GROWTH`] the
/// rise is within about 1 % of ever finer rows (`tests/convergence.rs`).
pub const FIRST_ROW_M: f64 = 0.1e-3;
/// Each laminate row this much thicker than the one outside it.
pub const ROW_GROWTH: f64 = 2.0;
/// Nodes of the first mesh.
pub const START_NODES: f64 = 60_000.0;
/// No mesh past this many nodes: about 2 GB of factorisation.
pub const MAX_NODES: usize = 700_000;
/// The mesh is fine enough when a pass moves no reported temperature by
/// more than this share of the largest rise.
pub const MESH_TOLERANCE: f64 = 0.01;
/// Share of the squared error indicator each pass refines (Dörfler
/// marking).
pub const BULK_FRACTION: f64 = 0.7;
/// A cell whose copper is in separate pieces is split while more than this
/// share of the heat crosses it: ten times less moves a board's peak by less
/// than 0.5 %.
pub const BRIDGE_FRACTION: f64 = 0.002;
/// A plated hole under a part spans at least this many cells: its wall then
/// runs through cells of its own.
pub const CELLS_ACROSS_HOLE: usize = 2;
/// What a screw or another mount presses on spans at least this many cells:
/// the ring under a screw's head is about a fifth of the head wide.
pub const CELLS_ACROSS_MOUNT: usize = 10;
/// Features take at most one part in this many of the node limit, leaving the
/// rest to follow the solution.
const FEATURE_SHARE: usize = 2;
/// A limit on passes no board has reached; the node limit comes first.
pub const MAX_PASSES: usize = 16;

/// What every mesh of a run is built from.
pub struct Inputs<'a> {
    /// The board with its laminate split.
    pub board: &'a ThermalBoard,
    pub materials: &'a Materials,
    pub sources: &'a [HeatSource],
    pub given: &'a ThermalEnvironment,
}

/// The network on one mesh, its parts placed and its mounts tied.
pub struct Model {
    pub board: ThermalBoard,
    pub mesh: ThermalMesh,
    pub net: BoardNetwork,
    pub placed: Vec<Placed>,
    /// What holds it at fixed temperatures.
    pub held: Vec<Held>,
    pub ambient_c: f64,
}

impl Model {
    /// The model on `lattice` with the cells `refinement` splits.
    ///
    /// # Errors
    /// A part or mount the board does not have; a boolean that fails.
    pub fn build(
        inputs: &Inputs<'_>,
        lattice: Descriptor,
        refinement: Refinement,
    ) -> Result<Self, ThermalError> {
        let mesh = ThermalMesh::build(inputs.board, lattice, refinement)?;
        let mut net = assemble::assemble(inputs.board, &mesh, inputs.materials)?;
        let placed = components::place(inputs.board, &mesh, &mut net, inputs.sources)?;
        components::set_ambient(&mut net, inputs.given.ambient_c);
        let mut model = Self {
            board: inputs.board.clone(),
            mesh,
            net,
            placed,
            held: Vec::new(),
            ambient_c: inputs.given.ambient_c,
        };
        let covered = mounts::hold(inputs.given, &mut model, inputs.materials)?;
        components::cover(&model.mesh, &mut model.net, &model.placed, &covered);
        Ok(model)
    }

    /// Nodes of the board itself; parts' own nodes follow.
    #[must_use]
    pub fn board_nodes(&self) -> usize {
        self.net.rows * self.net.cells
    }

    /// The board's hottest node with its temperature.
    #[must_use]
    pub fn hottest(&self, temperature_c: &[f64]) -> (usize, f64) {
        temperature_c[..self.board_nodes()]
            .iter()
            .copied()
            .enumerate()
            .fold((0, f64::MIN), |a, b| if b.1 > a.1 { b } else { a })
    }

    /// Every temperature the result reports by name: the board's highest,
    /// and each part's junction, case and board under it.
    fn reported(&self, t: &[f64]) -> Vec<f64> {
        let mut out = vec![self.hottest(t).1];
        for part in &self.placed {
            out.extend(part.junction.map(|n| t[n]));
            out.extend(part.case.map(|n| t[n]));
            out.push(under(part, t));
        }
        out
    }
}

/// The highest board temperature under `part`.
#[must_use]
pub fn under(part: &Placed, t: &[f64]) -> f64 {
    let nodes = part.footprint.iter().map(|f| t[f.0]);
    nodes.fold(f64::MIN, f64::max)
}

/// The first lattice for `board`.
///
/// # Errors
/// [`ThermalError::NoOutline`].
pub fn lattice(board: &ThermalBoard) -> Result<Descriptor, ThermalError> {
    let b = poly::region_bounds(&board.outline).ok_or(ThermalError::NoOutline)?;
    let [w, h] = [b.max_x - b.min_x, b.max_y - b.min_y].map(|v| v / NM_PER_M);
    let columns = START_NODES / board.rows.len().max(1) as f64;
    let pitch = (w * h / columns).sqrt();
    Ok(grid::descriptor(
        b.min_x / NM_PER_M,
        b.min_y / NM_PER_M,
        w,
        h,
        pitch,
    ))
}

/// The refined model and how it was reached.
pub struct Refined {
    pub model: Model,
    pub steady: Steady,
    pub passes: Vec<ThermalMeshPass>,
    /// Largest change of a reported temperature in the last pass, K.
    pub last_change_k: f64,
    pub converged: bool,
}

/// Solves one model: its temperatures and node heat.
pub type SolveModel<'a> = &'a mut dyn FnMut(&Model) -> Result<(Steady, Vec<f64>), ThermalError>;

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Splits [`lattice`] where the geometry alone says it must be, before
/// anything is solved: the parts' footprints, the plated holes under them
/// (a part's heat leaves through those, and a cell coarser than one mixes its
/// barrel with the pad and planes round it), the mounts, and once along copper
/// edges.
fn features(
    inputs: &Inputs<'_>,
    settings: &Resolved,
    lattice: Descriptor,
) -> Result<Refinement, ThermalError> {
    let board = inputs.board;
    let mut parts: Vec<[f64; 4]> = Vec::new();
    for source in inputs.sources {
        let pads = board.pads.get(&source.component);
        if let Some((_, region)) = pads.and_then(|p| components::footprint(p))
            && let Some(b) = poly::region_bounds(&region)
        {
            parts.push([b.min_x, b.min_y, b.max_x, b.max_y].map(|v| v / NM_PER_M));
        }
    }
    let holes: Vec<[f64; 4]> = board
        .barrels
        .iter()
        .filter(|b| parts.iter().any(|p| holds(p, b.center_m)))
        .map(|b| {
            let ([x, y], r) = (b.center_m, b.radius_m);
            [x - r, y - r, x + r, y + r]
        })
        .collect();
    let mut mounts: Vec<[f64; 4]> = Vec::new();
    for mount in inputs.given.mounts.iter().flatten() {
        let spots = mounts::spots(mount, board)?;
        let boxes = spots.iter().filter_map(|s| poly::region_bounds(&s.region));
        mounts.extend(boxes.map(|b| [b.min_x, b.min_y, b.max_x, b.max_y].map(|v| v / NM_PER_M)));
    }
    let limit = MAX_NODES / board.rows.len().max(1) / FEATURE_SHARE;
    let mut mesh = ThermalMesh::build(board, lattice, Refinement::default())?;
    let mut marks: BTreeSet<usize> = mesh::contrast_marks_at(&mesh, settings.contrast)
        .into_iter()
        .collect();
    loop {
        marks.extend(adaptive::footprint_marks(
            &mesh,
            &parts,
            settings.cells_across_footprint,
        ));
        marks.extend(adaptive::footprint_marks(&mesh, &holes, CELLS_ACROSS_HOLE));
        marks.extend(adaptive::footprint_marks(
            &mesh,
            &mounts,
            CELLS_ACROSS_MOUNT,
        ));
        let deepest = mesh.level_limit();
        let split: Vec<usize> = std::mem::take(&mut marks)
            .into_iter()
            .filter(|&i| mesh.cells[i].level < deepest)
            .collect();
        if split.is_empty() || mesh.cells.len() + 3 * split.len() > limit {
            return Ok(mesh.refinement);
        }
        let next = mesh::split(&mesh, &split);
        mesh = ThermalMesh::build(board, lattice, next)?;
    }
}

fn holds(r: &[f64; 4], [x, y]: [f64; 2]) -> bool {
    r[0] <= x && x <= r[2] && r[1] <= y && y <= r[3]
}

/// Refines from [`lattice`] until the reported temperatures settle or the
/// node limit is reached.
///
/// # Errors
/// As [`Model::build`] and `solve`.
pub fn refine(
    inputs: &Inputs<'_>,
    settings: &Resolved,
    environment: &Environment,
    solve: SolveModel<'_>,
) -> Result<Refined, ThermalError> {
    let lattice = lattice(inputs.board)?;
    let adapt = AdaptSettings {
        max_passes: MAX_PASSES,
        max_cells: MAX_NODES / inputs.board.rows.len().max(1),
        min_cells_across_footprint: settings.cells_across_footprint,
        source_power_fraction: Some(settings.source_power_fraction),
        gradient_tolerance_k: Some(settings.gradient_tolerance_k),
        bridge_fraction: Some(BRIDGE_FRACTION),
        contrast: false,
        bulk_fraction: Some(BULK_FRACTION),
    };
    let mut refinement = features(inputs, settings, lattice)?;
    let mut passes = Vec::new();
    let mut before: Option<Vec<f64>> = None;
    loop {
        let model = Model::build(inputs, lattice, refinement)?;
        let (steady, heat_w) = solve(&model)?;
        let t = &steady.temperature_c;
        passes.push(ThermalMeshPass {
            cells: count(model.mesh.cells.len()),
            max_temperature_c: model.hottest(t).1,
        });
        let now = model.reported(t);
        let peak = now.iter().map(|v| (v - environment.ambient_c).abs());
        let peak = peak.fold(0.0, f64::max);
        let change = before.as_ref().map_or(f64::INFINITY, |old| {
            let moved = old.iter().zip(&now).map(|(a, b)| (a - b).abs());
            moved.fold(0.0, f64::max)
        });
        let solved = Solved {
            net: &model.net,
            temperature_c: t,
            heat_w: &heat_w,
            footprints: &[],
        };
        let settled = change <= MESH_TOLERANCE * peak;
        let (next, marked) = adaptive::next(&model.mesh, &solved, &adapt);
        let stop = settled || marked == 0;
        match next {
            Some(next) if !stop && passes.len() < adapt.max_passes => {
                refinement = next;
                before = Some(now);
            }
            _ => {
                return Ok(Refined {
                    model,
                    steady,
                    passes,
                    last_change_k: if change.is_finite() { change } else { 0.0 },
                    converged: stop,
                });
            }
        }
    }
}
