//! The same board and circuit solved over a ladder of cell budgets: how the
//! drop, the source current and the copper loss change with the mesh.

use board_model::model::BoardModel;
use dc_grid::circuit::{Draw, Solution, Supply};
use dc_grid::error::EngineError;
use dc_grid::mesh::{self, Mesh, MeshOptions, PadAssociation, ViaContact};

/// One solved level.
#[derive(Clone, Debug, PartialEq)]
pub struct Level {
    pub budget: u64,
    pub dx_m: f64,
    pub dy_m: f64,
    pub unknowns: u64,
    /// Largest supply voltage minus the lowest load-pad voltage, V.
    pub max_drop_v: f64,
    /// Total current delivered by every supply, A.
    pub source_current_a: f64,
    pub copper_loss_w: f64,
    pub relative_residual: f64,
}

/// Relative change of a quantity from the previous level.
#[must_use]
pub fn relative_change(previous: f64, current: f64) -> f64 {
    if previous == 0.0 {
        (current - previous).abs()
    } else {
        ((current - previous) / previous).abs()
    }
}

/// The study quantities of one solved mesh.
#[must_use]
pub fn measure(mesh: &Mesh, solution: &Solution, supplies: &[Supply], draws: &[Draw]) -> Level {
    let top = supplies
        .iter()
        .map(|s| s.voltage_v)
        .fold(f64::NEG_INFINITY, f64::max);
    let lowest = draws
        .iter()
        .flat_map(|d| d.pads.pads.iter())
        .filter_map(|p| mesh.pads.get(p).copied().flatten())
        .map(|u| solution.voltages[u as usize])
        .fold(f64::INFINITY, f64::min);
    Level {
        budget: mesh.budget,
        dx_m: mesh.grid.dx_m,
        dy_m: mesh.grid.dy_m,
        unknowns: mesh.measured_count(),
        max_drop_v: top - lowest,
        source_current_a: solution.supply_current_a.iter().sum(),
        copper_loss_w: solution.copper_loss_w(),
        relative_residual: solution.relative_residual,
    }
}

/// The discretization choices a study compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scheme {
    pub pads: PadAssociation,
    pub vias: ViaContact,
}

/// Solves `model` at each budget with `solve`.
pub fn run(
    model: &BoardModel,
    budgets: &[u64],
    scheme: Scheme,
    circuit: (&[Supply], &[Draw]),
    solve: &dyn Fn(&Mesh) -> Result<Solution, EngineError>,
) -> Result<Vec<Level>, EngineError> {
    budgets
        .iter()
        .map(|&budget| {
            // A high accuracy level keeps the nominal minimum pitch out of the way.
            let mesh = mesh::build(
                model,
                &MeshOptions {
                    budget,
                    accuracy_level: 16,
                    pads: scheme.pads,
                    vias: scheme.vias,
                    contact: mesh::PadContact::Ideal,
                },
            )?;
            let solution = solve(&mesh)?;
            Ok(measure(&mesh, &solution, circuit.0, circuit.1))
        })
        .collect()
}
