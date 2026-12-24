//! The thermal analysis's settings with the engine's defaults filled in.

use crate::electro::CouplingOptions;
use crate::error::ThermalError;
use crate::mesh::{CONTRAST_BAND, CONTRAST_JUMP};
use crate::steady::SteadyOptions;
use dc_grid::solve::FAER_SPARSE_CHOLESKY;
use sim_contracts::{Defaults, ResultWarning, ThermalSettings};

/// A column holding more than this share of the heat is split.
pub const DEFAULT_SOURCE_POWER_FRACTION: f64 = 0.02;
/// Cells whose temperature turns by less than this are never split, K: half
/// of what a board measurement resolves.
pub const DEFAULT_GRADIENT_TOLERANCE_K: f64 = 0.05;
/// The contract's defaults.
pub const DEFAULT_CELLS_ACROSS_FOOTPRINT: i32 = 4;
pub const DEFAULT_TOLERANCE_K: f64 = 0.05;
pub const DEFAULT_RELAXATION: f64 = 0.7;
pub const DEFAULT_INITIAL_RISE_K: f64 = 20.0;
pub const DEFAULT_NONLINEAR_ITERATIONS: i32 = 50;
pub const DEFAULT_COUPLING_RELAXATION: f64 = 1.0;
pub const DEFAULT_VOLTAGE_TOLERANCE: f64 = 1e-4;
pub const DEFAULT_COUPLING_ITERATIONS: i32 = 20;
/// Largest error of one time step, K.
pub const DEFAULT_STEP_TOLERANCE_K: f64 = 0.1;

/// Settings the run uses.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    pub cells_across_footprint: usize,
    pub source_power_fraction: f64,
    pub gradient_tolerance_k: f64,
    /// Lower and upper coverage, and the jump, of contrast refinement.
    pub contrast: ([f64; 2], f64),
    pub steady: SteadyOptions,
    pub coupling: CouplingOptions,
    /// As given, with the defaults written in.
    pub settings: ThermalSettings,
    pub defaults: Defaults,
    pub warnings: Vec<ResultWarning>,
}

fn count(n: i32) -> usize {
    usize::try_from(n).unwrap_or(1).max(1)
}

/// What this engine does not do, asked for.
fn refuse(settings: &ThermalSettings) -> Result<(), ThermalError> {
    let unsupported = |path: &str, reason: &str| {
        Err(ThermalError::Unsupported {
            path: path.into(),
            reason: reason.into(),
        })
    };
    let Some(solver) = &settings.linear_solver else {
        return Ok(());
    };
    if solver.method.as_deref().is_some_and(|m| m != "direct") {
        return unsupported(
            "/linear_solver/method",
            "only the direct solver is available",
        );
    }
    if solver
        .backend
        .as_deref()
        .is_some_and(|b| b != FAER_SPARSE_CHOLESKY)
    {
        return unsupported("/linear_solver/backend", "no such backend");
    }
    Ok(())
}

/// Fills `given` with the defaults.
///
/// # Errors
/// [`ThermalError::Unsupported`] for another solver.
pub fn resolve(given: Option<ThermalSettings>) -> Result<Resolved, ThermalError> {
    let mut settings = given.unwrap_or_default();
    refuse(&settings)?;
    let mut f = Defaults::default();
    let mesh = settings.mesh.get_or_insert_default();
    let cells_across_footprint = count(f.fill(
        "/mesh/min_cells_across_footprint",
        &mut mesh.min_cells_across_footprint,
        DEFAULT_CELLS_ACROSS_FOOTPRINT,
    ));
    let source_power_fraction = f.fill(
        "/mesh/source_power_fraction",
        &mut mesh.source_power_fraction,
        DEFAULT_SOURCE_POWER_FRACTION,
    );
    let gradient_tolerance_k = f.fill(
        "/mesh/gradient_tolerance_k",
        &mut mesh.gradient_tolerance_k,
        DEFAULT_GRADIENT_TOLERANCE_K,
    );
    let low = f.fill(
        "/mesh/coverage_low",
        &mut mesh.coverage_low,
        CONTRAST_BAND[0],
    );
    let high = f.fill(
        "/mesh/coverage_high",
        &mut mesh.coverage_high,
        CONTRAST_BAND[1],
    );
    let jump = f.fill(
        "/mesh/coverage_contrast",
        &mut mesh.coverage_contrast,
        CONTRAST_JUMP,
    );
    let steady = nonlinear(&mut f, &mut settings);
    let coupling = coupling(&mut f, &mut settings, steady.tolerance_k);
    let mut warnings = Vec::new();
    if settings
        .engine_options
        .as_ref()
        .is_some_and(|o| !o.is_empty())
    {
        warnings.push(ResultWarning {
            code: "setting-ignored".into(),
            message: "/engine_options is not read by this engine".into(),
            refs: None,
        });
    }
    Ok(Resolved {
        cells_across_footprint,
        source_power_fraction,
        gradient_tolerance_k,
        contrast: ([low, high], jump),
        steady,
        coupling,
        settings,
        defaults: f,
        warnings,
    })
}

impl Resolved {
    /// The largest error of one time step, K, for an analysis over time.
    pub fn step_tolerance_k(&mut self) -> f64 {
        let given = self.settings.over_time.get_or_insert_default();
        self.defaults.fill(
            "/over_time/tolerance_k",
            &mut given.tolerance_k,
            DEFAULT_STEP_TOLERANCE_K,
        )
    }
}

fn nonlinear(f: &mut Defaults, settings: &mut ThermalSettings) -> SteadyOptions {
    let n = settings.nonlinear.get_or_insert_default();
    SteadyOptions {
        tolerance_k: f.fill(
            "/nonlinear/tolerance_k",
            &mut n.tolerance_k,
            DEFAULT_TOLERANCE_K,
        ),
        max_iterations: count(f.fill(
            "/nonlinear/max_iterations",
            &mut n.max_iterations,
            DEFAULT_NONLINEAR_ITERATIONS,
        )),
        initial_rise_k: f.fill(
            "/nonlinear/initial_rise_k",
            &mut n.initial_rise_k,
            DEFAULT_INITIAL_RISE_K,
        ),
        relaxation: f.fill(
            "/nonlinear/relaxation",
            &mut n.relaxation,
            DEFAULT_RELAXATION,
        ),
    }
}

fn coupling(f: &mut Defaults, settings: &mut ThermalSettings, tolerance_k: f64) -> CouplingOptions {
    let c = settings.coupling.get_or_insert_default();
    CouplingOptions {
        two_way: f.fill("/coupling/mode", &mut c.mode, "two-way".to_owned()) != "one-way",
        relaxation: f.fill(
            "/coupling/relaxation",
            &mut c.relaxation,
            DEFAULT_COUPLING_RELAXATION,
        ),
        tolerance_k,
        voltage_tolerance: f.fill(
            "/coupling/voltage_tolerance",
            &mut c.voltage_tolerance,
            DEFAULT_VOLTAGE_TOLERANCE,
        ),
        max_iterations: count(f.fill(
            "/coupling/max_iterations",
            &mut c.max_iterations,
            DEFAULT_COUPLING_ITERATIONS,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn defaults_are_filled_and_recorded_and_given_values_are_kept() {
        let given: ThermalSettings = serde_json::from_value(json!({
            "nonlinear": {"tolerance_k": 0.01}, "coupling": {"mode": "one-way"}}))
        .expect("settings");
        let r = resolve(Some(given)).expect("resolve");
        assert_eq!(r.steady.tolerance_k, 0.01);
        assert_eq!(r.coupling.tolerance_k, 0.01);
        assert!(!r.coupling.two_way);
        let paths: Vec<&str> = r.defaults.0.iter().map(|d| d.path.as_str()).collect();
        assert!(paths.contains(&"/mesh/min_cells_across_footprint"));
        assert!(!paths.contains(&"/nonlinear/tolerance_k"));
        assert!(!paths.contains(&"/coupling/mode"));
    }

    #[test]
    fn another_solver_is_refused_not_ignored() {
        let given: ThermalSettings =
            serde_json::from_value(json!({"linear_solver": {"method": "iterative"}}))
                .expect("settings");
        assert!(matches!(
            resolve(Some(given)),
            Err(ThermalError::Unsupported { .. })
        ));
    }
}
