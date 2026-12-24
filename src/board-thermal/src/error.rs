//! Why a thermal model cannot be built.

use board_model::classify::ClassifyError;
use board_model::lower::LowerError;
use board_model::planes::PlaneError;
use board_model::poly::PolyError;

/// Failures of the thermal mesh and coverage stage.
#[derive(Debug, thiserror::Error)]
pub enum ThermalError {
    #[error("the board has no closed outline on any dielectric slice")]
    NoOutline,
    #[error("stack slice {0} has no thickness; a thickness is never guessed")]
    NoThickness(String),
    #[error("the stack has no conductor or dielectric slice")]
    EmptyStack,
    #[error("outline operation {index}: {source}")]
    Outline { index: u32, source: LowerError },
    #[error(transparent)]
    Classify(#[from] ClassifyError),
    #[error(transparent)]
    Planes(#[from] PlaneError),
    #[error(transparent)]
    Poly(#[from] PolyError),
    #[error("the sparse factorization failed: {0}")]
    Factor(String),
    #[error(
        "{floating} thermal node(s) have no path for heat to leave the board (no boundary, mount or sink)"
    )]
    NoHeatPath { floating: usize },
    #[error("{what} did not converge in {iterations} iterations (last change {last_change_k} K)")]
    NotConverged {
        what: &'static str,
        iterations: usize,
        last_change_k: f64,
    },
    #[error("the temperature left the physical range ({0} C): thermal runaway suspected")]
    Runaway(f64),
    #[error("invalid thermal input: {0}")]
    Input(String),
    #[error("{path}: {reason}")]
    Unsupported { path: String, reason: String },
    #[error(
        "the setup has no thermal_environment; a thermal analysis needs the ambient temperature and how each board face loses heat"
    )]
    NoEnvironment,
    #[error("analysis {0} is not a dc-drop analysis of this setup")]
    NoDcAnalysis(String),
    #[error(transparent)]
    Dc(#[from] dc_grid::error::EngineError),
}

impl ThermalError {
    /// The failure code a job reports.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::NoOutline
            | Self::Outline { .. }
            | Self::Classify(_)
            | Self::Planes(_)
            | Self::Poly(_) => "geometry-unreadable",
            Self::NoThickness(_) | Self::EmptyStack => "missing-thickness",
            Self::Factor(_)
            | Self::NoHeatPath { .. }
            | Self::NotConverged { .. }
            | Self::Runaway(_) => self.solver_code(),
            Self::Input(_) => "setup-unreadable",
            Self::Unsupported { .. } => "unsupported-configuration",
            Self::NoEnvironment => "no-thermal-environment",
            Self::NoDcAnalysis(_) => "no-analysis",
            Self::Dc(error) => error.code(),
        }
    }

    /// The code where the solver ran and gave no temperatures.
    fn solver_code(&self) -> &'static str {
        match self {
            Self::NoHeatPath { .. } => "no-heat-path",
            Self::NotConverged { .. } => "not-converged",
            Self::Runaway(_) => "thermal-runaway",
            _ => "solve-failed",
        }
    }
}
