//! Engine failures, each with a stable code for `prism.sim.progress`.

use crate::material::{MaterialError, MissingThickness};
use crate::mesh::MeshError;
use crate::settings::Unsupported;
use crate::solve::SolveError;
use board_model::planes::PlaneError;

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Unsupported(#[from] Unsupported),
    #[error("rail {0:?} is not defined in the setup")]
    UnknownRail(String),
    #[error("net {0:?} is not in the bundle")]
    UnknownNet(String),
    #[error("terminal {terminal:?}: pad {pad} is not on the solved copper")]
    PadNotOnCopper { terminal: String, pad: String },
    #[error("port {0:?} is not defined in the setup's ports")]
    UnknownPort(String),
    #[error("the analysis has no source on its rails")]
    NoSources,
    #[error("{} load(s) sit on copper with no source: {}", loads.len(), loads.join(", "))]
    Unsupplied { loads: Vec<String>, unknowns: usize },
    #[error(
        "{islands} copper island(s) with no source or load; set copper_cleanup.drop_floating_islands to remove them"
    )]
    FloatingCopper { islands: usize },
    #[error("the solve produced non-finite voltages; the system is singular")]
    Singular,
    #[error(transparent)]
    Planes(#[from] PlaneError),
    #[error(transparent)]
    Mesh(#[from] MeshError),
    #[error(transparent)]
    Material(#[from] MaterialError),
    #[error(transparent)]
    Solve(#[from] SolveError),
}

impl From<MissingThickness> for EngineError {
    fn from(error: MissingThickness) -> Self {
        Self::Material(error.into())
    }
}

impl From<prism_geometry::gaps::StatedDatum> for EngineError {
    fn from(error: prism_geometry::gaps::StatedDatum) -> Self {
        Self::Material(error.into())
    }
}

impl EngineError {
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Unsupported(_) => "unsupported-configuration",
            Self::Planes(_) => "geometry-unreadable",
            Self::Mesh(_) => "mesh-failed",
            Self::Material(MaterialError::Thickness(_)) => "missing-thickness",
            Self::Material(MaterialError::Stated(_)) => "bundle-datum-not-read",
            Self::Solve(_) => "solve-failed",
            Self::Singular => "singular-system",
            other => other.setup_code(),
        }
    }

    /// Codes of failures caused by the setup's references and topology.
    fn setup_code(&self) -> &'static str {
        match self {
            Self::UnknownRail(_) => "unknown-rail",
            Self::UnknownNet(_) => "unknown-net",
            Self::UnknownPort(_) => "unknown-port",
            Self::PadNotOnCopper { .. } => "terminal-not-on-copper",
            Self::NoSources => "no-sources",
            _ => "disconnected-network",
        }
    }
}
