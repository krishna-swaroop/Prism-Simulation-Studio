//! Zone refill through `kicad-cli` (sim-adr-0007).
//!
//! The board is copied, with its project and custom rules, into a scratch
//! directory and refilled there with
//! `kicad-cli pcb drc --refill-zones --save-board`; the original sources
//! are never touched. The refiller is a trait so tests and other hosts can
//! inject their own.

use crate::error::BundleError;
use crate::scratch::ScratchDir;
use crate::sources::ProjectSources;
use std::path::{Path, PathBuf};
use std::process::Command;

/// macOS application bundle location of `kicad-cli`.
pub const MACOS_APP_KICAD_CLI: &str = "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli";

/// Something that can refill a board's zones in place.
pub trait ZoneRefiller {
    /// Version string of the tool, recorded in the manifest.
    fn version(&self) -> Result<String, BundleError>;
    /// Refill every zone of the board file at `board` and save it in
    /// place, writing the tool's report to `report`.
    fn refill(&self, board: &Path, report: &Path) -> Result<(), BundleError>;
}

/// The real `kicad-cli` executable.
#[derive(Clone, Debug)]
pub struct KicadCli {
    path: PathBuf,
}

fn run(command: &mut Command, action: &'static str) -> Result<String, BundleError> {
    let output = command.output().map_err(|error| BundleError::KicadCli {
        action,
        message: error.to_string(),
    })?;
    if !output.status.success() {
        return Err(BundleError::KicadCli {
            action,
            message: format!(
                "{}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

impl KicadCli {
    /// Use the executable at `path`.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// The executable's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Find `kicad-cli`: on `PATH`, then at the macOS application path.
    #[must_use]
    pub fn discover() -> Option<Self> {
        let names: &[&str] = if cfg!(windows) {
            &["kicad-cli.exe"]
        } else {
            &["kicad-cli"]
        };
        let on_path = std::env::var_os("PATH").and_then(|paths| {
            std::env::split_paths(&paths)
                .flat_map(|dir| names.iter().map(move |name| dir.join(name)))
                .find(|candidate| candidate.is_file())
        });
        on_path
            .or_else(|| {
                let app = PathBuf::from(MACOS_APP_KICAD_CLI);
                (cfg!(target_os = "macos") && app.is_file()).then_some(app)
            })
            .map(Self::new)
    }
}

impl ZoneRefiller for KicadCli {
    fn version(&self) -> Result<String, BundleError> {
        run(Command::new(&self.path).arg("version"), "version")
    }

    fn refill(&self, board: &Path, report: &Path) -> Result<(), BundleError> {
        run(
            Command::new(&self.path)
                .args(["pcb", "drc", "--refill-zones", "--save-board", "--output"])
                .arg(report)
                .arg(board),
            "pcb drc --refill-zones",
        )
        .map(|_| ())
    }
}

/// A board the host already refilled (with the same KiCad), handed in so one
/// refill serves the bundle and the host's other artifacts. Its bytes replace
/// the scratch copy; everything after refill is unchanged.
#[derive(Clone, Debug)]
pub struct PrefilledBoard {
    path: PathBuf,
    tool_version: String,
}

impl PrefilledBoard {
    /// The refilled board at `path`, refilled by `tool_version`.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, tool_version: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            tool_version: tool_version.into(),
        }
    }
}

impl ZoneRefiller for PrefilledBoard {
    fn version(&self) -> Result<String, BundleError> {
        Ok(self.tool_version.clone())
    }

    fn refill(&self, board: &Path, _report: &Path) -> Result<(), BundleError> {
        std::fs::copy(&self.path, board)
            .map(|_| ())
            .map_err(|source| BundleError::io("read", &self.path, source))
    }
}

/// A refilled board and the tool version that produced it.
#[derive(Clone, Debug)]
pub struct Refilled {
    /// The board file after refill.
    pub board: Vec<u8>,
    /// Tool version.
    pub tool_version: String,
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), BundleError> {
    std::fs::write(path, bytes).map_err(|source| BundleError::io("write", path, source))
}

/// Refill a scratch copy of the project's board.
pub fn refill_board(
    sources: &ProjectSources,
    refiller: &dyn ZoneRefiller,
) -> Result<Refilled, BundleError> {
    let tool_version = refiller.version()?;
    let scratch = ScratchDir::new("refill")?;
    let dir = scratch.path();
    let stem = &sources.stem;
    write(
        &dir.join(format!("{stem}.kicad_pro")),
        &sources.project.bytes,
    )?;
    if let Some(rules) = &sources.rules {
        write(&dir.join(format!("{stem}.kicad_dru")), &rules.bytes)?;
    }
    let board = dir.join(format!("{stem}.kicad_pcb"));
    write(&board, &sources.board.bytes)?;
    refiller.refill(&board, &dir.join("refill-drc.rpt"))?;
    let board = std::fs::read(&board).map_err(|source| BundleError::io("read", board, source))?;
    Ok(Refilled {
        board,
        tool_version,
    })
}
