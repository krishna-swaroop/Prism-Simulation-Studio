//! Typed bundle build and read failures.

use std::path::PathBuf;

/// Every way a bundle build or read can fail.
#[derive(Debug, thiserror::Error)]
pub enum BundleError {
    /// A file could not be read or written.
    #[error("{action} {path}: {source}")]
    Io {
        /// What was being done (`read`, `write`, `copy`, ...).
        action: &'static str,
        /// File the action was applied to.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// The project path does not name a `.kicad_pro` file.
    #[error("not a KiCad project file: {0}")]
    NotAProject(PathBuf),
    /// A required source next to the project is missing.
    #[error("missing {role}: {path}")]
    MissingSource {
        /// Role of the missing file (`board`, `schematic`, `sheet`).
        role: &'static str,
        /// Path that was expected.
        path: PathBuf,
    },
    /// A sheet reference leaves the project directory or is malformed.
    #[error("sheet reference {reference:?} in {parent} is not a project-relative path")]
    BadSheetReference {
        /// Sheet file that holds the reference.
        parent: String,
        /// The `Sheetfile` value.
        reference: String,
    },
    /// A schematic could not be tokenized while discovering sheets.
    #[error("schematic {path} is malformed: {message}")]
    MalformedSchematic {
        /// Project-relative sheet path.
        path: String,
        /// What was wrong.
        message: String,
    },
    /// A source is not UTF-8 text.
    #[error("{0} is not UTF-8 text")]
    NotText(String),
    /// `kicad-cli` failed.
    #[error("kicad-cli {action} failed: {message}")]
    KicadCli {
        /// Sub-command that failed.
        action: &'static str,
        /// Exit status and stderr, or the spawn error.
        message: String,
    },
    /// The materializer rejected the board.
    #[error("materialization failed: {0}")]
    Materialization(String),
    /// The materialization pack could not be encoded or re-read.
    #[error("materialization pack: {0}")]
    Pack(String),
    /// The design JSON could not be built.
    #[error("design JSON: {0}")]
    Design(String),
    /// A viewer asset is a symbolic link; only regular files are bundled.
    #[error("viewer asset {0} is a symbolic link")]
    ViewerAssetSymlink(PathBuf),
    /// A viewer asset's relative path is not UTF-8, or holds a backslash or
    /// colon, so it is not an archive path.
    #[error("viewer asset path {0} is not UTF-8 or holds a backslash or colon")]
    ViewerAssetPath(PathBuf),
    /// JSON serialization failed.
    #[error("JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// A `.prism` archive is malformed or unsupported.
    #[error("archive: {0}")]
    Archive(String),
    /// A value does not fit the archive or manifest encoding.
    #[error("{0} is too large")]
    TooLarge(&'static str),
}

impl BundleError {
    /// I/O failure helper.
    pub(crate) fn io(
        action: &'static str,
        path: impl Into<PathBuf>,
        source: std::io::Error,
    ) -> Self {
        Self::Io {
            action,
            path: path.into(),
            source,
        }
    }
}
