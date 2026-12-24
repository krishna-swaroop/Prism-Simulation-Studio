//! Shared helpers for the bundle integration tests.

#![allow(dead_code, reason = "each test binary uses a different subset")]

use prism_bundle::BundleError;
use prism_bundle::refill::ZoneRefiller;
use std::cell::RefCell;
use std::path::{Path, PathBuf};

/// The synthetic demo project (board, project, root sheet, one sub-sheet).
pub fn demo_project() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/demo/demo.kicad_pro")
}

/// The saved fill polygon of the demo board's GND zone.
pub const SAVED_FILL: &str =
    "(xy 81.125 41.125) (xy 123.875 41.125) (xy 123.875 58.875) (xy 81.125 58.875)";

/// A fake `kicad-cli`: optionally rewrites the board text, and records
/// what it was asked to do.
pub struct FakeRefiller {
    /// Replacement applied to the board (`from`, `to`), if any.
    pub rewrite: Option<(&'static str, &'static str)>,
    /// When set, refill fails with this message.
    pub fail: Option<&'static str>,
    /// Boards it refilled, and whether the project sat next to each.
    pub calls: RefCell<Vec<(PathBuf, bool)>>,
}

impl FakeRefiller {
    pub fn unchanged() -> Self {
        Self {
            rewrite: None,
            fail: None,
            calls: RefCell::new(Vec::new()),
        }
    }

    pub fn rewriting(from: &'static str, to: &'static str) -> Self {
        Self {
            rewrite: Some((from, to)),
            ..Self::unchanged()
        }
    }
}

impl ZoneRefiller for FakeRefiller {
    fn version(&self) -> Result<String, BundleError> {
        Ok("10.0.0-fake".to_owned())
    }

    fn refill(&self, board: &Path, _report: &Path) -> Result<(), BundleError> {
        let project = board.with_extension("kicad_pro").is_file();
        self.calls.borrow_mut().push((board.to_path_buf(), project));
        if let Some(message) = self.fail {
            return Err(BundleError::KicadCli {
                action: "pcb drc --refill-zones",
                message: message.to_owned(),
            });
        }
        if let Some((from, to)) = self.rewrite {
            let io = |source| BundleError::Io {
                action: "fake refill",
                path: board.to_path_buf(),
                source,
            };
            let text = std::fs::read_to_string(board).map_err(io)?;
            assert!(text.contains(from), "fake refill pattern not found");
            std::fs::write(board, text.replace(from, to)).map_err(io)?;
        }
        Ok(())
    }
}
