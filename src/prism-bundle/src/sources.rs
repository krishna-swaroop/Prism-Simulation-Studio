//! Collects the KiCad sources of one project: the `.kicad_pro`, the board
//! with the same stem, the root schematic with every sub-sheet it reaches
//! when there is one, and the optional custom design rules (`.kicad_dru`),
//! which the zone refill reads.

use crate::error::BundleError;
use crate::sheets::{resolve_sheet, sheet_references};
use std::collections::{BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

/// One source file, addressed by its project-relative `/`-separated path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceFile {
    /// Project-relative path, for example `sub/power.kicad_sch`.
    pub path: String,
    /// Exact file bytes.
    pub bytes: Vec<u8>,
}

impl SourceFile {
    /// The file as UTF-8 text.
    pub fn text(&self) -> Result<&str, BundleError> {
        std::str::from_utf8(&self.bytes).map_err(|_| BundleError::NotText(self.path.clone()))
    }
}

/// Every source a bundle is built from.
#[derive(Clone, Debug)]
pub struct ProjectSources {
    /// File stem shared by project, board, and root schematic.
    pub stem: String,
    /// `<stem>.kicad_pro`.
    pub project: SourceFile,
    /// `<stem>.kicad_pcb` as saved.
    pub board: SourceFile,
    /// `<stem>.kicad_dru`, when present.
    pub rules: Option<SourceFile>,
    /// Root schematic first, then sub-sheets in discovery order; each once.
    /// Empty when the project has no root schematic.
    pub sheets: Vec<SourceFile>,
}

impl ProjectSources {
    /// Project-relative path of the root schematic; empty without one.
    #[must_use]
    pub fn root_schematic(&self) -> &str {
        self.sheets.first().map_or("", |sheet| sheet.path.as_str())
    }
}

fn read(dir: &Path, relative: &str) -> Result<Vec<u8>, BundleError> {
    let path = dir.join(relative);
    std::fs::read(&path).map_err(|source| BundleError::io("read", path, source))
}

fn read_required(
    dir: &Path,
    relative: String,
    role: &'static str,
) -> Result<SourceFile, BundleError> {
    let path = dir.join(&relative);
    if !path.is_file() {
        return Err(BundleError::MissingSource { role, path });
    }
    Ok(SourceFile {
        bytes: read(dir, &relative)?,
        path: relative,
    })
}

/// Read the root schematic and every sheet it reaches, breadth first.
fn collect_sheets(dir: &Path, root: String) -> Result<Vec<SourceFile>, BundleError> {
    let mut seen = BTreeSet::from([root.clone()]);
    let mut queue = VecDeque::from([root]);
    let mut sheets = Vec::new();
    while let Some(path) = queue.pop_front() {
        let sheet = read_required(dir, path, "sheet")?;
        for reference in sheet_references(&sheet.path, sheet.text()?)? {
            let child = resolve_sheet(&sheet.path, &reference)?;
            if seen.insert(child.clone()) {
                queue.push_back(child);
            }
        }
        sheets.push(sheet);
    }
    Ok(sheets)
}

/// Collect the sources of the project at `project` (a `.kicad_pro`).
pub fn collect_sources(project: &Path) -> Result<ProjectSources, BundleError> {
    let not_project = || BundleError::NotAProject(project.to_path_buf());
    if project.extension().and_then(|e| e.to_str()) != Some("kicad_pro") {
        return Err(not_project());
    }
    let stem = project
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(not_project)?
        .to_owned();
    let dir = project
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let project = read_required(&dir, format!("{stem}.kicad_pro"), "project")?;
    let board = read_required(&dir, format!("{stem}.kicad_pcb"), "board")?;
    let root = format!("{stem}.kicad_sch");
    let sheets = if dir.join(&root).is_file() {
        collect_sheets(&dir, root)?
    } else {
        Vec::new()
    };
    let rules_path = format!("{stem}.kicad_dru");
    let rules = if dir.join(&rules_path).is_file() {
        Some(read_required(&dir, rules_path, "rules")?)
    } else {
        None
    };
    Ok(ProjectSources {
        stem,
        project,
        board,
        rules,
        sheets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scratch::ScratchDir;

    fn write(dir: &Path, relative: &str, text: &str) {
        let path = dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    fn sheet_with(children: &[&str]) -> String {
        let sheets: String = children
            .iter()
            .map(|c| format!("(sheet (property \"Sheetfile\" \"{c}\"))"))
            .collect();
        format!("(kicad_sch {sheets})")
    }

    #[test]
    fn collects_nested_and_shared_sheets_once() {
        let scratch = ScratchDir::new("sources").unwrap();
        let dir = scratch.path();
        write(dir, "demo.kicad_pro", "{}");
        write(dir, "demo.kicad_pcb", "(kicad_pcb)");
        write(
            dir,
            "demo.kicad_sch",
            &sheet_with(&["sub/a.kicad_sch", "sub/a.kicad_sch"]),
        );
        write(
            dir,
            "sub/a.kicad_sch",
            &sheet_with(&["b.kicad_sch", "../top.kicad_sch"]),
        );
        write(dir, "sub/b.kicad_sch", &sheet_with(&[]));
        write(dir, "top.kicad_sch", &sheet_with(&["sub/b.kicad_sch"]));
        let sources = collect_sources(&dir.join("demo.kicad_pro")).unwrap();
        let paths: Vec<&str> = sources.sheets.iter().map(|s| s.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "demo.kicad_sch",
                "sub/a.kicad_sch",
                "sub/b.kicad_sch",
                "top.kicad_sch"
            ]
        );
        assert_eq!(sources.root_schematic(), "demo.kicad_sch");
        assert!(sources.rules.is_none());
    }

    #[test]
    fn rejects_missing_board_and_sheets() {
        let scratch = ScratchDir::new("sources-missing").unwrap();
        let dir = scratch.path();
        let project = dir.join("demo.kicad_pro");
        write(dir, "demo.kicad_pro", "{}");
        assert!(matches!(
            collect_sources(&project),
            Err(BundleError::MissingSource { role: "board", .. })
        ));
        write(dir, "demo.kicad_pcb", "(kicad_pcb)");
        let sources = collect_sources(&project).unwrap();
        assert!(sources.sheets.is_empty(), "no schematic, no sheets");
        assert_eq!(sources.root_schematic(), "");
        write(dir, "demo.kicad_sch", &sheet_with(&["gone.kicad_sch"]));
        assert!(matches!(
            collect_sources(&project),
            Err(BundleError::MissingSource { role: "sheet", .. })
        ));
        write(
            dir,
            "demo.kicad_sch",
            &sheet_with(&["../outside.kicad_sch"]),
        );
        assert!(matches!(
            collect_sources(&project),
            Err(BundleError::BadSheetReference { .. })
        ));
        assert!(matches!(
            collect_sources(&dir.join("demo.kicad_pcb")),
            Err(BundleError::NotAProject(_))
        ));
    }
}
