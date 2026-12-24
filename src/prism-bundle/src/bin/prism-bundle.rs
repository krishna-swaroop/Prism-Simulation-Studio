//! `prism-bundle`: build or verify a `.prism` simulation bundle.
//!
//! ```text
//! prism-bundle build <project.kicad_pro> -o <out.prism> [--kicad-cli <path> | --no-refill |
//!     --refilled-board <board.kicad_pcb> --refill-tool <version>] [--tile-size-mm <mm>]
//!     [--viewer-dir <dir>]
//! prism-bundle verify <bundle.prism>
//! prism-bundle version
//! ```
//!
//! `version` prints what decides a bundle's content (this crate's version,
//! the manifest version, the materializer and design-JSON revisions) as one
//! JSON line. Hosts key stored bundles on it rather than on the binary, so a
//! rebuild that changes nothing keeps them; bump the crate version when a
//! change alters what `build` writes.
//!
//! `build` exits 0 whenever it writes a bundle, including when the
//! cross-check failed or was skipped; it prints each cross-check error.

use prism_bundle::{
    BuildOptions, BuildOutput, BundleReader, KicadCli, PrefilledBoard, Refill, ZoneRefiller,
    build_bundle,
};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage:
  prism-bundle build <project.kicad_pro> -o <out.prism> [--kicad-cli <path> | --no-refill |
      --refilled-board <board.kicad_pcb> --refill-tool <version>] [--tile-size-mm <mm>]
      [--viewer-dir <dir>]
  prism-bundle verify <bundle.prism>
  prism-bundle version";

#[derive(Debug, Default)]
struct BuildArgs {
    project: Option<PathBuf>,
    output: Option<PathBuf>,
    kicad_cli: Option<PathBuf>,
    no_refill: bool,
    refilled_board: Option<PathBuf>,
    refill_tool: Option<String>,
    tile_size_nm: Option<i64>,
    viewer_dir: Option<PathBuf>,
}

fn tile_size_nm(text: &str) -> Result<i64, String> {
    let mm: f64 = text
        .parse()
        .map_err(|_| format!("bad --tile-size-mm {text:?}"))?;
    let nm = (mm * 1e6).round();
    if !(1.0..=f64::from(i32::MAX)).contains(&nm) {
        return Err(format!("--tile-size-mm {text} is out of range"));
    }
    Ok(nm as i64)
}

impl BuildArgs {
    /// Takes `value` for the option `flag`.
    fn set(&mut self, flag: &str, value: String) -> Result<(), String> {
        match flag {
            "-o" | "--output" => self.output = Some(PathBuf::from(value)),
            "--kicad-cli" => self.kicad_cli = Some(PathBuf::from(value)),
            "--refilled-board" => self.refilled_board = Some(PathBuf::from(value)),
            "--refill-tool" => self.refill_tool = Some(value),
            "--tile-size-mm" => self.tile_size_nm = Some(tile_size_nm(&value)?),
            "--viewer-dir" => self.viewer_dir = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown option {flag}")),
        }
        Ok(())
    }

    /// Refuses options that contradict each other.
    fn check(&self) -> Result<(), String> {
        let sources = [
            self.no_refill,
            self.kicad_cli.is_some(),
            self.refilled_board.is_some(),
        ];
        if sources.into_iter().filter(|given| *given).count() > 1 {
            return Err(
                "--no-refill, --kicad-cli and --refilled-board exclude each other".to_owned(),
            );
        }
        if self.refilled_board.is_some() != self.refill_tool.is_some() {
            return Err("--refilled-board and --refill-tool go together".to_owned());
        }
        Ok(())
    }
}

fn parse_build(args: &[String]) -> Result<BuildArgs, String> {
    let mut parsed = BuildArgs::default();
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        if arg == "--no-refill" {
            parsed.no_refill = true;
        } else if arg.starts_with('-') {
            let value = rest.next().cloned().ok_or(format!("{arg} needs a value"))?;
            parsed.set(arg, value)?;
        } else if parsed.project.is_none() {
            parsed.project = Some(PathBuf::from(arg));
        } else {
            return Err(format!("unexpected argument {arg}"));
        }
    }
    parsed.check()?;
    Ok(parsed)
}

/// How zones get refilled: not at all, by kicad-cli, or by the host beforehand.
enum Refiller {
    Cli(KicadCli),
    Prefilled(PrefilledBoard),
}

impl Refiller {
    fn as_dyn(&self) -> &dyn ZoneRefiller {
        match self {
            Self::Cli(cli) => cli,
            Self::Prefilled(board) => board,
        }
    }
}

fn refiller(args: &BuildArgs) -> Result<Option<Refiller>, String> {
    if args.no_refill {
        return Ok(None);
    }
    if let (Some(board), Some(tool)) = (&args.refilled_board, &args.refill_tool) {
        if !board.is_file() {
            return Err(format!("refilled board not found at {}", board.display()));
        }
        return Ok(Some(Refiller::Prefilled(PrefilledBoard::new(board, tool))));
    }
    match &args.kicad_cli {
        Some(path) if path.is_file() => Ok(Some(Refiller::Cli(KicadCli::new(path)))),
        Some(path) => Err(format!("kicad-cli not found at {}", path.display())),
        None => Ok(KicadCli::discover().map(Refiller::Cli)),
    }
}

/// The build options `args` ask for, refilling with `refill`.
fn options<'a>(
    args: &'a BuildArgs,
    refill: Option<&'a Refiller>,
) -> Result<BuildOptions<'a>, String> {
    let mut options = BuildOptions::default();
    if let Some(tile) = args.tile_size_nm {
        options.tile_size_nm = tile;
    }
    if let Some(dir) = &args.viewer_dir {
        if !dir.is_dir() {
            return Err(format!("viewer directory not found at {}", dir.display()));
        }
        options.viewer_dir = Some(dir);
    }
    match refill {
        Some(Refiller::Cli(cli)) => eprintln!("refilling zones with {}", cli.path().display()),
        Some(Refiller::Prefilled(_)) => eprintln!("using the board the host refilled"),
        None => eprintln!("kicad-cli not used; materializing the saved zone fills"),
    }
    if let Some(refill) = refill {
        options.refill = Refill::With(refill.as_dyn());
    }
    Ok(options)
}

fn report(output: &Path, built: &BuildOutput) {
    let manifest = &built.manifest;
    eprintln!(
        "wrote {} ({} bytes, {} members, {} operations, fills {:?}, cross-check {:?})",
        output.display(),
        built.archive.len(),
        manifest.members.len() + 1,
        built.operation_count,
        manifest.fill_provenance,
        manifest.cross_check.status,
    );
    for mapping in &manifest.cross_check.mappings {
        eprintln!(
            "mapping {}: {:?} = {:?}",
            mapping.kind, mapping.board, mapping.design
        );
    }
    for error in &manifest.cross_check.errors {
        eprintln!("error: {}", error.message);
    }
    for warning in &manifest.warnings {
        eprintln!("warning: {}", warning.message);
    }
    for (stage, elapsed) in &built.timings {
        eprintln!("  {stage}: {:.3} s", elapsed.as_secs_f64());
    }
}

fn build(args: &[String]) -> Result<(), String> {
    let args = parse_build(args)?;
    let project = args.project.as_ref().ok_or("missing <project.kicad_pro>")?;
    let output = args.output.as_ref().ok_or("missing -o <out.prism>")?;
    let refill = refiller(&args)?;
    let options = options(&args, refill.as_ref())?;
    let built = build_bundle(project, &options).map_err(|error| {
        eprintln!("error: {error}");
        "bundle build failed".to_owned()
    })?;
    std::fs::write(output, &built.archive)
        .map_err(|error| format!("write {}: {error}", output.display()))?;
    report(output, &built);
    Ok(())
}

fn verify(args: &[String]) -> Result<(), String> {
    let [path] = args else {
        return Err("verify takes exactly one bundle path".to_owned());
    };
    let bytes = std::fs::read(path).map_err(|error| format!("read {path}: {error}"))?;
    let bundle = BundleReader::open(&bytes).map_err(|error| error.to_string())?;
    let geometry = bundle.geometry().map_err(|error| error.to_string())?;
    geometry.document().map_err(|error| error.to_string())?;
    eprintln!(
        "{path}: {} members verified; {} operations in {} chunks",
        bundle.manifest().members.len() + 1,
        geometry.operation_count(),
        geometry.chunks().len()
    );
    Ok(())
}

fn identity() -> String {
    serde_json::json!({
        "prism_bundle": env!("CARGO_PKG_VERSION"),
        "manifest": prism_bundle::manifest::MANIFEST_VERSION,
        "materializer_revision": prism_bundle::MATERIALIZER_REVISION,
        "design_engine": kicad_monkey_core::ENGINE_VERSION,
    })
    .to_string()
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.split_first() {
        Some((command, rest)) if command == "build" => build(rest),
        Some((command, rest)) if command == "verify" => verify(rest),
        Some((command, [])) if command == "version" => {
            println!("{}", identity());
            Ok(())
        }
        _ => Err(USAGE.to_owned()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
