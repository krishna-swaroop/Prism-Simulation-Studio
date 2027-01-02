//! `sim-worker`: runs one engine on a workspace that Prism's sim job handler
//! staged (sim-adr-0003).
//!
//! ```text
//! sim-worker engines            print every engine descriptor as JSON
//! sim-worker run [--export-vtu] WORKSPACE/job.json
//! ```
//!
//! `--export-vtu` also writes the solved grid as `out/dc-grid.vtu` for
//! ParaView; hosts do not pass it.
//!
//! `run` checks the bundle and setup against the hashes the job pins,
//! refuses a bundle whose cross-check failed or was skipped (sim-adr-0020),
//! runs the engine, writes `out/result.json` and its artifacts next to the job,
//! and streams `prism.sim.progress` lines on stdout. Prism owns staging,
//! storage and presentation; this binary owns no UI policy.

mod dc_checks;
mod dc_ratings;
mod grid_engine;
mod output;
mod pi_decoupling;
mod pi_decoupling_out;
mod pi_droop;
mod pi_engine;
mod pi_export;
mod pi_extract;
mod pi_field;
mod pi_links;
mod pi_loop;
mod pi_network;
mod pi_regulator;
mod pi_summary;
mod pi_tolerance;
mod progress;
mod staging;
mod synthetic;
mod thermal_engine;

use output::{Failure, write_json};
use prism_bundle::EngineBundle;
use prism_bundle::crosscheck::{CrossCheckReport, CrossCheckStatus};
use progress::Progress;
use sim_contracts::{
    AnalysisRealization, AnalysisSummary, EngineDescriptor, EngineIdentity, GeometryKey,
    ProgressBody, ResultArtifact, ResultBundle, ResultFailure, ResultSetup, ResultWarning,
    SimResult,
};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const RESULT_PATH: &str = "out/result.json";
const ENGINES: [&str; 7] = [
    dc_grid::engine::ENGINE_ID,
    synthetic::ENGINE_ID,
    pi_engine::ENGINE_ID,
    pi_droop::ENGINE_ID,
    pi_decoupling::ENGINE_ID,
    pi_loop::ENGINE_ID,
    thermal_engine::ENGINE_ID,
];

fn identity(id: &str) -> EngineIdentity {
    EngineIdentity {
        id: id.into(),
        engine_version: env!("CARGO_PKG_VERSION").into(),
        runner: "process".into(),
    }
}

fn descriptor(id: &str, display_name: &str, analysis: &str) -> EngineDescriptor {
    EngineDescriptor {
        schema: "prism.sim.engine".into(),
        version: "a0".into(),
        identity: identity(id),
        display_name: display_name.into(),
        analyses: vec![analysis.into()],
        materialization_schemas: vec!["kicad_monkey.materialization.a0".into()],
    }
}

fn descriptors() -> Vec<EngineDescriptor> {
    vec![
        descriptor(
            dc_grid::engine::ENGINE_ID,
            "DC IR drop on a rectilinear cut-cell grid",
            "dc-drop",
        ),
        descriptor(
            synthetic::ENGINE_ID,
            "Synthetic DC drop (no physics, for testing the pipeline)",
            "dc-drop",
        ),
        descriptor(
            pi_engine::ENGINE_ID,
            "PDN impedance and plane noise of the rails on a 2.5-D cell network",
            "pi-ac",
        ),
        descriptor(
            pi_droop::ENGINE_ID,
            "Voltage droop of the loads from the rails' impedance",
            "pdn-transient",
        ),
        descriptor(
            pi_decoupling::ENGINE_ID,
            "Capacitor ranking, next best change and cheapest set for the rails",
            "decoupling",
        ),
        descriptor(
            pi_loop::ENGINE_ID,
            "Hot loops of the switching converters by partial inductances",
            "loop-inductance",
        ),
        descriptor(
            thermal_engine::ENGINE_ID,
            "Board temperature from the power tree on a layered finite-volume grid",
            "thermal",
        ),
    ]
}

/// What an engine produced, before the manifest is written.
struct Produced {
    summary: AnalysisSummary,
    realization: Option<AnalysisRealization>,
    warnings: Vec<ResultWarning>,
    artifacts: Vec<ResultArtifact>,
    fields: Vec<sim_contracts::ResultField>,
}

fn synthetic_run(
    staged: &staging::Staged,
    analysis: &sim_contracts::Analysis,
    geometry: &prism_geometry::Geometry<'_>,
    key: GeometryKey,
    progress: &mut Progress,
) -> Result<Produced, Failure> {
    progress.stage("solve");
    let solution = synthetic::run(&staged.setup, analysis, geometry)
        .map_err(|error| Failure::new(error.code(), error))?;
    progress.fraction(0.9, "writing results");
    let mut pack = output::Pack::new(key, ("voltage_v", "V"));
    pack.items(&solution.voltages, None);
    let artifact = pack.write(&staged.root)?;
    Ok(Produced {
        summary: solution.summary.into(),
        realization: None,
        warnings: Vec::new(),
        artifacts: vec![artifact],
        fields: Vec::new(),
    })
}

/// Refuse a bundle whose schematic and board disagree, or that has no
/// schematic: its pads cannot be trusted to join the right pins and nets.
fn check_simulatable(report: &CrossCheckReport) -> Result<(), Failure> {
    match report.status {
        CrossCheckStatus::Passed | CrossCheckStatus::PassedWithWarnings => Ok(()),
        CrossCheckStatus::Failed => {
            let first = report
                .errors
                .first()
                .map_or("no error recorded", |error| error.message.as_str());
            Err(Failure::new(
                "cross-check-failed",
                format!(
                    "the schematic and board disagree ({} cross-check error(s)); first: {first}",
                    report.errors.len()
                ),
            ))
        }
        CrossCheckStatus::Skipped => Err(Failure::new(
            "no-schematic",
            "the project has no schematic, so its board cannot be cross-checked",
        )),
    }
}

/// Runs the engine the job names.
fn produce<'g>(
    staged: &staging::Staged,
    analysis: &sim_contracts::Analysis,
    geometry: &dyn Fn() -> Result<prism_geometry::Geometry<'g>, Failure>,
    key: GeometryKey,
    options: Options,
    progress: &mut Progress,
) -> Result<Produced, Failure> {
    Ok(match staged.job.engine.id.as_str() {
        dc_grid::engine::ENGINE_ID => {
            let vtu = options.export_vtu;
            let out = grid_engine::run(staged, analysis, geometry, &key, vtu, progress)?;
            Produced {
                summary: out.summary.into(),
                realization: Some(out.realization.into()),
                warnings: out.warnings,
                artifacts: out.artifacts,
                fields: Vec::new(),
            }
        }
        pi_engine::ENGINE_ID => pi_engine::run(staged, analysis, &geometry()?, progress)?,
        pi_droop::ENGINE_ID => pi_droop::run(staged, analysis, &geometry()?, progress)?,
        pi_decoupling::ENGINE_ID => pi_decoupling::run(staged, analysis, &geometry()?, progress)?,
        pi_loop::ENGINE_ID => pi_loop::run(staged, analysis, &geometry()?, &key, progress)?,
        thermal_engine::ENGINE_ID => {
            thermal_engine::run(staged, analysis, &geometry()?, key, progress)?
        }
        _ => synthetic_run(staged, analysis, &geometry()?, key, progress)?,
    })
}

fn execute(
    staged: &staging::Staged,
    options: Options,
    progress: &mut Progress,
) -> Result<SimResult, Failure> {
    progress.stage("open-bundle");
    // The engine's own a1 bundle, or Prism's design bundle (a3).
    let reader = EngineBundle::open(&staged.bundle_bytes)
        .map_err(|error| Failure::new("bundle-unreadable", error))?;
    check_simulatable(reader.cross_check())?;
    // Read only when needed: a re-run on a stored mesh never reads it.
    let geometry = || {
        reader
            .geometry()
            .map_err(|error| Failure::new("geometry-unreadable", error))
    };
    let analysis = staged
        .setup
        .analysis(&staged.job.analysis_id)
        .ok_or_else(|| Failure::new("no-analysis", &staged.job.analysis_id))?;
    let key = GeometryKey {
        bundle_sha256: staged.job.bundle.sha256.clone(),
        board_id: reader.board_id().to_owned(),
        materialization_schema: reader.materialization_schema().to_owned(),
    };
    let produced = produce(staged, analysis, &geometry, key, options, progress)?;
    let mut result = result(
        staged,
        reader.board_id().to_owned(),
        "succeeded",
        Some(produced.summary),
        produced.artifacts,
    );
    result.realization = produced.realization;
    result.fields = (!produced.fields.is_empty()).then_some(produced.fields);
    result.warnings = (!produced.warnings.is_empty()).then_some(produced.warnings);
    Ok(result)
}

fn result(
    staged: &staging::Staged,
    board_id: String,
    status: &str,
    summary: Option<AnalysisSummary>,
    artifacts: Vec<ResultArtifact>,
) -> SimResult {
    SimResult {
        schema: "prism.sim.result".into(),
        version: "a0".into(),
        job_id: staged.job.job_id.clone(),
        status: status.into(),
        engine: identity(&staged.job.engine.id),
        bundle: ResultBundle {
            sha256: staged.job.bundle.sha256.clone(),
            board_id,
        },
        setup: ResultSetup {
            sha256: staged.job.setup.sha256.clone(),
            analysis_id: staged.job.analysis_id.clone(),
        },
        summary,
        fields: None,
        artifacts,
        realization: None,
        warnings: None,
        failure: None,
    }
}

/// How a run was asked for on the command line.
#[derive(Clone, Copy, Debug, Default)]
struct Options {
    /// Also write the solved grid as `out/dc-grid.vtu`, for ParaView.
    export_vtu: bool,
}

fn run(job_path: &Path, options: Options) -> ExitCode {
    let staged = match staging::stage(job_path) {
        Ok(staged) => staged,
        Err(error) => {
            Progress::new("unknown").emit(ProgressBody::Failed {
                code: "staging-failed".into(),
                message: error.to_string(),
                retryable: false,
            });
            return ExitCode::FAILURE;
        }
    };
    let mut progress = Progress::new(&staged.job.job_id);
    progress.emit(ProgressBody::Started {
        engine: identity(&staged.job.engine.id),
    });
    if !ENGINES.contains(&staged.job.engine.id.as_str()) {
        return fail(
            &staged,
            &mut progress,
            Failure::new(
                "unknown-engine",
                format!("no engine {:?}", staged.job.engine.id),
            ),
        );
    }
    match execute(&staged, options, &mut progress)
        .and_then(|result| write_json(&staged.root, RESULT_PATH, &result))
    {
        Ok(_) => {
            progress.emit(ProgressBody::Completed {
                result_path: RESULT_PATH.into(),
            });
            ExitCode::SUCCESS
        }
        Err(failure) => fail(&staged, &mut progress, failure),
    }
}

fn fail(staged: &staging::Staged, progress: &mut Progress, failure: Failure) -> ExitCode {
    let board_id = staged.setup.bundle.board_id.clone();
    let mut result = result(staged, board_id, "failed", None, Vec::new());
    result.failure = Some(ResultFailure {
        code: failure.code.into(),
        message: failure.message.clone(),
    });
    let _ = write_json(&staged.root, RESULT_PATH, &result);
    progress.log("error", failure.message.clone());
    progress.emit(ProgressBody::Failed {
        code: failure.code.into(),
        message: failure.message,
        retryable: false,
    });
    ExitCode::FAILURE
}

/// A thread-caching allocator: the searches and field solves allocate from
/// many threads at once, and the process heap of some systems serialises them.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["engines"] => match serde_json::to_string(&descriptors()) {
            Ok(text) => {
                println!("{text}");
                ExitCode::SUCCESS
            }
            Err(_) => ExitCode::FAILURE,
        },
        ["run", job] => run(&PathBuf::from(job), Options::default()),
        ["run", "--export-vtu", job] => run(&PathBuf::from(job), Options { export_vtu: true }),
        _ => {
            eprintln!(
                "usage: sim-worker engines | sim-worker run [--export-vtu] WORKSPACE/job.json"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_bundle::manifest::BundleWarning;

    fn report(status: CrossCheckStatus, errors: &[&str]) -> CrossCheckReport {
        CrossCheckReport {
            status,
            errors: errors
                .iter()
                .map(|message| BundleWarning {
                    code: "net-mismatch".to_owned(),
                    message: (*message).to_owned(),
                })
                .collect(),
            ..CrossCheckReport::skipped()
        }
    }

    #[test]
    fn passed_cross_checks_allow_simulation() {
        for status in [
            CrossCheckStatus::Passed,
            CrossCheckStatus::PassedWithWarnings,
        ] {
            assert!(check_simulatable(&report(status, &[])).is_ok());
        }
    }

    #[test]
    fn failed_or_skipped_cross_checks_are_refused() {
        let errors = ["net-mismatch: R1.1", "net-mismatch: R1.2"];
        let Err(failure) = check_simulatable(&report(CrossCheckStatus::Failed, &errors)) else {
            panic!("a failed cross-check must be refused");
        };
        assert_eq!(failure.code, "cross-check-failed");
        assert!(failure.message.contains("2 cross-check error(s)"));
        assert!(failure.message.contains("net-mismatch: R1.1"));

        let Err(failure) = check_simulatable(&CrossCheckReport::skipped()) else {
            panic!("a skipped cross-check must be refused");
        };
        assert_eq!(failure.code, "no-schematic");
        assert!(failure.message.contains("the project has no schematic"));
    }
}
