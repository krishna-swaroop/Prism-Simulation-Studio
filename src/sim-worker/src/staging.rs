//! Reads the workspace Prism staged: the job, its setup and its bundle, each
//! checked against the hash the job pins.

use prism_bundle::manifest::sha256_hex;
use sim_contracts::{FileRef, SimJob, SimSetup};
use std::path::{Component, Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StagingError {
    #[error("cannot read {path}: {source}")]
    Read {
        path: String,
        source: std::io::Error,
    },
    #[error("{what} is not valid JSON: {source}")]
    Json {
        what: String,
        source: serde_json::Error,
    },
    #[error("{what} must be prism.sim.{schema} a0")]
    Schema { what: String, schema: &'static str },
    #[error("{path} must be a relative path inside the workspace")]
    Escapes { path: String },
    #[error("{path} has SHA-256 {actual}, but the job pins {expected}")]
    Hash {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("the setup has no analysis {0:?}")]
    NoAnalysis(String),
    #[error(
        "a load and a converter of the setup share the id {0:?}, so a result could not tell them apart"
    )]
    SharedId(String),
}

pub struct Staged {
    pub job: SimJob,
    pub setup: SimSetup,
    pub bundle_bytes: Vec<u8>,
    pub root: PathBuf,
}

fn read(path: &Path) -> Result<Vec<u8>, StagingError> {
    std::fs::read(path).map_err(|source| StagingError::Read {
        path: path.display().to_string(),
        source,
    })
}

fn inside(root: &Path, relative: &str) -> Result<PathBuf, StagingError> {
    let path = Path::new(relative);
    let clean = path
        .components()
        .all(|part| matches!(part, Component::Normal(_)));
    if !clean || relative.is_empty() {
        return Err(StagingError::Escapes {
            path: relative.to_owned(),
        });
    }
    Ok(root.join(path))
}

fn pinned(root: &Path, file: &FileRef) -> Result<Vec<u8>, StagingError> {
    let bytes = read(&inside(root, &file.path)?)?;
    let actual = sha256_hex(&bytes);
    if actual != file.sha256 {
        return Err(StagingError::Hash {
            path: file.path.clone(),
            expected: file.sha256.clone(),
            actual,
        });
    }
    Ok(bytes)
}

fn json<T: serde::de::DeserializeOwned>(what: &str, bytes: &[u8]) -> Result<T, StagingError> {
    serde_json::from_slice(bytes).map_err(|source| StagingError::Json {
        what: what.to_owned(),
        source,
    })
}

/// An id a load and a converter share: both draw from a rail, and limits and
/// results name what draws by its id.
fn shared_id(setup: &SimSetup) -> Option<&str> {
    let ids = setup.loads.iter().map(|l| l.id.as_str());
    let mut shared = ids.filter(|id| setup.converters.iter().any(|c| c.id == *id));
    shared.next()
}

/// Loads `job_path` and everything it pins, relative to the job's directory.
pub fn stage(job_path: &Path) -> Result<Staged, StagingError> {
    let root = job_path
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let job: SimJob = json("the job", &read(job_path)?)?;
    if job.schema != "prism.sim.job" || job.version != "a0" {
        return Err(StagingError::Schema {
            what: "the job".into(),
            schema: "job",
        });
    }
    let setup: SimSetup = json("the setup", &pinned(&root, &job.setup)?)?;
    if setup.schema != "prism.sim.setup" || setup.version != "a0" {
        return Err(StagingError::Schema {
            what: "the setup".into(),
            schema: "setup",
        });
    }
    if setup.analysis(&job.analysis_id).is_none() {
        return Err(StagingError::NoAnalysis(job.analysis_id.clone()));
    }
    if let Some(id) = shared_id(&setup) {
        return Err(StagingError::SharedId(id.to_owned()));
    }
    let bundle_bytes = pinned(&root, &job.bundle)?;
    Ok(Staged {
        job,
        setup,
        bundle_bytes,
        root,
    })
}

#[cfg(test)]
mod tests {
    use super::inside;
    use std::path::Path;

    #[test]
    fn paths_stay_inside_the_workspace() {
        let root = Path::new("/w");
        assert!(inside(root, "input/board.prism").is_ok());
        for bad in ["../x", "/etc/passwd", "a/../../b", ""] {
            assert!(inside(root, bad).is_err(), "{bad}");
        }
    }
}
