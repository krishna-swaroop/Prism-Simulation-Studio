//! Hashes the sources that decide a mesh (this crate, board-model,
//! prism-geometry and the pinned dependencies in the manifests) into
//! `DC_GRID_SOURCE_HASH`.
//! A stored mesh is keyed on it, so any change to the engine invalidates
//! meshes stored by an earlier build instead of reusing them.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

const INPUTS: [&str; 7] = [
    "src",
    "Cargo.toml",
    "../board-model/src",
    "../board-model/Cargo.toml",
    "../prism-geometry/src",
    "../prism-geometry/Cargo.toml",
    "../../Cargo.toml",
];

fn files(path: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if path.is_dir() {
        for entry in std::fs::read_dir(path)? {
            files(&entry?.path(), out)?;
        }
    } else {
        out.push(path.to_path_buf());
    }
    Ok(())
}

fn main() -> std::io::Result<()> {
    let mut paths = Vec::new();
    for input in INPUTS {
        println!("cargo:rerun-if-changed={input}");
        files(Path::new(input), &mut paths)?;
    }
    paths.sort();
    let mut hasher = DefaultHasher::new();
    for path in &paths {
        path.hash(&mut hasher);
        std::fs::read(path)?.hash(&mut hasher);
    }
    println!(
        "cargo:rustc-env=DC_GRID_SOURCE_HASH={:016x}",
        hasher.finish()
    );
    Ok(())
}
