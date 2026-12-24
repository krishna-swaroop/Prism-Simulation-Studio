//! Shared helpers: oracle fixture reader and element builders.

#![allow(dead_code, reason = "each test binary uses a subset")]
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test helpers fail the test on bad fixtures"
)]

use std::path::PathBuf;

use peec_loop::{Axis, Bar, Barrel, Element};

/// Rows of `fixtures/oracles/peec-loop/<name>.csv` (header skipped).
pub fn fixture(name: &str) -> Vec<Vec<f64>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/oracles/peec-loop")
        .join(format!("{name}.csv"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .skip(1)
        .map(|l| l.split(',').map(|v| v.parse().unwrap()).collect())
        .collect()
}

/// Relative difference `|a/b - 1|`.
pub fn rel(a: f64, b: f64) -> f64 {
    (a / b - 1.0).abs()
}

/// Box from `[x0, x1, y0, y1, z0, z1]` with current along `x`, rotated so the
/// current runs along `axis` (cyclic permutation of the coordinates).
pub fn bar_on(v: &[f64], axis: Axis) -> Element {
    let (lo, hi) = ([v[0], v[2], v[4]], [v[1], v[3], v[5]]);
    let k = axis.index();
    let mut min = [0.0; 3];
    let mut max = [0.0; 3];
    for i in 0..3 {
        min[(i + k) % 3] = lo[i];
        max[(i + k) % 3] = hi[i];
    }
    Bar::new(min, max, axis).unwrap().into()
}

/// Bar from corners, current along `axis`.
pub fn bar(min: [f64; 3], max: [f64; 3], axis: Axis) -> Element {
    Bar::new(min, max, axis).unwrap().into()
}

/// Barrel (or vertical filament when the outer radius is zero) from
/// `[cx, cy, z0, z1, ri, ro]`.
pub fn cylinder(v: &[f64]) -> Element {
    if v[5] == 0.0 {
        Bar::filament([v[0], v[1], v[2]], v[3] - v[2], Axis::Z)
            .unwrap()
            .into()
    } else {
        Barrel::new([v[0], v[1]], [v[2], v[3]], v[4], v[5])
            .unwrap()
            .into()
    }
}

/// Barrel from centre, span and radii.
pub fn barrel(c: [f64; 2], z: [f64; 2], ri: f64, ro: f64) -> Element {
    Barrel::new(c, z, ri, ro).unwrap().into()
}

pub const MM: f64 = 1e-3;
pub const UM: f64 = 1e-6;
