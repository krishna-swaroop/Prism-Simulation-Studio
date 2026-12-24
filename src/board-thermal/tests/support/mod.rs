//! Synthetic boards and fixture reading for the board-thermal tests.
//! Lengths in nanometres unless named `_m`.

#![allow(dead_code, reason = "each test crate uses a different subset")]

use board_model::poly::{self, Rect, Region};
use board_thermal::board::ThermalBoard;
use board_thermal::mesh::ThermalMesh;
use board_thermal::stack::{Row, RowKind};
use std::path::PathBuf;

pub const UM: f64 = 1_000.0;
pub const MM: f64 = 1_000_000.0;

pub fn rect(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Rect {
    Rect {
        min_x,
        min_y,
        max_x,
        max_y,
    }
}

pub fn region_of(rects: &[Rect]) -> Region {
    let raw: Region = rects.iter().map(|r| vec![r.ring()]).collect();
    poly::union(&raw).expect("union")
}

pub fn polygon_region(points: &[[f64; 2]]) -> Region {
    poly::union(&vec![vec![points.to_vec()]]).expect("union")
}

pub fn row(key: &str, kind: RowKind, thickness_m: f64) -> Row {
    Row {
        key: key.into(),
        kind,
        thickness_m,
    }
}

/// A board of one conductor row (35 um) under one dielectric row.
pub fn one_layer(outline: Region, copper: Region) -> ThermalBoard {
    ThermalBoard {
        rows: vec![
            row("copper.top", RowKind::Conductor, 35e-6),
            row("dielectric.1", RowKind::Dielectric, 1.5e-3),
        ],
        outline,
        copper: vec![copper, Vec::new()],
        ..ThermalBoard::default()
    }
}

pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// An oracle fixture: column names, rows of numbers, and the sidecar.
pub struct Fixture {
    pub header: Vec<String>,
    pub values: Vec<Vec<f64>>,
    pub sidecar: serde_json::Value,
}

impl Fixture {
    pub fn read(name: &str) -> Self {
        let dir = repo_root().join("fixtures/oracles/thermal");
        let csv = std::fs::read_to_string(dir.join(format!("{name}.csv"))).expect("csv");
        let mut lines = csv.lines();
        let header = lines
            .next()
            .expect("header")
            .split(',')
            .map(String::from)
            .collect();
        let values = lines
            .map(|l| l.split(',').map(|v| v.parse().expect("number")).collect())
            .collect();
        let sidecar = serde_json::from_str(
            &std::fs::read_to_string(dir.join(format!("{name}.json"))).expect("json"),
        )
        .expect("sidecar");
        Self {
            header,
            values,
            sidecar,
        }
    }

    /// Value of column `name` in row 0.
    pub fn column(&self, name: &str) -> f64 {
        let i = self.header.iter().position(|h| h == name).expect("column");
        self.values[0][i]
    }

    pub fn parameter(&self, name: &str) -> &serde_json::Value {
        &self.sidecar["parameters"][name]["value"]
    }

    pub fn number(&self, name: &str) -> f64 {
        self.parameter(name).as_f64().expect("number")
    }

    /// A list parameter; `null` entries read as `None`.
    pub fn list(&self, name: &str) -> Vec<Option<f64>> {
        self.parameter(name)
            .as_array()
            .expect("list")
            .iter()
            .map(serde_json::Value::as_f64)
            .collect()
    }

    pub fn strings(&self, name: &str) -> Vec<String> {
        self.parameter(name)
            .as_array()
            .expect("list")
            .iter()
            .map(|v| v.as_str().expect("string").to_owned())
            .collect()
    }
}

pub fn close(a: f64, b: f64, relative: f64) -> bool {
    (a - b).abs() <= relative * a.abs().max(b.abs())
}

/// Modified Bessel function K0 (Abramowitz and Stegun 9.8.1, 9.8.5, 9.8.6;
/// absolute error below 1e-7 relative to the leading term).
pub fn bessel_k0(x: f64) -> f64 {
    if x <= 2.0 {
        let t = x / 3.75;
        let t2 = t * t;
        let i0 = 1.0
            + t2 * (3.5156229
                + t2 * (3.0899424
                    + t2 * (1.2067492 + t2 * (0.2659732 + t2 * (0.0360768 + t2 * 0.0045813)))));
        let y = x * x / 4.0;
        -(x / 2.0).ln() * i0
            + (-0.57721566
                + y * (0.42278420
                    + y * (0.23069756
                        + y * (0.03488590 + y * (0.00262698 + y * (0.00010750 + y * 0.0000074))))))
    } else {
        let y = 2.0 / x;
        (-x).exp() / x.sqrt()
            * (1.25331414
                + y * (-0.07832358
                    + y * (0.02189568
                        + y * (-0.01062446
                            + y * (0.00587872 + y * (-0.00251540 + y * 0.00053208))))))
    }
}

/// Copper area of conductor row `row` inside the cells, m^2.
pub fn copper_area(mesh: &ThermalMesh, row: usize) -> f64 {
    mesh.row_coverage(row)
        .map_or(0.0, |c| c.copper_m2.iter().sum())
}
