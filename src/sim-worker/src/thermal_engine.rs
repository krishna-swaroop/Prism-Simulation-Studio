//! Runs the `board-thermal` engine and writes its artifacts: the
//! temperature as a quantity pack (`out/temperature_c.qpack`), one mesh pack
//! per conductor slice (`out/thermal/`), and the hot spots. An analysis with
//! phases also gives the reported temperatures over time as series, and the
//! board at the phases' ends and at its hottest as a pack with a time axis
//! (`out/temperature_over_time_c.qpack`).

use crate::Produced;
use crate::output::{self, Failure, Pack, write_bytes};
use crate::progress::Progress;
use crate::staging::Staged;
use board_thermal::ThermalError;
use board_thermal::engine::{self, Run};
use board_thermal::fields;
use board_thermal::record::{Field, Record, Row};
use prism_geometry::Geometry;
use serde_json::json;
use sim_contracts::{
    Analysis, AnalysisRealization, AnalysisSummary, Axis, GeometryKey, Quantity, RealSeriesValues,
    ResultArtifact, ResultField, SeriesField, SeriesValues,
};
use std::path::Path;

pub use board_thermal::engine::ENGINE_ID;

/// The most points of a series over time.
const MOST_POINTS: usize = 2_000;
/// The most boards in the pack over time: the hottest one, and the ends of
/// the last phases.
const MOST_BOARDS: usize = 8;

/// Runs a `thermal` analysis of the staged job.
///
/// # Errors
/// A [`Failure`] with the engine's stable code.
pub fn run(
    staged: &Staged,
    analysis: &Analysis,
    geometry: &Geometry<'_>,
    key: GeometryKey,
    progress: &mut Progress,
) -> Result<Produced, Failure> {
    let run = engine::run(&staged.setup, analysis, geometry, progress).map_err(failure)?;
    progress.stage("write-results");
    for warning in &run.warnings {
        progress.log("warning", format!("{}: {}", warning.code, warning.message));
    }
    let hot_spots = fields::hot_spots(
        &run.model,
        &run.temperature_c,
        (run.summary.ambient_c, &key.board_id),
    );
    let mut artifacts = mesh_packs(&staged.root, &key, &run)?;
    let mut fields = vec![hot_spots];
    if let Some(record) = &run.over_time {
        artifacts.push(pack_over_time(&staged.root, key.clone(), (&run, record))?);
        fields.extend(series(record));
    }
    artifacts.insert(0, field_pack(&staged.root, key, &run)?);
    Ok(Produced {
        summary: AnalysisSummary::Thermal(Box::new(run.summary)),
        realization: Some(AnalysisRealization::Thermal(Box::new(run.realization))),
        warnings: run.warnings,
        artifacts,
        fields,
    })
}

fn failure(error: ThermalError) -> Failure {
    Failure::new(error.code(), error)
}

/// Adds the temperature of every conductor slice as rasters over the whole
/// board (no net: laminate has a temperature too), and each plated hole's, one
/// plane for each of `boards`.
fn add_boards(pack: &mut Pack, run: &Run, boards: &[&[f64]]) -> Result<(), Failure> {
    let model = &run.model;
    let level = fields::display_level(&model.mesh);
    let lattice = model.mesh.grid.at(level);
    let frame = output::GridFrame {
        origin_x_m: lattice.origin_x_m,
        origin_y_m: lattice.origin_y_m,
        dx_m: lattice.dx_m,
        dy_m: lattice.dy_m,
    };
    let mut rasters = Vec::new();
    for board in boards {
        let planes = fields::rasters(model, board, level);
        if rasters.is_empty() {
            rasters = planes;
        } else {
            let more = rasters.iter_mut().zip(planes);
            more.for_each(|(r, p)| r.values.extend(p.values));
        }
    }
    let outs: Vec<output::RasterOut<'_>> = rasters
        .iter()
        .map(|r| output::RasterOut {
            slice_key: &r.slice_key,
            ix0: r.ix0,
            iy0: r.iy0,
            nx: r.nx,
            ny: r.ny,
            values: &r.values,
        })
        .collect();
    pack.net(&frame, None, &outs)?;
    let holes: Vec<_> = boards.iter().map(|t| fields::barrels(model, t)).collect();
    let indices: Vec<u32> = holes[0].keys().copied().collect();
    if !indices.is_empty() {
        let planes = holes.iter().map(|h| h.values().copied().collect());
        pack.items_planes(&indices, &planes.collect::<Vec<Vec<f64>>>(), None);
    }
    Ok(())
}

fn field_pack(root: &Path, key: GeometryKey, run: &Run) -> Result<ResultArtifact, Failure> {
    let mut pack = Pack::new(key, (fields::QUANTITY, fields::UNIT));
    add_boards(&mut pack, run, &[&run.temperature_c])?;
    pack.write(root)
}

/// The board at the last phases' ends and at its hottest, in order of time.
fn pack_over_time(
    root: &Path,
    key: GeometryKey,
    (run, record): (&Run, &Record),
) -> Result<ResultArtifact, Failure> {
    let hottest = record.hottest.iter();
    let hottest = hottest.filter(|h| record.ends.iter().all(|e| e.t_s != h.t_s));
    let first = record.ends.len().saturating_sub(MOST_BOARDS - 1);
    let mut boards: Vec<&Field> = hottest.chain(&record.ends[first..]).collect();
    boards.sort_by(|a, b| a.t_s.total_cmp(&b.t_s));
    let mut pack = Pack::new(key, ("temperature_over_time_c", fields::UNIT));
    pack.axis(Axis {
        name: "time".into(),
        unit: "s".into(),
        values: boards.iter().map(|b| b.t_s).collect(),
    });
    let planes: Vec<&[f64]> = boards.iter().map(|b| b.temperature_c.as_slice()).collect();
    add_boards(&mut pack, run, &planes)?;
    pack.write(root)
}

/// The steps a series shows: all, or evenly fewer with every phase's end and
/// the board's peak.
fn shown(record: &Record) -> Vec<&Row> {
    let every = record.rows.len().div_ceil(MOST_POINTS).max(1);
    let top = record.board().0.t_s;
    let rows = record.rows.iter().enumerate();
    rows.filter(|(i, r)| i % every == 0 || r.ends_phase || r.t_s == top)
        .map(|(_, r)| r)
        .collect()
}

/// The reported temperatures over time: the board's highest, and of each part
/// the board under it, its case and its junction.
fn series(record: &Record) -> Vec<ResultField> {
    let rows = shown(record);
    let field = |id: String, refs: Vec<String>, values: Vec<f64>| {
        ResultField::Series(SeriesField {
            id,
            quantity: Quantity {
                name: fields::QUANTITY.into(),
                unit: fields::UNIT.into(),
            },
            axes: vec![Axis {
                name: "time".into(),
                unit: "s".into(),
                values: rows.iter().map(|r| r.t_s).collect(),
            }],
            refs: Some(refs),
            values: SeriesValues::Real(RealSeriesValues { values }),
        })
    };
    let highest = rows.iter().map(|r| r.board_c).collect();
    let mut out = vec![field(
        "over-time.board".into(),
        vec!["board".into()],
        highest,
    )];
    for (index, part) in record.parts.iter().enumerate() {
        let of = |r: &&Row| r.parts[index];
        let board: Option<Vec<f64>> = Some(rows.iter().map(|r| of(r).board).collect());
        let case = rows.iter().map(|r| of(r).case).collect();
        let junction = rows.iter().map(|r| of(r).junction).collect();
        for (what, values) in [("board", board), ("case", case), ("junction", junction)] {
            let id = format!("over-time.{index}.{what}");
            let refs = vec![part.reference.clone(), what.into()];
            out.extend(values.map(|v| field(id, refs, v)));
        }
    }
    out
}

/// One mesh pack per conductor slice: the solved cells with their
/// temperature.
fn mesh_packs(root: &Path, key: &GeometryKey, run: &Run) -> Result<Vec<ResultArtifact>, Failure> {
    let meta = json!({
        "bundle_sha256": key.bundle_sha256,
        "producer": {"engine": ENGINE_ID, "revision": env!("CARGO_PKG_VERSION")},
    });
    let packs = fields::mesh_packs(&run.model, &run.temperature_c, &meta).map_err(failure)?;
    packs
        .iter()
        .map(|(slice, bytes)| {
            let path = format!("out/thermal/{}.meshpack", slice.replace('.', "-"));
            let mut a = write_bytes(root, &path, bytes, "application/octet-stream")?;
            a.kind = "mesh-pack".into();
            a.quantity = Some(fields::QUANTITY.into());
            Ok(a)
        })
        .collect()
}
