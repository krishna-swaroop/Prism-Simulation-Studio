//! Runs the `dc-drop-grid` engine and writes its artifacts.

use crate::output::{self, Failure, Pack};
use crate::progress::Progress;
use crate::staging::Staged;
use dc_grid::engine::{self, Observer};
use dc_grid::error::EngineError;
use dc_grid::{cache, raster, report, vtu};
use prism_geometry::Geometry;
use sim_contracts::{
    Analysis, DcDropRealization, DcDropSummary, GeometryKey, ResultArtifact, ResultWarning,
};
use std::collections::BTreeMap;
use std::path::Path;

impl Observer for Progress {
    fn stage(&mut self, stage: &str) {
        Progress::stage(self, stage);
    }

    fn fraction(&mut self, fraction: f64, message: &str) {
        Progress::fraction(self, fraction, message);
    }
}

pub struct GridOutput {
    pub summary: DcDropSummary,
    pub realization: DcDropRealization,
    pub warnings: Vec<ResultWarning>,
    pub artifacts: Vec<ResultArtifact>,
}

/// Solves once on a stored mesh when the job keeps meshes and an earlier
/// run's matches; otherwise meshes the board and stores the mesh.
fn solve<'g>(
    staged: &Staged,
    analysis: &Analysis,
    geometry: &dyn Fn() -> Result<Geometry<'g>, Failure>,
    progress: &mut Progress,
) -> Result<engine::Run, Failure> {
    let fail = |error: EngineError| Failure::new(error.code(), error);
    let store = match staged.job.mesh_cache_dir.as_deref() {
        Some(dir) => Some((
            staged.root.join(dir),
            cache::key(&staged.job.bundle.sha256, &staged.setup, &analysis.id)
                .map_err(|error| Failure::new("setup-unreadable", error))?,
        )),
        None => None,
    };
    if let Some(stored) = store.as_ref().and_then(|(dir, key)| cache::load(dir, key)) {
        progress.log(
            "info",
            "reusing the mesh of an earlier run with the same board, rails, terminals and settings"
                .into(),
        );
        return engine::rerun(&staged.setup, analysis, stored, progress).map_err(fail);
    }
    let run = engine::run(&staged.setup, analysis, &geometry()?, progress).map_err(fail)?;
    if let Some((dir, key)) = &store
        && let Err(error) = cache::store(dir, key, &run)
    {
        progress.log("warning", format!("mesh-not-stored: {error}"));
    }
    Ok(run)
}

pub fn run<'g>(
    staged: &Staged,
    analysis: &Analysis,
    geometry: &dyn Fn() -> Result<Geometry<'g>, Failure>,
    key: &GeometryKey,
    export_vtu: bool,
    progress: &mut Progress,
) -> Result<GridOutput, Failure> {
    let (root, setup) = (staged.root.as_path(), &staged.setup);
    let run = solve(staged, analysis, geometry, progress)?;
    progress.stage("write-results");
    for warning in &run.warnings {
        progress.log("warning", format!("{}: {}", warning.code, warning.message));
    }
    let field = |name| run.resolved.fields.iter().any(|f| f == name);
    let joule = report::wants_joule(&run).then(|| report::joule_density(&run));
    let mut arrays = vec![vtu::CellArray {
        name: "voltage_v",
        values: &run.fields.voltage_v,
    }];
    if field("current-density") {
        arrays.push(vtu::CellArray {
            name: "current_density_a_per_m2",
            values: &run.fields.current_density_a_per_m2,
        });
    }
    if field("power-density") {
        arrays.push(vtu::CellArray {
            name: "power_density_w_per_m3",
            values: &run.fields.power_density_w_per_m3,
        });
    }
    if let Some(values) = &joule {
        arrays.push(vtu::CellArray {
            name: "joule_loss_w_per_m2",
            values,
        });
    }
    let mut artifacts = field_packs(root, key, &run, &arrays)?;
    if !run.solution.barrels.is_empty() {
        if run.resolved.via_currents {
            artifacts.extend(via_packs(root, key, &run)?);
        } else if joule.is_some() {
            let mut power = Pack::new(key.clone(), ("via_power_w", "W"));
            power.items(&report::via_power(&run), None);
            artifacts.push(power.write(root)?);
        }
    }
    // For inspection in ParaView only (sim-adr-0018): no host reads it, and on
    // a large board it is most of a run's output (163 MB on a 12-layer board).
    if export_vtu {
        let text = vtu::write(&run.model, &run.mesh, &arrays);
        artifacts.push(output::write_text(
            root,
            "out/dc-grid.vtu",
            &text,
            "application/vnd.vtk.vtu+xml",
            "vtk-unstructured-grid",
        )?);
    }
    let mut summary = report::summary(&run, setup);
    let mut warnings = Vec::new();
    let mut warn = |code: &str, message| {
        warnings.push(ResultWarning {
            code: code.into(),
            message,
            refs: None,
        });
    };
    // the solved drop stands without its checks: say what stopped them
    match crate::dc_checks::checks(&run, setup) {
        Ok((checks, left_out)) => {
            summary.checks = Some(checks);
            left_out
                .into_iter()
                .for_each(|why| warn("drop-not-divided", why));
        }
        Err(message) => warn("checks-failed", message),
    }
    let realization = report::realization(&run);
    warnings.extend(run.warnings);
    Ok(GridOutput {
        summary,
        realization,
        warnings,
        artifacts,
    })
}

/// Per-operation values a field's pack carries besides its rasters: what no
/// slice raster covers (the via barrels) and each copper operation's mean.
fn field_items(run: &engine::Run, name: &str) -> Option<BTreeMap<u32, f64>> {
    let barrels = run.resolved.via_currents && !run.solution.barrels.is_empty();
    match name {
        "voltage_v" => {
            // Copper operations from their fragments; plated holes from their contacts.
            let mut voltages = report::per_operation(run, &run.fields.voltage_v);
            voltages.extend(report::via_voltages(run));
            Some(voltages)
        }
        "current_density_a_per_m2" if barrels => Some(report::via_densities(run).0),
        "power_density_w_per_m3" if barrels => Some(report::via_densities(run).1),
        // Each copper operation's mean areal loss; the barrels' loss is
        // its own pack (via_power_w).
        "joule_loss_w_per_m2" => Some(report::per_operation(run, &report::joule_density(run))),
        _ => None,
    }
}

/// The stack's conductor slices, and per via the pair of them its busiest
/// barrel segment joins, as indices.
type Spans = (Vec<String>, BTreeMap<u32, [u8; 2]>);

/// Per via, the slice pair of its busiest barrel segment.
fn busiest_spans(run: &engine::Run) -> Result<Spans, Failure> {
    let slices: Vec<String> = run.model.conductors.iter().map(|c| c.key.clone()).collect();
    let index = |key: &str| {
        slices
            .iter()
            .position(|s| s == key)
            .and_then(|i| u8::try_from(i).ok())
            .ok_or_else(|| Failure::new("write-failed", format!("slice {key} is not indexable")))
    };
    let mut best: BTreeMap<u32, (f64, [u8; 2])> = BTreeMap::new();
    for segment in &run.solution.barrels {
        let current = run.solution.segment_current_a(segment).abs();
        let pair = [
            index(&segment.upper_slice_key)?,
            index(&segment.lower_slice_key)?,
        ];
        let entry = best.entry(segment.hole).or_insert((-1.0, pair));
        if current > entry.0 {
            *entry = (current, pair);
        }
    }
    Ok((slices, best.into_iter().map(|(h, (_, p))| (h, p)).collect()))
}

/// Per-via current (with each via's busiest span) and heat: values with no
/// field, one per plated hole.
fn via_packs(
    root: &Path,
    key: &GeometryKey,
    run: &engine::Run,
) -> Result<Vec<ResultArtifact>, Failure> {
    let currents = report::via_currents(run);
    let (slices, spans) = busiest_spans(run)?;
    let pairs: Vec<[u8; 2]> = currents
        .keys()
        .map(|hole| spans.get(hole).copied().unwrap_or([0, 0]))
        .collect();
    let mut current = Pack::new(key.clone(), ("via_current_a", "A"));
    current.items(&currents, Some((&slices, &pairs)));
    let mut power = Pack::new(key.clone(), ("via_power_w", "W"));
    power.items(&report::via_power(run), None);
    Ok(vec![current.write(root)?, power.write(root)?])
}

/// One pack per written field: a raster per net and slice on the display
/// level of the grid (sim-adr-0018), plus its per-operation values.
fn field_packs(
    root: &Path,
    key: &GeometryKey,
    run: &engine::Run,
    arrays: &[vtu::CellArray<'_>],
) -> Result<Vec<ResultArtifact>, Failure> {
    let level = raster::display_level(&run.mesh);
    let lattice = run.mesh.grid.at(level);
    let frame = output::GridFrame {
        origin_x_m: lattice.origin_x_m,
        origin_y_m: lattice.origin_y_m,
        dx_m: lattice.dx_m,
        dy_m: lattice.dy_m,
    };
    let mut fields: Vec<(&str, &str, std::borrow::Cow<'_, [f64]>)> = Vec::new();
    for (name, unit) in [
        ("voltage_v", "V"),
        ("current_density_a_per_m2", "A/m^2"),
        ("power_density_w_per_m3", "W/m^3"),
        ("joule_loss_w_per_m2", "W/m^2"),
    ] {
        if let Some(array) = arrays.iter().find(|a| a.name == name) {
            fields.push((name, unit, array.values.into()));
        }
    }
    // The current density's components, for arrows on the copper.
    if arrays.iter().any(|a| a.name == "current_density_a_per_m2") {
        let vector = &run.fields.current_density_xy_a_per_m2;
        for (axis, name) in [
            (0, "current_density_x_a_per_m2"),
            (1, "current_density_y_a_per_m2"),
        ] {
            fields.push((
                name,
                "A/m^2",
                vector.iter().map(|j| j[axis]).collect::<Vec<_>>().into(),
            ));
        }
    }
    // Each net its own rasters: rails and their return differ by volts, so
    // each gets its own colour range, and no cell mixes two nets' values.
    let mut nets: Vec<&str> = Vec::new();
    for plane in &run.model.planes {
        if !nets.contains(&plane.net_key.as_str()) {
            nets.push(&plane.net_key);
        }
    }
    let mut artifacts = Vec::new();
    for (name, unit, values) in &fields {
        let mut pack = Pack::new(key.clone(), (name, unit));
        // Each coarse cell is drawn with its field's slope, limited to its
        // neighbours' range, not flat: the adaptive mesh leaves large cells
        // where the field varies little, which a flat fill shows as blocks.
        let gradients = dc_grid::post::gradients(&run.mesh, values);
        let slope = raster::Slope::new(&run.mesh, values, &gradients);
        for net in &nets {
            let rasters = raster::rasters(
                (&run.model, Some(net)),
                &run.mesh,
                values,
                level,
                Some(&slope),
            );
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
            pack.net(&frame, Some(net), &outs)?;
        }
        if let Some(items) = field_items(run, name) {
            pack.items(&items, None);
        }
        artifacts.push(pack.write(root)?);
    }
    Ok(artifacts)
}
