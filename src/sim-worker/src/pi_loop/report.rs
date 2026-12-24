//! A solved loop in the result contract: its numbers, its path and the
//! current density a viewer draws.

use super::Case;
use super::board::Board;
use crate::output::{Failure, GridFrame, Pack, RasterOut};
use dc_grid::{post, raster};
use peec_loop::hotloop::{Cell, Topology};
use peec_loop::stage::Answer;
use peec_loop::trace;
use sim_contracts::{
    Axis, ConverterLoop, FieldPoint, GeometryKey, LoopCapacitor, LoopImpedance, LoopPart,
    LoopShare, LoopSummary, PointsField, Quantity, RealSeriesValues, ResultArtifact, ResultField,
    SeriesField, SeriesValues,
};
use sim_numerics::Complex64;
use std::path::Path;

impl Case {
    /// The current as the parts divide it at frequency `k`: with their own
    /// impedance when every one has a model, else by the copper alone.
    /// `None` where modelled capacitors pass no current (at DC).
    pub fn divided(&self, k: usize) -> Option<Answer> {
        if self.modelled() {
            if self.f_hz.get(k).is_none_or(|f| *f <= 0.0) {
                return None;
            }
            return self.stage.answer(k, &self.loaded(k)?, &[]);
        }
        self.stage.answer(k, &self.shorts(), &[])
    }

    fn capacitor(&self, board: &Board, i: usize) -> Option<LoopCapacitor> {
        let seat = self.seats.get(i)?;
        let top = self.top();
        let alone = self.through(top, |s| s == i)?;
        let others = |s: usize| s != i && self.seats[s].fitted;
        let share = |k: usize| {
            let part = *self.divided(k)?.capacitors.get(i)?;
            Some(LoopShare {
                f_hz: self.f_hz[k],
                percent: 100.0 * part.norm(),
                phase_deg: part.arg().to_degrees(),
            })
        };
        Some(LoopCapacitor {
            component: board.reference(&seat.part),
            distance_m: seat.distance_m,
            inductance_h: alone.inductance_h,
            resistance_ohm: alone.z.re,
            if_removed_h: self.through(top, others).map(|a| a.inductance_h),
            modelled: seat.z.is_some(),
            shares: (0..self.f_hz.len()).filter_map(share).collect(),
        })
    }

    fn impedance(&self) -> Vec<LoopImpedance> {
        let of = |(k, f): (usize, &f64)| {
            let a = self.stage.answer(k, &self.shorts(), &[])?;
            Some(LoopImpedance {
                f_hz: *f,
                resistance_ohm: a.z.re,
                inductance_h: a.inductance_h,
            })
        };
        self.f_hz.iter().enumerate().filter_map(of).collect()
    }
}

/// The loop's switches with their shares, and its inductors.
fn parts(board: &Board, case: &Case) -> Vec<LoopPart> {
    let answer = case.divided(case.field);
    let d = &case.stage.devices;
    let paired = matches!(case.hot.cell, Cell::Integrated(_));
    let share = |all: Option<&Vec<Complex64>>, k: usize| all?.get(k).map(|s| 100.0 * s.norm());
    let mut out = Vec::new();
    let high = if paired { "switch-pair" } else { "high-side" };
    let sides = [
        (&d.high, high, answer.as_ref().map(|a| &a.high)),
        (&d.low, "low-side", answer.as_ref().map(|a| &a.low)),
    ];
    for (devices, role, shares) in sides {
        for (k, device) in devices.iter().enumerate() {
            out.push(LoopPart {
                component: board.reference(&device.part),
                role: role.into(),
                share_pct: share(shares, k),
            });
        }
    }
    out.extend(case.hot.inductors.iter().map(|l| LoopPart {
        component: board.reference(l),
        role: "inductor".into(),
        share_pct: None,
    }));
    out
}

/// The loop at the highest frequency solved against the tree's limit.
fn verdict(impedance: &[LoopImpedance], limit_h: Option<f64>) -> &'static str {
    match (impedance.last(), limit_h) {
        (Some(z), Some(limit)) if z.inductance_h > limit => "fail",
        (Some(_), Some(_)) => "pass",
        _ => "unjudged",
    }
}

pub fn converter(board: &Board, case: &Case, paths: Vec<String>) -> ConverterLoop {
    let hot = &case.hot;
    let fitted = (0..case.seats.len()).filter(|&i| case.seats[i].fitted);
    let mut capacitors: Vec<LoopCapacitor> =
        fitted.filter_map(|i| case.capacitor(board, i)).collect();
    capacitors.sort_by(|a, b| a.inductance_h.total_cmp(&b.inductance_h));
    let node = board.model.planes.iter();
    let area: f64 = node
        .filter(|p| p.net_key == hot.switch_net)
        .flat_map(|p| &p.copper)
        .map(board_model::poly::polygon_area)
        .sum();
    let some = |v: Vec<String>| (!v.is_empty()).then_some(v);
    let region = &case.stage.region;
    let impedance = case.impedance();
    ConverterLoop {
        loop_id: case.id.clone(),
        converter: case.ask.id.clone(),
        topology: match hot.topology {
            Topology::Buck => "buck",
            Topology::Boost => "boost",
        }
        .into(),
        hot_net: board.reference(&hot.hot_net),
        switch_net: board.reference(&hot.switch_net),
        return_net: board.reference(&hot.return_net),
        parts: parts(board, case),
        capacitors,
        shares_with_parts: case.modelled(),
        limit_h: case.ask.limit_h,
        verdict: Some(verdict(&impedance, case.ask.limit_h).into()),
        impedance,
        switch_node_area_m2: Some(area.abs() * 1e-18),
        cell_m: region.cell_m,
        branches: u32::try_from(case.stage.net.branches.len()).unwrap_or(u32::MAX),
        left_out_slices: some(region.left_out.clone()),
        left_out_capacitors: some(case.far.iter().map(|c| board.reference(c)).collect()),
        field_paths: some(paths),
        field_f_hz: Some(case.f_hz[case.field]),
    }
}

/// The loop's entry in the common list. Its DC resistance is that of the
/// lowest frequency solved.
pub fn summary(case: &Case) -> Option<LoopSummary> {
    let each = case.impedance();
    let (low, high) = (each.first()?, each.last()?);
    Some(LoopSummary {
        loop_id: case.id.clone(),
        dc_resistance_ohm: low.resistance_ohm,
        low_frequency_inductance_h: low.inductance_h,
        high_frequency_inductance_h: high.inductance_h,
    })
}

fn quantity(name: &str, unit: &str) -> Quantity {
    Quantity {
        name: name.into(),
        unit: unit.into(),
    }
}

/// The loop's inductance and resistance over frequency, its path, and the
/// places in `plan` a via would help.
pub fn fields(case: &Case, plan: &[usize]) -> Vec<ResultField> {
    let each = case.impedance();
    let id = &case.id;
    let series = |name: &str, (what, unit): (&str, &str), of: fn(&LoopImpedance) -> f64| {
        ResultField::Series(SeriesField {
            id: format!("{name}-{id}"),
            quantity: quantity(what, unit),
            axes: vec![Axis {
                name: "frequency".into(),
                unit: "Hz".into(),
                values: each.iter().map(|z| z.f_hz).collect(),
            }],
            refs: Some(vec![id.clone()]),
            values: SeriesValues::Real(RealSeriesValues {
                values: each.iter().map(of).collect(),
            }),
        })
    };
    let points = |name: &str, what: &str, role: &str, points: Vec<FieldPoint>| {
        ResultField::Points(PointsField {
            id: format!("{name}-{id}"),
            quantity: quantity(what, "1"),
            role: role.into(),
            axis: None,
            points,
        })
    };
    let point = |at: [f64; 2], slice: &str| FieldPoint {
        x_m: at[0],
        y_m: at[1],
        slice_key: Some(slice.to_owned()),
        value: None,
        axis_value: None,
        refs: None,
    };
    let mut out = vec![
        series("l", ("inductance_h", "H"), |z| z.inductance_h),
        series("r", ("resistance_ohm", "ohm"), |z| z.resistance_ohm),
    ];
    if let Some(answer) = case.divided(case.field) {
        let currents = case.stage.branch_currents(case.field, &answer);
        let route = trace::path(&case.stage, &answer, &currents);
        let route = route.iter().map(|p| point(p.at, &p.slice_key)).collect();
        out.push(points("path", "loop_path", "path", route));
    }
    if !plan.is_empty() {
        let at = plan.iter().filter_map(|&k| case.sites.get(k));
        let places = at.map(|s| point(s.site.at.map(|v| v / super::NM), &s.site.slices[0]));
        let places = places.collect();
        out.push(points("vias", "via_site", "suggested-site", places));
    }
    out
}

/// The current density at the loop's field frequency as quantity packs,
/// for one ampere of loop current, and their paths.
pub fn packs(
    root: &Path,
    case: &Case,
    key: &GeometryKey,
) -> Result<(Vec<ResultArtifact>, Vec<String>), Failure> {
    let k = case.field;
    let answer = case
        .divided(k)
        .or_else(|| case.stage.answer(k, &case.shorts(), &[]));
    let Some(answer) = answer else {
        return Ok((Vec::new(), Vec::new()));
    };
    let currents = case.stage.branch_currents(k, &answer);
    let density = trace::density(&case.stage, &currents);
    let of = |f: fn(&[Complex64; 2]) -> f64| -> Vec<f64> { density.iter().map(f).collect() };
    let quantities = [
        (
            "current_density_a_per_m2",
            of(|j| (j[0].norm_sqr() + j[1].norm_sqr()).sqrt()),
        ),
        ("current_density_x_a_per_m2", of(|j| j[0].re)),
        ("current_density_y_a_per_m2", of(|j| j[1].re)),
    ];
    let dir = format!("out/loop/{}", case.id);
    let mut artifacts = Vec::new();
    for (name, values) in &quantities {
        let pack = pack(case, (name, values), key)?;
        artifacts.push(pack.write_in(root, &dir)?);
    }
    let paths = artifacts.iter().map(|a| a.path.clone()).collect();
    Ok((artifacts, paths))
}

/// One raster per net and slice of `values`, given per mesh fragment.
fn pack(case: &Case, (name, values): (&str, &[f64]), key: &GeometryKey) -> Result<Pack, Failure> {
    let region = &case.stage.region;
    let (mesh, model) = (&region.mesh, &region.model);
    let level = raster::display_level(mesh);
    let lattice = mesh.grid.at(level);
    let frame = GridFrame {
        origin_x_m: lattice.origin_x_m,
        origin_y_m: lattice.origin_y_m,
        dx_m: lattice.dx_m,
        dy_m: lattice.dy_m,
    };
    let mut nets: Vec<&str> = model.planes.iter().map(|p| p.net_key.as_str()).collect();
    nets.sort_unstable();
    nets.dedup();
    let gradients = post::gradients(mesh, values);
    let slope = raster::Slope::new(mesh, values, &gradients);
    let mut pack = Pack::new(key.clone(), (name, "A/m^2"));
    for net in nets {
        let rasters = raster::rasters((model, Some(net)), mesh, values, level, Some(&slope));
        let outs: Vec<RasterOut<'_>> = rasters
            .iter()
            .map(|r| RasterOut {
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
    Ok(pack)
}
