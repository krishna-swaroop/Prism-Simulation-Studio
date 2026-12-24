//! The result contract's summary and realization for a [`Run`].

use crate::adapt;
use crate::cutcell;
use crate::engine::{AdaptiveRecord, Run};
use crate::mesh;
use crate::solve;
use sim_contracts::{
    AdaptivePassRealization, AdaptiveRealization, ConductorRealization, ConverterResult,
    DcDropRealization, DcDropSummary, DcPortResistance, DcPortResult, DcPowerBalance,
    GridRealization, LoadResult, MeshRealization, NetResult, PadResult, ProbeResult,
    RegulatorRealization, SimSetup, SolverRealization, SourceResult, ViaClassRealization,
    ViaRealization, split_pin_ref,
};
use std::collections::BTreeMap;

/// A pad's voltage: its node's, or for a distributed contact the mean over
/// its copper weighted by the current each part takes.
fn pad_voltage(run: &Run, key: &str) -> Option<f64> {
    let spread = run.mesh.pad_spread.get(key)?;
    let (mut sum, mut weight) = (0.0, 0.0);
    for &(unknown, share) in spread {
        let v = run.solution.voltages[unknown as usize];
        if v.is_finite() {
            sum += share * v;
            weight += share;
        }
    }
    (weight > 0.0).then(|| sum / weight)
}

fn key_of(pin: &str) -> String {
    split_pin_ref(pin).map_or_else(|| pin.to_owned(), |(_, r, p)| format!("{r}.{p}"))
}

fn terminal_voltages(run: &Run, setup: &SimSetup, terminal: &str) -> Vec<f64> {
    setup
        .terminal(terminal)
        .map(|t| {
            t.positive
                .iter()
                .filter_map(|p| pad_voltage(run, &key_of(p)))
                .collect()
        })
        .unwrap_or_default()
}

/// Mean voltage of `pins` that lie on solved copper; `None` when none do.
fn mean_of(run: &Run, pins: &[String]) -> Option<f64> {
    let values: Vec<f64> = pins
        .iter()
        .filter_map(|p| pad_voltage(run, &key_of(p)))
        .collect();
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

/// The return level of the source holding `rail`: its return pads' mean,
/// or the ideal return (0 V) when it has none.
fn source_return(run: &Run, setup: &SimSetup, rail: &str) -> f64 {
    setup
        .sources
        .iter()
        .find(|s| s.rail == rail && run.supplies.iter().any(|p| p.pads.id == s.id))
        .and_then(|s| setup.terminal(&s.terminal))
        .and_then(|t| mean_of(run, &t.reference))
        .unwrap_or(0.0)
}

/// A load's voltages over its return pads (or its source's return), and
/// its drop split into the supply side and the return side.
fn load_result(run: &Run, setup: &SimSetup, load: &sim_contracts::Load) -> Option<LoadResult> {
    let values = terminal_voltages(run, setup, &load.terminal);
    let rail = setup.rail(&load.rail)?.voltage_v;
    let base = source_return(run, setup, &load.rail);
    let own = setup
        .terminal(&load.terminal)
        .and_then(|t| mean_of(run, &t.reference));
    let low = own.unwrap_or(base);
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let return_drop = own.map(|v| v - base);
    (!values.is_empty()).then(|| LoadResult {
        load: load.id.clone(),
        rail: Some(load.rail.clone()),
        min_voltage_v: min - low,
        max_voltage_v: max - low,
        max_drop_v: rail - (min - low),
        supply_drop_v: Some(rail - (min - base)),
        return_drop_v: return_drop,
    })
}

/// Each converter's operating point, with powers and loss.
fn converters(run: &Run) -> Vec<ConverterResult> {
    run.solution
        .couplings
        .iter()
        .map(|c| {
            let input = c.input_voltage_v * c.input_current_a;
            let output = c.output_voltage_v * c.output_current_a;
            ConverterResult {
                converter: c.id.clone(),
                input_voltage_v: c.input_voltage_v,
                input_current_a: c.input_current_a,
                input_power_w: input,
                output_voltage_v: c.output_voltage_v,
                output_current_a: c.output_current_a,
                output_power_w: output,
                loss_w: input - output,
                iterations: i32::try_from(c.iterations).unwrap_or(i32::MAX),
                converged: c.converged,
            }
        })
        .collect()
}

/// `DcDropSummary` of the run.
#[must_use]
pub fn summary(run: &Run, setup: &SimSetup) -> DcDropSummary {
    let loads = setup
        .loads
        .iter()
        .filter(|l| run.draws.iter().any(|d| d.pads.id == l.id))
        .filter_map(|load| load_result(run, setup, load))
        .collect();
    let converters = converters(run);
    let sources = run
        .supplies
        .iter()
        .zip(&run.solution.supply_current_a)
        .map(|(s, current)| SourceResult {
            source: s.pads.id.clone(),
            current_a: *current,
        })
        .collect();
    let probes = setup
        .probes
        .iter()
        .filter_map(|probe| {
            let values = terminal_voltages(run, setup, &probe.terminal);
            (!values.is_empty()).then(|| ProbeResult {
                probe: probe.id.clone(),
                voltage_v: values.iter().sum::<f64>() / values.len() as f64,
            })
        })
        .collect();
    let mut pads: BTreeMap<String, f64> = BTreeMap::new();
    for terminal in &setup.terminals {
        for pin in &terminal.positive {
            if let Some(v) = pad_voltage(run, &key_of(pin)) {
                pads.insert(pin.clone(), v);
            }
        }
    }
    let max_j = run
        .fields
        .current_density_a_per_m2
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0, f64::max);
    DcDropSummary {
        kind: "dc-drop".into(),
        checks: None,
        loads,
        sources,
        probes,
        converters: (!converters.is_empty()).then_some(converters),
        max_current_density_a_per_m2: Some(max_j),
        copper_loss_w: Some(run.solution.copper_loss_w()),
        pads: Some(
            pads.into_iter()
                .map(|(pad, voltage_v)| PadResult { pad, voltage_v })
                .collect(),
        ),
        nets: Some(nets(run)),
        ports: run.port_outputs.as_ref().map(|o| {
            run.ports
                .iter()
                .zip(&o.voltages_v)
                .map(|(p, v)| DcPortResult {
                    port: p.id.clone(),
                    voltage_v: *v,
                })
                .collect()
        }),
        port_resistance: run.port_outputs.as_ref().map(|o| DcPortResistance {
            ports: run.ports.iter().map(|p| p.id.clone()).collect(),
            r_ohm: o.r_ohm.clone(),
        }),
        power_balance: wants_joule(run).then(|| power_balance(run)),
    }
}

/// Whether the analysis asks for the `joule-loss` output.
#[must_use]
pub fn wants_joule(run: &Run) -> bool {
    run.resolved.fields.iter().any(|f| f == "joule-loss")
}

/// Joule power per fragment, W: apportioned from the solved branches, or
/// the link formula when they did not line up (a warning says so).
#[must_use]
pub fn joule_w(run: &Run) -> &[f64] {
    run.fields
        .branch_joule_w
        .as_deref()
        .unwrap_or(&run.fields.joule_w)
}

/// Areal Joule loss density per fragment, W/m^2.
#[must_use]
pub fn joule_density(run: &Run) -> Vec<f64> {
    crate::post::areal_density(&run.mesh, joule_w(run))
}

/// Terminal power ([`crate::circuit::Solution::terminal_power_w`])
/// against the Joule loss of the copper field and the barrels.
#[must_use]
pub fn power_balance(run: &Run) -> DcPowerBalance {
    let (source_power_w, load_power_w) = run.solution.terminal_power_w();
    DcPowerBalance {
        source_power_w,
        load_power_w,
        joule_loss_w: joule_w(run).iter().sum::<f64>() + via_power(run).values().sum::<f64>(),
    }
}

/// Copper loss and peak current density of each solved net. A branch counts
/// toward the net both its ends are on; every copper and barrel branch is.
fn nets(run: &Run) -> Vec<NetResult> {
    net_results(
        &run.model,
        &run.mesh,
        &run.solution,
        &run.fields.current_density_a_per_m2,
    )
}

/// `nets` from its parts; `density` is per fragment and may be empty.
#[must_use]
pub fn net_results(
    model: &board_model::model::BoardModel,
    mesh: &mesh::Mesh,
    solution: &crate::circuit::Solution,
    density: &[f64],
) -> Vec<NetResult> {
    let net_of_fragment = |i: usize| {
        model.planes[mesh.fragments[i].plane as usize]
            .net_key
            .as_str()
    };
    let mut net_of_unknown: Vec<Option<&str>> = vec![None; mesh.unknowns as usize];
    let mut out: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
    for (i, &unknown) in mesh.unknown_of.iter().enumerate() {
        let net = net_of_fragment(i);
        if let Some(slot) = net_of_unknown.get_mut(unknown as usize) {
            slot.get_or_insert(net);
        }
        let j = density.get(i).copied().unwrap_or(0.0);
        let entry = out.entry(net).or_insert((0.0, 0.0));
        if j.is_finite() {
            entry.1 = entry.1.max(j);
        }
    }
    let v = &solution.voltages;
    for b in &solution.branches {
        let at = |u: u32| net_of_unknown.get(u as usize).copied().flatten();
        let (Some(a), Some(c)) = (at(b.a), at(b.b)) else {
            continue;
        };
        let dv = v[b.a as usize] - v[b.b as usize];
        if a == c && dv.is_finite() {
            out.entry(a).or_insert((0.0, 0.0)).0 += b.conductance_s * dv * dv;
        }
    }
    out.into_iter()
        .map(
            |(net, (copper_loss_w, max_current_density_a_per_m2))| NetResult {
                net: net.to_owned(),
                copper_loss_w,
                max_current_density_a_per_m2,
            },
        )
        .collect()
}

fn mesh_realization(run: &Run) -> MeshRealization {
    let m = &run.mesh;
    MeshRealization {
        accuracy_level: run.resolved.accuracy_level,
        target_count: run.budget.target,
        final_budget: run.budget.final_budget,
        count_metric: "electrical-unknowns".into(),
        measured_count: m.measured_count(),
        full_cells: m.stats.full_cells,
        boundary_fragments: m.stats.boundary_fragments,
        discarded_fragments: m.stats.dropped_by_area + m.stats.dropped_by_extent,
        links: m.links,
        pads: m.pads.values().filter(|u| u.is_some()).count() as u64,
        via_contacts: m.via_contacts.len() as u64,
        unknowns: u64::from(m.unknowns),
        pad_association: run.resolved.pads.as_str().into(),
        geometry_factor: "normal-distance-over-shared-edge".into(),
        area_cutoff_m2: cutcell::AREA_CUTOFF_M2,
        min_extent_m: cutcell::MIN_EXTENT_M,
        min_shared_edge_m: mesh::MIN_SHARED_EDGE_M,
        chord_tolerance_m: run.resolved.chord_tolerance_m,
        adaptive: run.budget.adaptive.as_ref().map(adaptive_realization),
        reused: run.reused_mesh.then_some(true),
    }
}

fn adaptive_realization(record: &AdaptiveRecord) -> AdaptiveRealization {
    AdaptiveRealization {
        start_budget: record.start_budget,
        max_unknowns: record.max_unknowns,
        max_passes: i32::try_from(record.max_passes).unwrap_or(i32::MAX),
        target_error: record.target_error,
        convergence_tolerance: Some(record.convergence_tolerance),
        bulk_fraction: adapt::BULK_FRACTION,
        min_cell_m: adapt::MIN_CELL_M,
        max_jump: Some(i32::from(record.max_jump)),
        merge: Some(record.merge),
        indicator: "recovered-gradient-energy".into(),
        hanging_faces: "weighted-mean-coupling".into(),
        passes: record
            .passes
            .iter()
            .map(|p| AdaptivePassRealization {
                unknowns: p.unknowns,
                max_level: i32::from(p.max_level),
                relative_estimate: p.relative_estimate,
                split_cells: p.split_cells,
                merged_cells: Some(p.merged_cells),
                max_drop_change: p.max_drop_change,
            })
            .collect(),
        stop: record.stop.as_str().into(),
    }
}

fn via_realization(run: &Run) -> ViaRealization {
    let given = run.plating.override_thickness_m.is_some();
    ViaRealization {
        barrels: run.model.barrels.len() as u64,
        segments: run.solution.barrels.len() as u64,
        plating_thickness_m: run
            .plating
            .override_thickness_m
            .unwrap_or(run.plating.default_thickness_m),
        plating_source: if given { "setup" } else { "engine-default" }.into(),
        plating_resistivity_ohm_m: run.plating.resistivity_ohm_m,
        pad_to_barrel: run.resolved.vias.as_str().into(),
        classes: (!run.vias.classes.is_empty()).then(|| {
            run.vias
                .classes
                .iter()
                .map(|c| ViaClassRealization {
                    id: c.id.clone(),
                    barrels: c.barrels,
                    plating_thickness_m: c.plating_m,
                    plating_source: c.plating_source.clone(),
                    plating_resistivity_ohm_m: c.plating_resistivity_ohm_m,
                    fill: c.fill.as_str().into(),
                    fill_resistivity_ohm_m: c.fill_resistivity_ohm_m,
                })
                .collect()
        }),
        unclassified_barrels: (!run.vias.classes.is_empty()).then_some(run.vias.unclassified),
        backdrilled_segments: Some(run.notes.backdrilled_segments),
    }
}

fn grid_realization(run: &Run) -> GridRealization {
    let m = &run.mesh;
    let mut slices: Vec<String> = Vec::new();
    for plane in &run.model.planes {
        if !slices.contains(&plane.slice_key) {
            slices.push(plane.slice_key.clone());
        }
    }
    GridRealization {
        group: "all-selected-planes".into(),
        slice_keys: slices,
        plane_count: run.model.planes.len() as u64,
        bbox_area_m2: m.bbox_area_m2,
        budget: m.budget,
        pitch_target_m: m.pitch.target_m,
        pitch_min_m: m.pitch.min_m,
        pitch_m: m.pitch.pitch_m,
        pitch_rule: m.pitch.rule.as_str().into(),
        dx_m: m.grid.dx_m,
        dy_m: m.grid.dy_m,
        nx: m.grid.nx,
        ny: m.grid.ny,
        origin_x_m: m.grid.origin_x_m,
        origin_y_m: m.grid.origin_y_m,
    }
}

/// `DcDropRealization` of the run.
#[must_use]
pub fn realization(run: &Run) -> DcDropRealization {
    let s = &run.solution;
    let backend = solve::backend(&run.resolved.backend).ok();
    DcDropRealization {
        kind: "dc-drop".into(),
        settings: run.resolved.settings.clone(),
        defaults: run.resolved.defaults.0.clone(),
        grids: vec![grid_realization(run)],
        mesh: mesh_realization(run),
        conductors: run
            .conductors
            .iter()
            .map(|c| ConductorRealization {
                slice_key: c.slice_key.clone(),
                thickness_m: c.thickness_m,
                thickness_source: c.thickness_origin.as_str().into(),
                base_resistivity_ohm_m: c.base_resistivity_ohm_m,
                resistivity_source: c.resistivity_origin.as_str().into(),
                reference_temperature_c: c.reference_temperature_c,
                temperature_coefficient_per_k: c.temperature_coefficient_per_k,
                board_temperature_c: c.board_temperature_c,
                temperature_factor: c.temperature_factor,
                effective_resistivity_ohm_m: c.effective_resistivity_ohm_m,
                sheet_resistance_ohm_per_sq: c.sheet_resistance_ohm_per_sq(),
            })
            .collect(),
        vias: (!run.model.barrels.is_empty()).then(|| via_realization(run)),
        solver: SolverRealization {
            method: "direct".into(),
            backend: run.resolved.backend.clone(),
            ordering: backend.map_or_else(|| "unknown".to_owned(), |b| b.ordering().to_owned()),
            formulation: "negative-laplacian-shunt".into(),
            unknowns: s.solved_unknowns as u64,
            nonzeros: s.nonzeros as u64,
            relative_residual: s.relative_residual,
            max_kcl_error_a: s.max_kcl_error_a,
            source_pin_resistance_ohm: run.resolved.source_pin_resistance_ohm,
            dropped_islands: s.dropped_islands as u64,
            solves: s.solves as u64,
        },
        regulators: s
            .regulations
            .iter()
            .map(|r| RegulatorRealization {
                source: run.supplies[r.supply].pads.id.clone(),
                target_v: r.target_v,
                unregulated_v: r.unregulated_v,
                source_gain: r.gain,
            })
            .collect(),
        convergence_study: "not-run".into(),
    }
}

/// Area-weighted mean of a fragment field per materialization operation.
#[must_use]
pub fn per_operation(run: &Run, values: &[f64]) -> BTreeMap<u32, f64> {
    let mut sums: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for (i, fragment) in run.mesh.fragments.iter().enumerate() {
        if let (Some(op), true) = (run.mesh.operation_of[i], values[i].is_finite()) {
            let entry = sums.entry(op).or_insert((0.0, 0.0));
            entry.0 += values[i] * fragment.area_m2;
            entry.1 += fragment.area_m2;
        }
    }
    sums.into_iter()
        .filter(|(_, (_, a))| *a > 0.0)
        .map(|(op, (s, a))| (op, s / a))
        .collect()
}

/// Largest barrel-segment current magnitude per hole operation, A.
#[must_use]
pub fn via_currents(run: &Run) -> BTreeMap<u32, f64> {
    let mut out: BTreeMap<u32, f64> = BTreeMap::new();
    for segment in &run.solution.barrels {
        let current = run.solution.segment_current_a(segment).abs();
        let entry = out.entry(segment.hole).or_insert(0.0);
        *entry = entry.max(current);
    }
    out
}

/// Largest current density and power density in each plated hole's plating
/// over its segments: `J = |I| R / (L rho_p)`, the axial field over the
/// plating's resistivity (a conductive core in parallel carries the rest at
/// the same field), and `p = rho_p J^2`. A/m^2 and W/m^3.
#[must_use]
pub fn via_densities(run: &Run) -> (BTreeMap<u32, f64>, BTreeMap<u32, f64>) {
    let barrels: BTreeMap<u32, &board_model::model::Barrel> =
        run.model.barrels.iter().map(|b| (b.hole, b)).collect();
    let (mut current, mut power) = (BTreeMap::new(), BTreeMap::new());
    for segment in &run.solution.barrels {
        let Some(barrel) = barrels.get(&segment.hole) else {
            continue;
        };
        let rho = crate::circuit::plating_resistivity_ohm_m(barrel, &run.plating);
        let field = run.solution.segment_current_a(segment).abs()
            / segment.branch.conductance_s
            / segment.length_m;
        let j = field / rho;
        let slot = current.entry(segment.hole).or_insert(0.0_f64);
        *slot = slot.max(j);
        let slot = power.entry(segment.hole).or_insert(0.0_f64);
        *slot = slot.max(rho * j * j);
    }
    (current, power)
}

/// Joule heat of each plated hole's barrel, summed over its segments, W.
#[must_use]
pub fn via_power(run: &Run) -> BTreeMap<u32, f64> {
    let mut out: BTreeMap<u32, f64> = BTreeMap::new();
    for segment in &run.solution.barrels {
        *out.entry(segment.hole).or_insert(0.0) += run.solution.segment_power_w(segment);
    }
    out
}

/// Mean voltage of each plated hole's contacts over the slices it joins, V.
#[must_use]
pub fn via_voltages(run: &Run) -> BTreeMap<u32, f64> {
    let mut sums: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for ((hole, _), &unknown) in &run.mesh.via_contacts {
        let v = run.solution.voltages[unknown as usize];
        if v.is_finite() {
            let entry = sums.entry(*hole).or_insert((0.0, 0.0));
            entry.0 += v;
            entry.1 += 1.0;
        }
    }
    sums.into_iter()
        .map(|(hole, (s, n))| (hole, s / n))
        .collect()
}
