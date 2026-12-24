//! `dc-drop-synthetic`: a stand-in DC engine with no physics.
//!
//! It exists so the whole Simulation Studio loop (setup, job, worker,
//! result, overlay) can be built and tested before the real solver. For each
//! solved rail it gives every copper operation on the rail's net a voltage
//! that falls from the rail voltage at the source pads towards the load pads,
//! in proportion to the load current. The numbers are illustrative only and
//! its engine id says so.

use prism_geometry::Geometry;
use prism_geometry::model::{MaterialAction, MaterialOperation, NmBounds};
use sim_contracts::{
    Analysis, DcDropSummary, LoadResult, ProbeResult, SimSetup, SourceResult, split_pin_ref,
    split_ref,
};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

pub const ENGINE_ID: &str = "dc-drop-synthetic";
/// Largest synthetic drop, as a fraction of the rail voltage.
const MAX_DROP_FRACTION: f64 = 0.05;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("rail {0:?} is not defined in the setup")]
    UnknownRail(String),
    #[error("net {0:?} is not in the bundle")]
    UnknownNet(String),
    #[error("rail {rail:?}: {what} pads are not on the rail's copper")]
    NoPads { rail: String, what: &'static str },
    #[error("cannot read the materialization: {0}")]
    Geometry(String),
}

impl EngineError {
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::UnknownRail(_) => "unknown-rail",
            Self::UnknownNet(_) => "unknown-net",
            Self::NoPads { .. } => "terminal-not-on-copper",
            Self::Geometry(_) => "geometry-unreadable",
        }
    }
}

type Point = (f64, f64);

/// Voltages keyed by operation index, and the summary.
pub struct Solution {
    pub voltages: BTreeMap<u32, f64>,
    pub summary: DcDropSummary,
}

fn centre(bounds: &NmBounds) -> Point {
    let x = (bounds.min_x_nm.0 as f64 + bounds.max_x_nm.0 as f64) / 2.0;
    let y = (bounds.min_y_nm.0 as f64 + bounds.max_y_nm.0 as f64) / 2.0;
    (x, y)
}

fn on_net(operation: &MaterialOperation, net_key: &str) -> Option<(u32, Point)> {
    match operation {
        MaterialOperation::SurfaceOperation(surface) => (surface.action == MaterialAction::Add
            && surface.net_key.as_deref() == Some(net_key))
        .then(|| (surface.index, centre(&surface.bounds))),
        MaterialOperation::HoleOperation(hole) => {
            (hole.net_key.as_deref() == Some(net_key)).then(|| (hole.index, centre(&hole.bounds)))
        }
    }
}

/// Centre of every copper operation (and plated hole) on `net_key`.
fn net_copper(geometry: &Geometry<'_>, net_key: &str) -> Result<BTreeMap<u32, Point>, EngineError> {
    let mut copper = BTreeMap::new();
    let positions: Vec<usize> = geometry
        .chunks_with_net(net_key)
        .map(|(position, _)| position)
        .collect();
    for position in positions {
        let operations = geometry
            .operations_at(position)
            .map_err(|error| EngineError::Geometry(error.to_string()))?;
        copper.extend(
            operations
                .iter()
                .filter_map(|operation| on_net(operation, net_key)),
        );
    }
    Ok(copper)
}

/// Operation indices bound to any of `pins` (`board:REF.PAD`) that lie on the rail's copper.
fn pad_operations(
    geometry: &Geometry<'_>,
    pins: &[String],
    copper: &BTreeMap<u32, Point>,
) -> Vec<u32> {
    let wanted: BTreeSet<(&str, &str)> = pins
        .iter()
        .filter_map(|pin| split_pin_ref(pin))
        .map(|(_, refdes, pad)| (refdes, pad))
        .collect();
    let mut found: Vec<u32> = geometry
        .binding()
        .iter()
        .filter(|entry| copper.contains_key(&entry.operation_index))
        .filter(
            |entry| match (entry.refdes.as_deref(), entry.pad_number.as_deref()) {
                (Some(refdes), Some(pad)) => wanted.contains(&(refdes, pad)),
                _ => false,
            },
        )
        .map(|entry| entry.operation_index)
        .collect();
    found.sort_unstable();
    found.dedup();
    found
}

fn nearest(point: Point, targets: &[Point]) -> f64 {
    targets
        .iter()
        .map(|t| (point.0 - t.0).hypot(point.1 - t.1))
        .fold(f64::INFINITY, f64::min)
}

fn terminal_pins<'s>(setup: &'s SimSetup, terminal: &str) -> &'s [String] {
    setup
        .terminal(terminal)
        .map_or(&[], |t| t.positive.as_slice())
}

struct RailInput<'s> {
    id: &'s str,
    voltage_v: f64,
    net_key: String,
    load_current_a: f64,
}

fn rail_input<'s>(
    setup: &'s SimSetup,
    geometry: &Geometry<'_>,
    rail_id: &'s str,
) -> Result<RailInput<'s>, EngineError> {
    let rail = setup
        .rail(rail_id)
        .ok_or_else(|| EngineError::UnknownRail(rail_id.to_owned()))?;
    let name = split_ref(&rail.net).map_or(rail.net.as_str(), |(_, name)| name);
    let net_key = geometry
        .nets()
        .iter()
        .find(|net| net.name == name)
        .map(|net| net.key.clone())
        .ok_or_else(|| EngineError::UnknownNet(name.to_owned()))?;
    let load_current_a = setup
        .loads
        .iter()
        .filter(|load| load.rail == rail_id)
        .map(|load| load.current_a)
        .sum();
    Ok(RailInput {
        id: rail_id,
        voltage_v: rail.voltage_v,
        net_key,
        load_current_a,
    })
}

fn points(indices: &[u32], copper: &BTreeMap<u32, Point>) -> Vec<Point> {
    indices
        .iter()
        .filter_map(|index| copper.get(index).copied())
        .collect()
}

/// Synthetic voltages for one rail's copper.
fn solve_rail(
    setup: &SimSetup,
    geometry: &Geometry<'_>,
    rail: &RailInput<'_>,
) -> Result<BTreeMap<u32, f64>, EngineError> {
    let copper = net_copper(geometry, &rail.net_key)?;
    let source_pins: Vec<String> = setup
        .sources
        .iter()
        .filter(|s| s.rail == rail.id)
        .flat_map(|s| terminal_pins(setup, &s.terminal).iter().cloned())
        .collect();
    let load_pins: Vec<String> = setup
        .loads
        .iter()
        .filter(|l| l.rail == rail.id)
        .flat_map(|l| terminal_pins(setup, &l.terminal).iter().cloned())
        .collect();
    let sources = points(&pad_operations(geometry, &source_pins, &copper), &copper);
    let loads = points(&pad_operations(geometry, &load_pins, &copper), &copper);
    if sources.is_empty() {
        return Err(EngineError::NoPads {
            rail: rail.id.to_owned(),
            what: "source",
        });
    }
    if loads.is_empty() {
        return Err(EngineError::NoPads {
            rail: rail.id.to_owned(),
            what: "load",
        });
    }
    let drop = rail.voltage_v * (MAX_DROP_FRACTION * rail.load_current_a.min(1.0));
    Ok(copper
        .iter()
        .map(|(&index, &point)| {
            let to_source = nearest(point, &sources);
            let to_load = nearest(point, &loads);
            let share = if to_source + to_load > 0.0 {
                to_source / (to_source + to_load)
            } else {
                0.0
            };
            (index, rail.voltage_v - drop * share)
        })
        .collect())
}

fn voltage_range(
    geometry: &Geometry<'_>,
    pins: &[String],
    voltages: &BTreeMap<u32, f64>,
) -> Option<(f64, f64)> {
    let copper: BTreeMap<u32, Point> = voltages.keys().map(|&index| (index, (0.0, 0.0))).collect();
    let values: Vec<f64> = pad_operations(geometry, pins, &copper)
        .iter()
        .filter_map(|index| voltages.get(index).copied())
        .collect();
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (!values.is_empty()).then_some((min, max))
}

fn summarize(
    setup: &SimSetup,
    geometry: &Geometry<'_>,
    solved: &BTreeSet<&str>,
    voltages: &BTreeMap<u32, f64>,
) -> DcDropSummary {
    let loads = setup
        .loads
        .iter()
        .filter(|load| solved.contains(load.rail.as_str()))
        .filter_map(|load| {
            let (min, max) =
                voltage_range(geometry, terminal_pins(setup, &load.terminal), voltages)?;
            let rail_v = setup.rail(&load.rail).map_or(max, |rail| rail.voltage_v);
            Some(LoadResult {
                load: load.id.clone(),
                rail: Some(load.rail.clone()),
                min_voltage_v: min,
                max_voltage_v: max,
                max_drop_v: rail_v - min,
                supply_drop_v: None,
                return_drop_v: None,
            })
        })
        .collect();
    let sources = setup
        .sources
        .iter()
        .filter(|source| solved.contains(source.rail.as_str()))
        .map(|source| {
            let current_a = setup
                .loads
                .iter()
                .filter(|load| load.rail == source.rail)
                .map(|load| load.current_a)
                .sum::<f64>()
                / setup
                    .sources
                    .iter()
                    .filter(|other| other.rail == source.rail)
                    .count()
                    .max(1) as f64;
            SourceResult {
                source: source.id.clone(),
                current_a,
            }
        })
        .collect();
    let probes = setup
        .probes
        .iter()
        .filter_map(|probe| {
            let (min, max) =
                voltage_range(geometry, terminal_pins(setup, &probe.terminal), voltages)?;
            Some(ProbeResult {
                probe: probe.id.clone(),
                voltage_v: (min + max) / 2.0,
            })
        })
        .collect();
    DcDropSummary {
        checks: None,
        kind: "dc-drop".into(),
        loads,
        sources,
        probes,
        converters: None,
        max_current_density_a_per_m2: None,
        copper_loss_w: None,
        pads: None,
        nets: None,
        ports: None,
        port_resistance: None,
        power_balance: None,
    }
}

/// Runs the analysis over every rail it names.
pub fn run(
    setup: &SimSetup,
    analysis: &Analysis,
    geometry: &Geometry<'_>,
) -> Result<Solution, EngineError> {
    let mut voltages = BTreeMap::new();
    for rail_id in &analysis.rails {
        let rail = rail_input(setup, geometry, rail_id)?;
        voltages.extend(solve_rail(setup, geometry, &rail)?);
    }
    let solved: BTreeSet<&str> = analysis.rails.iter().map(String::as_str).collect();
    let summary = summarize(setup, geometry, &solved, &voltages);
    Ok(Solution { voltages, summary })
}
