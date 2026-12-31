//! The circuit a setup asks for on the rails an analysis solves: supplies
//! (sources and converter outputs), draws (loads and converter inputs), the
//! converters coupling them, and the return nets their reference pads lie on.

use crate::circuit::{Coupling, Draw, Law, PadSet, Supply};
use crate::error::EngineError;
use crate::regulate::Sense;
use crate::settings::Unsupported;
use prism_geometry::Geometry;
use sim_contracts::{Analysis, SimSetup, split_pin_ref};
use std::collections::{BTreeMap, BTreeSet};

/// Relative voltage margin tolerated on an equal-rail linear converter (such
/// as a pass switch) before refusing it as an impossible step-up.
const LINEAR_STEP_UP_MARGIN: f64 = 0.02;

/// What a setup's rails become.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Circuit {
    pub supplies: Vec<Supply>,
    pub draws: Vec<Draw>,
    pub couplings: Vec<Coupling>,
    /// Each draw's rail setting, V: a draw's drop is this less its voltage.
    pub draw_rail_v: Vec<f64>,
}

/// `REFDES.PAD` of a pin reference.
#[must_use]
pub fn pad_key(pin: &str) -> String {
    split_pin_ref(pin).map_or_else(
        || pin.to_owned(),
        |(_, refdes, pad)| format!("{refdes}.{pad}"),
    )
}

fn terminal_sets(
    setup: &SimSetup,
    id: &str,
    as_id: &str,
) -> Result<(PadSet, Option<PadSet>), EngineError> {
    let terminal = setup
        .terminal(id)
        .ok_or_else(|| EngineError::UnknownRail(id.to_owned()))?;
    let set = |pins: &[String]| PadSet {
        id: as_id.to_owned(),
        pads: pins.iter().map(|p| pad_key(p)).collect(),
    };
    let reference = (!terminal.reference.is_empty()).then(|| set(&terminal.reference));
    Ok((set(&terminal.positive), reference))
}

fn supplies(
    setup: &SimSetup,
    solved: &BTreeSet<&str>,
) -> Result<(Vec<Supply>, Vec<String>), EngineError> {
    let mut out = Vec::new();
    let mut ids = Vec::new();
    for source in setup
        .sources
        .iter()
        .filter(|s| solved.contains(s.rail.as_str()))
    {
        let rail = setup
            .rail(&source.rail)
            .ok_or_else(|| EngineError::UnknownRail(source.rail.clone()))?;
        let (pads, reference) = terminal_sets(setup, &source.terminal, &source.id)?;
        let sense = match source.sense_terminal.as_deref() {
            Some(t) => {
                let (pads, reference) = terminal_sets(setup, t, t)?;
                Some(Sense { pads, reference })
            }
            None => None,
        };
        out.push(Supply {
            pads,
            voltage_v: rail.voltage_v,
            sense,
            reference,
        });
        ids.push(source.id.clone());
    }
    Ok((out, ids))
}

/// Supplies, draws and converters of the solved rails. A converter between
/// two solved rails couples them; one with only one side solved is refused.
pub fn circuit_of(setup: &SimSetup, analysis: &Analysis) -> Result<Circuit, EngineError> {
    let solved: BTreeSet<&str> = analysis.rails.iter().map(String::as_str).collect();
    let (supplies, source_ids) = supplies(setup, &solved)?;
    let mut draws = Vec::new();
    for load in setup
        .loads
        .iter()
        .filter(|l| solved.contains(l.rail.as_str()))
    {
        let (pads, reference) = terminal_sets(setup, &load.terminal, &load.id)?;
        draws.push(Draw {
            pads,
            current_a: load.current_a,
            reference,
        });
    }
    let mut couplings = Vec::new();
    let mut rails_of_draws: Vec<String> = setup
        .loads
        .iter()
        .filter(|l| solved.contains(l.rail.as_str()))
        .map(|l| l.rail.clone())
        .collect();
    for (index, converter) in setup.converters.iter().enumerate() {
        let output_rail = setup
            .sources
            .iter()
            .find(|s| s.id == converter.output_source)
            .map(|s| s.rail.as_str());
        let input = solved.contains(converter.input_rail.as_str());
        let output = output_rail.is_some_and(|r| solved.contains(r));
        if !input && !output {
            continue;
        }
        if input != output {
            return Err(Unsupported {
                path: "/converters".into(),
                reason: format!("converter {} couples a solved rail to one the analysis does not solve; solve both", converter.id),
            }
            .into());
        }
        let supply = source_ids
            .iter()
            .position(|id| *id == converter.output_source)
            .ok_or_else(|| EngineError::UnknownRail(converter.output_source.clone()))?;
        let law = law_of(setup, converter, index)?;
        check_linear_voltage(setup, converter, &law, output_rail, index)?;
        let (pads, reference) = terminal_sets(setup, &converter.input_terminal, &converter.id)?;
        couplings.push(Coupling {
            id: converter.id.clone(),
            draw: draws.len(),
            supply,
            law,
        });
        draws.push(Draw {
            pads,
            current_a: 0.0,
            reference,
        });
        rails_of_draws.push(converter.input_rail.clone());
    }
    check_converter_cycles(setup, &couplings, &source_ids, &rails_of_draws)?;
    first_guess(
        setup,
        &supplies,
        &source_ids,
        &couplings,
        (&mut draws, &rails_of_draws),
    );
    let draw_rail_v = rails_of_draws
        .iter()
        .map(|rail| setup.rail(rail).map_or(f64::NAN, |r| r.voltage_v))
        .collect();
    Ok(Circuit {
        supplies,
        draws,
        couplings,
        draw_rail_v,
    })
}

/// How `converter` passes its current on.
fn law_of(
    setup: &SimSetup,
    converter: &sim_contracts::Converter,
    index: usize,
) -> Result<Law, EngineError> {
    if let Some(link) = setup.link(converter) {
        let ohm = link.resistance_ohm;
        return Ok(Law::Link { ohm });
    }
    match converter.kind.as_deref().unwrap_or("switching") {
        "switching" => {
            let efficiency = converter.efficiency.clone().ok_or_else(|| Unsupported {
                path: format!("/converters/{index}/efficiency"),
                reason: format!("switching converter {} needs its efficiency", converter.id),
            })?;
            Ok(Law::Switching { efficiency })
        }
        "linear" => Ok(Law::Linear {
            quiescent_a: converter.quiescent_current_a.unwrap_or(0.0),
        }),
        other => Err(Unsupported {
            path: format!("/converters/{index}/kind"),
            reason: format!("unknown converter kind {other}"),
        }
        .into()),
    }
}

/// Refuses a linear converter whose nominal output exceeds its input (above a
/// small margin for equal-rail switches) or reverses polarity.
fn check_linear_voltage(
    setup: &SimSetup,
    converter: &sim_contracts::Converter,
    law: &Law,
    output_rail: Option<&str>,
    index: usize,
) -> Result<(), EngineError> {
    if !matches!(law, Law::Linear { .. }) {
        return Ok(());
    }
    let Some(v_in) = setup.rail(&converter.input_rail).map(|r| r.voltage_v) else {
        return Ok(());
    };
    let Some(v_out) = output_rail.and_then(|id| setup.rail(id).map(|r| r.voltage_v)) else {
        return Ok(());
    };
    let opposite = v_in * v_out < 0.0;
    let step_up = v_out.abs() > v_in.abs() * (1.0 + LINEAR_STEP_UP_MARGIN);
    if opposite || step_up {
        return Err(Unsupported {
            path: format!("/converters/{index}"),
            reason: format!(
                "linear converter {} cannot step {v_in} V to {v_out} V",
                converter.id
            ),
        }
        .into());
    }
    Ok(())
}

/// Refuses a cycle in the solved rails' converter graph, naming the converter
/// that closes it.
fn check_converter_cycles(
    setup: &SimSetup,
    couplings: &[Coupling],
    source_ids: &[String],
    rails_of_draws: &[String],
) -> Result<(), EngineError> {
    let mut edges: BTreeMap<&str, Vec<(&str, &str)>> = BTreeMap::new();
    for c in couplings {
        let Some(out_rail) = setup
            .sources
            .iter()
            .find(|s| s.id == source_ids[c.supply])
            .map(|s| s.rail.as_str())
        else {
            continue;
        };
        let in_rail = rails_of_draws[c.draw].as_str();
        if in_rail == out_rail {
            return Err(Unsupported {
                path: "/converters".into(),
                reason: format!("converter {} feeds its own input rail {out_rail}", c.id),
            }
            .into());
        }
        edges
            .entry(in_rail)
            .or_default()
            .push((out_rail, c.id.as_str()));
    }
    let mut state: BTreeMap<&str, u8> = BTreeMap::new();
    for &start in edges.keys() {
        if state.get(start).copied().unwrap_or(0) == 0 {
            visit_rail(start, &edges, &mut state)?;
        }
    }
    Ok(())
}

fn visit_rail<'a>(
    rail: &'a str,
    edges: &BTreeMap<&'a str, Vec<(&'a str, &'a str)>>,
    state: &mut BTreeMap<&'a str, u8>,
) -> Result<(), EngineError> {
    state.insert(rail, 1);
    for &(next, conv_id) in edges.get(rail).into_iter().flatten() {
        match state.get(next).copied().unwrap_or(0) {
            1 => {
                return Err(Unsupported {
                    path: "/converters".into(),
                    reason: format!(
                        "converter {conv_id} forms a power-tree cycle through rail {next}"
                    ),
                }
                .into());
            }
            0 => visit_rail(next, edges, state)?,
            _ => {}
        }
    }
    state.insert(rail, 2);
    Ok(())
}

/// Converter input currents to start the coupled solve from: each rail's
/// draws at the rail voltages, carried up the tree (a few passes reach the
/// top of any realistic one). The solve then corrects them for the drops.
fn first_guess(
    setup: &SimSetup,
    supplies: &[Supply],
    source_ids: &[String],
    couplings: &[Coupling],
    (draws, rails): (&mut [Draw], &[String]),
) {
    let rail_v = |rail: &str| setup.rail(rail).map_or(1.0, |r| r.voltage_v);
    let rail_of_supply = |supply: usize| {
        setup
            .sources
            .iter()
            .find(|s| s.id == source_ids[supply])
            .map_or("", |s| s.rail.as_str())
    };
    for _ in 0..(couplings.len() + 1) {
        for c in couplings {
            let out_rail = rail_of_supply(c.supply);
            let i_out: f64 = draws
                .iter()
                .zip(rails)
                .filter(|(_, r)| r.as_str() == out_rail)
                .map(|(d, _)| d.current_a)
                .sum();
            let v_in = rail_v(&rails[c.draw]);
            draws[c.draw].current_a =
                c.law
                    .input_current(supplies[c.supply].voltage_v, i_out, v_in);
        }
    }
}

/// Net keys of the circuit's return pads: the copper the returns flow in.
#[must_use]
pub fn return_nets(circuit: &Circuit, geometry: &Geometry<'_>) -> BTreeSet<String> {
    let pads: BTreeSet<&str> = circuit
        .supplies
        .iter()
        .filter_map(|s| s.reference.as_ref())
        .chain(circuit.draws.iter().filter_map(|d| d.reference.as_ref()))
        .flat_map(|set| set.pads.iter().map(String::as_str))
        .collect();
    geometry
        .binding()
        .iter()
        .filter_map(|entry| {
            let (refdes, pad) = (entry.refdes.as_ref()?, entry.pad_number.as_ref()?);
            pads.contains(format!("{refdes}.{pad}").as_str())
                .then(|| entry.net_key.clone())
                .flatten()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base_setup(converters: serde_json::Value) -> (SimSetup, Analysis) {
        let setup: SimSetup = serde_json::from_value(json!({
            "schema": "prism.sim.setup", "version": "a0", "name": "tree",
            "bundle": {"board_id": "main"},
            "rails": [
                {"id": "r3v7", "net": "main:VBAT", "voltage_v": 3.7},
                {"id": "r5v", "net": "main:5V", "voltage_v": 5.0},
                {"id": "r12a", "net": "main:12V_IN", "voltage_v": 12.0},
                {"id": "r12b", "net": "main:12V_SW", "voltage_v": 12.0}
            ],
            "terminals": [
                {"id": "t1", "positive": ["main:U1.1"], "reference": ["main:U1.2"]},
                {"id": "t2", "positive": ["main:U1.3"], "reference": ["main:U1.2"]}
            ],
            "sources": [
                {"id": "s3v7", "rail": "r3v7", "terminal": "t1"},
                {"id": "s5v", "rail": "r5v", "terminal": "t2"},
                {"id": "s12a", "rail": "r12a", "terminal": "t1"},
                {"id": "s12b", "rail": "r12b", "terminal": "t2"}
            ],
            "loads": [],
            "converters": converters,
            "analyses": [{
                "id": "dc", "kind": "dc-drop",
                "rails": ["r3v7", "r5v", "r12a", "r12b"]
            }]
        }))
        .expect("setup");
        let analysis = setup.analyses[0].clone();
        (setup, analysis)
    }

    #[test]
    fn refuses_linear_step_up_and_allows_equal_rail_switch() {
        let (bad, a) = base_setup(json!([{
            "id": "u14-boost", "component": "main:U14", "kind": "linear",
            "input_rail": "r3v7", "input_terminal": "t1", "output_source": "s5v"
        }]));
        let err = circuit_of(&bad, &a).unwrap_err().to_string();
        assert!(err.contains("u14-boost"), "{err}");

        let (ok, a) = base_setup(json!([{
            "id": "u9-sw", "component": "main:U9", "kind": "linear",
            "input_rail": "r12a", "input_terminal": "t1", "output_source": "s12b"
        }]));
        assert!(circuit_of(&ok, &a).is_ok());
    }

    #[test]
    fn refuses_power_tree_cycle_naming_converter() {
        let (looped, a) = base_setup(json!([
            {
                "id": "c-up", "component": "main:U1", "kind": "switching",
                "efficiency": 0.9, "input_rail": "r3v7", "input_terminal": "t1",
                "output_source": "s5v"
            },
            {
                "id": "c-down", "component": "main:U1", "kind": "switching",
                "efficiency": 0.9, "input_rail": "r5v", "input_terminal": "t2",
                "output_source": "s3v7"
            }
        ]));
        let err = circuit_of(&looped, &a).unwrap_err().to_string();
        assert!(err.contains("c-up") || err.contains("c-down"), "{err}");
        assert!(err.contains("cycle"), "{err}");
    }
}
