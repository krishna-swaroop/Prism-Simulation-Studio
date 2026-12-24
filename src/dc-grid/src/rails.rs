//! The circuit a setup asks for on the rails an analysis solves: supplies
//! (sources and converter outputs), draws (loads and converter inputs), the
//! converters coupling them, and the return nets their reference pads lie on.

use crate::circuit::{Coupling, Draw, Law, PadSet, Supply};
use crate::error::EngineError;
use crate::regulate::Sense;
use crate::settings::Unsupported;
use prism_geometry::Geometry;
use sim_contracts::{Analysis, SimSetup, split_pin_ref};
use std::collections::BTreeSet;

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
        let (pads, reference) = terminal_sets(setup, &converter.input_terminal, &converter.id)?;
        couplings.push(Coupling {
            id: converter.id.clone(),
            draw: draws.len(),
            supply,
            law: law_of(setup, converter, index)?,
        });
        draws.push(Draw {
            pads,
            current_a: 0.0,
            reference,
        });
        rails_of_draws.push(converter.input_rail.clone());
    }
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
