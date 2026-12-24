//! The regulators of an impedance check: where they sense, and the averaged
//! model of a switching step-down converter the power tree describes.

use crate::output::Failure;
use crate::pi_engine::{Plan, net, parts, port_of};
use crate::pi_extract::{PortSpec, Rails, Role, at_terminal};
use crate::staging::Staged;
use pdn::impedance::attach::Seat;
use pdn::impedance::extraction::Extraction;
use pdn::parts::buck::{Buck, Stage};
use pdn::parts::vrm::Vrm;
use pdn::parts::{Complex64, Conditions, Model, Part};
use sim_contracts::{Converter, SimSetup, Source};

/// The power tree's source at the regulator port `p`.
fn source<'a>(setup: &'a SimSetup, p: &PortSpec) -> Option<&'a Source> {
    let here = |s: &&Source| {
        let part = s.component.as_deref().map(net);
        let rail = setup.rail(&s.rail).map(|r| net(&r.net));
        part == Some(p.component()) && rail == Some(p.rail.as_str())
    };
    setup.sources.iter().find(here)
}

/// Where the check's regulators sense.
#[derive(Default)]
pub(crate) struct Senses {
    /// Per port, the one its regulator senses at, when that is not its own.
    pub at: Vec<Option<usize>>,
    /// Regulators whose sense point cannot have a port, taken to sense at
    /// their output.
    pub ignored: Vec<String>,
}

/// The sense points of the regulators among `ports`: the port that stands
/// there, or a new one.
pub(crate) fn senses(setup: &SimSetup, on: &Rails<'_>, ports: &mut Vec<PortSpec>) -> Senses {
    let mut out = Senses::default();
    for i in 0..ports.len() {
        let found = sense(setup, on, ports, i);
        let at = match found {
            Sense::Own => None,
            Sense::At(port) => Some(port),
            Sense::New(port) => {
                ports.push(port);
                Some(ports.len() - 1)
            }
            Sense::Nowhere => {
                out.ignored.push(ports[i].component().to_owned());
                None
            }
        };
        out.at.push(at);
    }
    out.at.resize(ports.len(), None);
    out
}

enum Sense {
    Own,
    At(usize),
    New(PortSpec),
    Nowhere,
}

fn sense(setup: &SimSetup, on: &Rails<'_>, ports: &[PortSpec], i: usize) -> Sense {
    let own = &ports[i];
    let terminal = source(setup, own)
        .filter(|_| own.role == Role::Regulator)
        .and_then(|s| setup.terminal(s.sense_terminal.as_deref()?));
    let Some(terminal) = terminal else {
        return Sense::Own;
    };
    let owner = |pins: &[String]| {
        let pin = pins.first().map_or("", |p| net(p));
        pin.split('.').next().unwrap_or_default().to_owned()
    };
    let (high, low) = (owner(&terminal.positive), owner(&terminal.reference));
    let output = own.pins.as_ref().map(|p| owner(&p[0]));
    if output.as_ref() == Some(&high) {
        return Sense::Own;
    }
    // a pad stands in one port only: next to a part that has one, its port is
    // the sense point
    let supply = on.links.supply(&own.rail);
    let stands = |part: &str| {
        let here = |p: &&PortSpec| p.part == part && p.role != Role::Regulator;
        let held = |rail: &str| ports.iter().position(|p| here(&p) && p.rail == rail);
        supply.iter().find_map(|rail| held(rail))
    };
    if let Some(port) = stands(&high).or_else(|| stands(&low)) {
        return Sense::At(port);
    }
    let taken = own.pins.as_ref().map(|p| owner(&p[1]));
    let free = |low: String| low != own.component() && Some(low) != taken && !on.links.has(&high);
    match at_terminal(own.component(), terminal, on) {
        Some(port) if supply.contains(&port.rail.as_str()) && free(low) => Sense::New(PortSpec {
            part: format!("{} sense", port.part),
            role: Role::Sense,
            ..port
        }),
        _ => Sense::Nowhere,
    }
}

/// The converter that feeds the regulator port `p`, if it is a switching one
/// that steps down.
pub(crate) fn step_down<'a>(setup: &'a SimSetup, p: &PortSpec) -> Option<&'a Converter> {
    let source = source(setup, p)?;
    let c = setup
        .converters
        .iter()
        .find(|c| c.output_source == source.id)?;
    let (vin, vout) = (
        setup.rail(&c.input_rail)?.voltage_v,
        setup.rail(&source.rail)?.voltage_v,
    );
    let switching = c.kind.as_deref().is_none_or(|k| k == "switching");
    (switching && vin * vout > 0.0 && vin.abs() > vout.abs()).then_some(c)
}

/// Each port's part model: the setup's own, and for a switching step-down
/// converter whose inductor and switching frequency the tree gives, its
/// averaged model. A measured output impedance stays.
///
/// # Errors
/// A model that cannot be read, or a loop that cannot be.
pub(crate) fn models(staged: &Staged, plan: &Plan) -> Result<Vec<Option<Part>>, Failure> {
    let mut models = parts(staged, &plan.ports)?;
    for (i, p) in plan.ports.iter().enumerate() {
        let open = match models[i].as_ref().map(|m| &m.model) {
            None | Some(Model::Vrm(Vrm::Network(_))) => true,
            Some(_) => false,
        };
        if p.role == Role::Regulator
            && open
            && let Some(b) = buck(staged, plan, &models, p)?
        {
            models[i] = Some(Part::buck(b));
        }
    }
    Ok(models)
}

fn buck(
    staged: &Staged,
    plan: &Plan,
    models: &[Option<Part>],
    p: &PortSpec,
) -> Result<Option<Buck>, Failure> {
    let setup = &staged.setup;
    let Some(c) = step_down(setup, p) else {
        return Ok(None);
    };
    let (Some(inductance_h), Some(switching_hz)) = (c.output_inductance_h, c.switching_hz) else {
        return Ok(None);
    };
    let volts = |rail: &str| setup.rail(rail).map_or(0.0, |r| r.voltage_v.abs());
    let output = source(setup, p).map_or("", |s| s.rail.as_str());
    let conditions = plan.conditions(volts(output));
    let on_rail: Vec<&Part> = plan
        .ports
        .iter()
        .zip(models)
        .filter(|(q, _)| q.site() && plan.links.joined(&q.rail, &p.rail))
        .filter_map(|(_, m)| m.as_ref())
        .collect();
    if on_rail.is_empty() {
        return Ok(None);
    }
    let rail = |f: f64| {
        let w = std::f64::consts::TAU * f;
        let y = |m: &&Part| 1.0 / m.impedance(w, &conditions);
        1.0 / on_rail.iter().map(y).sum::<Complex64>()
    };
    let stage = Stage {
        input_v: volts(&c.input_rail),
        output_v: volts(output),
        inductance_h,
        switching_hz,
    };
    let b = Buck::new(stage, c.control_bandwidth_hz, rail)
        .map_err(|e| Failure::new("model-invalid", format!("{}: {e}", c.id)))?;
    let sources = setup.sources.iter().filter(|s| s.rail == output).count();
    Ok(Some(b.shared(sources)))
}

impl Plan {
    /// Where a part on a rail of `bias_v` is evaluated.
    pub fn conditions(&self, bias_v: f64) -> Conditions {
        Conditions {
            bias_v,
            temp_c: self.s.board_temperature_c,
            derate: self.s.derate,
        }
    }

    /// Where port `i`'s part sits in the extraction `x`.
    pub fn seat(&self, x: &Extraction, i: usize) -> Option<Seat> {
        let port = port_of(x, &self.ports[i])?;
        let sense = self.senses.at[i].map(|s| port_of(x, &self.ports[s]));
        Some(Seat {
            port,
            sense: sense.unwrap_or(Some(port))?,
        })
    }
}

/// What a check says of the regulators it had to sense at their output.
pub(crate) fn ignored(parts: &[String]) -> String {
    format!(
        "{} is taken to sense at its output: its sense terminal is off these rails, or shares the \
         regulator's own ground pins.",
        parts.join(", ")
    )
}

/// What a check with a loop that oscillates fails with.
pub(crate) fn oscillates(part: &str, phase_deg: f64) -> String {
    format!(
        "The control loop of {part} oscillates on this board: it senses beyond a resonance that \
         turns its phase {:.0}° too far. Sense nearer to its output, or give it a lower control \
         bandwidth.",
        phase_deg.abs()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pi_links::Links;
    use serde_json::json;
    use std::collections::BTreeMap;

    /// U14 makes +0V9 through L1 and senses at `sense` against `low`.
    fn sensed(sense: &str, low: &str) -> (Vec<PortSpec>, Senses) {
        let setup: SimSetup = serde_json::from_value(json!({"schema": "prism.sim.setup",
            "version": "a0", "name": "t", "bundle": {"board_id": "main"}, "analyses": [],
            "rails": [{"id": "0v9", "net": "main:+0V9", "voltage_v": 0.9}],
            "terminals": [
                {"id": "out", "positive": ["main:L1.2"], "reference": ["main:U14.1"]},
                {"id": "sense", "positive": [sense], "reference": [low]}],
            "sources": [{"id": "s", "rail": "0v9", "terminal": "out", "sense_terminal": "sense",
                "component": "main:U14"}]}))
        .unwrap();
        let nets = vec!["+0V9".to_owned()];
        let parts: BTreeMap<String, Vec<String>> = [
            ("U1", ["+0V9", "GND"]),
            ("C1", ["+0V9", "GND"]),
            ("L1", ["SW", "+0V9"]),
            ("R7", ["+0V9", "FB"]),
        ]
        .into_iter()
        .map(|(p, n)| (p.to_owned(), n.map(str::to_owned).to_vec()))
        .collect();
        let on = Rails {
            nets: &nets,
            reference: "GND",
            parts: &parts,
            grounds: &BTreeMap::new(),
            links: &Links::default(),
        };
        let port = |part: &str, role, pins| PortSpec {
            part: part.to_owned(),
            rail: "+0V9".to_owned(),
            role,
            pins,
        };
        let out = [vec!["L1.2".to_owned()], vec!["U14.1".to_owned()]];
        let mut ports = vec![
            port("U1", Role::Load, None),
            port("U14", Role::Regulator, Some(out)),
            port("C1", Role::Site, None),
        ];
        let senses = senses(&setup, &on, &mut ports);
        (ports, senses)
    }

    #[test]
    fn a_regulator_senses_at_a_port_that_is_there_or_gets_one() {
        // the load's pins, a capacitor's pad, a divider beside the load
        for (high, low, at) in [
            ("main:U1.4", "main:U1.5", 0),
            ("main:C1.1", "main:C1.2", 2),
            ("main:R7.1", "main:U1.5", 0),
        ] {
            assert_eq!(sensed(high, low).1.at, [None, Some(at), None]);
        }
        // a divider with a ground of its own: a port that stays open
        let (ports, senses) = sensed("main:R7.1", "main:R8.2");
        assert_eq!(senses.at, [None, Some(3), None, None]);
        assert!(ports[3].watched() && ports[3].part == "U14 sense");
        assert_eq!(ports[3].pins.as_ref().unwrap()[0], ["R7.1"]);
        // at its own output there is nothing remote, and against its own
        // ground no port can stand
        let own = sensed("main:L1.2", "main:U14.1").1;
        assert!(own.at == [None; 3] && own.ignored.is_empty());
        for high in ["main:R7.1", "main:U14.9"] {
            let lost = sensed(high, "main:U14.1").1;
            assert!(lost.at == [None; 3] && lost.ignored == ["U14"]);
        }
    }
}
