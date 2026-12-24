//! The setup's ports: parts and pin ports.
//!
//! A port is a part's every pad or a pin port, the contract's `PinPort`: a
//! subset of a part's pads, or pads of several parts (a split marker port).

use crate::api::{PortSpec, Setup};
use crate::board::pins::Footprints;
use crate::board::rail::{PadSet, PortGroup, RailNets};

/// Refuses a pin port `id` whose `pins` on one `side` are none, or not
/// `REF.PAD`.
fn check_pin_names(id: &str, side: &str, pins: &[String]) -> Result<(), String> {
    if pins.is_empty() || pins.iter().any(|x| !x.contains('.')) {
        return Err(format!("ports: {id}: `{side}` needs pins as REF.PAD"));
    }
    Ok(())
}

/// The setup's port groups:
/// - a part is every pad of the part;
/// - a pin port is exactly its pads;
/// - then each part with a model (`components`, `tables`), terminated in
///   its element.
///
/// # Errors
/// A malformed pin port, a pin port named like a part, or ports that share
/// pads.
pub fn port_groups(setup: &Setup) -> Result<Vec<PortGroup>, String> {
    let mut out: Vec<PortGroup> = Vec::new();
    let mut add = |name: &str, pads: PadSet| -> Result<(), String> {
        if out.iter().any(|g| g.name == name) {
            return if matches!(pads, PadSet::Component(_)) {
                Ok(())
            } else {
                Err(format!("ports: {name} listed twice"))
            };
        }
        out.push(PortGroup {
            name: name.to_string(),
            pads,
        });
        Ok(())
    };
    for p in &setup.ports {
        match p {
            PortSpec::Part(part) | PortSpec::OnRail { part, .. } => {
                add(part, PadSet::Component(part.clone()))?;
            }
            PortSpec::Pins {
                id,
                positive,
                reference,
            } => {
                check_pin_names(id, "positive", positive)?;
                check_pin_names(id, "reference", reference)?;
                let pads = positive.iter().chain(reference).cloned().collect();
                add(id, PadSet::Pads(pads))?;
            }
        }
    }
    let components = setup.components.iter().map(|p| &p.part);
    for part in components.chain(setup.tables.iter().map(|p| &p.part)) {
        add(part, PadSet::Component(part.clone()))?;
    }
    overlap(&out)?;
    Ok(out)
}

/// Whether two port groups share a pad.
fn shares(a: &PadSet, b: &PadSet) -> bool {
    let in_part = |pads: &[String], r: &str| {
        pads.iter()
            .any(|p| p.split_once('.').is_some_and(|x| x.0 == r))
    };
    match (a, b) {
        (PadSet::Pads(x), PadSet::Pads(y)) => x.iter().any(|p| y.contains(p)),
        (PadSet::Pads(x), PadSet::Component(r)) | (PadSet::Component(r), PadSet::Pads(x)) => {
            in_part(x, r)
        }
        (PadSet::Component(r), PadSet::Component(q)) => r == q,
    }
}

/// A port's pads are tied by an ideal conductor, which would short another
/// port on the same pads: refused.
///
/// # Errors
/// Two ports sharing a pad.
fn overlap(groups: &[PortGroup]) -> Result<(), String> {
    for (i, a) in groups.iter().enumerate() {
        if let Some(b) = groups[i + 1..].iter().find(|b| shares(&a.pads, &b.pads)) {
            return Err(format!(
                "ports: {} and {} share pads; their tied pins would short one another",
                a.name, b.name
            ));
        }
    }
    Ok(())
}

/// Port `id`'s pin (`REF.PAD`) on the net it names: the reference for a
/// `reference` pin, else a rail.
///
/// # Errors
/// A pin missing from the board or on another net.
fn check_pin(
    fp: &Footprints,
    nets: &RailNets,
    id: &str,
    pin: &str,
    reference: bool,
) -> Result<(), String> {
    let (r, n) = pin.split_once('.').unwrap_or((pin, ""));
    let net = fp
        .net_of(r, n)
        .ok_or_else(|| format!("ports: {id}: no pad {pin} on the board"))?;
    let (ok, side) = if reference {
        (net == Some(nets.reference), "reference")
    } else {
        let on_rail = net.is_some_and(|x| nets.rails.iter().any(|r| r == x));
        (on_rail, "rails")
    };
    if ok {
        return Ok(());
    }
    Err(format!(
        "ports: {id}: pad {pin} is on {}, not the {side}",
        net.unwrap_or("no net")
    ))
}

/// Every pin port's pins on the nets it names (`pads`: the board's, when the
/// bundle carries them) and a port formed for it.
///
/// # Errors
/// A pin missing from the board, a positive pin off the rails or a
/// reference pin off the reference, or a pin port with no port.
pub fn check_pin_ports(
    setup: &Setup,
    pads: Option<&Footprints>,
    nets: &RailNets,
    formed: &[&str],
) -> Result<(), String> {
    for port in &setup.ports {
        let PortSpec::Pins {
            id,
            positive,
            reference,
        } = port
        else {
            continue;
        };
        if let Some(fp) = pads {
            for pin in positive {
                check_pin(fp, nets, id, pin, false)?;
            }
            for pin in reference {
                check_pin(fp, nets, id, pin, true)?;
            }
        }
        if !formed
            .iter()
            .any(|d| d == id || d.split_once('@').is_some_and(|x| x.0 == id))
        {
            return Err(format!(
                "ports: {id}: no port formed (pins with no copper on the analysed nets?)"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn groups(ports: Value, components: Value) -> Result<Vec<PortGroup>, String> {
        let setup = json!({"rails": ["VCC"], "reference": "GND", "ports": ports,
            "components": components});
        port_groups(&serde_json::from_value(setup).map_err(|e| e.to_string())?)
    }

    #[test]
    fn a_pin_port_is_exactly_its_pads_and_parts_are_every_pad() {
        let ports = json!([
            {"part": "U1", "rail": "VCC"},
            {"id": "u2-core", "positive": ["U2.3", "U2.5"], "reference": ["U2.4"]},
        ]);
        let parts = json!([{"part": "C1", "c": 1e-7, "r": 0.01, "l": 0.0}]);
        let g = groups(ports, parts).unwrap_or_default();
        let names: Vec<&str> = g.iter().map(|x| x.name.as_str()).collect();
        assert_eq!(names, ["U1", "u2-core", "C1"]);
        assert_eq!(
            g[1].pads,
            PadSet::Pads(vec!["U2.3".into(), "U2.5".into(), "U2.4".into()])
        );
        assert_eq!(g[0].pads, PadSet::Component("U1".into()));
    }

    #[test]
    fn a_pin_port_needs_an_id_and_pins_on_both_sides() {
        let bad = [
            json!([{"positive": ["U1.1"], "reference": ["U1.2"]}]),
            json!([{"id": "a", "positive": ["U1.1"]}]),
            json!([{"id": "a", "positive": ["U1.1"], "reference": []}]),
            json!([{"id": "a", "positive": ["U1"], "reference": ["U1.2"]}]),
            // a pin port may not take a part's name already listed
            json!(["U1", {"id": "U1", "positive": ["U1.1"], "reference": ["U1.2"]}]),
        ];
        for ports in bad {
            assert!(groups(ports.clone(), json!([])).is_err(), "{ports}");
        }
    }

    #[test]
    fn ports_on_shared_pads_are_refused() {
        let ports =
            json!([{"part": "U1"}, {"id": "pair", "positive": ["U1.1"], "reference": ["U1.5"]}]);
        let err = groups(ports, json!([])).err().unwrap_or_default();
        assert!(err.contains("share pads"), "{err}");
        // disjoint pin ports on one part are fine
        let split = json!([{"id": "a", "positive": ["U1.1"], "reference": ["U1.5"]}, {"id": "b", "positive": ["U1.2"], "reference": ["U1.6"]}]);
        assert!(groups(split, json!([])).is_ok());
    }
}
