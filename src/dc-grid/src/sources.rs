//! How supplies meet the copper. A supply without return pads holds each of
//! its pads at its voltage through the pin resistance (a shunt to an ideal
//! return). A supply with return pads is a floating source between its pads
//! and its return pads: a conductance in series with an EMF, so the current
//! it delivers comes back through the return copper. One such supply, the
//! first that is not a converter's output, also holds its return pads at
//! 0 V: the anchor every other potential is measured from. The anchor
//! carries no current when every supply has return pads, since nothing
//! else reaches the ideal return.
//!
//! A supply behind a link (a shunt, a 0 Ω resistor) holds nothing: it is the
//! link's resistance from the pads of the rail before it, a floating source
//! without an EMF.
//!
//! When every supply with return pads is a converter output (a main supply
//! without return pads feeding regulators that have them), the first of
//! those outputs anchors the return instead. Without it the return copper
//! and every rail joined to it through a floating supply would hold no
//! potential at all. That anchor then carries the current the return-less
//! supplies deliver back to their ideal return: the board return is tied
//! to the ideal return at that converter's return pads.

use crate::circuit::{PadSet, Supply, unknowns};
use crate::error::EngineError;
use crate::mesh::Mesh;
use crate::network::{Branch, Injection, Shunt};

/// A floating supply's branch from return unknown `b` to pad unknown `a`,
/// driving `emf_v` from `b` to `a`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceBranch {
    pub branch: Branch,
    pub emf_v: f64,
    pub source: usize,
}

/// What the supplies stamp at given supply gains.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stamps {
    /// Supplies without return pads.
    pub shunts: Vec<Shunt>,
    /// Supplies with return pads.
    pub branches: Vec<SourceBranch>,
    /// The anchor's return pads, held at 0 V.
    pub anchors: Vec<Shunt>,
}

/// Marks an injection that is a source's EMF, not a load.
pub const EMF_LOAD: usize = usize::MAX;

impl Stamps {
    /// The floating supplies' EMFs as injections (negative: delivered):
    /// `g E` leaves the return unknown and enters the pad unknown.
    #[must_use]
    pub fn emf_injections(&self) -> Vec<Injection> {
        self.branches
            .iter()
            .flat_map(|s| {
                let drive = s.branch.conductance_s * s.emf_v;
                [
                    Injection {
                        unknown: s.branch.a,
                        current_a: -drive,
                        load: EMF_LOAD,
                    },
                    Injection {
                        unknown: s.branch.b,
                        current_a: drive,
                        load: EMF_LOAD,
                    },
                ]
            })
            .collect()
    }

    /// Current each supply delivers, A, from `voltages` per unknown.
    #[must_use]
    pub fn currents(&self, supplies: usize, voltages: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; supplies];
        for s in &self.shunts {
            out[s.source] += s.conductance_s * (s.voltage_v - voltages[s.unknown as usize]);
        }
        for s in &self.branches {
            let across = voltages[s.branch.a as usize] - voltages[s.branch.b as usize];
            out[s.source] += s.branch.conductance_s * (s.emf_v - across);
        }
        out
    }
}

/// A supply that is a converter's output; when that is a link, the pads
/// before it and its resistance.
#[derive(Clone, Copy, Debug)]
pub struct Output<'a> {
    pub supply: usize,
    pub link: Option<(&'a PadSet, f64)>,
}

/// The branches of a link of `ohm` from the unknowns `before` to `after`,
/// by share.
fn link<'a>(
    before: &'a [(u32, f64)],
    after: &'a [(u32, f64)],
    (ohm, source): (f64, usize),
) -> impl Iterator<Item = SourceBranch> + 'a {
    let to = move |&(a, p): &(u32, f64)| {
        let between = move |&(b, q): &(u32, f64)| SourceBranch {
            branch: Branch {
                a,
                b,
                conductance_s: p * q / ohm,
            },
            emf_v: 0.0,
            source,
        };
        before.iter().map(between)
    };
    after.iter().flat_map(to)
}

/// The supplies' stamps at `gains`; the `outputs` of converters never
/// anchor the return.
pub fn stamps(
    mesh: &Mesh,
    supplies: &[Supply],
    pin_ohm: f64,
    gains: &[f64],
    outputs: &[Output<'_>],
) -> Result<Stamps, EngineError> {
    let mut out = Stamps::default();
    let mut fallback: Option<Vec<Shunt>> = None;
    for (source, supply) in supplies.iter().enumerate() {
        // Each pad meets the supply through `pin_ohm`, spread over its unknowns.
        let pads = supply.pads.pads.len() as f64;
        let emf = supply.voltage_v * gains[source];
        let plus = unknowns(mesh, &supply.pads)?;
        let output = outputs.iter().find(|o| o.supply == source);
        if let Some((before, ohm)) = output.and_then(|o| o.link) {
            let before = unknowns(mesh, before)?;
            out.branches.extend(link(&before, &plus, (ohm, source)));
            continue;
        }
        let Some(reference) = &supply.reference else {
            out.shunts
                .extend(plus.into_iter().map(|(unknown, share)| Shunt {
                    unknown,
                    conductance_s: share * pads / pin_ohm,
                    voltage_v: emf,
                    source,
                }));
            continue;
        };
        let minus = unknowns(mesh, reference)?;
        for &(a, p) in &plus {
            for &(b, q) in minus.iter().filter(|(b, _)| *b != a) {
                out.branches.push(SourceBranch {
                    branch: Branch {
                        a,
                        b,
                        conductance_s: p * q * pads / pin_ohm,
                    },
                    emf_v: emf,
                    source,
                });
            }
        }
        if out.anchors.is_empty() && output.is_none() {
            out.anchors = anchor(&minus, reference, pin_ohm, source);
        } else if fallback.is_none() {
            fallback = Some(anchor(&minus, reference, pin_ohm, source));
        }
    }
    if out.anchors.is_empty() {
        out.anchors = fallback.unwrap_or_default();
    }
    Ok(out)
}

fn anchor(minus: &[(u32, f64)], reference: &PadSet, pin_ohm: f64, source: usize) -> Vec<Shunt> {
    let pads = reference.pads.len() as f64;
    minus
        .iter()
        .map(|&(unknown, share)| Shunt {
            unknown,
            conductance_s: share * pads / pin_ohm,
            voltage_v: 0.0,
            source,
        })
        .collect()
}

/// The share-weighted mean voltage of `set`'s unknowns.
pub fn level(mesh: &Mesh, set: &PadSet, voltages: &[f64]) -> Result<f64, EngineError> {
    let (mut sum, mut weight) = (0.0, 0.0);
    for (u, share) in unknowns(mesh, set)? {
        let v = voltages[u as usize];
        if v.is_finite() {
            sum += share * v;
            weight += share;
        }
    }
    Ok(if weight > 0.0 { sum / weight } else { f64::NAN })
}

/// Voltage of `set` over its return `reference`, or over the ideal return.
pub fn across(
    mesh: &Mesh,
    set: &PadSet,
    reference: Option<&PadSet>,
    voltages: &[f64],
) -> Result<f64, EngineError> {
    let low = match reference {
        Some(r) => level(mesh, r, voltages)?,
        None => 0.0,
    };
    Ok(level(mesh, set, voltages)? - low)
}
