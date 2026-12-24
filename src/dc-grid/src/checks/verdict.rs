//! Whether each load gets its voltage, and with what margin.

pub use crate::checks::circuit::DrawKind;
use crate::checks::circuit::{
    Islands, NamedDraw, draw_current, level, named_draw, sides, supply_id,
};
use crate::checks::limits::{Limits, judge_max, judge_min};
use crate::circuit::PadSet;
use crate::engine::Run;
use sim_contracts::SimSetup;
use std::collections::BTreeSet;

/// The verdict of one check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Pass,
    Fail,
    /// No limit was given, or the solve does not resolve the value.
    Unjudged,
}

/// One value judged against one limit.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Judged {
    pub limit: Option<f64>,
    /// Distance to the limit in the value's unit; negative when it fails.
    pub margin: Option<f64>,
    /// `margin` in percent of the limit; `None` for a zero limit.
    pub margin_pct: Option<f64>,
    pub verdict: Verdict,
}

impl Judged {
    fn new(limit: Option<f64>, margin: Option<f64>, verdict: Verdict) -> Self {
        Self {
            limit,
            margin,
            margin_pct: margin
                .zip(limit)
                .and_then(|(m, l)| (l != 0.0).then(|| 100.0 * m / l)),
            verdict,
        }
    }

    /// `value` must stay at or below `limit`.
    pub(crate) fn below(value: f64, limit: Option<f64>, item: &str) -> Result<Self, String> {
        let verdict = judge_max(value, limit, item)?;
        Ok(Self::new(limit, limit.map(|l| l - value), verdict))
    }

    fn above(value: f64, limit: Option<f64>, item: &str) -> Result<Self, String> {
        let verdict = judge_min(value, limit, item)?;
        Ok(Self::new(limit, limit.map(|l| value - l), verdict))
    }
}

/// One supply pin (pad) of a load.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PinVerdict {
    /// Pad key, `REFDES.PAD`.
    pub pin: String,
    /// Voltage over the load's return pads (or its source's return), V.
    pub voltage_v: f64,
    /// Current the solve drew at this pin, A: an equal share of the load's.
    pub current_a: f64,
}

/// One load, or converter input, against its voltage and drop limits. Both
/// limits are judged at the worst pin. Voltages carry the rail's sign;
/// drops and margins are positive when the load sees less than its source.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LoadVerdict {
    /// Load id, or converter id for a converter's input.
    pub load: String,
    pub kind: DrawKind,
    pub rail: String,
    pub current_a: f64,
    /// Source the drop is counted from: of those feeding the load's copper,
    /// the one with the highest EMF.
    pub source: String,
    /// Its EMF, behind its contact resistance and with any remote-sense
    /// adjustment, V.
    pub source_voltage_v: f64,
    /// Mean voltage of the supply pads against the solve's zero, V.
    pub supply_voltage_v: f64,
    /// Mean voltage of the return pads against the solve's zero, V; the
    /// source's return level when the load has none (`return_ideal`).
    pub return_voltage_v: f64,
    /// The load has no return pads, so no return drop is included.
    pub return_ideal: bool,
    /// `supply_voltage_v - return_voltage_v`, V.
    pub load_voltage_v: f64,
    /// Drop from the source to the load on the supply side, V.
    pub supply_drop_v: f64,
    /// Drop from the load back to the source on the return side, V.
    pub return_drop_v: f64,
    /// `supply_drop_v + return_drop_v`, V.
    pub drop_v: f64,
    /// Pin with the least voltage.
    pub worst_pin: String,
    pub worst_pin_voltage_v: f64,
    pub worst_pin_drop_v: f64,
    /// The worst pin's voltage against the minimum, V.
    pub voltage: Judged,
    /// The worst pin's drop against the maximum, V.
    pub drop: Judged,
    /// `Fail` when either check fails, `Pass` when at least one was judged
    /// and none failed, `Unjudged` when neither has a limit.
    pub verdict: Verdict,
    /// Every supply pin, in setup order.
    pub pins: Vec<PinVerdict>,
}

fn combine(a: Verdict, b: Verdict) -> Verdict {
    match (a, b) {
        (Verdict::Fail, _) | (_, Verdict::Fail) => Verdict::Fail,
        (Verdict::Unjudged, Verdict::Unjudged) => Verdict::Unjudged,
        _ => Verdict::Pass,
    }
}

fn pins_of(run: &Run, named: &NamedDraw<'_>, return_v: f64) -> Result<Vec<PinVerdict>, String> {
    let pads = &named.draw.pads.pads;
    let current_a = draw_current(run, named.index) / pads.len().max(1) as f64;
    pads.iter()
        .map(|pin| {
            let one = PadSet {
                id: format!("{} pin {pin}", named.draw.pads.id),
                pads: vec![pin.clone()],
            };
            Ok(PinVerdict {
                pin: pin.clone(),
                voltage_v: level(run, &one)? - return_v,
                current_a,
            })
        })
        .collect()
}

fn load_verdict(
    run: &Run,
    islands: &Islands,
    named: &NamedDraw<'_>,
    limits: &Limits,
) -> Result<LoadVerdict, String> {
    let id = &named.draw.pads.id;
    let sides = sides(run, islands, named)?;
    let (source, feed, emf) = sides.supply.reference_source(id)?;
    let sign = if emf < 0.0 { -1.0 } else { 1.0 };
    let base = feed.base_v();
    let supply_voltage_v = level(run, &named.draw.pads)?;
    let return_voltage_v = match &named.draw.reference {
        Some(set) => level(run, set)?,
        None => base,
    };
    let pins = pins_of(run, named, return_voltage_v)?;
    let worst = pins
        .iter()
        .min_by(|a, b| {
            (sign * a.voltage_v)
                .total_cmp(&(sign * b.voltage_v))
                .then_with(|| a.pin.cmp(&b.pin))
        })
        .ok_or_else(|| format!("load {id} has no supply pins"))?;
    let worst_pin_drop_v = sign * (emf - worst.voltage_v);
    let voltage = Judged::above(
        sign * worst.voltage_v,
        limits.min_voltage(id),
        &format!("load {id} voltage"),
    )?;
    let drop = Judged::below(
        worst_pin_drop_v,
        limits.max_drop_for(id, &named.rail),
        &format!("load {id} drop"),
    )?;
    let load_voltage_v = supply_voltage_v - return_voltage_v;
    Ok(LoadVerdict {
        load: id.clone(),
        kind: named.kind,
        rail: named.rail.clone(),
        current_a: draw_current(run, named.index),
        source: supply_id(run, source),
        source_voltage_v: emf,
        supply_voltage_v,
        return_voltage_v,
        return_ideal: named.draw.reference.is_none(),
        load_voltage_v,
        supply_drop_v: sign * (base + emf - supply_voltage_v),
        return_drop_v: sign * (return_voltage_v - base),
        drop_v: sign * (emf - load_voltage_v),
        worst_pin: worst.pin.clone(),
        worst_pin_voltage_v: worst.voltage_v,
        worst_pin_drop_v,
        verdict: combine(voltage.verdict, drop.verdict),
        voltage,
        drop,
        pins,
    })
}

/// A limit under an id nothing in the setup has would silently judge
/// nothing, so it is an error.
fn check_ids(setup: &SimSetup, limits: &Limits) -> Result<(), String> {
    let loads: BTreeSet<&str> = setup
        .loads
        .iter()
        .map(|l| l.id.as_str())
        .chain(setup.converters.iter().map(|c| c.id.as_str()))
        .collect();
    if let Some(id) = limits
        .min_load_voltage
        .keys()
        .find(|id| !loads.contains(id.as_str()))
    {
        return Err(format!("limit min_load_voltage[{id}]: no such load"));
    }
    match limits
        .max_drop
        .keys()
        .find(|id| !loads.contains(id.as_str()) && setup.rail(id).is_none())
    {
        Some(id) => Err(format!("limit max_drop[{id}]: no such load or rail")),
        None => Ok(()),
    }
}

/// Judges every solved load and converter input: loads in setup order, then
/// converters. Loads on rails the analysis did not solve are left out.
///
/// # Errors
/// An invalid limit or one for an unknown id; a load without a solved
/// voltage or source, or solved with its current reversed.
pub fn verdicts(run: &Run, setup: &SimSetup, limits: &Limits) -> Result<Vec<LoadVerdict>, String> {
    limits.validate()?;
    check_ids(setup, limits)?;
    let islands = Islands::new(run);
    (0..run.draws.len())
        .map(|index| load_verdict(run, &islands, &named_draw(run, setup, index)?, limits))
        .collect()
}
