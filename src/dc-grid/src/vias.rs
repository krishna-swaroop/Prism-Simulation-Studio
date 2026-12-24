//! Via classes: the setup's rules that give groups of plated holes their
//! plating and fill. Classes are tried in order and a hole takes the first
//! one it matches; a hole no class takes keeps the run-wide plating and
//! carries no fill.

use crate::circuit::Plating;
use crate::settings::Unsupported;
use board_model::model::{Barrel, BarrelElectrics, BoardModel};
use sim_contracts::{DcViaClass, DcViaMatch};
use std::collections::BTreeMap;

/// What fills a hole's core.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FillKind {
    None,
    NonConductive,
    Conductive,
}

impl FillKind {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::NonConductive => "non-conductive",
            Self::Conductive => "conductive",
        }
    }

    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "none" => Some(Self::None),
            "non-conductive" => Some(Self::NonConductive),
            "conductive" => Some(Self::Conductive),
            _ => None,
        }
    }
}

/// How one class was applied.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ClassUse {
    pub id: String,
    pub barrels: u64,
    pub plating_m: f64,
    pub plating_source: String,
    pub plating_resistivity_ohm_m: f64,
    pub fill: FillKind,
    pub fill_resistivity_ohm_m: Option<f64>,
}

/// The outcome of classifying every barrel.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Classified {
    pub classes: Vec<ClassUse>,
    pub unclassified: u64,
    /// Filled holes whose class says nothing about the fill (or no class).
    pub fill_unknown: Vec<u32>,
}

/// Where a hole's drill sits in the stack.
fn span_of(model: &BoardModel, barrel: &Barrel) -> &'static str {
    let first = model.conductors.first().map(|c| c.key.as_str());
    let last = model.conductors.last().map(|c| c.key.as_str());
    let has = |key: Option<&str>| key.is_some_and(|k| barrel.drilled.iter().any(|s| s == k));
    match (has(first), has(last)) {
        (true, true) => "through",
        (false, false) => "buried",
        _ => "blind",
    }
}

fn check_words(
    path: &str,
    words: Option<&Vec<String>>,
    allowed: &[&str],
) -> Result<(), Unsupported> {
    match words
        .into_iter()
        .flatten()
        .find(|w| !allowed.contains(&w.as_str()))
    {
        Some(word) => Err(Unsupported {
            path: path.into(),
            reason: format!("unknown value {word}"),
        }),
        None => Ok(()),
    }
}

/// Whether `barrel` satisfies every field `rule` gives. `net_names` maps net
/// keys to names, so a rule may name either.
fn matches(
    model: &BoardModel,
    barrel: &Barrel,
    rule: &DcViaMatch,
    net_names: &BTreeMap<String, String>,
) -> bool {
    let within = |list: &Option<Vec<String>>, value: &str| {
        list.as_ref().is_none_or(|l| l.iter().any(|v| v == value))
    };
    let drill_um = 2.0 * barrel.radius_m * 1e6;
    let layers = i32::try_from(barrel.drilled.len()).unwrap_or(i32::MAX);
    let name = net_names.get(&barrel.net_key).map_or("", String::as_str);
    within(&rule.sources, barrel.source.as_str())
        && within(&rule.spans, span_of(model, barrel))
        && rule.min_layers.is_none_or(|n| layers >= n)
        && rule.max_layers.is_none_or(|n| layers <= n)
        && rule.min_drill_um.is_none_or(|d| drill_um >= d)
        && rule.max_drill_um.is_none_or(|d| drill_um <= d)
        && rule
            .nets
            .as_ref()
            .is_none_or(|l| l.iter().any(|n| *n == barrel.net_key || n == name))
        && rule.filled.is_none_or(|f| f == barrel.filled)
}

/// Fill and its resistivity, temperature factor applied.
fn fill_of(
    index: usize,
    class: &DcViaClass,
    factor: f64,
) -> Result<(FillKind, Option<f64>, bool), Unsupported> {
    let Some(fill) = &class.fill else {
        return Ok((FillKind::None, None, false));
    };
    let kind = FillKind::parse(&fill.kind).ok_or_else(|| Unsupported {
        path: format!("/vias/classes/{index}/fill/kind"),
        reason: format!("unknown fill {}", fill.kind),
    })?;
    if kind != FillKind::Conductive {
        return Ok((kind, None, true));
    }
    let sigma = fill.conductivity_s_per_m.ok_or_else(|| Unsupported {
        path: format!("/vias/classes/{index}/fill/conductivity_s_per_m"),
        reason: "conductive fill needs its conductivity".into(),
    })?;
    Ok((kind, Some(factor / sigma), true))
}

fn validate(index: usize, class: &DcViaClass) -> Result<(), Unsupported> {
    let Some(rule) = &class.matches else {
        return Ok(());
    };
    let at = |field: &str| format!("/vias/classes/{index}/match/{field}");
    check_words(&at("sources"), rule.sources.as_ref(), &["via", "pad"])?;
    check_words(
        &at("spans"),
        rule.spans.as_ref(),
        &["through", "blind", "buried"],
    )
}

/// Plating thickness and where it came from, for a class's barrels.
fn plating_of(class: &DcViaClass, members: &[&Barrel], plating: &Plating) -> (f64, &'static str) {
    if let Some(um) = class.plating_um {
        return (um * 1e-6, "setup");
    }
    if let Some(t) = plating.override_thickness_m {
        return (t, "setup");
    }
    match members.first().and_then(|b| b.plating_m) {
        Some(t) if members.iter().all(|b| b.plating_m == Some(t)) => (t, "bundle"),
        _ => (plating.default_thickness_m, "engine-default"),
    }
}

/// Gives every barrel of `model` its class. `factor` is the plating
/// temperature factor of the run.
pub fn apply(
    model: &mut BoardModel,
    classes: &[DcViaClass],
    net_names: &BTreeMap<String, String>,
    plating: &Plating,
    factor: f64,
) -> Result<Classified, Unsupported> {
    let mut out = Classified::default();
    let mut chosen: Vec<Option<usize>> = Vec::with_capacity(model.barrels.len());
    for (index, class) in classes.iter().enumerate() {
        validate(index, class)?;
    }
    for barrel in &model.barrels {
        chosen.push(classes.iter().position(|c| {
            c.matches
                .as_ref()
                .is_none_or(|rule| matches(model, barrel, rule, net_names))
        }));
    }
    for (index, class) in classes.iter().enumerate() {
        let (fill, fill_resistivity_ohm_m, fill_given) = fill_of(index, class, factor)?;
        let members: Vec<&Barrel> = model
            .barrels
            .iter()
            .zip(&chosen)
            .filter(|(_, c)| **c == Some(index))
            .map(|(b, _)| b)
            .collect();
        let (plating_m, plating_source) = plating_of(class, &members, plating);
        if !fill_given {
            out.fill_unknown
                .extend(members.iter().filter(|b| b.filled).map(|b| b.hole));
        }
        out.classes.push(ClassUse {
            id: class.id.clone(),
            barrels: members.len() as u64,
            plating_m,
            plating_source: plating_source.into(),
            plating_resistivity_ohm_m: class
                .plating_conductivity_s_per_m
                .map_or(plating.resistivity_ohm_m, |sigma| factor / sigma),
            fill,
            fill_resistivity_ohm_m,
        });
    }
    for (barrel, choice) in model.barrels.iter_mut().zip(&chosen) {
        let Some(index) = *choice else {
            out.unclassified += 1;
            if barrel.filled {
                out.fill_unknown.push(barrel.hole);
            }
            continue;
        };
        let class = &classes[index];
        let used = &out.classes[index];
        barrel.electrics = Some(BarrelElectrics {
            class: class.id.clone(),
            plating_m: class.plating_um.map(|um| um * 1e-6),
            plating_resistivity_ohm_m: class
                .plating_conductivity_s_per_m
                .map(|_| used.plating_resistivity_ohm_m),
            fill_resistivity_ohm_m: used.fill_resistivity_ohm_m,
        });
    }
    out.fill_unknown.sort_unstable();
    Ok(out)
}
