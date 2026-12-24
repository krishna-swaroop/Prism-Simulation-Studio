//! The parts a run places on the board: every part with heat, a limit, a
//! thermal model or a heat strap, with its heat from the power tree
//! (`sim_contracts::heat`) and its compact model from the setup.

use crate::board::ThermalBoard;
use crate::components::{self, CompactModel, Placed};
use crate::error::ThermalError;
use dc_grid::circuit::Solution;
use dc_grid::rails::pad_key;
use sim_contracts::{
    CompactThermalModel, HeatOrigin, HeatSource, OperatingPoint, PartFacts, ResultWarning,
    SimSetup, TreeHeat, split_ref,
};
use std::collections::{BTreeMap, BTreeSet};

const MM_PER_M: f64 = 1e3;

/// One part on the board.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// `board_id:refdes`.
    pub reference: String,
    pub refdes: String,
    /// `None`: the setup does not say, and the part was solved with none.
    pub power_w: Option<f64>,
    pub origin: Option<HeatOrigin>,
    /// Provenance keys its heat rests on.
    pub facts: Vec<String>,
    pub model: CompactModel,
    pub limits: PartFacts,
}

impl Part {
    /// `ComponentThermalModelUsed`.
    #[must_use]
    pub fn model_name(&self) -> &'static str {
        match self.model {
            CompactModel::TwoResistor { .. } => "two-resistor",
            CompactModel::PadResolved { .. } => "pad-resolved",
            CompactModel::Pads | CompactModel::Uniform => "uniform",
        }
    }
}

/// The setup side of a run's part heat.
pub struct Heat<'a> {
    pub setup: &'a SimSetup,
    pub overrides: &'a [HeatSource],
}

impl Heat<'_> {
    /// Every part's heat, the converters at `solution`'s operating points
    /// when there is one.
    #[must_use]
    pub fn at(&self, solution: Option<&Solution>) -> TreeHeat {
        let couplings = solution.map_or(&[][..], |s| &s.couplings);
        let points: BTreeMap<String, OperatingPoint> = couplings
            .iter()
            .map(|c| (c.id.clone(), OperatingPoint::from(c)))
            .collect();
        self.setup.part_heat(self.overrides, &points)
    }

    /// The compact model of `reference`: the analysis's, else the part's.
    fn model(&self, reference: &str) -> CompactModel {
        let own = self
            .overrides
            .iter()
            .find(|o| o.component == reference)
            .and_then(|o| o.compact_model.as_ref());
        let facts = self.setup.part_facts.as_ref();
        let given = own.or_else(|| facts?.get(reference)?.thermal.as_ref());
        match given {
            None => CompactModel::Pads,
            Some(CompactThermalModel::TwoResistor(m)) => CompactModel::TwoResistor {
                theta_jc_k_per_w: m.theta_jc_k_per_w,
                theta_jb_k_per_w: m.theta_jb_k_per_w,
                theta_sa_k_per_w: m.theta_sa_k_per_w,
            },
            Some(CompactThermalModel::PadResolved(m)) => CompactModel::PadResolved {
                groups: m
                    .groups
                    .iter()
                    .map(|g| (g.pads.iter().map(|p| pad_key(p)).collect(), g.theta_k_per_w))
                    .collect(),
                theta_jc_k_per_w: m.theta_jc_k_per_w,
            },
        }
    }

    /// What a part's facts ask of a thermal model that cannot be done.
    ///
    /// # Errors
    /// A heatsink to the air in a vacuum.
    fn check(&self, warnings: &mut Vec<ResultWarning>) -> Result<(), ThermalError> {
        let environment = self.setup.thermal_environment.as_ref();
        let vacuum = environment.is_some_and(|e| e.medium == "vacuum");
        let facts = self.setup.part_facts.iter().flatten();
        let own = self.overrides.iter().map(|o| (&o.component, None));
        for (part, facts) in facts.map(|(part, f)| (part, Some(f))).chain(own) {
            let model = self.model(part);
            let to_air = matches!(
                model,
                CompactModel::TwoResistor {
                    theta_sa_k_per_w: Some(_),
                    ..
                }
            );
            if vacuum && to_air {
                return Err(ThermalError::Input(format!(
                    "part {part}: its heatsink (theta_sa_k_per_w) is cooled by air, and the \
                     medium is vacuum; say what the heatsink is held at in \
                     thermal_environment.attachments instead"
                )));
            }
            if !model.has_case() && facts.is_some_and(|f| f.emissivity.is_some()) {
                warnings.push(ResultWarning {
                    code: "part-emissivity-unused".into(),
                    message: format!(
                        "part {part} has an emissivity but no theta_jc_k_per_w, so no case to \
                         radiate from; the board under it radiates as the rest of its face"
                    ),
                    refs: Some(vec![part.clone()]),
                });
            }
        }
        Ok(())
    }

    /// The parts whose case size nobody gave.
    fn unsized_cases(&self, parts: &[Part]) -> Option<ResultWarning> {
        let open = parts
            .iter()
            .filter(|p| p.model.has_case() && p.limits.body.is_none());
        let refs: Vec<String> = open.map(|p| p.reference.clone()).collect();
        (!refs.is_empty()).then(|| ResultWarning {
            code: "part-body-unknown".into(),
            message: format!(
                "no body size for {}: a case as large as the box round the pads was used, which \
                 loses nothing from its sides",
                refs.join(", ")
            ),
            refs: Some(refs),
        })
    }

    /// Every part to place. A part with heat must be on the board; one with
    /// only limits that is not is left out with a warning.
    ///
    /// # Errors
    /// A part with heat, or a strap, that has no pads on the board; a heatsink
    /// to the air in a vacuum.
    pub fn parts(
        &self,
        board: &ThermalBoard,
        heat: &TreeHeat,
        warnings: &mut Vec<ResultWarning>,
    ) -> Result<Vec<Part>, ThermalError> {
        self.check(warnings)?;
        let facts = self.setup.part_facts.as_ref();
        let environment = self.setup.thermal_environment.as_ref();
        let straps = environment.and_then(|e| e.attachments.as_ref());
        // A part said to give off nothing (a connector) is no source; it
        // stays only where a limit, a model or a strap asks for it.
        let heated = heat
            .parts
            .iter()
            .filter(|p| p.power_w != 0.0 || p.origin != HeatOrigin::Dissipation);
        let mut names: BTreeSet<&str> = heated.map(|p| p.component.as_str()).collect();
        names.extend(straps.into_iter().flatten().map(|s| s.component.as_str()));
        let needed = names.clone();
        let judged = |f: &PartFacts| {
            f.max_junction_c.is_some() || f.max_case_c.is_some() || f.thermal.is_some()
        };
        names.extend(
            facts
                .into_iter()
                .flatten()
                .filter(|(_, f)| judged(f))
                .map(|(name, _)| name.as_str()),
        );
        let mut out = Vec::new();
        for reference in names {
            let refdes = split_ref(reference).map_or(reference, |(_, r)| r);
            if !board.pads.contains_key(refdes) {
                if needed.contains(reference) {
                    return Err(ThermalError::Input(format!(
                        "part {reference} gives off heat or is tied to a sink, but has no pads on \
                         this board"
                    )));
                }
                warnings.push(ResultWarning {
                    code: "part-not-on-board".into(),
                    message: format!("part {reference} has no pads on this board; not judged"),
                    refs: Some(vec![reference.to_owned()]),
                });
                continue;
            }
            let own = heat.parts.iter().find(|p| p.component == reference);
            out.push(Part {
                reference: reference.to_owned(),
                refdes: refdes.to_owned(),
                power_w: own.map(|p| p.power_w),
                origin: own.map(|p| p.origin),
                facts: own.map(|p| p.facts.clone()).unwrap_or_default(),
                model: self.model(reference),
                limits: facts
                    .and_then(|f| f.get(reference))
                    .cloned()
                    .unwrap_or_default(),
            });
        }
        warnings.extend(self.unsized_cases(&out));
        Ok(out)
    }
}

/// Density times specific heat of a whole part, J/(m^3 K): about 1.7e6 for
/// mould compound, 3.4e6 for the copper in it.
const PART_J_PER_M3K: f64 = 2.2e6;

/// A part's heat capacity from the size of its body, J/K.
#[must_use]
pub fn by_size(part: &Part) -> Option<f64> {
    let body = part.limits.body.as_ref()?;
    Some(PART_J_PER_M3K * body.x_mm * body.y_mm * body.height_mm / MM_PER_M.powi(3))
}

/// `parts` as the network's sources. Their power goes in per solve
/// ([`node_heat`]), so the network itself holds none.
#[must_use]
pub fn sources(parts: &[Part]) -> Vec<components::HeatSource> {
    parts
        .iter()
        .map(|p| components::HeatSource {
            component: p.refdes.clone(),
            power_w: 0.0,
            model: p.model.clone(),
            emissivity: p.limits.emissivity,
            heat_capacity_j_per_k: p
                .limits
                .heat_capacity_j_per_k
                .or_else(|| by_size(p))
                .unwrap_or(0.0),
            body: p.limits.body.as_ref().map(|b| components::Body {
                size_m: [b.x_mm / MM_PER_M, b.y_mm / MM_PER_M],
                height_m: b.height_mm / MM_PER_M,
            }),
        })
        .collect()
}

/// The heat of `parts` on `nodes` nodes, W.
#[must_use]
pub fn node_heat(nodes: usize, placed: &[Placed], power_w: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; nodes];
    for (part, power) in placed.iter().zip(power_w) {
        for &(node, share) in &part.heat {
            out[node] += share * power;
        }
    }
    out
}

/// Each part's heat in `heat`, W; zero where unknown.
#[must_use]
pub fn powers(parts: &[Part], heat: &TreeHeat) -> Vec<f64> {
    let of = |p: &Part| {
        let found = heat.parts.iter().find(|h| h.component == p.reference);
        found.map_or(0.0, |h| h.power_w)
    };
    parts.iter().map(of).collect()
}
