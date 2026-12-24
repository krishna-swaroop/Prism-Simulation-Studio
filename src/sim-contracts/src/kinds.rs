//! The analysis-kind unions: typed analyses, summaries and realizations,
//! each selected by its `kind` member (`setup.tsp`, `result.tsp`).
//!
//! Every member struct keeps its own `kind` string, so these enums write
//! untagged and read by dispatching on `kind`.

use crate::{
    Analysis, DcDropRealization, DcDropSummary, DecouplingAnalysis, DecouplingRealization,
    DecouplingSummary, LoopInductanceAnalysis, LoopInductanceRealization, LoopInductanceSummary,
    PdnTransientAnalysis, PdnTransientRealization, PdnTransientSummary, PiAcAnalysis,
    PiAcRealization, PiAcSummary, ThermalAnalysis, ThermalRealization, ThermalSummary,
};
use serde::de::{DeserializeOwned, Error as _};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// Every analysis kind the contract defines.
pub const ANALYSIS_KINDS: [&str; 6] = [
    "dc-drop",
    "pi-ac",
    "decoupling",
    "pdn-transient",
    "thermal",
    "loop-inductance",
];

fn kind_of<E: serde::de::Error>(value: &Value) -> Result<String, E> {
    value
        .get("kind")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| E::missing_field("kind"))
}

fn member<T: DeserializeOwned, E: serde::de::Error>(value: Value) -> Result<T, E> {
    serde_json::from_value(value).map_err(E::custom)
}

/// `AnalysisSummary`.
#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(untagged)]
pub enum AnalysisSummary {
    DcDrop(DcDropSummary),
    PiAc(PiAcSummary),
    Decoupling(DecouplingSummary),
    PdnTransient(PdnTransientSummary),
    Thermal(Box<ThermalSummary>),
    LoopInductance(LoopInductanceSummary),
}

impl<'de> Deserialize<'de> for AnalysisSummary {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        Ok(match kind_of::<D::Error>(&value)?.as_str() {
            "dc-drop" => Self::DcDrop(member(value)?),
            "pi-ac" => Self::PiAc(member(value)?),
            "decoupling" => Self::Decoupling(member(value)?),
            "pdn-transient" => Self::PdnTransient(member(value)?),
            "thermal" => Self::Thermal(Box::new(member(value)?)),
            "loop-inductance" => Self::LoopInductance(member(value)?),
            other => return Err(D::Error::unknown_variant(other, &ANALYSIS_KINDS)),
        })
    }
}

impl From<DcDropSummary> for AnalysisSummary {
    fn from(summary: DcDropSummary) -> Self {
        Self::DcDrop(summary)
    }
}

/// `AnalysisRealization`.
#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(untagged)]
pub enum AnalysisRealization {
    DcDrop(Box<DcDropRealization>),
    PiAc(PiAcRealization),
    Decoupling(DecouplingRealization),
    PdnTransient(PdnTransientRealization),
    Thermal(Box<ThermalRealization>),
    LoopInductance(LoopInductanceRealization),
}

impl<'de> Deserialize<'de> for AnalysisRealization {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        Ok(match kind_of::<D::Error>(&value)?.as_str() {
            "dc-drop" => Self::DcDrop(Box::new(member(value)?)),
            "pi-ac" => Self::PiAc(member(value)?),
            "decoupling" => Self::Decoupling(member(value)?),
            "pdn-transient" => Self::PdnTransient(member(value)?),
            "thermal" => Self::Thermal(Box::new(member(value)?)),
            "loop-inductance" => Self::LoopInductance(member(value)?),
            other => return Err(D::Error::unknown_variant(other, &ANALYSIS_KINDS)),
        })
    }
}

impl From<DcDropRealization> for AnalysisRealization {
    fn from(realization: DcDropRealization) -> Self {
        Self::DcDrop(Box::new(realization))
    }
}

/// A power-integrity analysis read as its kind's typed model. `dc-drop`
/// stays in [`Analysis`] with its settings read by the DC engine.
#[derive(Clone, Debug, PartialEq)]
pub enum AnalysisSpec {
    PiAc(PiAcAnalysis),
    Decoupling(DecouplingAnalysis),
    PdnTransient(PdnTransientAnalysis),
    Thermal(Box<ThermalAnalysis>),
    LoopInductance(LoopInductanceAnalysis),
}

impl Analysis {
    /// This analysis as its kind's typed model; `Ok(None)` for `dc-drop`.
    ///
    /// # Errors
    /// When the kind is unknown or the analysis does not match its kind's
    /// model, e.g. a required setting is missing.
    pub fn spec(&self) -> Result<Option<AnalysisSpec>, serde_json::Error> {
        let value = serde_json::to_value(self)?;
        Ok(Some(match self.kind.as_str() {
            "dc-drop" => return Ok(None),
            "pi-ac" => AnalysisSpec::PiAc(serde_json::from_value(value)?),
            "decoupling" => AnalysisSpec::Decoupling(serde_json::from_value(value)?),
            "pdn-transient" => AnalysisSpec::PdnTransient(serde_json::from_value(value)?),
            "thermal" => AnalysisSpec::Thermal(Box::new(serde_json::from_value(value)?)),
            "loop-inductance" => AnalysisSpec::LoopInductance(serde_json::from_value(value)?),
            other => {
                return Err(serde_json::Error::unknown_variant(other, &ANALYSIS_KINDS));
            }
        }))
    }
}
