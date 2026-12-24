//! Conductor material per slice: thickness, resistivity at temperature,
//! and the effective resistivity-like coefficient the stencil uses.

use prism_geometry::gaps::{self, Assumptions, StatedDatum};
use serde::Deserialize;
use std::collections::BTreeMap;

/// Temperature the default conductivity holds at, degrees C.
pub const DEFAULT_REFERENCE_TEMPERATURE_C: f64 = gaps::DEFAULT_COPPER_REFERENCE_TEMPERATURE_C;
/// Engine default temperature coefficient of resistivity for copper, per K.
pub const DEFAULT_TEMPERATURE_COEFFICIENT_PER_K: f64 =
    gaps::DEFAULT_COPPER_TEMPERATURE_COEFFICIENT_PER_K;

/// `1 + coefficient * (board - reference)`.
#[must_use]
pub fn temperature_factor(coefficient_per_k: f64, board_c: f64, reference_c: f64) -> f64 {
    1.0 + coefficient_per_k * (board_c - reference_c)
}

/// Where a value came from (`RealizedSource` in the result contract).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    Setup,
    Bundle,
    EngineDefault,
}

impl Origin {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Setup => "setup",
            Self::Bundle => "bundle",
            Self::EngineDefault => "engine-default",
        }
    }
}

/// Resolved conductor of one slice.
#[derive(Clone, Debug, PartialEq)]
pub struct Conductor {
    pub slice_key: String,
    pub thickness_m: f64,
    pub thickness_origin: Origin,
    pub base_resistivity_ohm_m: f64,
    pub resistivity_origin: Origin,
    pub reference_temperature_c: f64,
    pub temperature_coefficient_per_k: f64,
    pub board_temperature_c: f64,
    pub temperature_factor: f64,
    pub effective_resistivity_ohm_m: f64,
}

impl Conductor {
    /// `rho / t`, ohms per square.
    #[must_use]
    pub fn sheet_resistance_ohm_per_sq(&self) -> f64 {
        self.effective_resistivity_ohm_m / self.thickness_m
    }
}

/// `ConductorOverride` from the setup.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct ConductorOverride {
    pub conductivity_s_per_m: Option<f64>,
    pub reference_temperature_c: Option<f64>,
    pub temperature_coefficient_per_k: Option<f64>,
    pub thickness_um: Option<f64>,
}

/// `SliceMaterial` from the setup.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct SliceMaterial {
    pub material: Option<String>,
    pub conductor: Option<ConductorOverride>,
}

/// `SetupMaterials`, as far as this engine reads it.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct SetupMaterials {
    #[serde(default)]
    pub slices: BTreeMap<String, SliceMaterial>,
}

/// Inputs to [`resolve`] for one slice.
pub struct SliceInput<'a> {
    pub slice_key: &'a str,
    pub stack_thickness_m: Option<f64>,
    pub setup: Option<&'a SliceMaterial>,
    pub board_temperature_c: f64,
}

/// A conductor that cannot be resolved.
#[derive(Debug, thiserror::Error)]
#[error("slice {0} has no thickness in the stackup or the setup")]
pub struct MissingThickness(pub String);

/// Why a conductor cannot be resolved.
#[derive(Debug, thiserror::Error)]
pub enum MaterialError {
    #[error(transparent)]
    Thickness(#[from] MissingThickness),
    #[error(transparent)]
    Stated(#[from] StatedDatum),
    #[error("slice {0}: the resistivity at the board temperature is not positive")]
    NotPositive(String),
}

/// The copper the run-wide plating uses: the engine-default conductivity,
/// temperature coefficient and reference temperature, assumed.
///
/// # Errors
/// When the bundle states one of them.
pub fn default_copper(assumptions: &mut Assumptions) -> Result<(f64, f64, f64), StatedDatum> {
    Ok((
        assumptions.board_default(gaps::COPPER_CONDUCTIVITY)?,
        assumptions.board_default(gaps::COPPER_TEMPERATURE_COEFFICIENT)?,
        assumptions.board_default(gaps::COPPER_REFERENCE_TEMPERATURE)?,
    ))
}

/// Resolves one conductor slice; a value neither the setup nor the bundle
/// gives is the engine default, assumed through `assumptions`.
pub fn resolve(
    input: &SliceInput<'_>,
    assumptions: &mut Assumptions,
) -> Result<Conductor, MaterialError> {
    let conductor = input
        .setup
        .and_then(|m| m.conductor.clone())
        .unwrap_or_default();
    let (thickness_m, thickness_origin) = match (conductor.thickness_um, input.stack_thickness_m) {
        (Some(um), _) => (um * 1e-6, Origin::Setup),
        (None, Some(m)) => (m, Origin::Bundle),
        (None, None) => return Err(MissingThickness(input.slice_key.to_owned()).into()),
    };
    let (conductivity, resistivity_origin) = match conductor.conductivity_s_per_m {
        Some(s) => (s, Origin::Setup),
        None => (
            assumptions.board_default(gaps::COPPER_CONDUCTIVITY)?,
            Origin::EngineDefault,
        ),
    };
    let reference = match conductor.reference_temperature_c {
        Some(c) => c,
        None => assumptions.board_default(gaps::COPPER_REFERENCE_TEMPERATURE)?,
    };
    let coefficient = match conductor.temperature_coefficient_per_k {
        Some(k) => k,
        None => assumptions.board_default(gaps::COPPER_TEMPERATURE_COEFFICIENT)?,
    };
    let base = 1.0 / conductivity;
    let factor = temperature_factor(coefficient, input.board_temperature_c, reference);
    let effective = base * factor;
    if effective.is_nan() || effective <= 0.0 {
        return Err(MaterialError::NotPositive(input.slice_key.to_owned()));
    }
    Ok(Conductor {
        slice_key: input.slice_key.to_owned(),
        thickness_m,
        thickness_origin,
        base_resistivity_ohm_m: base,
        resistivity_origin,
        reference_temperature_c: reference,
        temperature_coefficient_per_k: coefficient,
        board_temperature_c: input.board_temperature_c,
        temperature_factor: factor,
        effective_resistivity_ohm_m: effective,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temperature_factor_is_linear_about_the_reference() {
        assert_eq!(temperature_factor(0.004, 20.0, 20.0), 1.0);
        assert!((temperature_factor(0.004, 70.0, 20.0) - 1.2).abs() < 1e-12);
    }

    #[test]
    fn setup_overrides_win_and_sources_are_recorded() {
        let setup = SliceMaterial {
            material: None,
            conductor: Some(ConductorOverride {
                conductivity_s_per_m: Some(5e7),
                reference_temperature_c: Some(25.0),
                temperature_coefficient_per_k: Some(0.004),
                thickness_um: Some(70.0),
            }),
        };
        let missing = gaps::BOARD_GAPS.iter().map(|f| (gaps::BOARD_SUBJECT, *f));
        let mut assumptions = Assumptions::new(missing);
        let resolved = resolve(
            &SliceInput {
                slice_key: "copper.top",
                stack_thickness_m: Some(35e-6),
                setup: Some(&setup),
                board_temperature_c: 75.0,
            },
            &mut assumptions,
        )
        .unwrap();
        assert!(assumptions.made().is_empty(), "the setup gave every value");
        assert_eq!(resolved.thickness_m, 70e-6);
        assert_eq!(resolved.thickness_origin, Origin::Setup);
        assert_eq!(resolved.resistivity_origin, Origin::Setup);
        assert!((resolved.temperature_factor - 1.2).abs() < 1e-12);
        let input = |slice_key, stack_thickness_m| SliceInput {
            slice_key,
            stack_thickness_m,
            setup: None,
            board_temperature_c: 20.0,
        };
        let defaults = resolve(&input("copper.top", Some(35e-6)), &mut assumptions).unwrap();
        assert_eq!(defaults.thickness_origin, Origin::Bundle);
        assert_eq!(defaults.resistivity_origin, Origin::EngineDefault);
        // A second slice on defaults records nothing new.
        resolve(&input("copper.bottom", Some(35e-6)), &mut assumptions).unwrap();
        let assumed: Vec<&str> = assumptions
            .made()
            .iter()
            .map(|a| a.field.as_str())
            .collect();
        assert_eq!(
            assumed,
            [
                gaps::COPPER_CONDUCTIVITY,
                gaps::COPPER_REFERENCE_TEMPERATURE,
                gaps::COPPER_TEMPERATURE_COEFFICIENT
            ]
        );
        assert!(resolve(&input("copper.in1", None), &mut assumptions).is_err());
        // Data the bundle states are never assumed.
        let mut none = Assumptions::default();
        assert!(matches!(
            resolve(&input("copper.top", Some(35e-6)), &mut none),
            Err(MaterialError::Stated(_))
        ));
    }
}
