//! What the bundle does not state, and the values engines put in its place.
//!
//! [`crate::Geometry::missing`] lists every datum the materialization does
//! not state. An engine that needs one takes it from the setup, or else
//! assumes the engine default (`engine_default`) through
//! [`Assumptions`], which refuses to assume a datum the bundle states and
//! records each assumed value once, for the result's `realization`
//! (sim-adr-0016).

use std::collections::BTreeSet;

/// Subject of the board-level gaps in [`MissingDatum::subject`].
pub const BOARD_SUBJECT: &str = "board";

/// Copper conductivity at the reference temperature, S/m.
pub const COPPER_CONDUCTIVITY: &str = "copper_conductivity";
/// Temperature at which the copper conductivity holds, degrees C.
pub const COPPER_REFERENCE_TEMPERATURE: &str = "copper_reference_temperature";
/// Temperature coefficient of copper resistivity, per K.
pub const COPPER_TEMPERATURE_COEFFICIENT: &str = "copper_temperature_coefficient";
/// Frequency at which the stack's dielectric values hold, Hz.
pub const DIELECTRIC_REFERENCE_FREQUENCY: &str = "dielectric_reference_frequency";
/// Plating thickness of barrels, um: missing where a hole states none.
pub const BARREL_PLATING: &str = "plating_um";
/// Board data no bundle carries today; always listed.
pub const BOARD_GAPS: &[&str] = &[
    COPPER_CONDUCTIVITY,
    COPPER_REFERENCE_TEMPERATURE,
    COPPER_TEMPERATURE_COEFFICIENT,
    DIELECTRIC_REFERENCE_FREQUENCY,
];

/// Annealed copper, S/m (the engines' default since the DC engine).
pub const DEFAULT_COPPER_CONDUCTIVITY_S_PER_M: f64 = 5.8e7;
/// Temperature [`DEFAULT_COPPER_CONDUCTIVITY_S_PER_M`] holds at, degrees C.
pub const DEFAULT_COPPER_REFERENCE_TEMPERATURE_C: f64 = 20.0;
/// Temperature coefficient of resistivity of copper, per K.
pub const DEFAULT_COPPER_TEMPERATURE_COEFFICIENT_PER_K: f64 = 0.00393;
/// Reference frequency of datasheet dielectric values, Hz.
pub const DEFAULT_DIELECTRIC_REFERENCE_FREQUENCY_HZ: f64 = 1e9;

/// The engine default of board datum `field`. Data without one (dielectric
/// constants, thicknesses) are never assumed; the setup must give them.
fn engine_default(field: &str) -> Option<f64> {
    match field {
        COPPER_CONDUCTIVITY => Some(DEFAULT_COPPER_CONDUCTIVITY_S_PER_M),
        COPPER_REFERENCE_TEMPERATURE => Some(DEFAULT_COPPER_REFERENCE_TEMPERATURE_C),
        COPPER_TEMPERATURE_COEFFICIENT => Some(DEFAULT_COPPER_TEMPERATURE_COEFFICIENT_PER_K),
        DIELECTRIC_REFERENCE_FREQUENCY => Some(DEFAULT_DIELECTRIC_REFERENCE_FREQUENCY_HZ),
        _ => None,
    }
}

/// One datum the bundle does not state. Its presence in a missing list is
/// the "assumed" flag: whatever the engine uses in its place must come
/// from the setup or be recorded as assumed.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MissingDatum {
    /// What it is about: a slice key, a reference designator, `REF.PIN`,
    /// or [`BOARD_SUBJECT`].
    pub subject: String,
    /// The field, as the contract names it (`thickness_nm`,
    /// `relative_permittivity`, [`COPPER_CONDUCTIVITY`], ...).
    pub field: &'static str,
}

/// A value an engine assumed for a datum neither the bundle nor the setup
/// states.
#[derive(Clone, Debug, PartialEq)]
pub struct Assumption {
    /// As [`MissingDatum::subject`].
    pub subject: String,
    /// As [`MissingDatum::field`].
    pub field: String,
    /// The value used.
    pub value: f64,
}

impl Assumption {
    /// Where the value stands in a result's realization, a JSON Pointer:
    /// copper's in the setup's conductor members, a slice's under its key.
    #[must_use]
    pub fn path(&self) -> String {
        match self.field.as_str() {
            COPPER_CONDUCTIVITY => "/materials/conductor/conductivity_s_per_m".into(),
            COPPER_REFERENCE_TEMPERATURE => "/materials/conductor/reference_temperature_c".into(),
            COPPER_TEMPERATURE_COEFFICIENT => {
                "/materials/conductor/temperature_coefficient_per_k".into()
            }
            DIELECTRIC_REFERENCE_FREQUENCY => "/materials/dielectric/reference_frequency_hz".into(),
            BARREL_PLATING => "/vias/plating_um".into(),
            field => format!("/materials/slices/{}/{field}", self.subject),
        }
    }
}

/// An engine was about to assume a datum the bundle states.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[error(
    "the bundle states {field} of {subject}, which this engine does not read; it will not assume it"
)]
pub struct StatedDatum {
    /// As [`MissingDatum::subject`].
    pub subject: String,
    /// As [`MissingDatum::field`].
    pub field: String,
}

/// The data a run may assume, and what it did assume, each once.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Assumptions {
    missing: BTreeSet<(String, String)>,
    made: Vec<Assumption>,
}

impl Assumptions {
    /// Assumptions over `missing`, as (subject, field) pairs.
    pub fn new<'m>(missing: impl IntoIterator<Item = (&'m str, &'m str)>) -> Self {
        Self {
            missing: missing
                .into_iter()
                .map(|(s, f)| (s.to_owned(), f.to_owned()))
                .collect(),
            made: Vec::new(),
        }
    }

    /// Assumptions over a reader's missing list.
    #[must_use]
    pub fn of(missing: &[MissingDatum]) -> Self {
        Self::new(missing.iter().map(|m| (m.subject.as_str(), m.field)))
    }

    /// Adds a datum the engine found missing itself.
    pub fn note_missing(&mut self, subject: &str, field: &str) {
        self.missing.insert((subject.to_owned(), field.to_owned()));
    }

    /// Whether `field` of `subject` is unstated.
    #[must_use]
    pub fn is_missing(&self, subject: &str, field: &str) -> bool {
        self.missing
            .contains(&(subject.to_owned(), field.to_owned()))
    }

    /// `value` stands in for `field` of `subject`: recorded the first
    /// time, returned every time.
    ///
    /// # Errors
    /// [`StatedDatum`] when the bundle states the datum.
    pub fn assume(&mut self, subject: &str, field: &str, value: f64) -> Result<f64, StatedDatum> {
        if !self.is_missing(subject, field) {
            return Err(StatedDatum {
                subject: subject.to_owned(),
                field: field.to_owned(),
            });
        }
        if !self
            .made
            .iter()
            .any(|a| a.subject == subject && a.field == field)
        {
            self.made.push(Assumption {
                subject: subject.to_owned(),
                field: field.to_owned(),
                value,
            });
        }
        Ok(value)
    }

    /// The engine default of board datum `field`, assumed through [`Self::assume`]. A field without a default is
    /// reported as stated: it is never assumed.
    ///
    /// # Errors
    /// As [`Self::assume`].
    pub fn board_default(&mut self, field: &str) -> Result<f64, StatedDatum> {
        let Some(value) = engine_default(field) else {
            return Err(StatedDatum {
                subject: BOARD_SUBJECT.to_owned(),
                field: field.to_owned(),
            });
        };
        self.assume(BOARD_SUBJECT, field, value)
    }

    /// Every value assumed, in the order first assumed.
    #[must_use]
    pub fn made(&self) -> &[Assumption] {
        &self.made
    }
}

fn push(out: &mut Vec<MissingDatum>, subject: &str, field: &'static str, absent: bool) {
    if absent {
        out.push(MissingDatum {
            subject: subject.to_owned(),
            field,
        });
    }
}

/// Every datum the header does not state, sorted: [`BOARD_GAPS`], and per
/// stack slice the thickness of body slices and the dielectric constants of
/// dielectrics.
pub(crate) fn of_stack(stack: &crate::model::Stack) -> Vec<MissingDatum> {
    use crate::model::SliceRole;
    let mut out = Vec::new();
    for field in BOARD_GAPS {
        push(&mut out, BOARD_SUBJECT, field, true);
    }
    for slice in &stack.slices {
        let body = matches!(
            slice.role,
            SliceRole::Conductor | SliceRole::Dielectric | SliceRole::SolderMask
        );
        let key = &slice.key;
        push(
            &mut out,
            key,
            "thickness_nm",
            body && slice.thickness_nm.is_none(),
        );
        if slice.role == SliceRole::Dielectric {
            let permittivity = slice.relative_permittivity.is_none();
            push(&mut out, key, "relative_permittivity", permittivity);
            push(&mut out, key, "loss_tangent", slice.loss_tangent.is_none());
        }
    }
    out.sort();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::{
        Assumptions, BOARD_GAPS, BOARD_SUBJECT, COPPER_CONDUCTIVITY,
        DEFAULT_COPPER_CONDUCTIVITY_S_PER_M, MissingDatum,
    };

    fn board_gaps() -> Vec<MissingDatum> {
        BOARD_GAPS
            .iter()
            .map(|field| MissingDatum {
                subject: BOARD_SUBJECT.to_owned(),
                field,
            })
            .collect()
    }

    #[test]
    fn each_assumed_value_is_recorded_once() {
        let mut assumptions = Assumptions::of(&board_gaps());
        for _ in 0..3 {
            assert_eq!(
                assumptions.board_default(COPPER_CONDUCTIVITY),
                Ok(DEFAULT_COPPER_CONDUCTIVITY_S_PER_M)
            );
        }
        assert_eq!(assumptions.made().len(), 1);
        assert_eq!(assumptions.made()[0].field, COPPER_CONDUCTIVITY);
    }

    #[test]
    fn stated_data_and_data_without_a_default_are_not_assumed() {
        let mut assumptions = Assumptions::of(&board_gaps());
        // A datum an engine finds missing itself, such as a hole's plating.
        let plating = "plating_thickness_nm";
        assert!(assumptions.assume("hole 3", plating, 18e3).is_err());
        assumptions.note_missing("hole 3", plating);
        assert_eq!(assumptions.assume("hole 3", plating, 18e3), Ok(18e3));
        assert!(assumptions.board_default("loss_tangent").is_err());
        assert!(
            Assumptions::default()
                .board_default(COPPER_CONDUCTIVITY)
                .is_err()
        );
    }
}
