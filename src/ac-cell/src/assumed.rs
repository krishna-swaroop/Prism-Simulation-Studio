//! The values a run puts in place of data the bundle does not state
//! (sim-adr-0016). [`Assumptions`] refuses a datum the bundle does state.

use crate::board::sheets::UNSTATED;
use prism_geometry::Geometry;
use prism_geometry::gaps::{self, Assumption, Assumptions};

/// The assumed values of a run on `geometry`: the copper's and the
/// dielectrics', and the plating when `unplated` barrels state none.
///
/// # Errors
/// An engine default for a datum the bundle states.
pub(crate) fn values(geometry: &Geometry<'_>, unplated: usize) -> Result<Vec<Assumption>, String> {
    let missing = geometry.missing();
    let mut a = Assumptions::of(&missing);
    let err = |e: gaps::StatedDatum| e.to_string();
    for field in [
        gaps::COPPER_CONDUCTIVITY,
        gaps::COPPER_REFERENCE_TEMPERATURE,
        gaps::DIELECTRIC_REFERENCE_FREQUENCY,
    ] {
        a.board_default(field).map_err(err)?;
    }
    for m in &missing {
        let value = match m.field {
            "relative_permittivity" => UNSTATED.0,
            "loss_tangent" => UNSTATED.1,
            _ => continue,
        };
        a.assume(&m.subject, m.field, value).map_err(err)?;
    }
    if unplated > 0 {
        a.note_missing("barrels", gaps::BARREL_PLATING);
        a.assume(
            "barrels",
            gaps::BARREL_PLATING,
            crate::policy::PLATING_M * 1e6,
        )
        .map_err(err)?;
    }
    Ok(a.made().to_vec())
}

#[cfg(test)]
mod tests {
    use super::values;
    use prism_bundle::EngineBundle;

    #[test]
    fn defaults_are_recorded_and_plating_only_where_a_barrel_lacks_it() {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/handcalc/mounted-capacitor/board.prism");
        let bytes = std::fs::read(p).unwrap();
        let bundle = EngineBundle::open(&bytes).unwrap();
        let of = |unplated: usize, field: &str| {
            values(&bundle.geometry().unwrap(), unplated)
                .unwrap()
                .iter()
                .find(|a| a.field == field)
                .map(|a| a.value)
        };
        assert_eq!(of(0, "copper_conductivity"), Some(5.8e7));
        assert_eq!(of(0, "dielectric_reference_frequency"), Some(1e9));
        assert_eq!(of(0, "plating_um"), None);
        assert_eq!(of(3, "plating_um"), Some(25.0));
    }
}
