//! Resolves an analysis's `DcDropSettings` into what this engine runs with,
//! recording every default it fills in and rejecting what it cannot do.

use crate::mesh::{PadAssociation, PadContact, ViaContact};
use crate::solve::{FAER_SPARSE_CHOLESKY, FAER_SPARSE_LU};
use serde_json::Value;
use sim_contracts::{
    DcCopperCleanupSettings, DcDropSettings, DcMeshSettings, DcTemperatureSettings,
    DcTerminalSettings, DcViaSettings, Defaults, LinearSolverSettings, LoweringSettings,
    OutputSettings, ResultWarning,
};

/// Engine default accuracy level.
pub const DEFAULT_ACCURACY_LEVEL: i32 = 1;
/// Engine default chord tolerance, micrometres.
pub const DEFAULT_CHORD_TOLERANCE_UM: f64 = 1.0;
/// Engine default series resistance of a source pad, ohms.
pub const DEFAULT_SOURCE_PIN_RESISTANCE_OHM: f64 = 1e-6;
/// Engine default barrel plating thickness, micrometres.
pub const DEFAULT_PLATING_UM: f64 = 25.0;
/// Engine default for `/mesh/convergence_tolerance`: stop once, for two
/// passes running, no drop moved by more than 3 % of the largest from one
/// pass to the next.
pub const DEFAULT_CONVERGENCE_TOLERANCE: f64 = 0.03;
/// Engine default number of adaptive solves.
pub const DEFAULT_ADAPTIVE_PASSES: i32 = 40;

/// Adaptive refinement as the setup asks for it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adaptive {
    pub max_passes: u32,
    pub target_error: Option<f64>,
    /// Stop once the drops moved less than this share of the largest drop
    /// from one pass to the next.
    pub convergence_tolerance: f64,
    pub refine_near_vias: bool,
    pub refine_near_terminals: bool,
}

/// A setting this engine cannot honour.
#[derive(Debug, thiserror::Error)]
#[error("unsupported configuration at {path}: {reason}")]
pub struct Unsupported {
    pub path: String,
    pub reason: String,
}

fn unsupported(path: &str, reason: &str) -> Unsupported {
    Unsupported {
        path: path.into(),
        reason: reason.into(),
    }
}

/// Settings as this engine runs them.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    pub accuracy_level: i32,
    pub chord_tolerance_m: f64,
    pub backend: String,
    pub drop_floating_islands: bool,
    /// Setup plating override, metres.
    pub plating_m: Option<f64>,
    pub source_pin_resistance_ohm: f64,
    pub pads: PadAssociation,
    pub vias: ViaContact,
    pub contact: PadContact,
    pub board_temperature_c: Option<f64>,
    /// `Some` when the mesh is refined adaptively.
    pub adaptive: Option<Adaptive>,
    pub via_classes: Vec<sim_contracts::DcViaClass>,
    pub via_currents: bool,
    pub fields: Vec<String>,
    /// The settings with every default filled in.
    pub settings: DcDropSettings,
    pub defaults: Defaults,
    pub warnings: Vec<ResultWarning>,
    /// The data the bundle does not state, as (subject, field) pairs: the
    /// only data the run may assume (`prism_geometry::gaps`).
    pub missing: Vec<(String, String)>,
}

struct Filler {
    defaults: Defaults,
    warnings: Vec<ResultWarning>,
}

impl Filler {
    fn take<T: Clone + Into<Value>>(&mut self, path: &str, given: &mut Option<T>, default: T) -> T {
        self.defaults.fill(path, given, default)
    }

    fn ignored(&mut self, path: &str, present: bool) {
        if present {
            self.warnings.push(ResultWarning {
                code: "setting-not-used".into(),
                message: format!(
                    "{path} does not apply to the cut-cell grid engine and was ignored"
                ),
                refs: Some(vec![path.into()]),
            });
        }
    }
}

/// Adaptive refinement settings; the pass limit and target only apply with it.
fn adaptive(f: &mut Filler, mesh: &mut DcMeshSettings) -> Option<Adaptive> {
    if !f.take("/mesh/adaptive", &mut mesh.adaptive, false) {
        f.ignored(
            "/mesh/max_adaptive_passes",
            mesh.max_adaptive_passes.is_some(),
        );
        f.ignored("/mesh/target_error", mesh.target_error.is_some());
        f.ignored(
            "/mesh/convergence_tolerance",
            mesh.convergence_tolerance.is_some(),
        );
        f.ignored("/mesh/refine_near_vias", mesh.refine_near_vias.is_some());
        f.ignored(
            "/mesh/refine_near_terminals",
            mesh.refine_near_terminals.is_some(),
        );
        return None;
    }
    let passes = f.take(
        "/mesh/max_adaptive_passes",
        &mut mesh.max_adaptive_passes,
        DEFAULT_ADAPTIVE_PASSES,
    );
    let convergence_tolerance = f.take(
        "/mesh/convergence_tolerance",
        &mut mesh.convergence_tolerance,
        DEFAULT_CONVERGENCE_TOLERANCE,
    );
    let refine_near_vias = f.take("/mesh/refine_near_vias", &mut mesh.refine_near_vias, true);
    let refine_near_terminals = f.take(
        "/mesh/refine_near_terminals",
        &mut mesh.refine_near_terminals,
        true,
    );
    Some(Adaptive {
        max_passes: u32::try_from(passes.max(1)).unwrap_or(1),
        target_error: mesh.target_error,
        convergence_tolerance,
        refine_near_vias,
        refine_near_terminals,
    })
}

type MeshChoice = (i32, Option<Adaptive>);

fn mesh(f: &mut Filler, mesh: &mut DcMeshSettings) -> Result<MeshChoice, Unsupported> {
    let adaptive = adaptive(f, mesh);
    f.ignored("/mesh/max_element_um", mesh.max_element_um.is_some());
    f.ignored("/mesh/min_element_um", mesh.min_element_um.is_some());
    f.ignored("/mesh/min_angle_deg", mesh.min_angle_deg.is_some());
    let level = f.take(
        "/mesh/accuracy_level",
        &mut mesh.accuracy_level,
        DEFAULT_ACCURACY_LEVEL,
    );
    if !(0..=16).contains(&level) {
        return Err(unsupported(
            "/mesh/accuracy_level",
            "accuracy level must be 0..=16",
        ));
    }
    Ok((level, adaptive))
}

fn solver(f: &mut Filler, solver: &mut LinearSolverSettings) -> Result<String, Unsupported> {
    let method = f.take(
        "/linear_solver/method",
        &mut solver.method,
        "direct".to_owned(),
    );
    if method != "direct" {
        return Err(unsupported(
            "/linear_solver/method",
            "only the direct sparse solve is available",
        ));
    }
    let backend = f.take(
        "/linear_solver/backend",
        &mut solver.backend,
        FAER_SPARSE_CHOLESKY.to_owned(),
    );
    if backend != FAER_SPARSE_CHOLESKY && backend != FAER_SPARSE_LU {
        return Err(unsupported(
            "/linear_solver/backend",
            "available backends: faer-sparse-cholesky, faer-sparse-lu",
        ));
    }
    f.ignored("/linear_solver/ordering", solver.ordering.is_some());
    f.ignored(
        "/linear_solver/preconditioner",
        solver.preconditioner.is_some(),
    );
    f.ignored("/linear_solver/tolerance", solver.tolerance.is_some());
    f.ignored(
        "/linear_solver/max_iterations",
        solver.max_iterations.is_some(),
    );
    Ok(backend)
}

/// What the terminal and via settings resolve to.
struct Contacts {
    pin_ohm: f64,
    pads: PadAssociation,
    vias: ViaContact,
    contact: PadContact,
}

fn terminals_and_vias(
    f: &mut Filler,
    terminals: &mut DcTerminalSettings,
    vias: &mut DcViaSettings,
) -> Result<Contacts, Unsupported> {
    let contact = f.take(
        "/terminals/contact",
        &mut terminals.contact,
        "ideal-pad".to_owned(),
    );
    let contact = PadContact::parse(&contact)
        .ok_or_else(|| unsupported("/terminals/contact", "unknown terminal contact"))?;
    let pin = f.take(
        "/terminals/source_pin_resistance_ohm",
        &mut terminals.source_pin_resistance_ohm,
        DEFAULT_SOURCE_PIN_RESISTANCE_OHM,
    );
    let association = f.take(
        "/terminals/pad_association",
        &mut terminals.pad_association,
        "touch".to_owned(),
    );
    let pads = PadAssociation::parse(&association)
        .ok_or_else(|| unsupported("/terminals/pad_association", "unknown pad association"))?;
    // The wall contact converges to the exact via-spreading drop; the land
    // contact stays about 6 % low at any pitch (sim-adr-0019).
    let barrel = f.take(
        "/vias/pad_to_barrel",
        &mut vias.pad_to_barrel,
        "annular-ring".to_owned(),
    );
    let via_contact = ViaContact::parse(&barrel)
        .ok_or_else(|| unsupported("/vias/pad_to_barrel", "unknown pad-to-barrel contact"))?;
    if vias.merge_arrays == Some(true) {
        return Err(unsupported(
            "/vias/merge_arrays",
            "via arrays are not merged by this engine",
        ));
    }
    Ok(Contacts {
        pin_ohm: pin,
        pads,
        vias: via_contact,
        contact,
    })
}

fn outputs(f: &mut Filler, outputs: &mut OutputSettings) -> (bool, Vec<String>) {
    f.ignored("/outputs/field_pitch_um", outputs.field_pitch_um.is_some());
    let fields = f.take(
        "/outputs/fields",
        &mut outputs.fields,
        vec![
            "voltage".to_owned(),
            "current-density".to_owned(),
            "power-density".to_owned(),
        ],
    );
    let via_currents = f.take("/outputs/via_currents", &mut outputs.via_currents, true);
    (via_currents, fields)
}

/// Resolves `raw` (the analysis's `settings`, possibly absent).
pub fn resolve(raw: Option<&Value>) -> Result<Resolved, Unsupported> {
    let mut settings: DcDropSettings = match raw {
        Some(value) => serde_json::from_value(value.clone()).map_err(|error| {
            unsupported(
                "/",
                &format!("settings do not match DcDropSettings: {error}"),
            )
        })?,
        None => DcDropSettings::default(),
    };
    let mut f = Filler {
        defaults: Defaults::default(),
        warnings: Vec::new(),
    };
    let (accuracy_level, adaptive) =
        mesh(&mut f, settings.mesh.get_or_insert_with(Default::default))?;
    let backend = solver(
        &mut f,
        settings.linear_solver.get_or_insert_with(Default::default),
    )?;
    let lowering: &mut LoweringSettings = settings.lowering.get_or_insert_with(Default::default);
    let chord_um = f.take(
        "/lowering/chord_tolerance_um",
        &mut lowering.chord_tolerance_um,
        DEFAULT_CHORD_TOLERANCE_UM,
    );
    f.ignored(
        "/lowering/min_feature_um",
        lowering.min_feature_um.is_some(),
    );
    let cleanup: &mut DcCopperCleanupSettings =
        settings.copper_cleanup.get_or_insert_with(Default::default);
    let drop_floating_islands = f.take(
        "/copper_cleanup/drop_floating_islands",
        &mut cleanup.drop_floating_islands,
        true,
    );
    f.ignored("/copper_cleanup/min_neck_um", cleanup.min_neck_um.is_some());
    let contacts = terminals_and_vias(
        &mut f,
        settings.terminals.get_or_insert_with(Default::default),
        settings.vias.get_or_insert_with(Default::default),
    )?;
    let plating_m = settings
        .vias
        .as_ref()
        .and_then(|v| v.plating_um)
        .map(|um| um * 1e-6);
    let (via_currents, fields) = outputs(
        &mut f,
        settings.outputs.get_or_insert_with(Default::default),
    );
    let temperature: &mut DcTemperatureSettings =
        settings.temperature.get_or_insert_with(Default::default);
    let board_temperature_c = temperature.board_c;
    if settings
        .engine_options
        .as_ref()
        .is_some_and(|o| !o.is_empty())
    {
        f.ignored("/engine_options", true);
    }
    Ok(Resolved {
        source_pin_resistance_ohm: contacts.pin_ohm,
        pads: contacts.pads,
        vias: contacts.vias,
        contact: contacts.contact,
        accuracy_level,
        chord_tolerance_m: chord_um * 1e-6,
        backend,
        drop_floating_islands,
        plating_m,
        board_temperature_c,
        adaptive,
        via_classes: settings
            .vias
            .as_ref()
            .and_then(|v| v.classes.clone())
            .unwrap_or_default(),
        via_currents,
        fields,
        settings,
        defaults: f.defaults,
        warnings: f.warnings,
        missing: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn empty_settings_fill_and_record_every_default() {
        let resolved = resolve(None).unwrap();
        assert_eq!(resolved.accuracy_level, 1);
        let paths: Vec<&str> = resolved
            .defaults
            .0
            .iter()
            .map(|d| d.path.as_str())
            .collect();
        for path in [
            "/mesh/accuracy_level",
            "/mesh/accuracy_level",
            "/linear_solver/backend",
            "/terminals/source_pin_resistance_ohm",
        ] {
            assert!(paths.contains(&path), "{path}");
        }
        let mesh = resolved.settings.mesh.as_ref().unwrap();
        assert_eq!(mesh.accuracy_level, Some(DEFAULT_ACCURACY_LEVEL));
    }

    #[test]
    fn given_settings_are_kept_and_not_recorded_as_defaults() {
        let raw = json!({"mesh": {"accuracy_level": 3, "adaptive": false}});
        let resolved = resolve(Some(&raw)).unwrap();
        assert_eq!(resolved.accuracy_level, 3);
        assert!(
            !resolved
                .defaults
                .0
                .iter()
                .any(|d| d.path.starts_with("/mesh/"))
        );
    }

    #[test]
    fn unsupported_choices_are_typed_errors() {
        for raw in [
            json!({"linear_solver": {"method": "iterative"}}),
            json!({"linear_solver": {"backend": "other"}}),
            json!({"terminals": {"contact": "spread"}}),
            json!({"vias": {"pad_to_barrel": "barrel-only"}}),
            json!({"terminals": {"pad_association": "nearest"}}),
        ] {
            assert!(resolve(Some(&raw)).is_err(), "{raw}");
        }
        let ignored = resolve(Some(&json!({"mesh": {"max_element_um": 50.0}}))).unwrap();
        assert_eq!(ignored.warnings.len(), 1);
    }

    #[test]
    fn adaptive_refinement_records_its_pass_limit() {
        let off = resolve(Some(&json!({"mesh": {"target_error": 0.01}}))).unwrap();
        assert!(off.adaptive.is_none());
        assert_eq!(
            off.warnings.len(),
            1,
            "target_error without adaptive is ignored"
        );
        let on = resolve(Some(
            &json!({"mesh": {"adaptive": true, "target_error": 0.01}}),
        ))
        .unwrap();
        assert_eq!(
            on.adaptive,
            Some(Adaptive {
                max_passes: DEFAULT_ADAPTIVE_PASSES as u32,
                target_error: Some(0.01),
                convergence_tolerance: DEFAULT_CONVERGENCE_TOLERANCE,
                refine_near_vias: true,
                refine_near_terminals: true,
            })
        );
        assert!(
            on.defaults
                .0
                .iter()
                .any(|d| d.path == "/mesh/max_adaptive_passes")
        );
        assert!(
            on.defaults
                .0
                .iter()
                .any(|d| d.path == "/mesh/convergence_tolerance")
        );
        let fine = resolve(Some(
            &json!({"mesh": {"adaptive": true, "convergence_tolerance": 0.01}}),
        ))
        .unwrap();
        assert_eq!(fine.adaptive.map(|a| a.convergence_tolerance), Some(0.01));
    }
}
