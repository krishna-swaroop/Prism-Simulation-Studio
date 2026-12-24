//! Each stack slice's thermal material: what the setup gives, else the
//! engine's named defaults, each recorded and warned about by slice.
//!
//! A conductor slice's properties are its copper's; the resin between its
//! copper takes the nearest laminate's.

use crate::assemble::{Base, Materials, Mixing};
use crate::board::ThermalBoard;
use crate::error::ThermalError;
use crate::stack::RowKind;
use dc_grid::settings::DEFAULT_PLATING_UM;
use sim_contracts::{
    Defaults, ResultWarning, SimSetup, SliceThermal, ThermalSliceRealization, split_ref,
};
use std::collections::BTreeMap;

/// Copper: annealed copper conducts about 400 W/(m K) at board temperatures;
/// foil and plating, a little less pure, 385.
pub const COPPER_K_W_PER_MK: f64 = 385.0;
/// Copper, 8 933 kg/m^3 times 385 J/(kg K).
pub const COPPER_RHO_C_J_PER_M3K: f64 = 3.44e6;
/// Glass-epoxy laminate: through the glass cloth 0.3; along it 0.6 to 0.9,
/// which is not assumed, so a board without laminate data reads warm.
pub const LAMINATE_K_W_PER_MK: f64 = 0.3;
/// Laminate, 1 850 kg/m^3 times 1 200 J/(kg K).
pub const LAMINATE_RHO_C_J_PER_M3K: f64 = 2.2e6;
/// Solder mask: an unfilled epoxy.
pub const MASK_K_W_PER_MK: f64 = 0.2;
/// Solder mask, 1 400 kg/m^3 times 1 400 J/(kg K).
pub const MASK_RHO_C_J_PER_M3K: f64 = 2.0e6;

/// A slice's material and where it came from.
#[derive(Clone, Debug, PartialEq)]
struct Slice {
    base: Base,
    given: bool,
}

/// The board's thermal materials, by slice.
#[derive(Clone, Debug)]
pub struct SliceMaterials {
    slices: BTreeMap<String, Slice>,
    /// Emissivity of the top and bottom slice, when the setup gives them.
    pub emissivity: [Option<f64>; 2],
    pub plating_m: f64,
    pub defaults: Defaults,
    pub warnings: Vec<ResultWarning>,
}

fn default_of(kind: RowKind) -> (f64, f64, &'static str) {
    match kind {
        RowKind::Conductor => (COPPER_K_W_PER_MK, COPPER_RHO_C_J_PER_M3K, "copper"),
        RowKind::Dielectric => (LAMINATE_K_W_PER_MK, LAMINATE_RHO_C_J_PER_M3K, "laminate"),
        RowKind::SolderMask => (MASK_K_W_PER_MK, MASK_RHO_C_J_PER_M3K, "solder mask"),
    }
}

/// Resolves the materials of `board` (before its laminate is split) from
/// `setup`; `plating_m` is the DC analysis's barrel plating, which then
/// holds on every barrel as it does there. Applies the setup's copper
/// thicknesses to the board's rows.
///
/// # Errors
/// Thermal materials that do not read as the contract's, or a conductivity
/// that is not positive.
pub fn resolve(
    board: &mut ThermalBoard,
    setup: &SimSetup,
    plating_m: Option<f64>,
) -> Result<SliceMaterials, ThermalError> {
    let given: BTreeMap<String, SliceThermal> = setup
        .slice_thermals()
        .map_err(|e| ThermalError::Input(format!("materials.slices: {e}")))?;
    let given = |slice: &str| {
        given
            .iter()
            .find(|(key, _)| split_ref(key).is_some_and(|(_, s)| s == slice))
            .map(|(_, thermal)| thermal)
    };
    let mut out = SliceMaterials {
        slices: BTreeMap::new(),
        emissivity: [board.rows.first(), board.rows.last()]
            .map(|row| given(&row?.key).and_then(|t| t.emissivity)),
        plating_m: DEFAULT_PLATING_UM * 1e-6,
        defaults: Defaults::default(),
        warnings: Vec::new(),
    };
    let mut assumed: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for row in &board.rows {
        let path = format!(
            "/materials/slices/{}:{}/thermal",
            setup.bundle.board_id, row.key
        );
        let (slice, typical) = out.slice(row.kind, given(&row.key), &path);
        if let Some(typical) = typical {
            assumed.entry(typical).or_default().push(row.key.clone());
        }
        if !(slice.base.k_xy > 0.0 && slice.base.k_z > 0.0 && slice.base.rho_c > 0.0) {
            return Err(ThermalError::Input(format!(
                "slice {}: thermal conductivity and heat capacity must be positive",
                row.key
            )));
        }
        out.slices.insert(row.key.clone(), slice);
    }
    out.warnings
        .extend(assumed.into_iter().map(|(typical, slices)| ResultWarning {
            code: "thermal-material-assumed".into(),
            message: format!(
                "the setup gives no thermal data for {}; {typical}",
                slices.join(", ")
            ),
            refs: Some(slices),
        }));
    thicknesses(board, setup);
    out.barrels(board, plating_m);
    out.left_out(board);
    Ok(out)
}

/// The setup's copper thickness in place of the stack's, as in the DC engine.
fn thicknesses(board: &mut ThermalBoard, setup: &SimSetup) {
    let materials = setup.other.get("materials");
    let slices = materials.and_then(|m| m.get("slices"));
    for (key, slice) in slices.and_then(|s| s.as_object()).into_iter().flatten() {
        let um = slice
            .pointer("/conductor/thickness_um")
            .and_then(serde_json::Value::as_f64);
        let row = board
            .rows
            .iter_mut()
            .find(|r| split_ref(key).is_some_and(|(_, s)| s == r.key));
        if let (Some(um), Some(row)) = (um, row) {
            row.thickness_m = um * 1e-6;
        }
    }
}

impl SliceMaterials {
    /// The slice's material, and what typical values stand in for the
    /// setup's, if any do.
    fn slice(
        &mut self,
        kind: RowKind,
        given: Option<&SliceThermal>,
        path: &str,
    ) -> (Slice, Option<String>) {
        let (k, rho_c, name) = default_of(kind);
        let mut assumed = Vec::new();
        let mut take = |field: &str, unit: &str, value: Option<f64>, default: f64| {
            value.unwrap_or_else(|| {
                self.defaults.note(format!("{path}/{field}"), default);
                assumed.push(format!("{default} {unit}"));
                default
            })
        };
        let k_xy = take(
            "conductivity_w_per_mk",
            "W/(m K)",
            given.and_then(|g| g.conductivity_w_per_mk),
            k,
        );
        let rho_c = take(
            "volumetric_heat_capacity_j_per_m3k",
            "J/(m^3 K)",
            given.and_then(|g| g.volumetric_heat_capacity_j_per_m3k),
            rho_c,
        );
        let typical = (!assumed.is_empty())
            .then(|| format!("typical {name} was used ({})", assumed.join(", ")));
        let slice = Slice {
            base: Base {
                k_xy,
                k_z: given
                    .and_then(|g| g.conductivity_z_w_per_mk)
                    .unwrap_or(k_xy),
                rho_c,
            },
            given: assumed.is_empty(),
        };
        (slice, typical)
    }

    fn barrels(&mut self, board: &mut ThermalBoard, plating_m: Option<f64>) {
        for barrel in &mut board.barrels {
            barrel.plating_m = plating_m.or(barrel.plating_m);
        }
        if board.barrels.iter().any(|b| b.plating_m.is_none()) {
            self.defaults.note("/vias/plating_um", DEFAULT_PLATING_UM);
        }
        let filled = board.barrels.iter().filter(|b| b.filled);
        let holes: Vec<String> = filled.map(|b| format!("hole:{}", b.hole)).collect();
        if !holes.is_empty() {
            self.warnings.push(ResultWarning {
                code: "via-fill-not-modelled".into(),
                message: format!(
                    "{} filled hole(s) conduct heat through their plating only",
                    holes.len()
                ),
                refs: Some(holes),
            });
        }
    }

    /// What of the board is not in the model.
    fn left_out(&mut self, board: &ThermalBoard) {
        if !board.notes.surface_masks.is_empty() {
            self.warnings.push(ResultWarning {
                code: "solder-mask-left-out".into(),
                message: "the stackup gives this solder mask no thickness, so it is not in the \
                          model"
                    .into(),
                refs: Some(board.notes.surface_masks.clone()),
            });
        }
        if board.notes.unnetted_copper > 0 {
            self.warnings.push(ResultWarning {
                code: "copper-without-net-left-out".into(),
                message: format!(
                    "{} copper shape(s) without a net spread no heat in the model",
                    board.notes.unnetted_copper
                ),
                refs: None,
            });
        }
    }

    /// The assembly's materials for `board`, its laminate split or not.
    #[must_use]
    pub fn on(&self, board: &ThermalBoard) -> Materials {
        let of = |i: usize| self.slices.get(board.rows[i].slice()).map(|s| s.base);
        let copper = Base {
            k_xy: COPPER_K_W_PER_MK,
            k_z: COPPER_K_W_PER_MK,
            rho_c: COPPER_RHO_C_J_PER_M3K,
        };
        let laminate = Base {
            k_xy: LAMINATE_K_W_PER_MK,
            k_z: LAMINATE_K_W_PER_MK,
            rho_c: LAMINATE_RHO_C_J_PER_M3K,
        };
        let rows = board.rows.len();
        let resin = |i: usize| {
            (0..rows)
                .filter(|&j| board.rows[j].kind == RowKind::Dielectric)
                .min_by_key(|&j| j.abs_diff(i))
                .and_then(of)
                .unwrap_or(laminate)
        };
        let conductor = |i: usize| board.rows[i].kind == RowKind::Conductor;
        Materials {
            copper_k: COPPER_K_W_PER_MK,
            copper_rho_c: COPPER_RHO_C_J_PER_M3K,
            copper: (0..rows)
                .map(|i| of(i).filter(|_| conductor(i)).unwrap_or(copper))
                .collect(),
            base: (0..rows)
                .map(|i| if conductor(i) { None } else { of(i) }.unwrap_or_else(|| resin(i)))
                .collect(),
            plating_m: self.plating_m,
            fill_k: None,
            mixing: Mixing::FaceCoverage,
        }
    }

    /// The slices as the run solved them: `whole` the stack, `split` the
    /// mesh's rows.
    #[must_use]
    pub fn realized(
        &self,
        whole: &ThermalBoard,
        split: &ThermalBoard,
    ) -> Vec<ThermalSliceRealization> {
        whole
            .rows
            .iter()
            .filter_map(|row| {
                let slice = self.slices.get(&row.key)?;
                let rows = split.rows.iter().filter(|r| r.slice() == row.key).count();
                Some(ThermalSliceRealization {
                    slice_key: row.key.clone(),
                    kind: match row.kind {
                        RowKind::Conductor => "conductor",
                        RowKind::Dielectric => "dielectric",
                        RowKind::SolderMask => "solder-mask",
                    }
                    .into(),
                    thickness_m: row.thickness_m,
                    rows: u32::try_from(rows).unwrap_or(u32::MAX),
                    conductivity_w_per_mk: slice.base.k_xy,
                    conductivity_z_w_per_mk: slice.base.k_z,
                    volumetric_heat_capacity_j_per_m3k: slice.base.rho_c,
                    source: if slice.given {
                        "setup"
                    } else {
                        "engine-default"
                    }
                    .into(),
                })
            })
            .collect()
    }
}
