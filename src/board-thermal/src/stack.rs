//! Stack rows: the vertical discretisation, one row per conductor
//! slice and per dielectric slice in stack order, plus solder mask where
//! the stack gives it a thickness. A mask without a thickness is a surface
//! resistance, not a row, and is listed apart.

use crate::error::ThermalError;
use board_model::NM_PER_M;
use prism_geometry::model::{SliceRole, Stack};

/// What a row is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RowKind {
    /// A copper slice: copper where the board has it, resin elsewhere.
    Conductor,
    /// A laminate slice.
    Dielectric,
    /// Solder mask with a stated thickness.
    SolderMask,
}

/// One row of the stack.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Row {
    /// Stack slice key.
    pub key: String,
    pub kind: RowKind,
    /// Thickness, metres.
    pub thickness_m: f64,
}

impl Row {
    /// The stack slice the row belongs to: its key without the `#k` of a
    /// split laminate.
    #[must_use]
    pub fn slice(&self) -> &str {
        self.key
            .split_once('#')
            .map_or(&self.key, |(slice, _)| slice)
    }
}

/// The rows and what the stack holds besides them.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StackRows {
    /// Top to bottom.
    pub rows: Vec<Row>,
    /// Solder mask slices without a thickness: surface resistances.
    pub surface_masks: Vec<String>,
    /// Slices that are neither rows nor masks (paste, silkscreen, flex
    /// build-up), by key; not part of the thermal model.
    pub skipped: Vec<String>,
}

/// The rows of `stack` in stack order.
///
/// # Errors
/// [`ThermalError::NoThickness`] when a conductor or dielectric slice has
/// no thickness; [`ThermalError::EmptyStack`] when there is no such slice.
pub fn rows(stack: &Stack) -> Result<StackRows, ThermalError> {
    let mut slices: Vec<_> = stack.slices.iter().collect();
    slices.sort_by_key(|s| s.order);
    let mut out = StackRows::default();
    for slice in slices {
        let thickness_m = slice.thickness_nm.as_ref().map(|t| t.0 as f64 / NM_PER_M);
        let kind = match slice.role {
            SliceRole::Conductor => RowKind::Conductor,
            SliceRole::Dielectric => RowKind::Dielectric,
            SliceRole::SolderMask if thickness_m.is_some_and(|t| t > 0.0) => RowKind::SolderMask,
            SliceRole::SolderMask => {
                out.surface_masks.push(slice.key.clone());
                continue;
            }
            _ => {
                out.skipped.push(slice.key.clone());
                continue;
            }
        };
        let thickness_m =
            thickness_m.ok_or_else(|| ThermalError::NoThickness(slice.key.clone()))?;
        out.rows.push(Row {
            key: slice.key.clone(),
            kind,
            thickness_m,
        });
    }
    if out.rows.iter().all(|r| r.kind == RowKind::SolderMask) {
        return Err(ThermalError::EmptyStack);
    }
    Ok(out)
}
