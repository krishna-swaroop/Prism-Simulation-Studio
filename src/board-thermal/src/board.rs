//! What the thermal mesh needs from the bundle's geometry: the stack rows,
//! the board outline with its cut-outs, and per conductor row the copper of
//! every net.
//!
//! The outline is the materializer's board profile: one planar region per
//! closed board loop with its cut-outs as holes, emitted on every dielectric
//! slice (`BindingSourceKind::Profile`). It is taken from the first
//! dielectric slice that has it and lowered with `board-model`.
//!
//! Copper comes from `board_model::planes::build` over every net the board
//! has, so lowering and the materializer's combination rules (adds minus
//! own subtracts, drills of plated holes removed) are the DC engine's. The
//! per-net planes of a slice are united into one region and clipped to the
//! outline. Copper with no net is not part of a plane and is counted in
//! [`BoardNotes::unnetted_copper`].

use crate::error::ThermalError;
use crate::stack::{self, Row, RowKind};
use board_model::classify::{self, GeometryClass};
use board_model::model::{BoardModel, ContactKind};
use board_model::planes::{self, PlaneNotes};
use board_model::poly::{self, Region};
use prism_geometry::Geometry;
use prism_geometry::model::{MaterialOperation, SurfaceMaterial};
use std::collections::{BTreeMap, BTreeSet};

/// A hole at least this wide is cut out of the board: nothing is soldered into
/// it as into a pin's or a via's, and an M1.6 screw needs no more.
pub const WIDE_HOLE_M: f64 = 1.6e-3;

type Operations = BTreeMap<u32, MaterialOperation>;

/// Board-wide thermal geometry, nanometres.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThermalBoard {
    /// Stack rows, top to bottom.
    pub rows: Vec<Row>,
    /// Board region: outline loops with cut-outs and the drills of wide holes
    /// ([`WIDE_HOLE_M`]) as holes.
    pub outline: Region,
    /// Per row, the copper of all nets on it (empty for non-conductor rows).
    pub copper: Vec<Region>,
    /// The same copper by net: (row, net key, region nm).
    pub nets: Vec<(usize, String, Region)>,
    /// Plated holes with plating on at least two conductor rows.
    pub barrels: Vec<ThermalBarrel>,
    /// Component pads by reference designator: (row, pad key, region nm).
    pub pads: BTreeMap<String, Vec<(usize, String, Region)>>,
    /// The drills of each part's holes, plated or not, nm.
    pub holes: BTreeMap<String, Vec<Region>>,
    pub notes: BoardNotes,
}

/// A plated hole as the thermal model sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct ThermalBarrel {
    pub hole: u32,
    pub net_key: String,
    /// The thin ring just outside the drill where copper meets the plating,
    /// nm: the DC engine's own via contact.
    pub wall: Region,
    /// Hole centre, metres.
    pub center_m: [f64; 2],
    /// Finished hole radius, metres.
    pub radius_m: f64,
    /// Plating thickness the bundle records, metres.
    pub plating_m: Option<f64>,
    pub filled: bool,
    /// Conductor rows the plating spans, top to bottom, with each row's
    /// mid-plane depth below the board top, metres.
    pub rows: Vec<(usize, f64)>,
}

/// Findings that do not stop the build.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoardNotes {
    /// Nets whose copper is in the model.
    pub nets: usize,
    /// Copper surface operations without a net, left out of the copper.
    pub unnetted_copper: usize,
    /// Solder mask slices that are surface resistances, not rows.
    pub surface_masks: Vec<String>,
    /// Stack slices outside the thermal stack.
    pub skipped_slices: Vec<String>,
    /// Lowering tolerance the copper and outline were built with, nm.
    pub chord_tolerance_nm: f64,
    /// What the plane builder reported.
    pub planes: PlaneNotes,
}

impl ThermalBoard {
    /// Splits each dielectric row into rows of the thicknesses `parts` gives
    /// for its own (keys `<slice>#<k>` when split); copper, nets, barrels and
    /// pads follow the new row indices.
    fn split_rows(&self, parts: impl Fn(f64) -> Vec<f64>) -> Self {
        let mut out = Self {
            outline: self.outline.clone(),
            holes: self.holes.clone(),
            notes: self.notes.clone(),
            ..Self::default()
        };
        let mut new_index = Vec::with_capacity(self.rows.len());
        for (row, copper) in self.rows.iter().zip(&self.copper) {
            new_index.push(out.rows.len());
            let parts = if row.kind == RowKind::Dielectric {
                parts(row.thickness_m)
            } else {
                Vec::new()
            };
            if parts.len() < 2 {
                out.rows.push(row.clone());
                out.copper.push(copper.clone());
                continue;
            }
            for (k, thickness_m) in parts.into_iter().enumerate() {
                out.rows.push(Row {
                    key: format!("{}#{k}", row.key),
                    kind: row.kind,
                    thickness_m,
                });
                out.copper.push(Vec::new());
            }
        }
        out.nets = self
            .nets
            .iter()
            .map(|(r, net, region)| (new_index[*r], net.clone(), region.clone()))
            .collect();
        out.barrels = self
            .barrels
            .iter()
            .map(|b| ThermalBarrel {
                rows: b.rows.iter().map(|&(r, z)| (new_index[r], z)).collect(),
                ..b.clone()
            })
            .collect();
        out.pads = self
            .pads
            .iter()
            .map(|(k, v)| {
                let moved = v
                    .iter()
                    .map(|(r, key, region)| (new_index[*r], key.clone(), region.clone()));
                (k.clone(), moved.collect())
            })
            .collect();
        out
    }

    /// The same board with each dielectric row split into rows that start
    /// at most `first_m` thick at both of its faces and grow by `growth`
    /// towards its middle: heat leaves the copper through the outermost
    /// laminate, where the temperature turns fastest.
    #[must_use]
    pub fn split_graded(&self, first_m: f64, growth: f64) -> Self {
        self.split_rows(|t| graded(t, first_m, growth))
    }

    /// Reads `geometry`, lowering curves within `chord_tolerance_nm`.
    ///
    /// # Errors
    /// When the stack lacks thicknesses, the board has no outline, or
    /// lowering or a boolean fails.
    pub fn from_geometry(
        geometry: &Geometry<'_>,
        chord_tolerance_nm: f64,
    ) -> Result<Self, ThermalError> {
        let stack = stack::rows(geometry.stack())?;
        let operations = classify::all_operations(geometry)?;
        let (nets, unnetted_copper) = copper_nets(&operations);
        let outline = outline(geometry, &operations, (&stack.rows, chord_tolerance_nm))?;
        let drills = drills(geometry, &operations, chord_tolerance_nm)?;
        let outline = poly::difference(&outline, &drills.wide)?;
        let (model, plane_notes) = planes::build(geometry, &nets, chord_tolerance_nm)?;
        let mut copper = Vec::with_capacity(stack.rows.len());
        for row in &stack.rows {
            if row.kind != RowKind::Conductor {
                copper.push(Vec::new());
                continue;
            }
            let raw: Region = model
                .planes
                .iter()
                .filter(|p| p.slice_key == row.key)
                .flat_map(|p| p.copper.iter().cloned())
                .collect();
            copper.push(poly::intersect(&poly::union(&raw)?, &outline)?);
        }
        let nets_on = net_copper(&model, &stack.rows);
        let barrels = barrels(&model, &stack.rows);
        let pads = pads(&model, &stack.rows);
        Ok(Self {
            rows: stack.rows,
            outline,
            copper,
            nets: nets_on,
            barrels,
            pads,
            holes: drills.by_part,
            notes: BoardNotes {
                nets: nets.len(),
                unnetted_copper,
                surface_masks: stack.surface_masks,
                skipped_slices: stack.skipped,
                chord_tolerance_nm,
                planes: plane_notes,
            },
        })
    }
}

/// `t` in rows that grow by `growth` from both faces, scaled down to fill
/// it, the outermost at most `first`; one row when it is no thicker.
fn graded(t: f64, first: f64, growth: f64) -> Vec<f64> {
    if first <= 0.0 || t <= first {
        return vec![t];
    }
    let mut side = vec![first];
    let mut sum = first;
    while 2.0 * sum < t {
        let next = side.last().map_or(first, |l| l * growth.max(1.0));
        side.push(next);
        sum += next;
    }
    let scale = t / (2.0 * sum);
    let half = side.iter().map(|h| h * scale);
    half.clone().chain(half.rev()).collect()
}

/// Each net's copper by row.
fn net_copper(model: &BoardModel, rows: &[Row]) -> Vec<(usize, String, Region)> {
    model
        .planes
        .iter()
        .filter_map(|p| {
            let row = rows.iter().position(|r| r.key == p.slice_key)?;
            Some((row, p.net_key.clone(), p.copper.clone()))
        })
        .collect()
}

/// Every net with copper on the board, and the count of copper operations
/// without a net.
fn copper_nets(operations: &Operations) -> (BTreeSet<String>, usize) {
    let mut nets = BTreeSet::new();
    let mut unnetted = 0;
    for operation in operations.values() {
        let MaterialOperation::SurfaceOperation(surface) = operation else {
            continue;
        };
        if surface.material != SurfaceMaterial::Copper {
            continue;
        }
        match &surface.net_key {
            Some(net) => {
                nets.insert(net.clone());
            }
            None => unnetted += 1,
        }
    }
    (nets, unnetted)
}

/// The board profile on the first dielectric row that carries it.
fn outline(
    geometry: &Geometry<'_>,
    operations: &Operations,
    (rows, tolerance): (&[Row], f64),
) -> Result<Region, ThermalError> {
    for row in rows.iter().filter(|r| r.kind == RowKind::Dielectric) {
        let mut raw: Region = Vec::new();
        for (&index, operation) in operations {
            let MaterialOperation::SurfaceOperation(surface) = operation else {
                continue;
            };
            let class = classify::classify_operation(operation, geometry.binding_of(index));
            if class != GeometryClass::BoardOutline || surface.slice_key != row.key {
                continue;
            }
            let lowered = board_model::lower::lower(&surface.shape, &surface.affine, tolerance)
                .map_err(|source| ThermalError::Outline { index, source })?;
            raw.extend(lowered);
        }
        if !raw.is_empty() {
            return Ok(poly::union(&raw)?);
        }
    }
    Err(ThermalError::NoOutline)
}

/// The board's holes as the thermal model needs them.
#[derive(Default)]
struct Drills {
    /// Each part's own.
    by_part: BTreeMap<String, Vec<Region>>,
    /// Every one of at least [`WIDE_HOLE_M`].
    wide: Region,
}

fn drills(
    geometry: &Geometry<'_>,
    operations: &Operations,
    tolerance: f64,
) -> Result<Drills, ThermalError> {
    let mut out = Drills::default();
    for (&index, operation) in operations {
        let MaterialOperation::HoleOperation(hole) = operation else {
            continue;
        };
        let part = geometry
            .binding_of(index)
            .iter()
            .find_map(|b| b.refdes.as_ref());
        let b = &hole.bounds;
        let width = (b.max_x_nm.0 - b.min_x_nm.0).min(b.max_y_nm.0 - b.min_y_nm.0);
        let wide = width as f64 >= WIDE_HOLE_M * board_model::NM_PER_M;
        if part.is_none() && !wide {
            continue;
        }
        let drill = board_model::lower::lower(&hole.shape, &hole.affine, tolerance)
            .map_err(|source| ThermalError::Outline { index, source })?;
        if wide {
            out.wide.extend(drill.iter().cloned());
        }
        if let Some(part) = part {
            out.by_part.entry(part.clone()).or_default().push(drill);
        }
    }
    Ok(out)
}

/// The model's barrels with a known centre on rows of `rows`.
fn barrels(model: &BoardModel, rows: &[Row]) -> Vec<ThermalBarrel> {
    let row_of = |key: &str| rows.iter().position(|r| r.key == key);
    model
        .barrels
        .iter()
        .filter_map(|b| {
            let wall = b.wall.as_ref()?;
            let center_m = [
                0.5 * (wall.bounds.min_x + wall.bounds.max_x) / board_model::NM_PER_M,
                0.5 * (wall.bounds.min_y + wall.bounds.max_y) / board_model::NM_PER_M,
            ];
            let spanned: Vec<(usize, f64)> = b
                .slices
                .iter()
                .filter_map(|s| Some((row_of(s)?, model.conductor(s)?.mid_depth_m)))
                .collect();
            (spanned.len() >= 2).then(|| ThermalBarrel {
                hole: b.hole,
                net_key: b.net_key.clone(),
                wall: wall.region.clone(),
                center_m,
                radius_m: b.radius_m,
                plating_m: b.plating_m,
                filled: b.filled,
                rows: spanned,
            })
        })
        .collect()
}

/// Component pads by reference designator.
fn pads(model: &BoardModel, rows: &[Row]) -> BTreeMap<String, Vec<(usize, String, Region)>> {
    let mut out: BTreeMap<String, Vec<(usize, String, Region)>> = BTreeMap::new();
    for plane in &model.planes {
        let Some(row) = rows.iter().position(|r| r.key == plane.slice_key) else {
            continue;
        };
        for contact in &plane.contacts {
            let ContactKind::Pad(key) = &contact.kind else {
                continue;
            };
            let refdes = key.split('.').next().unwrap_or(key).to_owned();
            out.entry(refdes)
                .or_default()
                .push((row, key.clone(), contact.region.clone()));
        }
    }
    out
}
