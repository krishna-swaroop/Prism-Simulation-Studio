//! Geometry classes: what each materialization operation is, from its
//! bindings' `source_kind`.
//!
//! Every class but the zone fill keeps the operation's analytic shape,
//! placement and offset. Zone fills arrive as straight-segment outlines
//! with clearances notched in, so they are resolved into regions with
//! explicit holes instead ([`crate::fill`]).

use crate::fill::{self, ResolvedFill};
use crate::lower::LowerError;
use prism_geometry::Geometry;
use prism_geometry::model::{
    Affine2D, BindingEntry, BindingSourceKind, HolePlating, MaterialAction, MaterialOperation,
    Shape2d, SurfaceMaterial, SurfaceOperation,
};
use std::collections::BTreeMap;

/// What a piece of copper (or a hole, or the board edge) is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GeometryClass {
    /// A zone fill: a planar region whose holes are clearances.
    ZoneFill,
    /// A component pad's copper.
    Pad,
    /// A via's copper land on one slice.
    ViaLand,
    /// A via's drill.
    ViaBarrel,
    /// Any other hole: pad drills, slots, mounting holes.
    Drill,
    Track,
    /// The board profile and its cut-outs.
    BoardOutline,
    /// Copper graphics and text, non-copper surfaces, derived operations.
    Other,
}

fn bound_to(bindings: &[BindingEntry], kind: BindingSourceKind) -> bool {
    bindings.iter().any(|b| b.source_kind == kind)
}

/// Copper source kinds that decide the class before the track rule, in
/// order of precedence.
const COPPER_KINDS: [(BindingSourceKind, GeometryClass); 3] = [
    (BindingSourceKind::ZoneFill, GeometryClass::ZoneFill),
    (BindingSourceKind::Pad, GeometryClass::Pad),
    (BindingSourceKind::Via, GeometryClass::ViaLand),
];

fn surface_class(surface: &SurfaceOperation, bindings: &[BindingEntry]) -> GeometryClass {
    let kind = |k| bound_to(bindings, k);
    if kind(BindingSourceKind::Profile) {
        return GeometryClass::BoardOutline;
    }
    if surface.material != SurfaceMaterial::Copper {
        return GeometryClass::Other;
    }
    if let Some((_, class)) = COPPER_KINDS.iter().find(|(k, _)| kind(*k)) {
        return *class;
    }
    if kind(BindingSourceKind::Track) || kind(BindingSourceKind::TrackArc) {
        return GeometryClass::Track;
    }
    GeometryClass::Other
}

/// The class of one operation given its bindings.
#[must_use]
pub fn classify_operation(
    operation: &MaterialOperation,
    bindings: &[BindingEntry],
) -> GeometryClass {
    match operation {
        MaterialOperation::HoleOperation(_) if bound_to(bindings, BindingSourceKind::Via) => {
            GeometryClass::ViaBarrel
        }
        MaterialOperation::HoleOperation(_) => GeometryClass::Drill,
        MaterialOperation::SurfaceOperation(surface) => surface_class(surface, bindings),
    }
}

/// An operation's analytic shape as the bundle gives it.
#[derive(Clone, Debug)]
pub struct AnalyticShape {
    pub shape: Shape2d,
    pub affine: Affine2D,
    /// Signed offset to apply in the shape's local frame, nanometres.
    pub offset_nm: Option<i32>,
}

/// Where an operation sits in the stack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Placement {
    /// A surface operation on one slice.
    Slice(String),
    /// A hole from one slice to another, inclusive.
    Span { start: String, end: String },
}

/// One classified operation.
#[derive(Clone, Debug)]
pub struct Classified {
    pub index: u32,
    pub class: GeometryClass,
    pub placement: Placement,
    pub net_key: Option<String>,
    /// A subtracting surface operation (it removes material).
    pub subtract: bool,
    /// The hole is plated (holes only).
    pub plated: bool,
    /// The analytic shape; `None` for zone fills, which are resolved.
    pub shape: Option<AnalyticShape>,
}

/// Every operation of a board, classified, with zone fills resolved.
#[derive(Clone, Debug, Default)]
pub struct BoardClasses {
    pub items: Vec<Classified>,
    pub fills: Vec<ResolvedFill>,
}

/// Why a board cannot be classified.
#[derive(Debug, thiserror::Error)]
pub enum ClassifyError {
    #[error("cannot read the materialization: {0}")]
    Geometry(String),
    #[error("zone fill {index}: {source}")]
    Fill { index: u32, source: LowerError },
}

/// Every operation of the materialization, by index.
pub fn all_operations(
    geometry: &Geometry<'_>,
) -> Result<BTreeMap<u32, MaterialOperation>, ClassifyError> {
    let mut operations = BTreeMap::new();
    for position in 0..geometry.chunks().len() {
        for operation in geometry
            .operations_at(position)
            .map_err(|error| ClassifyError::Geometry(error.to_string()))?
        {
            let index = match &operation {
                MaterialOperation::SurfaceOperation(s) => s.index,
                MaterialOperation::HoleOperation(h) => h.index,
            };
            operations.insert(index, operation);
        }
    }
    Ok(operations)
}

fn classified(operation: &MaterialOperation, class: GeometryClass) -> Classified {
    match operation {
        MaterialOperation::SurfaceOperation(s) => Classified {
            index: s.index,
            class,
            placement: Placement::Slice(s.slice_key.clone()),
            net_key: s.net_key.clone(),
            subtract: s.action == MaterialAction::Subtract,
            plated: false,
            shape: (class != GeometryClass::ZoneFill).then(|| AnalyticShape {
                shape: s.shape.clone(),
                affine: s.affine.clone(),
                offset_nm: s.offset_nm.as_ref().map(|o| o.0),
            }),
        },
        MaterialOperation::HoleOperation(h) => Classified {
            index: h.index,
            class,
            placement: Placement::Span {
                start: h.start_slice_key.clone(),
                end: h.end_slice_key.clone(),
            },
            net_key: h.net_key.clone(),
            subtract: true,
            plated: h.plating == HolePlating::Plated,
            shape: Some(AnalyticShape {
                shape: h.shape.clone(),
                affine: h.affine.clone(),
                offset_nm: None,
            }),
        },
    }
}

/// Classifies every operation of the board and resolves its zone fills,
/// flattening fill arcs (if any) within `tolerance` nanometres.
pub fn classify_board(
    geometry: &Geometry<'_>,
    tolerance: f64,
) -> Result<BoardClasses, ClassifyError> {
    let mut board = BoardClasses::default();
    for operation in all_operations(geometry)?.values() {
        let index = match operation {
            MaterialOperation::SurfaceOperation(s) => s.index,
            MaterialOperation::HoleOperation(h) => h.index,
        };
        let class = classify_operation(operation, geometry.binding_of(index));
        if let (GeometryClass::ZoneFill, MaterialOperation::SurfaceOperation(surface)) =
            (class, operation)
        {
            let resolved = fill::resolve_surface(surface, tolerance)
                .map_err(|source| ClassifyError::Fill { index, source })?;
            board.fills.push(resolved);
        }
        board.items.push(classified(operation, class));
    }
    Ok(board)
}
