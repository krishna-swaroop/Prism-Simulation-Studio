//! The analysed copper as the bundle draws it: one [`Piece`] per pad, via
//! land, track, fill island and hole, with its exact outline, and the
//! plated barrels.
//!
//! Every track is copper, however narrow (a pad's only link to its net may
//! be a narrow one). A zone fill gives its islands and, as cuts, their
//! stored holes. An unplated drill cuts every net of the slices it spans; a
//! plated drill is a barrel, not a cut.

use board_model::arcs::lower_curved;
use board_model::classify::{BoardClasses, Classified, GeometryClass, Placement, classify_board};
use board_model::curve::{CurvedPolygon, Loop};
use board_model::fill::ResolvedFill;
use board_model::model::{BoardModel, ConductorSlice};
use board_model::poly::Pt;
use board_model::stack;
use prism_geometry::Geometry;
use std::collections::BTreeSet;

/// Chord tolerance for shapes that lines and arcs cannot carry, nm.
const TOLERANCE_NM: f64 = 10.0;

/// Whether a piece is copper or a hole in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Add,
    /// A hole: a fill's own, or a drill.
    Cut,
}

/// One piece of copper, or of a hole in it.
#[derive(Clone, Debug)]
pub struct Piece {
    /// Conductor slice key.
    pub slice: String,
    /// Net key; `None` for a cut that applies to every net of the slice.
    pub net: Option<String>,
    pub class: GeometryClass,
    pub role: Role,
    /// The materialization operation the shape comes from.
    pub operation: Option<u32>,
    /// Outer loop positive, holes negative, nm.
    pub shape: CurvedPolygon,
}

/// A plated hole.
#[derive(Clone, Debug)]
pub struct Via {
    /// Hole operation index.
    pub hole: u32,
    pub net_key: String,
    /// Drill centre, nm.
    pub centre: Pt,
    /// The conductor slices the drill spans, in stack order.
    pub slices: Vec<String>,
}

/// The analysed copper.
#[derive(Clone, Debug, Default)]
pub struct Pieces {
    pub pieces: Vec<Piece>,
    pub vias: Vec<Via>,
}

fn single(outer: Loop) -> CurvedPolygon {
    CurvedPolygon {
        outer: outer.oriented(true),
        holes: Vec::new(),
    }
}

/// The islands of a fill, each followed by its holes.
fn fill_pieces(fill: &ResolvedFill, net: &str, out: &mut Vec<Piece>) {
    for polygon in &fill.region {
        for (k, ring) in polygon.iter().enumerate() {
            out.push(Piece {
                slice: fill.slice_key.clone(),
                net: Some(net.to_string()),
                class: GeometryClass::ZoneFill,
                role: if k == 0 { Role::Add } else { Role::Cut },
                operation: Some(fill.index),
                shape: single(Loop::from_ring(ring)),
            });
        }
    }
}

/// `item`'s outlines.
fn outlines(item: &Classified) -> Result<Vec<CurvedPolygon>, String> {
    let Some(shape) = &item.shape else {
        return Ok(Vec::new());
    };
    lower_curved(&shape.shape, &shape.affine, shape.offset_nm, TOLERANCE_NM)
        .map(|curved| curved.pieces)
        .map_err(|e| format!("operation {}: {e}", item.index))
}

/// What `item` adds to the copper of `nets` or cuts from it.
fn item_pieces(
    item: &Classified,
    nets: &BTreeSet<String>,
    conductors: &[ConductorSlice],
    out: &mut Vec<Piece>,
) -> Result<(), String> {
    use GeometryClass::{Drill, Pad, Track, ViaLand};
    let net = item.net_key.as_ref().filter(|n| nets.contains(*n));
    let (slices, net, role) = match (&item.placement, item.class, net) {
        (Placement::Span { start, end }, Drill, _) if !item.plated => {
            (stack::span(conductors, start, end), None, Role::Cut)
        }
        (Placement::Slice(slice), Pad | ViaLand | Track, Some(net)) if !item.subtract => {
            (vec![slice.clone()], Some(net.clone()), Role::Add)
        }
        _ => return Ok(()),
    };
    let shapes = outlines(item)?;
    for slice in slices {
        out.extend(shapes.iter().map(|shape| Piece {
            slice: slice.clone(),
            net: net.clone(),
            class: item.class,
            role,
            operation: Some(item.index),
            shape: shape.clone(),
        }));
    }
    Ok(())
}

/// The nets with a zone fill, or without one every net with copper, and
/// those of `also`.
fn nets_of(board: &BoardClasses, also: &BTreeSet<String>) -> BTreeSet<String> {
    let mut nets: BTreeSet<String> = board
        .fills
        .iter()
        .filter_map(|f| f.net_key.clone())
        .collect();
    if nets.is_empty() {
        nets.extend(board.items.iter().filter_map(|i| i.net_key.clone()));
    }
    nets.extend(also.iter().cloned());
    nets
}

/// The board's barrels with a known centre.
fn vias(model: &BoardModel) -> Vec<Via> {
    model
        .barrels
        .iter()
        .filter_map(|b| {
            let bounds = b.wall.as_ref()?.bounds;
            Some(Via {
                hole: b.hole,
                net_key: b.net_key.clone(),
                centre: [
                    (bounds.min_x + bounds.max_x) / 2.0,
                    (bounds.min_y + bounds.max_y) / 2.0,
                ],
                slices: b.drilled.clone(),
            })
        })
        .collect()
}

/// The copper of the nets with a zone fill and of `also` (a rail made only
/// of tracks has none), and the plane model it comes with.
///
/// # Errors
/// A bundle whose geometry cannot be read, or a stack without a dielectric
/// gap.
pub fn read(
    geometry: &Geometry<'_>,
    also: &BTreeSet<String>,
) -> Result<(Pieces, BoardModel), String> {
    let conductors = stack::conductors(geometry).map_err(|e| e.to_string())?;
    has_gap(&conductors)?;
    let board = classify_board(geometry, TOLERANCE_NM).map_err(|e| e.to_string())?;
    let nets = nets_of(&board, also);
    let mut pieces = Vec::new();
    for item in &board.items {
        item_pieces(item, &nets, &conductors, &mut pieces)?;
    }
    for fill in &board.fills {
        if let Some(net) = fill.net_key.as_ref().filter(|n| nets.contains(*n)) {
            fill_pieces(fill, net, &mut pieces);
        }
    }
    let (model, _) =
        board_model::planes::build(geometry, &nets, TOLERANCE_NM).map_err(|e| e.to_string())?;
    let vias = vias(&model);
    Ok((Pieces { pieces, vias }, model))
}

/// Refuses a stack whose conductors enclose no dielectric.
fn has_gap(conductors: &[ConductorSlice]) -> Result<(), String> {
    if conductors.len() < 2 {
        return Err("fewer than two conductor slices: no dielectric gap".into());
    }
    let half = |c: &ConductorSlice| {
        c.thickness_m
            .map(|t| t / 2.0)
            .ok_or_else(|| format!("slice {} has no thickness in the stack", c.key))
    };
    for pair in conductors.windows(2) {
        let centres = (pair[1].mid_depth_m - pair[0].mid_depth_m).abs();
        if centres <= half(&pair[0])? + half(&pair[1])? {
            return Err(format!(
                "no dielectric between slices {} and {}",
                pair[0].key, pair[1].key
            ));
        }
    }
    Ok(())
}
