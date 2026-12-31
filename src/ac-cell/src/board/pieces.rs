//! The analysed copper as the bundle draws it: one [`Piece`] per pad, via
//! land, track, fill island and hole, with its exact outline, and the
//! plated barrels.
//!
//! Every track is copper, however narrow (a pad's only link to its net may
//! be a narrow one). A zone fill gives its islands and, as cuts, their
//! stored holes. An unplated drill cuts every net of the slices it spans; a
//! plated drill is a barrel, not a cut.

use board_model::arcs::lower_curved;
use board_model::classify::GeometryClass;
#[cfg(test)]
use board_model::classify::{BoardClasses, Classified, Placement, classify_board};
use board_model::curve::{CurvedPolygon, Loop};
use board_model::fill::ResolvedFill;
#[cfg(test)]
use board_model::model::BoardModel;
use board_model::model::ConductorSlice;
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
#[cfg(test)]
fn outlines(item: &Classified) -> Result<Vec<CurvedPolygon>, String> {
    let Some(shape) = &item.shape else {
        return Ok(Vec::new());
    };
    lower_curved(&shape.shape, &shape.affine, shape.offset_nm, TOLERANCE_NM)
        .map(|curved| curved.pieces)
        .map_err(|e| format!("operation {}: {e}", item.index))
}

/// What `item` adds to the copper of `nets` or cuts from it.
#[cfg(test)]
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
#[cfg(test)]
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
#[cfg(test)]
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

/// A plated barrel on an analysed net, lowered directly from its drill shape
/// without running `board_model::planes::build` or `wall_ring` booleans.
pub(crate) struct RailBarrel {
    pub hole: u32,
    pub radius_m: f64,
    pub plating_m: Option<f64>,
    pub slotted: bool,
}

/// One pad contact lowered from a copper add operation bound to a pad.
pub(crate) struct PadContact {
    pub slice: String,
    pub net: String,
    pub key: String,
    pub region: board_model::poly::Region,
}

/// Single-pass Stage 1 extraction for one rail run: pieces, barrels, pad
/// contacts on `own` nets, and whether any barrel in the board's fill/rail
/// nets lacked stated plating thickness.
pub(crate) struct RailRead {
    pub input: Pieces,
    pub barrels: Vec<RailBarrel>,
    pub pad_contacts: Vec<PadContact>,
    pub plating_assumed: usize,
}

/// Roundness (`4πA / P²`) below which a drill is a slot, not a round hole.
const ROUND_DRILL: f64 = 0.99;

fn hole_perimeter_m(region: &board_model::poly::Region) -> f64 {
    region
        .iter()
        .filter_map(|polygon| polygon.first())
        .map(|ring| {
            ring.iter()
                .enumerate()
                .map(|(i, a)| {
                    let b = ring[(i + 1) % ring.len()];
                    (b[0] - a[0]).hypot(b[1] - a[1])
                })
                .sum::<f64>()
        })
        .sum::<f64>()
        / board_model::NM_PER_M
}

fn drill_slotted(region: &board_model::poly::Region) -> bool {
    let drill = region.iter().flatten().min_by(|a, c| {
        board_model::poly::ring_area(a)
            .abs()
            .total_cmp(&board_model::poly::ring_area(c).abs())
    });
    let Some(ring) = drill else {
        return false;
    };
    let area = board_model::poly::ring_area(ring).abs();
    let perimeter: f64 = ring
        .iter()
        .zip(ring.iter().cycle().skip(1))
        .map(|(a, c)| (c[0] - a[0]).hypot(c[1] - a[1]))
        .sum();
    perimeter > 0.0 && 4.0 * std::f64::consts::PI * area / (perimeter * perimeter) < ROUND_DRILL
}

#[derive(Default)]
struct RailAccum {
    items: Vec<(u32, Vec<Piece>)>,
    fills: Vec<(u32, Vec<Piece>)>,
    barrels: Vec<(u32, RailBarrel)>,
    vias: Vec<(u32, Via)>,
    pad_contacts: Vec<(u32, PadContact)>,
}

fn read_rail_hole(
    h: &prism_geometry::model::HoleOperation,
    class: GeometryClass,
    own: &BTreeSet<String>,
    conductors: &[ConductorSlice],
    acc: &mut RailAccum,
) -> Result<(), String> {
    use prism_geometry::model::HolePlating;
    let plated = h.plating == HolePlating::Plated;
    if !plated && class == GeometryClass::Drill {
        let slices = stack::span(conductors, &h.start_slice_key, &h.end_slice_key);
        let shapes = lower_curved(&h.shape, &h.affine, None, TOLERANCE_NM)
            .map(|c| c.pieces)
            .map_err(|e| format!("operation {}: {e}", h.index))?;
        let mut out = Vec::with_capacity(slices.len() * shapes.len());
        for slice in slices {
            for shape in &shapes {
                out.push(Piece {
                    slice: slice.clone(),
                    net: None,
                    class,
                    role: Role::Cut,
                    operation: Some(h.index),
                    shape: shape.clone(),
                });
            }
        }
        acc.items.push((h.index, out));
        return Ok(());
    }
    if plated && let Some(net_key) = h.net_key.as_ref().filter(|n| own.contains(*n)) {
        let drill = board_model::lower::lower(&h.shape, &h.affine, TOLERANCE_NM)
            .map_err(|e| e.to_string())?;
        let radius_m = hole_perimeter_m(&drill) / std::f64::consts::TAU;
        let plating_m = h
            .plating_thickness_nm
            .as_ref()
            .map(|t| t.0 as f64 / board_model::NM_PER_M);
        let slotted = drill_slotted(&drill);
        acc.barrels.push((
            h.index,
            RailBarrel {
                hole: h.index,
                radius_m,
                plating_m,
                slotted,
            },
        ));
        if let Some(bounds) = board_model::poly::region_bounds(&drill) {
            acc.vias.push((
                h.index,
                Via {
                    hole: h.index,
                    net_key: net_key.clone(),
                    centre: [
                        (bounds.min_x + bounds.max_x) * 0.5,
                        (bounds.min_y + bounds.max_y) * 0.5,
                    ],
                    slices: stack::span(conductors, &h.start_slice_key, &h.end_slice_key),
                },
            ));
        }
    }
    Ok(())
}

fn collect_pad_contacts(
    geometry: &Geometry<'_>,
    s: &prism_geometry::model::SurfaceOperation,
    net: &str,
    acc: &mut RailAccum,
) -> Result<(), String> {
    use prism_geometry::model::{BindingSourceKind, MaterialAction, SurfaceMaterial};
    if s.material != SurfaceMaterial::Copper || s.action != MaterialAction::Add {
        return Ok(());
    }
    let pad_keys: Vec<String> = geometry
        .binding_of(s.index)
        .iter()
        .filter(|e| e.source_kind == BindingSourceKind::Pad)
        .filter_map(|e| {
            Some(format!(
                "{}.{}",
                e.refdes.as_deref()?,
                e.pad_number.as_deref()?
            ))
        })
        .collect();
    if pad_keys.is_empty() {
        return Ok(());
    }
    let region =
        board_model::lower::lower(&s.shape, &s.affine, TOLERANCE_NM).map_err(|e| e.to_string())?;
    if board_model::poly::region_bounds(&region).is_some() {
        for key in pad_keys {
            acc.pad_contacts.push((
                s.index,
                PadContact {
                    slice: s.slice_key.clone(),
                    net: net.to_string(),
                    key,
                    region: region.clone(),
                },
            ));
        }
    }
    Ok(())
}

fn read_rail_surface(
    geometry: &Geometry<'_>,
    s: &prism_geometry::model::SurfaceOperation,
    class: GeometryClass,
    net: &str,
    acc: &mut RailAccum,
) -> Result<(), String> {
    use prism_geometry::model::{MaterialAction, SurfaceMaterial};
    if s.material == SurfaceMaterial::Copper && s.offset_nm.is_some() {
        return Err(format!(
            "copper operation {} carries an offset, which this engine does not lower",
            s.index
        ));
    }
    if class == GeometryClass::ZoneFill {
        let resolved = board_model::fill::resolve_surface(s, TOLERANCE_NM)
            .map_err(|e| format!("zone fill {}: {e}", s.index))?;
        let mut out = Vec::new();
        fill_pieces(&resolved, net, &mut out);
        acc.fills.push((s.index, out));
    } else if s.material == SurfaceMaterial::Copper
        && class != GeometryClass::BoardOutline
        && s.action != MaterialAction::Subtract
    {
        let shapes = lower_curved(
            &s.shape,
            &s.affine,
            s.offset_nm.as_ref().map(|o| o.0),
            TOLERANCE_NM,
        )
        .map(|c| c.pieces)
        .map_err(|e| format!("operation {}: {e}", s.index))?;
        let out = shapes
            .into_iter()
            .map(|shape| Piece {
                slice: s.slice_key.clone(),
                net: Some(net.to_string()),
                class,
                role: Role::Add,
                operation: Some(s.index),
                shape,
            })
            .collect();
        acc.items.push((s.index, out));
    }
    collect_pad_contacts(geometry, s, net, acc)
}

fn process_rail_op(
    geometry: &Geometry<'_>,
    op: &prism_geometry::model::MaterialOperation,
    own: &BTreeSet<String>,
    conductors: &[ConductorSlice],
    acc: &mut RailAccum,
    plating_assumed: &mut usize,
) -> Result<(), String> {
    use prism_geometry::model::{HolePlating, MaterialOperation};
    let idx = match op {
        MaterialOperation::SurfaceOperation(s) => s.index,
        MaterialOperation::HoleOperation(h) => h.index,
    };
    let class = board_model::classify::classify_operation(op, geometry.binding_of(idx));
    match op {
        MaterialOperation::HoleOperation(h) => {
            if h.plating == HolePlating::Plated
                && h.net_key.as_ref().is_some_and(|n| own.contains(n))
                && h.plating_thickness_nm.is_none()
            {
                *plating_assumed += 1;
            }
            read_rail_hole(h, class, own, conductors, acc)
        }
        MaterialOperation::SurfaceOperation(s) => {
            if let Some(net) = s.net_key.as_ref().filter(|n| own.contains(*n)) {
                read_rail_surface(geometry, s, class, net, acc)?;
            }
            Ok(())
        }
    }
}

/// Single-pass reader for a rail run: decodes only the analysed nets (`own`)
/// and unplated drills, avoiding `classify_board` and `board_model::planes::build`.
pub(crate) fn read_for_rail(
    geometry: &Geometry<'_>,
    own: &BTreeSet<String>,
) -> Result<RailRead, String> {
    use prism_geometry::model::MaterialOperation;
    let conductors = stack::conductors(geometry).map_err(|e| e.to_string())?;
    has_gap(&conductors)?;
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut acc = RailAccum::default();
    let mut plating_assumed = 0usize;
    for pos in 0..geometry.chunks().len() {
        for op in geometry.operations_at(pos).map_err(|e| e.to_string())? {
            let idx = match &op {
                MaterialOperation::SurfaceOperation(s) => s.index,
                MaterialOperation::HoleOperation(h) => h.index,
            };
            if seen.insert(idx) {
                process_rail_op(
                    geometry,
                    &op,
                    own,
                    &conductors,
                    &mut acc,
                    &mut plating_assumed,
                )?;
            }
        }
    }
    acc.items.sort_unstable_by_key(|(idx, _)| *idx);
    acc.fills.sort_unstable_by_key(|(idx, _)| *idx);
    acc.barrels.sort_unstable_by_key(|(idx, _)| *idx);
    acc.vias.sort_unstable_by_key(|(idx, _)| *idx);
    acc.pad_contacts.sort_by_key(|(idx, _)| *idx);
    let mut pieces = Vec::new();
    for (_, v) in acc.items {
        pieces.extend(v);
    }
    for (_, v) in acc.fills {
        pieces.extend(v);
    }
    Ok(RailRead {
        input: Pieces {
            pieces,
            vias: acc.vias.into_iter().map(|(_, v)| v).collect(),
        },
        barrels: acc.barrels.into_iter().map(|(_, b)| b).collect(),
        pad_contacts: acc.pad_contacts.into_iter().map(|(_, c)| c).collect(),
        plating_assumed,
    })
}

/// The copper of the nets with a zone fill and of `also` (a rail made only
/// of tracks has none), and the plane model it comes with.
///
/// # Errors
/// A bundle whose geometry cannot be read, or a stack without a dielectric
/// gap.
#[cfg(test)]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_for_rail_matches_full_read_on_analysed_nets() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/compare/cmp-vip-a/board.prism");
        let bytes = std::fs::read(&path).expect("fixture bundle");
        let bundle = prism_bundle::EngineBundle::open(&bytes).expect("open bundle");
        let geom = bundle.geometry().expect("open geometry");
        let own = BTreeSet::from(["VDD".to_string(), "GND".to_string()]);
        let (full, model) = read(&geom, &own).expect("full read");
        let fast = read_for_rail(&geom, &own).expect("rail read");

        let filt_pieces: Vec<&Piece> = full
            .pieces
            .iter()
            .filter(|p| p.net.as_deref().is_none_or(|n| own.contains(n)))
            .collect();
        assert_eq!(fast.input.pieces.len(), filt_pieces.len());
        for (a, b) in fast.input.pieces.iter().zip(&filt_pieces) {
            assert_eq!(a.net, b.net);
            assert_eq!(a.slice, b.slice);
            assert_eq!(a.role, b.role);
            assert_eq!(a.class, b.class);
            assert_eq!(a.shape.loops().count(), b.shape.loops().count());
        }
        let filt_vias: Vec<&Via> = full
            .vias
            .iter()
            .filter(|v| own.contains(&v.net_key))
            .collect();
        assert_eq!(fast.input.vias.len(), filt_vias.len());
        for (a, b) in fast.input.vias.iter().zip(&filt_vias) {
            assert_eq!(a.net_key, b.net_key);
            assert_eq!(a.slices, b.slices);
            assert_eq!(a.hole, b.hole);
            assert_eq!(a.centre, b.centre);
        }
        let filt_barrels: Vec<_> = model
            .barrels
            .iter()
            .filter(|b| own.contains(&b.net_key))
            .collect();
        assert_eq!(fast.barrels.len(), filt_barrels.len());
    }

    #[test]
    fn copper_graphics_on_analysed_net_are_included_and_non_copper_ignored() {
        use prism_geometry::model::{MaterialAction, MaterialOperation, SurfaceMaterial};
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/compare/cmp-vip-a/board.prism");
        let bytes = std::fs::read(&path).expect("fixture bundle");
        let bundle = prism_bundle::EngineBundle::open(&bytes).expect("open bundle");
        let geom = bundle.geometry().expect("open geometry");

        let template = (0..geom.chunks().len())
            .flat_map(|c| geom.operations_at(c).expect("chunk ops"))
            .find_map(|op| match op {
                MaterialOperation::SurfaceOperation(s)
                    if s.material == SurfaceMaterial::Copper
                        && s.action == MaterialAction::Add
                        && s.offset_nm.is_none() =>
                {
                    Some(s)
                }
                _ => None,
            })
            .expect("copper surface op in fixture");

        let mut acc = RailAccum::default();
        let mut copper_graphic = template;
        copper_graphic.index = 900_001;
        copper_graphic.net_key = Some("VDD".into());
        read_rail_surface(
            &geom,
            &copper_graphic,
            GeometryClass::Other,
            "VDD",
            &mut acc,
        )
        .expect("copper graphic lowers");
        assert_eq!(acc.items.len(), 1);
        assert!(!acc.items[0].1.is_empty());
        assert_eq!(acc.items[0].1[0].class, GeometryClass::Other);

        let mut mask_graphic = copper_graphic.clone();
        mask_graphic.index = 900_002;
        mask_graphic.material = SurfaceMaterial::SolderMask;
        read_rail_surface(&geom, &mask_graphic, GeometryClass::Other, "VDD", &mut acc)
            .expect("non-copper ignored");
        assert_eq!(acc.items.len(), 1);

        let mut outline = copper_graphic;
        outline.index = 900_003;
        read_rail_surface(
            &geom,
            &outline,
            GeometryClass::BoardOutline,
            "VDD",
            &mut acc,
        )
        .expect("outline ignored");
        assert_eq!(acc.items.len(), 1);
    }
}
