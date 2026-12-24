//! The copper of one net on one slice as a [`Conductor`]: its [`Piece`]s
//! (exact arcs where the shape is exact) turned into curves in metres,
//! cuts acting within their class group.

use super::pieces::{self, Piece, Pieces};
use crate::board::curve::Curve;
use crate::board::shape::{Conductor, Role, Shape, Solid};
use board_model::classify::GeometryClass;
use board_model::curve::{CurvedPolygon, EdgeKind, Loop};
use std::collections::BTreeMap;

mod holes;
pub(crate) use holes::ignore_small_holes;
pub(crate) use holes::island_of_holes;

const NM: f64 = 1e-9;

fn to_curves(l: &Loop) -> Vec<Curve> {
    l.edges
        .iter()
        .map(|e| {
            let (a, b) = (
                [e.from[0] * NM, e.from[1] * NM],
                [e.to[0] * NM, e.to[1] * NM],
            );
            match e.kind {
                EdgeKind::Line => Curve::Line { a, b },
                EdgeKind::Arc {
                    centre,
                    radius,
                    sweep,
                } => Curve::Arc {
                    c: [centre[0] * NM, centre[1] * NM],
                    r: radius * NM,
                    t0: (e.from[1] - centre[1]).atan2(e.from[0] - centre[0]),
                    sweep,
                    a,
                    b,
                },
            }
        })
        .filter(|c| c.length() > 0.0)
        .collect()
}

pub(crate) fn shape_of(p: &CurvedPolygon) -> Shape {
    let mut loops = vec![to_curves(&p.outer)];
    loops.extend(p.holes.iter().map(to_curves));
    Shape::new(loops)
}

fn group_of(class: GeometryClass) -> u32 {
    match class {
        GeometryClass::Pad => 0,
        GeometryClass::ViaLand => 1,
        GeometryClass::Track => 2,
        GeometryClass::ZoneFill => 3,
        _ => 4,
    }
}

/// The CSG conductor of `net` on `slice` from collected pieces.
///
/// A zone fill's stored hole is a hole of its own island only: every
/// object of the net adds to one area, a void entering with the opposite
/// sign, and the copper is where the winding is ≥ 1, so an island lying
/// inside another island's hole stays copper.
#[must_use]
pub fn conductor(input: &Pieces, slice: &str, net: &str) -> Conductor {
    let mine: Vec<&Piece> = input
        .pieces
        .iter()
        .filter(|p| p.slice == slice && p.net.as_deref().is_none_or(|n| n == net))
        .collect();
    let owner = island_of_holes(&mine);
    let mut own_holes: BTreeMap<usize, Vec<Vec<Curve>>> = BTreeMap::new();
    for (k, o) in owner.iter().enumerate() {
        if let Some(i) = o {
            own_holes
                .entry(*i)
                .or_default()
                .push(to_curves(&mine[k].shape.outer.clone().oriented(false)));
        }
    }
    let solids = mine
        .iter()
        .enumerate()
        .filter(|(k, _)| owner[*k].is_none())
        .map(|(k, p)| Solid {
            shape: match own_holes.remove(&k) {
                Some(holes) => {
                    let mut loops = vec![to_curves(&p.shape.outer)];
                    loops.extend(p.shape.holes.iter().map(to_curves));
                    loops.extend(holes);
                    Shape::new(loops)
                }
                None => shape_of(&p.shape),
            },
            role: match (p.net.is_none(), p.role) {
                (true, _) => Role::Cutout,
                (false, pieces::Role::Add) => Role::Add,
                (false, pieces::Role::Cut) => Role::Cut,
            },
            group: group_of(p.class),
        })
        .collect();
    Conductor::new(solids)
}

pub(crate) fn new_piece(
    slice: &str,
    net: Option<&str>,
    class: GeometryClass,
    role: pieces::Role,
    l: Loop,
) -> Piece {
    Piece {
        slice: slice.into(),
        net: net.map(str::to_string),
        class,
        role,
        operation: None,
        shape: CurvedPolygon {
            outer: l.oriented(true),
            holes: Vec::new(),
        },
    }
}
