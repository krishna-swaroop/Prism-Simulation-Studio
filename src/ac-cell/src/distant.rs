//! Synthetic distant reference planes in the cell model: perfect planes
//! above the top layer and below the bottom one over the copper that has
//! no partner on another slice, grown (`plane`), each a net of its own,
//! joined to the board by the stacks of [`crate::board::distant`]. They
//! give the outer copper cavities to the far field (its only path for the
//! field outside the stack), and they are the outer slices the coarsening
//! test passes as such.

use crate::board::distant::DistantStacks;
use crate::copper::Layer;
use crate::material::Stack;
use crate::solve::Post;
use board_model::poly::{Polygon, Rect, Region};
use std::borrow::Cow;
use std::collections::HashMap;

/// The net (and slice) names of the planes.
pub const ABOVE: &str = "distant_reference_above";
pub const BELOW: &str = "distant_reference_below";

/// How far the planes reach past the copper they stand under (nm).
const EXPANSION_NM: f64 = 1.4e6;
/// How far the planes' edge may lie from the exact growth (nm), once for
/// the outline that grows and once for the arcs it grows by: a thousandth
/// of the growth, whose own choice moves the edge far more. Finer arcs only
/// cost time, which rises with the square of their points.
const EDGE_TOLERANCE_NM: f64 = 1e3;

/// Contours thinner than about this (nm) are slivers and left out.
const SLIVER_NM: f64 = 5.0;

/// Whether one contour is a sliver: `|A| ≤ P t + π t²`, `A` its own area
/// (holes not taken out), `P` its length, `t` = [`SLIVER_NM`].
fn thin(ring: &[[f64; 2]]) -> bool {
    let t = SLIVER_NM;
    let per: f64 = (0..ring.len())
        .map(|i| {
            let (p, n) = (ring[i], ring[(i + 1) % ring.len()]);
            (n[0] - p[0]).hypot(n[1] - p[1])
        })
        .sum();
    board_model::poly::ring_area(ring).abs() <= per * t + std::f64::consts::PI * t * t
}

/// `r` with its thin pieces left out ([`thin`]), holes and all.
fn del_thin(mut r: Region) -> Region {
    r.retain(|q| !q.first().is_some_and(|o| thin(o)));
    r
}

/// The planes' copper: per slice, the analysed copper no other slice's
/// analysed copper covers (above or below), all slices' unioned, each
/// piece's outer contour alone grown by the expansion distance, and
/// unioned. The same area above and below; `None` when every piece of
/// copper has a partner on another slice.
fn plane(layers: &[Layer], (threads, budget): (usize, u64)) -> Result<Option<Region>, String> {
    let e = |x: board_model::poly::PolyError| x.to_string();
    let mut slices: Vec<(&str, Vec<&Region>)> = Vec::new();
    for l in layers {
        match slices.iter_mut().find(|(s, _)| *s == l.slice) {
            Some((_, r)) => r.push(&l.copper),
            None => slices.push((&l.slice, vec![&l.copper])),
        }
    }
    let lone = lone_pieces(&slices, (threads, budget)).map_err(e)?;
    if lone.is_empty() {
        return Ok(None);
    }
    // the pieces unioned and cleaned as every union is, each its outer
    // contour alone, then grown and unioned
    let mut lone: Region = board_model::poly::union(&lone)
        .map_err(e)?
        .into_iter()
        .filter_map(crate::tidy::clean)
        .collect();
    let everywhere = Rect {
        min_x: f64::NEG_INFINITY,
        min_y: f64::NEG_INFINITY,
        max_x: f64::INFINITY,
        max_y: f64::INFINITY,
    };
    for p in &mut lone {
        p.truncate(1);
        for outer in p {
            *outer = crate::tidy::simplify(outer, &everywhere, EDGE_TOLERANCE_NM);
        }
    }
    // each piece grown on its own, bounded to `budget`, then all unioned
    let grow_verts: usize = lone.iter().flatten().map(Vec::len).max().unwrap_or(1);
    let grow_each = (grow_verts.max(1) as f64) * LONE_BYTES_PER_VERTEX * 4.0;
    let grow_workers = ((budget as f64 / grow_each).floor() as usize).clamp(1, threads.max(1));
    let grown: Region = crate::pool::par_map_items(&lone, grow_workers, &|p| {
        board_model::poly::grow(&vec![p.clone()], EXPANSION_NM, EDGE_TOLERANCE_NM)
    })
    .into_iter()
    .collect::<Result<Vec<Region>, _>>()
    .map_err(e)?
    .into_iter()
    .flatten()
    .collect();
    let total_verts: usize = grown.iter().flatten().map(Vec::len).sum();
    let union_each = (total_verts.max(1) as f64) * LONE_BYTES_PER_VERTEX;
    let union_workers = ((budget as f64 / union_each).floor() as usize).clamp(1, threads.max(1));
    let grown =
        tree_union(grown.into_iter().map(|p| vec![p]).collect(), union_workers).map_err(e)?;
    Ok((!grown.is_empty()).then_some(grown))
}

/// Adds the planes to `layers` (first and last), every stack they need to
/// `stacks` (layer indices shifted past the plane above), and shifts the
/// barrels' layers. `(threads, budget)` bounds the lone-copper booleans
/// run at once (`lone_threads`).
///
/// # Errors
/// No copper, or a dielectric fit.
pub fn add(
    layers: &mut Vec<Layer>,
    stacks: &mut HashMap<(usize, usize), Stack>,
    barrels: &mut [Post],
    ds: &DistantStacks,
    (threads, budget): (usize, u64),
) -> Result<(), String> {
    let Some(copper) = plane(layers, (threads, budget))? else {
        return Ok(());
    };
    let n = layers.len();
    // the wideband Debye law, as the board's gaps
    let fit = |s: &Stack| s.clone().debye(crate::board::distant::F_REF_HZ);
    let mut out: HashMap<(usize, usize), Stack> = stacks
        .drain()
        .map(|((i, j), s)| ((i + 1, j + 1), s))
        .collect();
    for (j, [up, down]) in ds.per_layer.iter().enumerate() {
        out.insert((0, j + 1), fit(up)?);
        out.insert((j + 1, n + 1), fit(down)?);
    }
    out.insert((0, n + 1), fit(&ds.through)?);
    *stacks = out;
    layers.insert(
        0,
        Layer {
            slice: ABOVE.to_string(),
            net: ABOVE.to_string(),
            copper: copper.clone(),
            pads: Vec::new(),
        },
    );
    layers.push(Layer {
        slice: BELOW.to_string(),
        net: BELOW.to_string(),
        copper,
        pads: Vec::new(),
    });
    for p in barrels {
        p.layers = [p.layers[0] + 1, p.layers[1] + 1];
    }
    Ok(())
}

/// Bytes one pairwise slice difference holds per input vertex.
const LONE_BYTES_PER_VERTEX: f64 = 240.0;

/// One unioned slice with its total area and per-polygon outer bounding boxes.
struct SliceUnion<'a> {
    region: Cow<'a, Region>,
    boxes: Vec<Option<Rect>>,
    area: f64,
    verts: usize,
}

fn poly_outer_box(p: &Polygon) -> Option<Rect> {
    let outer = p.first()?;
    let mut it = outer.iter();
    let &[x0, y0] = it.next()?;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (x0, y0, x0, y0);
    for &[x, y] in it {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    Some(Rect {
        min_x,
        min_y,
        max_x,
        max_y,
    })
}

/// Per slice, its copper no other slice's covers (thin contours left out),
/// all slices' together: each slice is unioned once (borrowed directly when
/// single-layer), then subtracted largest-area partner first with bbox pruning.
fn lone_pieces(
    slices: &[(&str, Vec<&Region>)],
    (threads, budget): (usize, u64),
) -> Result<Region, board_model::poly::PolyError> {
    if slices.len() <= 1 {
        let mut lone = Region::new();
        if let Some((_, regs)) = slices.first() {
            let r = if regs.len() == 1 {
                (*regs[0]).clone()
            } else {
                board_model::poly::union_refs(regs)?
            };
            lone.extend(del_thin(
                r.into_iter().filter_map(crate::tidy::clean).collect(),
            ));
        }
        return Ok(lone);
    }
    let idx: Vec<usize> = (0..slices.len()).collect();
    let max_slice_verts = slices
        .iter()
        .map(|(_, regs)| {
            regs.iter()
                .flat_map(|r| r.iter())
                .flatten()
                .map(Vec::len)
                .sum::<usize>()
        })
        .max()
        .unwrap_or(1);
    let union_each = (max_slice_verts.max(1) as f64) * LONE_BYTES_PER_VERTEX * 2.0;
    let union_workers = ((budget as f64 / union_each).floor() as usize).clamp(1, threads.max(1));
    let unions: Vec<SliceUnion<'_>> = crate::pool::par_map_items(&idx, union_workers, &|&k| {
        let regs = &slices[k].1;
        let region: Cow<'_, Region> = if regs.len() == 1 {
            Cow::Borrowed(regs[0])
        } else {
            Cow::Owned(board_model::poly::union_refs(regs)?)
        };
        let boxes: Vec<Option<Rect>> = region.iter().map(poly_outer_box).collect();
        let area: f64 = region.iter().map(board_model::poly::polygon_area).sum();
        let verts: usize = region.iter().flatten().map(Vec::len).sum();
        Ok(SliceUnion {
            region,
            boxes,
            area,
            verts,
        })
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    let mut by_area: Vec<usize> = (0..unions.len()).collect();
    by_area.sort_by(|&a, &b| unions[b].area.total_cmp(&unions[a].area));
    let max_verts = unions.iter().map(|u| u.verts).max().unwrap_or(0);
    let each = (2 * max_verts).max(1) as f64 * LONE_BYTES_PER_VERTEX;
    let workers = ((budget as f64 / each).floor() as usize).clamp(1, threads.max(1));
    let parts = crate::pool::par_map_items(&idx, workers, &|&k| {
        let mut rem: Region = unions[k].region.as_ref().clone();
        for &j in &by_area {
            if j == k || rem.is_empty() {
                continue;
            }
            let Some(rbox) = board_model::poly::region_bounds(&rem) else {
                break;
            };
            let clip: Vec<&Polygon> = unions[j]
                .region
                .iter()
                .zip(&unions[j].boxes)
                .filter(|(_, b)| b.is_some_and(|b| b.intersects(&rbox)))
                .map(|(p, _)| p)
                .collect();
            if clip.is_empty() {
                continue;
            }
            rem = board_model::poly::difference_polys(&rem, &clip)?;
        }
        Ok(del_thin(
            rem.into_iter().filter_map(crate::tidy::clean).collect(),
        ))
    });
    let mut lone = Region::new();
    for p in parts {
        lone.extend(p?);
    }
    Ok(lone)
}

/// The union of `parts` by pairs, in parallel rounds, the odd one carried.
fn tree_union(
    mut parts: Vec<Region>,
    threads: usize,
) -> Result<Region, board_model::poly::PolyError> {
    while parts.len() > 1 {
        let odd = (parts.len() % 2 == 1).then(|| parts.pop()).flatten();
        let pairs: Vec<(Region, Region)> = {
            let mut it = parts.into_iter();
            let mut out = Vec::new();
            while let (Some(a), Some(b)) = (it.next(), it.next()) {
                out.push((a, b));
            }
            out
        };
        let merged = crate::pool::par_map_items(&pairs, threads, &|(a, b)| {
            board_model::poly::union_refs(&[a, b])
        });
        parts = merged.into_iter().collect::<Result<_, _>>()?;
        parts.extend(odd);
    }
    Ok(parts.pop().unwrap_or_default())
}
