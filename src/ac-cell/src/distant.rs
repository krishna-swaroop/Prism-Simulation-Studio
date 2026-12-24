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
use board_model::poly::{Rect, Region};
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
fn plane(layers: &[Layer], budget: u64) -> Result<Option<Region>, String> {
    let e = |x: board_model::poly::PolyError| x.to_string();
    let mut slices: Vec<(&str, Region)> = Vec::new();
    for l in layers {
        match slices.iter_mut().find(|(s, _)| *s == l.slice) {
            Some((_, r)) => r.extend(l.copper.iter().cloned()),
            None => slices.push((&l.slice, l.copper.clone())),
        }
    }
    let lone = lone_pieces(&slices, budget).map_err(e)?;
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
    // each piece grown on its own, in parallel, then all unioned
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let grown: Region = crate::pool::par_map_items(&lone, threads, &|p| {
        board_model::poly::grow(&vec![p.clone()], EXPANSION_NM, EDGE_TOLERANCE_NM)
    })
    .into_iter()
    .collect::<Result<Vec<Region>, _>>()
    .map_err(e)?
    .into_iter()
    .flatten()
    .collect();
    let grown = tree_union(grown.into_iter().map(|p| vec![p]).collect()).map_err(e)?;
    Ok((!grown.is_empty()).then_some(grown))
}

/// Adds the planes to `layers` (first and last), every stack they need to
/// `stacks` (layer indices shifted past the plane above), and shifts the
/// barrels' layers. `budget` (bytes) bounds the lone-copper booleans
/// run at once (`lone_threads`).
///
/// # Errors
/// No copper, or a dielectric fit.
pub fn add(
    layers: &mut Vec<Layer>,
    stacks: &mut HashMap<(usize, usize), Stack>,
    barrels: &mut [Post],
    ds: &DistantStacks,
    budget: u64,
) -> Result<(), String> {
    let Some(copper) = plane(layers, budget)? else {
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
    let layer = |name: &str| Layer {
        slice: name.to_string(),
        net: name.to_string(),
        copper: copper.clone(),
        pads: Vec::new(),
    };
    layers.insert(0, layer(ABOVE));
    layers.push(layer(BELOW));
    for p in barrels {
        p.layers = [p.layers[0] + 1, p.layers[1] + 1];
    }
    Ok(())
}

/// Bytes one slice's difference holds per input vertex (its own copper
/// and every other slice's, all in the boolean at once), measured on the
/// largest boards tried.
const LONE_BYTES_PER_VERTEX: f64 = 120.0;

/// Slices differenced at once: as many as `budget` (bytes) holds at
/// [`LONE_BYTES_PER_VERTEX`] per input vertex, at least one, at most the
/// cores.
fn lone_threads(slices: &[(&str, Region)], budget: u64) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let vertices: usize = slices
        .iter()
        .flat_map(|(_, r)| r.iter().flatten())
        .map(Vec::len)
        .sum();
    let each = vertices as f64 * LONE_BYTES_PER_VERTEX;
    let fit = (budget as f64 / each.max(1.0)).floor();
    (fit.min(cores as f64) as usize).clamp(1, cores)
}

/// Per slice, its copper no other slice's covers (thin contours left out),
/// all slices' together; the slices in parallel, as many at once as
/// [`lone_threads`] allows within `budget` (bytes).
fn lone_pieces(
    slices: &[(&str, Region)],
    budget: u64,
) -> Result<Region, board_model::poly::PolyError> {
    let threads = lone_threads(slices, budget);
    let idx: Vec<usize> = (0..slices.len()).collect();
    let parts = crate::pool::par_map_items(&idx, threads, &|&k| {
        // every other slice's copper, in slice order, as the clip
        let others: Vec<&Region> = slices
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != k)
            .map(|(_, (_, r))| r)
            .collect();
        let mine = board_model::poly::union(&slices[k].1)?;
        let r = board_model::poly::difference_all(&mine, &others)?;
        Ok(del_thin(
            r.into_iter().filter_map(crate::tidy::clean).collect(),
        ))
    });
    let mut lone = Region::new();
    for p in parts {
        lone.extend(p?);
    }
    Ok(lone)
}

/// The union of `parts` by pairs, in parallel rounds, the odd one carried.
fn tree_union(mut parts: Vec<Region>) -> Result<Region, board_model::poly::PolyError> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    while parts.len() > 1 {
        let pairs: Vec<usize> = (0..parts.len() / 2).collect();
        let merged = crate::pool::par_map_items(&pairs, threads, &|&k| {
            let both: Region = parts[2 * k]
                .iter()
                .chain(&parts[2 * k + 1])
                .cloned()
                .collect();
            board_model::poly::union(&both)
        });
        let odd = (parts.len() % 2 == 1).then(|| parts.pop()).flatten();
        parts = merged.into_iter().collect::<Result<_, _>>()?;
        parts.extend(odd);
    }
    Ok(parts.pop().unwrap_or_default())
}
