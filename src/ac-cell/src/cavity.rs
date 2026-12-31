//! A cell region's overlap (cavity) records, formed by a walk down the
//! slices.
//!
//! Each layer's metal in the region (one net on one slice, all its pieces
//! as one region) walks the slices below it in depth order. On each slice
//! every piece `B` whose box meets it is crossed with the same `A`; a
//! crossing `C` is kept when its area is above the floor (strict), as a
//! record keyed (upper layer, lower layer). The kept `B` are then taken
//! out of `A`, and the walk stops when nothing is left. A record holds
//! `C`'s area, its boundary less what lies on the region box's lines
//! (`P = L − H − V`), its x and y lengths less the same (`Ex = Lx − H`,
//! `Ey = Ly − V`) and its outer contours' box.

use crate::cells::Cell;
use board_model::poly::{self, PolyError, Rect, Region};
use std::collections::BTreeMap;

/// A record's key: the upper and the lower layer.
pub type Pair = (usize, usize);

/// One overlap record (nm, nm²).
#[derive(Clone, Debug)]
pub struct Record {
    /// `C`'s area (holes subtracted).
    pub area: f64,
    /// `C`'s boundary, holes included, less its straight segments on the
    /// region box's lines.
    pub p: f64,
    /// `C`'s x length less the segments on the box's `y` lines, and its y
    /// length less those on its `x` lines.
    pub ex: f64,
    pub ey: f64,
    /// The box of `C`'s outer contours.
    pub bbox: Option<Rect>,
}

fn area(r: &Region) -> f64 {
    r.iter().map(poly::polygon_area).sum()
}

/// `r` cleaned as every boolean's result is ([`crate::tidy`]).
fn clean(r: Region) -> Region {
    r.into_iter().filter_map(crate::tidy::clean).collect()
}

/// The box of `r`'s outer contours (holes skipped, zero allocations).
fn outer_box(r: &Region) -> Option<Rect> {
    poly::region_bounds(r)
}

/// Whether `r` is a single hole-free axis-aligned integer rectangle matching `b`
/// with both sides above `LITTER_NM` (4 nm), so `tidy::clean` is a no-op.
fn is_full_box(r: &Region, b: &Rect) -> bool {
    let Some(pr) = crate::cells::axis_int_rect(r) else {
        return false;
    };
    pr.min_x == b.min_x
        && pr.max_x == b.max_x
        && pr.min_y == b.min_y
        && pr.max_y == b.max_y
        && (b.max_x - b.min_x) > 6.0
        && (b.max_y - b.min_y) > 6.0
}

#[derive(Default)]
struct EdgeSums {
    l: f64,
    lx: f64,
    ly: f64,
    h: f64,
    v: f64,
}

fn accum_ring_edges(ring: &[[f64; 2]], b: &Rect, s: &mut EdgeSums) {
    let n = ring.len();
    for k in 0..n {
        let (p, q) = (ring[k], ring[(k + 1) % n]);
        let (dx, dy) = ((q[0] - p[0]).abs(), (q[1] - p[1]).abs());
        s.l += if dy == 0.0 {
            dx
        } else if dx == 0.0 {
            dy
        } else {
            dx.hypot(dy)
        };
        s.lx += dx;
        s.ly += dy;
        if p[1] == q[1] && (p[1] == b.min_y || p[1] == b.max_y) {
            s.h += dx;
        }
        if p[0] == q[0] && (p[0] == b.min_x || p[0] == b.max_x) {
            s.v += dy;
        }
    }
}

/// `c`'s record against the region's integer bounds `b`: the
/// straight segments lying on a line of `b` (both ends' `y` equal to its
/// low or high `y`: `H`; both ends' `x` on its low or high `x`: `V`;
/// exact compares, our coordinates being whole nanometres after every
/// boolean) are taken out of the boundary and its projections.
///
/// Contours of zero area (the spikes a boolean leaves where two edges
/// coincide) are left out: they bound no metal, so they are no
/// fringing edge.
fn record(c: &Region, b: &Rect) -> Record {
    let mut s = EdgeSums::default();
    let mut area_sum = 0.0;
    let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for poly in c {
        let Some(outer) = poly.first() else {
            continue;
        };
        let outer_a = poly::ring_area(outer);
        if outer_a == 0.0 {
            continue;
        }
        let mut poly_a = outer_a.abs();
        for &[x, y] in outer {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        accum_ring_edges(outer, b, &mut s);
        for hole in &poly[1..] {
            let a = poly::ring_area(hole);
            if a != 0.0 {
                poly_a -= a.abs();
                accum_ring_edges(hole, b, &mut s);
            }
        }
        area_sum += poly_a.max(0.0);
    }
    let bbox = (min_x <= max_x).then_some(Rect {
        min_x,
        min_y,
        max_x,
        max_y,
    });
    Record {
        area: area_sum,
        p: s.l - s.h - s.v,
        ex: s.lx - s.h,
        ey: s.ly - s.v,
        bbox,
    }
}

/// Each layer's metal in the region of integer bounds `b` from a cell's
/// metal `copper`: crossed with the box, cleaned, and dropped
/// as a whole when its area is below `floor` (nm², strict).
///
/// # Errors
/// A polygon boolean fails.
pub fn pieces(copper: &[Region], b: &Rect, floor: f64) -> Result<Vec<Region>, PolyError> {
    copper
        .iter()
        .map(|c| {
            if c.is_empty() || !outer_box(c).is_some_and(|r| r.intersects(b)) {
                return Ok(Vec::new());
            }
            if let Some(pr) = crate::cells::axis_int_rect(c)
                && pr.min_x <= b.min_x
                && pr.max_x >= b.max_x
                && pr.min_y <= b.min_y
                && pr.max_y >= b.max_y
                && (b.max_x - b.min_x) > 6.0
                && (b.max_y - b.min_y) > 6.0
            {
                let a = (b.max_x - b.min_x) * (b.max_y - b.min_y);
                if a < floor {
                    return Ok(Vec::new());
                }
                return Ok(vec![vec![b.ring()]]);
            }
            let r = poly::clip_rect(c, b)?;
            let r = clean(r);
            Ok(if area(&r) < floor { Vec::new() } else { r })
        })
        .collect()
}

struct WalkState<'a> {
    metal: &'a [Region],
    boxes: Vec<Option<Rect>>,
    full: Vec<bool>,
    b: &'a Rect,
    box_area: f64,
    floor: f64,
    want_records: bool,
}

fn update_rem(
    ws: &WalkState<'_>,
    j: usize,
    a_ref: &Region,
    rem: &mut Option<Region>,
    covered: &mut bool,
) -> Result<(), PolyError> {
    if ws.full[j] {
        *covered = true;
        *rem = None;
    } else {
        let from = rem.as_ref().unwrap_or(a_ref);
        *rem = Some(clean(poly::difference(from, &ws.metal[j])?));
    }
    Ok(())
}

/// Crosses upper layer `i`'s current metal against one lower slice `slice_layers`.
fn cross_slice(
    ws: &WalkState<'_>,
    (i, a_ref, ab, a_is_full, more_slices): (usize, &Region, Rect, bool, bool),
    slice_layers: &[usize],
    emit: &mut impl FnMut(Pair, Option<Record>),
) -> Result<(Option<Region>, bool), PolyError> {
    let mut rem: Option<Region> = None;
    let mut covered = false;
    for &j in slice_layers {
        if !ws.boxes[j].is_some_and(|y| ab.intersects(&y)) {
            continue;
        }
        if a_is_full && ws.full[j] {
            if ws.box_area.partial_cmp(&ws.floor) == Some(std::cmp::Ordering::Greater) {
                let rec = ws.want_records.then_some(Record {
                    area: ws.box_area,
                    p: 0.0,
                    ex: 0.0,
                    ey: 0.0,
                    bbox: Some(*ws.b),
                });
                emit((i, j), rec);
                covered = true;
            }
            continue;
        }
        let c = clean(poly::intersect(a_ref, &ws.metal[j])?);
        if area(&c).partial_cmp(&ws.floor) != Some(std::cmp::Ordering::Greater) {
            continue;
        }
        emit((i, j), ws.want_records.then(|| record(&c, ws.b)));
        if more_slices && !covered {
            update_rem(ws, j, a_ref, &mut rem, &mut covered)?;
        }
    }
    Ok((if covered { None } else { rem }, covered))
}

/// Shared core walk: if `want_records` is false, computes only the set of
/// overlapping `(upper, lower)` pairs without calling `record()`.
fn walk_core(
    metal: &[Region],
    rank: &[usize],
    b: &Rect,
    floor: f64,
    max_slice: Option<&[usize]>,
    mut emit: impl FnMut(Pair, Option<Record>),
    want_records: bool,
) -> Result<(), PolyError> {
    let layers: Vec<usize> = (0..metal.len()).filter(|&l| !metal[l].is_empty()).collect();
    if layers.len() < 2 {
        return Ok(());
    }
    let last = layers.iter().map(|&l| rank[l]).max().unwrap_or(0);
    let mut by_slice: Vec<Vec<usize>> = vec![Vec::new(); last + 1];
    for &l in &layers {
        by_slice[rank[l]].push(l);
    }
    let ws = WalkState {
        metal,
        boxes: metal.iter().map(outer_box).collect(),
        full: metal.iter().map(|m| is_full_box(m, b)).collect(),
        b,
        box_area: (b.max_x - b.min_x) * (b.max_y - b.min_y),
        floor,
        want_records,
    };
    for &i in &layers {
        let stop_s = max_slice.map_or(last, |m| m[i].min(last));
        if rank[i] >= stop_s {
            continue;
        }
        let mut owned_a: Option<Region> = None;
        let mut a_is_full = ws.full[i];
        let mut abox = ws.boxes[i];
        for (s, slice_layers) in by_slice
            .iter()
            .enumerate()
            .take(stop_s + 1)
            .skip(rank[i] + 1)
        {
            let Some(ab) = abox else {
                break;
            };
            let a_ref: &Region = owned_a.as_ref().unwrap_or(&metal[i]);
            let (rem, emptied) = cross_slice(
                &ws,
                (i, a_ref, ab, a_is_full, s < stop_s),
                slice_layers,
                &mut emit,
            )?;
            if emptied {
                break;
            }
            if let Some(r) = rem {
                if area(&r) < floor * 1e-18 {
                    break;
                }
                abox = outer_box(&r);
                a_is_full = false;
                owned_a = Some(r);
            }
        }
    }
    Ok(())
}

/// The overlap records of a region: `metal` per layer (the
/// region's pieces), `rank` each layer's slice, `b` the region's integer
/// bounds, `floor` the board's least area (nm²).
///
/// # Errors
/// A polygon boolean fails.
pub fn walk(
    metal: &[Region],
    rank: &[usize],
    b: &Rect,
    floor: f64,
) -> Result<BTreeMap<Pair, Record>, PolyError> {
    let mut out = BTreeMap::new();
    walk_core(
        metal,
        rank,
        b,
        floor,
        None,
        |pair, rec| {
            if let Some(r) = rec {
                out.insert(pair, r);
            }
        },
        true,
    )?;
    Ok(out)
}

/// Overlap keys of cell `c`'s whole box without computing record boundaries.
pub(crate) fn whole_keys(
    c: &Cell,
    rank: &[usize],
    floor: f64,
) -> Result<std::collections::HashSet<Pair>, PolyError> {
    let b = crate::cells::int_box(&c.rect);
    let mut out = std::collections::HashSet::new();
    walk_core(
        &c.copper,
        rank,
        &b,
        floor,
        None,
        |pair, _| {
            out.insert(pair);
        },
        false,
    )?;
    Ok(out)
}

/// The records of cell `c`'s whole box.
///
/// # Errors
/// A polygon boolean fails.
pub fn whole(c: &Cell, rank: &[usize], floor: f64) -> Result<BTreeMap<Pair, Record>, PolyError> {
    walk(&c.copper, rank, &crate::cells::int_box(&c.rect), floor)
}

/// The records of cell `c`'s half box toward `side` (`+x, +y, −x, −y`),
/// restricted to upper layers whose `max_slice[i] > rank[i]`.
pub(crate) fn half_for(
    c: &Cell,
    side: usize,
    rank: &[usize],
    floor: f64,
    max_slice: &[usize],
) -> Result<BTreeMap<Pair, Record>, PolyError> {
    let b = crate::cells::int_box(&c.half(side).0);
    let mut out = BTreeMap::new();
    walk_core(
        &pieces(&c.copper, &b, floor)?,
        rank,
        &b,
        floor,
        Some(max_slice),
        |pair, rec| {
            if let Some(r) = rec {
                out.insert(pair, r);
            }
        },
        true,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sq(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
        vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    #[test]
    fn the_walk_pairs_each_piece_with_the_first_metal_below() {
        // top plane over the whole box; slice 1 covers the left half; slice
        // 2 the whole box: the right half walks on to slice 2
        let b = Rect {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 1000.0,
            max_y: 1000.0,
        };
        let metal = vec![
            vec![vec![sq(0.0, 0.0, 1000.0, 1000.0)]],
            vec![vec![sq(0.0, 0.0, 500.0, 1000.0)]],
            vec![vec![sq(0.0, 0.0, 1000.0, 1000.0)]],
        ];
        let m = walk(&metal, &[0, 1, 2], &b, 1.0).unwrap();
        let r01 = &m[&(0, 1)];
        assert!((r01.area - 500_000.0).abs() < 1e-6);
        // only the cut at x = 500 is free: the rest lies on the box
        assert!((r01.p - 1000.0).abs() < 1e-9, "{}", r01.p);
        assert!((r01.ex - 0.0).abs() < 1e-9 && (r01.ey - 1000.0).abs() < 1e-9);
        let r02 = &m[&(0, 2)];
        assert!((r02.area - 500_000.0).abs() < 1e-6);
        assert!((r02.p - 1000.0).abs() < 1e-9);
        // slice 1's own walk meets slice 2 under all of it
        assert!((m[&(1, 2)].area - 500_000.0).abs() < 1e-6);
        assert_eq!(m.len(), 3);
    }

    #[test]
    fn a_crossing_at_or_under_the_floor_is_not_kept_nor_taken_out() {
        let b = Rect {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 1000.0,
            max_y: 1000.0,
        };
        let metal = vec![
            vec![vec![sq(0.0, 0.0, 1000.0, 1000.0)]],
            vec![vec![sq(0.0, 0.0, 10.0, 10.0)]],
            vec![vec![sq(0.0, 0.0, 1000.0, 1000.0)]],
        ];
        let m = walk(&metal, &[0, 1, 2], &b, 100.0).unwrap();
        assert!(!m.contains_key(&(0, 1)));
        assert!((m[&(0, 2)].area - 1e6).abs() < 1e-6);
    }
}
