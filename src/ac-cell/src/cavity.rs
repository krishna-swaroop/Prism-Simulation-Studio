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

/// The box of `r`'s outer contours (holes skipped).
fn outer_box(r: &Region) -> Option<Rect> {
    let outers: Region = r
        .iter()
        .filter_map(|p| p.first().map(|o| vec![o.clone()]))
        .collect();
    poly::region_bounds(&outers)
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
fn record(c: Region, b: &Rect) -> Record {
    let c: Region = c
        .into_iter()
        .filter(|p| p.first().is_some_and(|o| poly::ring_area(o) != 0.0))
        .map(|p| {
            p.into_iter()
                .filter(|r| poly::ring_area(r) != 0.0)
                .collect()
        })
        .collect();
    let (mut l, mut lx, mut ly, mut h, mut v) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for ring in c.iter().flatten() {
        let n = ring.len();
        for k in 0..n {
            let (p, q) = (ring[k], ring[(k + 1) % n]);
            let (dx, dy) = ((q[0] - p[0]).abs(), (q[1] - p[1]).abs());
            l += dx.hypot(dy);
            lx += dx;
            ly += dy;
            if p[1] == q[1] && (p[1] == b.min_y || p[1] == b.max_y) {
                h += dx;
            }
            if p[0] == q[0] && (p[0] == b.min_x || p[0] == b.max_x) {
                v += dy;
            }
        }
    }
    Record {
        area: area(&c),
        p: l - h - v,
        ex: lx - h,
        ey: ly - v,
        bbox: outer_box(&c),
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
            if c.is_empty() {
                return Ok(Vec::new());
            }
            let r = poly::clip_rect(c, b)?;
            let r = clean(r);
            Ok(if area(&r) < floor { Vec::new() } else { r })
        })
        .collect()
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
    let layers: Vec<usize> = (0..metal.len()).filter(|&l| !metal[l].is_empty()).collect();
    let boxes: Vec<Option<Rect>> = metal.iter().map(outer_box).collect();
    let last = layers.iter().map(|&l| rank[l]).max().unwrap_or(0);
    for &i in &layers {
        let mut a = metal[i].clone();
        for s in rank[i] + 1..=last {
            let Some(abox) = outer_box(&a) else {
                break;
            };
            // within the slice every piece is crossed with the same `A`;
            // the kept ones are taken out of it afterwards
            let mut rem: Option<Region> = None;
            for &j in layers.iter().filter(|&&j| rank[j] == s) {
                if !boxes[j].is_some_and(|y| abox.intersects(&y)) {
                    continue;
                }
                let c = poly::intersect(&a, &metal[j])?;
                let c = clean(c);
                if area(&c).partial_cmp(&floor) != Some(std::cmp::Ordering::Greater) {
                    continue;
                }
                // one record per key in a walk (a key met twice keeps the
                // later record)
                out.insert((i, j), record(c, b));
                let from = rem.as_ref().unwrap_or(&a);
                let d = poly::difference(from, &metal[j])?;
                rem = Some(clean(d));
            }
            if let Some(r) = rem {
                a = r;
                // stop when nothing is left
                if area(&a) < floor * 1e-18 {
                    break;
                }
            }
        }
    }
    Ok(out)
}

/// The records of cell `c`'s whole box.
///
/// # Errors
/// A polygon boolean fails.
pub fn whole(c: &Cell, rank: &[usize], floor: f64) -> Result<BTreeMap<Pair, Record>, PolyError> {
    walk(&c.copper, rank, &crate::cells::int_box(&c.rect), floor)
}

/// The records of cell `c`'s half box toward `side` (`+x, +y, −x, −y`):
/// the walk over the cell's metal crossed with that box.
///
/// # Errors
/// A polygon boolean fails.
pub fn half(
    c: &Cell,
    side: usize,
    rank: &[usize],
    floor: f64,
) -> Result<BTreeMap<Pair, Record>, PolyError> {
    let b = crate::cells::int_box(&c.half(side).0);
    walk(&pieces(&c.copper, &b, floor)?, rank, &b, floor)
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
