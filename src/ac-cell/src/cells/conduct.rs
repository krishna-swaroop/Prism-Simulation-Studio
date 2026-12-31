//! The half-cells' conductances and form records per layer.

use super::*;

/// Per cell: `(g, len, area)` per layer.
type CellHalves = (Vec<[f64; 4]>, Vec<[f64; 4]>, Vec<[f64; 4]>);

/// If `region` is a single hole-free axis-aligned integer rectangle, returns its `Rect`.
pub(crate) fn axis_int_rect(region: &[board_model::poly::Polygon]) -> Option<Rect> {
    let [poly] = region else {
        return None;
    };
    let [ring] = poly.as_slice() else {
        return None;
    };
    if ring.len() != 4 {
        return None;
    }
    let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &[x, y] in ring {
        if x != x.trunc() || y != y.trunc() {
            return None;
        }
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    if min_x >= max_x || min_y >= max_y {
        return None;
    }
    for i in 0..4 {
        let (a, b) = (ring[i], ring[(i + 1) % 4]);
        if a[0] != b[0] && a[1] != b[1] {
            return None;
        }
    }
    let area = poly::ring_area(ring).abs();
    let expected = (max_x - min_x) * (max_y - min_y);
    (area == expected).then_some(Rect {
        min_x,
        min_y,
        max_x,
        max_y,
    })
}

/// Fast path for a full integer rectangle covering half-cell `h`.
fn full_rect_side(
    full_rect: Option<Rect>,
    side: usize,
    (h, h0_area, axis): (Rect, f64, crate::bem::Axis),
    floor: f64,
) -> Option<(f64, f64, f64)> {
    let pr = full_rect?;
    let covers =
        pr.min_x <= h.min_x && pr.max_x >= h.max_x && pr.min_y <= h.min_y && pr.max_y >= h.max_y;
    let (hw, hh) = (h.max_x - h.min_x, h.max_y - h.min_y);
    if !covers || hw <= 6.0 || hh <= 6.0 {
        return None;
    }
    let raw_a = hw * hh;
    if raw_a.partial_cmp(&floor) != Some(std::cmp::Ordering::Greater) {
        return Some((0.0, 0.0, 0.0));
    }
    let len = if axis == crate::bem::Axis::X { hw } else { hh };
    let g = if side.is_multiple_of(2) {
        hh / hw
    } else {
        hw / hh
    };
    Some((g, len, raw_a.min(h0_area)))
}

/// Evaluates one half-cell `(h, h0_area, axis)` for `copper`.
fn eval_side(
    copper: &Region,
    full_rect: Option<Rect>,
    side: usize,
    (h, h0_area, axis): (Rect, f64, crate::bem::Axis),
    floor: f64,
) -> Result<(f64, f64, f64), PolyError> {
    if let Some(res) = full_rect_side(full_rect, side, (h, h0_area, axis), floor) {
        return Ok(res);
    }
    let piece = poly::clip_rect(copper, &h)?;
    let cleaned: Region = piece.into_iter().filter_map(crate::tidy::clean).collect();
    let Some(f) = form_of(&cleaned, &h, h0_area, floor) else {
        return Ok((0.0, 0.0, 0.0));
    };
    let a = f.area;
    let len = if axis == crate::bem::Axis::X {
        f.size[0]
    } else {
        f.size[1]
    };
    let solved = (f.touch[side] && f.touch[(side + 2) % 4])
        .then(|| crate::bem::half_cell(&cleaned, &h, side, floor))
        .flatten();
    let g = match solved {
        Some(g) => g,
        None if a > 0.0 && len > 0.0 => a / (len * len),
        None => 0.0,
    };
    Ok((g, len, a))
}

/// A cell's half-cell conductances (and copper lengths) for every active
/// layer with copper there, by [`crate::bem::half_cell`].
fn cell_g(
    c: &Cell,
    floor: f64,
    active_slices: Option<u64>,
    rank: &[usize],
) -> Result<CellHalves, PolyError> {
    let halves: [(Rect, f64, crate::bem::Axis); 4] = std::array::from_fn(|side| {
        let (h0, axis) = c.half(side);
        (int_box(&h0), h0.area(), axis)
    });
    let nl = c.copper.len();
    let mut gs = Vec::with_capacity(nl);
    let mut lens = Vec::with_capacity(nl);
    let mut areas = Vec::with_capacity(nl);
    for (l, copper) in c.copper.iter().enumerate() {
        let active = active_slices.is_none_or(|mask| {
            let r = rank[l];
            r < 64 && ((mask >> r) & 1 == 1)
        });
        if !active || copper.is_empty() {
            gs.push([0.0; 4]);
            lens.push([0.0; 4]);
            areas.push([0.0; 4]);
            continue;
        }
        let cbox = poly::region_bounds(copper);
        let full_rect = axis_int_rect(copper);
        let (mut out, mut len, mut area) = ([0.0; 4], [0.0; 4], [0.0; 4]);
        for side in 0..4 {
            let h = halves[side].0;
            if !cbox.is_some_and(|b| b.intersects(&h)) {
                continue;
            }
            let (g, l_s, a_s) = eval_side(copper, full_rect, side, halves[side], floor)?;
            out[side] = g;
            len[side] = l_s;
            area[side] = a_s;
        }
        gs.push(out);
        lens.push(len);
        areas.push(area);
    }
    Ok((gs, lens, areas))
}

/// Active slice bitmask for a coarse cell: slices coarsened at `co` or at any
/// strict ancestor of `co` (non-coarsened slices' conductances are never read).
fn coarse_slice_mask(co: &Coarse, node: &Node) -> u64 {
    let mut mask = co.below | co.above;
    let lvl = co.cell.level;
    for s in 0..node.cb.len().min(64) {
        if node.cb[s] < lvl || node.ca[s] < lvl {
            mask |= 1u64 << s;
        }
    }
    mask
}

/// Each leaf's and coarse cell's half-cell conductances (`cell_g`).
///
/// # Errors
/// A polygon boolean fails.
pub fn conductances(cells: &mut Cells, threads: usize) -> Result<(), PolyError> {
    let n = cells.leaves.len();
    let all: Vec<usize> = (0..n + cells.coarse.len()).collect();
    let (leaves, coarse, nodes, rank, floor) = (
        &cells.leaves,
        &cells.coarse,
        &cells.nodes,
        &cells.rank,
        cells.min_area,
    );
    let g = crate::pool::par_map_items(&all, threads, &|&k| {
        if k < n {
            cell_g(&leaves[k], floor, None, rank)
        } else {
            let co = &coarse[k - n];
            let mask = coarse_slice_mask(co, &nodes[co.node]);
            cell_g(&co.cell, floor, Some(mask), rank)
        }
    });
    let mut g = g.into_iter();
    for c in cells
        .leaves
        .iter_mut()
        .chain(cells.coarse.iter_mut().map(|c| &mut c.cell))
    {
        let (cg, cl, ca) = g.next().ok_or(PolyError)??;
        c.g = cg;
        c.len = cl;
        c.area = ca;
    }
    Ok(())
}
