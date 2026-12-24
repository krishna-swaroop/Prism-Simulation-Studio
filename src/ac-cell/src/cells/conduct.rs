//! The half-cells' conductances and form records per layer.

use super::*;

/// Per side: conductance, copper length, copper area and form record.
pub(super) type Halves = ([f64; 4], [f64; 4], [f64; 4], [Option<Form>; 4]);

/// A cell's half-cell conductances (and copper lengths) for every layer
/// with copper there, by [`crate::bem::half_cell`].
///
/// Each half-cell's metal is the cell's crossed with the half box in whole
/// nanometres and cleaned as every crossing ([`crate::tidy`]); its form
/// record ([`form_of`]) gives the length (the record's extent along the
/// normal) and area. A half-cell with no record (area not above `floor`)
/// carries nothing. Where no piece of the copper joins the two contact
/// lines, it conducts as its area over the square of the record's full
/// extent along the normal.
pub(super) fn cell_g(c: &Cell, floor: f64) -> Result<Vec<Halves>, PolyError> {
    c.copper
        .iter()
        .map(|copper| {
            let mut out = [0.0; 4];
            let mut len = [0.0; 4];
            let mut area = [0.0; 4];
            let mut forms = [None; 4];
            if copper.is_empty() {
                return Ok((out, len, area, forms));
            }
            for (side, g) in out.iter_mut().enumerate() {
                let (h0, axis) = c.half(side);
                let h = int_box(&h0);
                let piece = poly::clip_rect(copper, &h)?;
                let cleaned: Region = piece
                    .iter()
                    .cloned()
                    .filter_map(crate::tidy::clean)
                    .collect();
                let Some(f) = form_of(&cleaned, &h, h0.area(), floor) else {
                    continue;
                };
                forms[side] = Some(f);
                let a = f.area;
                area[side] = a;
                len[side] = if axis == crate::bem::Axis::X {
                    f.size[0]
                } else {
                    f.size[1]
                };
                let solved = crate::bem::half_cell(&cleaned, &h, side, floor);
                *g = match solved {
                    Some(g) => g,
                    // copper reaching only one of the half-cell's contact
                    // lines: area over the form's extent squared
                    None if a > 0.0 && len[side] > 0.0 => a / (len[side] * len[side]),
                    None => 0.0,
                };
            }
            Ok((out, len, area, forms))
        })
        .collect()
}

/// Each leaf's and coarse cell's half-cell conductances (`cell_g`).
///
/// # Errors
/// A polygon boolean fails.
pub fn conductances(cells: &mut Cells, threads: usize) -> Result<(), PolyError> {
    let n = cells.leaves.len();
    let all: Vec<usize> = (0..n + cells.coarse.len()).collect();
    let (leaves, coarse, floor) = (&cells.leaves, &cells.coarse, cells.min_area);
    let g = crate::pool::par_map_items(&all, threads, &|&k| {
        if k < n {
            cell_g(&leaves[k], floor)
        } else {
            cell_g(&coarse[k - n].cell, floor)
        }
    });
    let mut g = g.into_iter();
    for c in cells
        .leaves
        .iter_mut()
        .chain(cells.coarse.iter_mut().map(|c| &mut c.cell))
    {
        let per = g.next().ok_or(PolyError)??;
        c.g = per.iter().map(|h| h.0).collect();
        c.len = per.iter().map(|h| h.1).collect();
        c.area = per.iter().map(|h| h.2).collect();
        c.sides = per.iter().map(|h| h.3).collect();
    }
    Ok(())
}
