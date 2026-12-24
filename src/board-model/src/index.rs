//! A static spatial index over axis-aligned boxes, for local queries
//! ("which items can be near this box?") in place of scans over a whole
//! board.
//!
//! Items are bucketed on a uniform grid sized to about one item per cell;
//! an item lands in every cell its box covers. A query returns, in
//! ascending order and without repeats, every item whose box intersects
//! the query box under [`Rect::intersects`] (touching counts), so callers
//! that need the first match in item order get the same answer as a scan.

use crate::poly::Rect;

/// Most cells along one axis: bounds the memory of very spread inputs.
const MAX_CELLS: usize = 2048;

/// Boxes bucketed on a uniform grid.
#[derive(Clone, Debug, Default)]
pub struct RectIndex {
    rects: Vec<Rect>,
    origin: [f64; 2],
    cell: f64,
    columns: usize,
    rows: usize,
    /// Item ids per cell, ascending.
    buckets: Vec<Vec<u32>>,
}

impl RectIndex {
    /// An index over `rects`; item `i` is `rects[i]`. Boxes with a
    /// non-finite or inverted extent are kept but never returned.
    #[must_use]
    pub fn new(rects: Vec<Rect>) -> Self {
        let valid = |r: &Rect| {
            r.min_x.is_finite()
                && r.min_y.is_finite()
                && r.max_x.is_finite()
                && r.max_y.is_finite()
                && r.min_x <= r.max_x
                && r.min_y <= r.max_y
        };
        let Some(bounds) = rects
            .iter()
            .filter(|r| valid(r))
            .copied()
            .reduce(|a, b| a.union(&b))
        else {
            return Self {
                rects,
                ..Self::default()
            };
        };
        let count = rects.len().max(1) as f64;
        let (width, height) = (bounds.max_x - bounds.min_x, bounds.max_y - bounds.min_y);
        // About one item per cell over the bounds' area.
        let cell = ((width * height / count).sqrt())
            .max(width / MAX_CELLS as f64)
            .max(height / MAX_CELLS as f64)
            .max(1.0);
        let columns = ((width / cell) as usize + 1).min(MAX_CELLS);
        let rows = ((height / cell) as usize + 1).min(MAX_CELLS);
        let mut index = Self {
            rects,
            origin: [bounds.min_x, bounds.min_y],
            cell,
            columns,
            rows,
            buckets: vec![Vec::new(); columns * rows],
        };
        for (id, rect) in index.rects.iter().enumerate() {
            if !valid(rect) {
                continue;
            }
            let (x0, y0, x1, y1) = index.cells_of(rect);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    index.buckets[y * columns + x].push(id as u32);
                }
            }
        }
        index
    }

    /// Item `id`'s box.
    #[must_use]
    pub fn rect(&self, id: usize) -> &Rect {
        &self.rects[id]
    }

    fn axis(&self, value: f64, origin: f64, cells: usize) -> usize {
        let at = ((value - origin) / self.cell).floor();
        if at <= 0.0 {
            0
        } else {
            (at as usize).min(cells - 1)
        }
    }

    /// The cell range a box covers, clamped to the grid.
    fn cells_of(&self, rect: &Rect) -> (usize, usize, usize, usize) {
        (
            self.axis(rect.min_x, self.origin[0], self.columns),
            self.axis(rect.min_y, self.origin[1], self.rows),
            self.axis(rect.max_x, self.origin[0], self.columns),
            self.axis(rect.max_y, self.origin[1], self.rows),
        )
    }

    /// Every item whose box intersects `query`, ascending.
    #[must_use]
    pub fn query(&self, query: &Rect) -> Vec<usize> {
        if self.buckets.is_empty() {
            return Vec::new();
        }
        let (x0, y0, x1, y1) = self.cells_of(query);
        let mut out: Vec<usize> = Vec::new();
        for y in y0..=y1 {
            for x in x0..=x1 {
                out.extend(
                    self.buckets[y * self.columns + x]
                        .iter()
                        .map(|&id| id as usize)
                        .filter(|&id| self.rects[id].intersects(query)),
                );
            }
        }
        if (x0, y0) != (x1, y1) {
            out.sort_unstable();
            out.dedup();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::RectIndex;
    use crate::poly::Rect;

    fn rect(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Rect {
        Rect {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    /// A small deterministic generator, so the test needs no dependency.
    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn queries_match_a_scan() {
        let mut s = 7;
        let mut rects: Vec<Rect> = (0..500)
            .map(|_| {
                let (x, y) = (lcg(&mut s) * 1e6, lcg(&mut s) * 1e6);
                let (w, h) = (lcg(&mut s) * 3e4, lcg(&mut s) * 3e4);
                rect(x, y, x + w, y + h)
            })
            .collect();
        // A board-sized box, a degenerate point box, and an empty one.
        rects.push(rect(-10.0, -10.0, 2e6, 2e6));
        rects.push(rect(5e5, 5e5, 5e5, 5e5));
        rects.push(rect(
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ));
        let index = RectIndex::new(rects.clone());
        for _ in 0..500 {
            let (x, y) = (lcg(&mut s) * 1.2e6 - 1e5, lcg(&mut s) * 1.2e6 - 1e5);
            let w = lcg(&mut s) * 5e4;
            let q = rect(x, y, x + w, y + w);
            let scan: Vec<usize> = (0..rects.len())
                .filter(|&i| rects[i].intersects(&q))
                .collect();
            assert_eq!(index.query(&q), scan);
        }
    }

    #[test]
    fn touching_boxes_are_returned() {
        let index = RectIndex::new(vec![
            rect(0.0, 0.0, 10.0, 10.0),
            rect(20.0, 0.0, 30.0, 10.0),
        ]);
        // Sharing an edge, a corner, and a degenerate point on an edge.
        assert_eq!(index.query(&rect(10.0, 2.0, 20.0, 3.0)), vec![0, 1]);
        assert_eq!(index.query(&rect(30.0, 10.0, 40.0, 20.0)), vec![1]);
        assert_eq!(index.query(&rect(10.0, 5.0, 10.0, 5.0)), vec![0]);
        assert!(index.query(&rect(10.5, 0.0, 19.5, 10.0)).is_empty());
    }

    #[test]
    fn an_empty_index_returns_nothing() {
        assert!(
            RectIndex::new(Vec::new())
                .query(&rect(0.0, 0.0, 1.0, 1.0))
                .is_empty()
        );
    }
}
