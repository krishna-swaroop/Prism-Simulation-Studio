//! Point location over a plane's operation shapes, to label each fragment
//! with the materialization operation its representative point lies in.
//!
//! Edges are bucketed by grid row, so a query only scans the edges that
//! cross its own row, even for a zone fill with many thousands of edges.

use board_model::model::OperationShape;
use board_model::poly::Pt;

struct Indexed {
    index: u32,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    first_row: i64,
    rows: Vec<Vec<(Pt, Pt)>>,
}

/// Locates points (nm) in operation shapes.
pub struct Locator {
    row_height: f64,
    origin_y: f64,
    shapes: Vec<Indexed>,
}

impl Locator {
    /// Indexes `operations` with rows `row_height` nm tall from `origin_y`.
    #[must_use]
    pub fn new(operations: &[OperationShape], origin_y: f64, row_height: f64) -> Self {
        let row = |y: f64| ((y - origin_y) / row_height).floor() as i64;
        let mut shapes: Vec<Indexed> = operations
            .iter()
            .map(|operation| {
                let first_row = row(operation.bounds.min_y);
                let count =
                    usize::try_from(row(operation.bounds.max_y) - first_row + 1).unwrap_or(1);
                let mut rows = vec![Vec::new(); count];
                for ring in operation.region.iter().flatten() {
                    for (position, a) in ring.iter().enumerate() {
                        let b = ring[(position + 1) % ring.len()];
                        let (low, high) = (row(a[1].min(b[1])), row(a[1].max(b[1])));
                        for r in low..=high {
                            if let Some(bucket) = usize::try_from(r - first_row)
                                .ok()
                                .and_then(|i| rows.get_mut(i))
                            {
                                bucket.push((*a, b));
                            }
                        }
                    }
                }
                Indexed {
                    index: operation.index,
                    min_x: operation.bounds.min_x,
                    min_y: operation.bounds.min_y,
                    max_x: operation.bounds.max_x,
                    max_y: operation.bounds.max_y,
                    first_row,
                    rows,
                }
            })
            .collect();
        shapes.sort_by_key(|shape| shape.index);
        Self {
            row_height,
            origin_y,
            shapes,
        }
    }

    /// The lowest operation index whose shape contains `point`.
    #[must_use]
    pub fn locate(&self, point: Pt) -> Option<u32> {
        let row = ((point[1] - self.origin_y) / self.row_height).floor() as i64;
        self.shapes
            .iter()
            .filter(|s| {
                s.min_x <= point[0]
                    && point[0] <= s.max_x
                    && s.min_y <= point[1]
                    && point[1] <= s.max_y
            })
            .find(|s| {
                usize::try_from(row - s.first_row)
                    .ok()
                    .and_then(|i| s.rows.get(i))
                    .is_some_and(|edges| odd_crossings(edges, point))
            })
            .map(|s| s.index)
    }
}

fn odd_crossings(edges: &[(Pt, Pt)], point: Pt) -> bool {
    let mut inside = false;
    for (a, b) in edges {
        if (a[1] > point[1]) != (b[1] > point[1]) {
            let x = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if point[0] < x {
                inside = !inside;
            }
        }
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;
    use board_model::poly::Rect;

    fn square(index: u32, min: f64, max: f64) -> OperationShape {
        let bounds = Rect {
            min_x: min,
            min_y: min,
            max_x: max,
            max_y: max,
        };
        OperationShape {
            index,
            region: vec![vec![bounds.ring()]],
            bounds,
            hole: None,
            zone_fill: false,
        }
    }

    #[test]
    fn finds_the_lowest_containing_operation() {
        let locator = Locator::new(&[square(7, 0.0, 100.0), square(3, 50.0, 150.0)], -10.0, 7.0);
        assert_eq!(locator.locate([10.0, 10.0]), Some(7));
        assert_eq!(locator.locate([75.0, 75.0]), Some(3));
        assert_eq!(locator.locate([140.0, 140.0]), Some(3));
        assert_eq!(locator.locate([200.0, 10.0]), None);
    }
}
