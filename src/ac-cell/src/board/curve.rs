//! Straight segments and true circular arcs (metres), their intersections,
//! and the uniform box grid used to find candidates.

use std::f64::consts::PI;

pub type Pt = [f64; 2];

#[must_use]
pub fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}

#[must_use]
pub fn add(a: Pt, b: Pt) -> Pt {
    [a[0] + b[0], a[1] + b[1]]
}

#[must_use]
pub fn scale(a: Pt, s: f64) -> Pt {
    [a[0] * s, a[1] * s]
}

#[must_use]
pub fn cross(a: Pt, b: Pt) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[must_use]
pub fn dist(a: Pt, b: Pt) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// An axis-aligned box `[lo, hi]`.
pub type Bbox = [Pt; 2];

#[must_use]
pub fn bbox_union(a: Bbox, b: Bbox) -> Bbox {
    [
        [a[0][0].min(b[0][0]), a[0][1].min(b[0][1])],
        [a[1][0].max(b[1][0]), a[1][1].max(b[1][1])],
    ]
}

#[must_use]
pub fn bbox_contains(a: &Bbox, p: Pt) -> bool {
    a[0][0] <= p[0] && p[0] <= a[1][0] && a[0][1] <= p[1] && p[1] <= a[1][1]
}

/// One boundary curve. An arc runs from angle `t0` through `sweep`
/// (positive: counter-clockwise in the `x`–`y` plane); `a` and `b` are its
/// stored end points, which other curves share exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Curve {
    Line {
        a: Pt,
        b: Pt,
    },
    Arc {
        c: Pt,
        r: f64,
        t0: f64,
        sweep: f64,
        a: Pt,
        b: Pt,
    },
}

impl Curve {
    #[must_use]
    pub fn arc(c: Pt, r: f64, t0: f64, sweep: f64) -> Self {
        let at = |t: f64| [c[0] + r * t.cos(), c[1] + r * t.sin()];
        Self::Arc {
            c,
            r,
            t0,
            sweep,
            a: at(t0),
            b: at(t0 + sweep),
        }
    }

    #[must_use]
    pub fn start(&self) -> Pt {
        match *self {
            Self::Line { a, .. } | Self::Arc { a, .. } => a,
        }
    }

    #[must_use]
    pub fn end(&self) -> Pt {
        match *self {
            Self::Line { b, .. } | Self::Arc { b, .. } => b,
        }
    }

    /// The point at parameter `s ∈ [0, 1]` (on the true arc).
    #[must_use]
    pub fn at(&self, s: f64) -> Pt {
        match *self {
            Self::Line { a, b } => add(a, scale(sub(b, a), s)),
            Self::Arc {
                c, r, t0, sweep, ..
            } => {
                let t = t0 + s * sweep;
                [c[0] + r * t.cos(), c[1] + r * t.sin()]
            }
        }
    }

    #[must_use]
    pub fn length(&self) -> f64 {
        match *self {
            Self::Line { a, b } => dist(a, b),
            Self::Arc { r, sweep, .. } => r * sweep.abs(),
        }
    }

    /// Stack-allocated quadrant break parameters in `(0, 1)`, sorted ascending.
    pub(crate) fn quadrant_breaks_array(&self) -> ([f64; 5], usize) {
        let mut buf = [0.0f64; 5];
        let mut len = 0usize;
        let Self::Arc { t0, sweep, .. } = *self else {
            return (buf, 0);
        };
        let (lo, hi) = if sweep > 0.0 {
            (t0, t0 + sweep)
        } else {
            (t0 + sweep, t0)
        };
        let mut k = (lo / (PI / 2.0)).floor() + 1.0;
        while k * PI / 2.0 < hi && len < 5 {
            let s = (k * PI / 2.0 - t0) / sweep;
            if s > 1e-15 && s < 1.0 - 1e-15 {
                buf[len] = s;
                len += 1;
            }
            k += 1.0;
        }
        buf[..len].sort_by(f64::total_cmp);
        (buf, len)
    }

    /// The arc's sweep split at the extreme angles `k π/2` it passes, as
    /// parameter break points in `(0, 1)` (for monotone pieces).
    #[cfg(test)]
    #[must_use]
    pub fn quadrant_breaks(&self) -> Vec<f64> {
        let (buf, len) = self.quadrant_breaks_array();
        buf[..len].to_vec()
    }

    #[must_use]
    pub fn bbox(&self) -> Bbox {
        let (a, b) = (self.start(), self.end());
        let mut bb = [
            [a[0].min(b[0]), a[1].min(b[1])],
            [a[0].max(b[0]), a[1].max(b[1])],
        ];
        if matches!(self, Self::Arc { .. }) {
            let (buf, len) = self.quadrant_breaks_array();
            for &s in &buf[..len] {
                let p = self.at(s);
                bb = bbox_union(bb, [p, p]);
            }
        }
        bb
    }
}

/// Uniform grid over boxes, for candidate queries. Boxes spanning many
/// cells are kept in a list checked on every query.
#[derive(Clone, Debug, Default)]
pub struct BoxGrid {
    lo: Pt,
    cell: f64,
    nx: usize,
    ny: usize,
    cells: Vec<Vec<u32>>,
    big: Vec<u32>,
    boxes: Vec<Bbox>,
}

impl BoxGrid {
    #[must_use]
    pub fn new(boxes: Vec<Bbox>) -> Self {
        if boxes.is_empty() {
            return Self::default();
        }
        let all = boxes.iter().copied().fold(boxes[0], bbox_union);
        let (w, h) = (
            (all[1][0] - all[0][0]).max(1e-300),
            (all[1][1] - all[0][1]).max(1e-300),
        );
        let target = (boxes.len() as f64).max(1.0);
        let cell = ((w * h) / target).sqrt().max(w.max(h) / 4096.0);
        let nx = ((w / cell).ceil() as usize).max(1);
        let ny = ((h / cell).ceil() as usize).max(1);
        let mut grid = Self {
            lo: all[0],
            cell,
            nx,
            ny,
            cells: vec![Vec::new(); nx * ny],
            big: Vec::new(),
            boxes,
        };
        for k in 0..grid.boxes.len() {
            let (i0, j0, i1, j1) = grid.range(&grid.boxes[k]);
            if (i1 - i0 + 1) * (j1 - j0 + 1) > 256 {
                grid.big.push(k as u32);
                continue;
            }
            for i in i0..=i1 {
                for j in j0..=j1 {
                    grid.cells[j * nx + i].push(k as u32);
                }
            }
        }
        grid
    }

    fn index(&self, v: f64, lo: f64, n: usize) -> usize {
        (((v - lo) / self.cell).floor().max(0.0) as usize).min(n - 1)
    }

    fn range(&self, b: &Bbox) -> (usize, usize, usize, usize) {
        (
            self.index(b[0][0], self.lo[0], self.nx),
            self.index(b[0][1], self.lo[1], self.ny),
            self.index(b[1][0], self.lo[0], self.nx),
            self.index(b[1][1], self.lo[1], self.ny),
        )
    }

    /// Items whose box contains `p`, in index order.
    #[must_use]
    pub fn at_point(&self, p: Pt) -> Vec<usize> {
        if self.cells.is_empty() {
            return Vec::new();
        }
        let i = self.index(p[0], self.lo[0], self.nx);
        let j = self.index(p[1], self.lo[1], self.ny);
        let mut out: Vec<usize> = self.cells[j * self.nx + i]
            .iter()
            .chain(&self.big)
            .map(|&k| k as usize)
            .filter(|&k| bbox_contains(&self.boxes[k], p))
            .collect();
        out.sort_unstable();
        out
    }
}

/// Points of one loop in nanometres (arcs area-keeping, [`mesh_pack::arc_points`]).
#[must_use]
pub fn tess_loop(curves: &[Curve]) -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    for c in curves {
        match *c {
            Curve::Line { a, .. } => out.push(a),
            Curve::Arc {
                c: o,
                r,
                t0,
                sweep,
                a,
                b,
            } => out.extend(mesh_pack::arc_points(o, r, (t0, sweep), (a, b), 1.0)),
        }
    }
    out.into_iter().map(|p| [p[0] * 1e9, p[1] * 1e9]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn a_full_circle_breaks_at_its_quadrants() {
        let full = Curve::arc([1.0, 2.0], 0.5, 0.3, TAU);
        assert_eq!(full.quadrant_breaks().len(), 4);
        let bb = full.bbox();
        assert!((bb[0][0] - 0.5).abs() < 1e-14 && (bb[1][1] - 2.5).abs() < 1e-14);
    }
}
