//! Point membership of exact shapes (lines and arcs) and of conductor
//! regions built from them.
//!
//! A shape is a set of closed loops; a point is inside when a ray towards
//! `+x` crosses the loops an odd number of times. Curves are cut into
//! `y`-monotone pieces (arcs at their extreme angles) and counted with the
//! half-open rule `y0 ≤ y < y1`, so shared end points count once. "Left of
//! the piece at height `y`" uses only orientation and distance-to-centre
//! tests, which stay exact in sign for points well off the curve.
//!
//! A conductor's copper follows `pi-mesh`'s rule per geometry class:
//! `(∪ add − ∪ cut) ∪ (∪ restore ∩ ∪ add)`, i.e. `add ∧ (¬cut ∨ restore)`,
//! united over classes, minus cut-outs that apply to every class.

use crate::kernel::curve::{Bbox, BoxGrid, Curve, Pt, bbox_contains, bbox_union, cross, sub};

#[derive(Clone, Copy, Debug)]
enum MonoKind {
    Line {
        a: Pt,
        b: Pt,
    },
    /// The piece lies on the half of the circle with `x ≥ c_x`.
    Right {
        c: Pt,
        r2: f64,
    },
    Left {
        c: Pt,
        r2: f64,
    },
}

#[derive(Clone, Copy, Debug)]
struct Mono {
    y0: f64,
    y1: f64,
    kind: MonoKind,
}

impl Mono {
    /// `p` lies strictly to the left (smaller `x`) of the piece at its height.
    fn left_of(&self, p: Pt) -> bool {
        match self.kind {
            MonoKind::Line { a, b } => {
                let o = cross(sub(b, a), sub(p, a));
                (o > 0.0) == (b[1] > a[1]) && o != 0.0
            }
            MonoKind::Right { c, r2 } => {
                let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
                dx < 0.0 || dx * dx + dy * dy < r2
            }
            MonoKind::Left { c, r2 } => {
                let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
                dx < 0.0 && dx * dx + dy * dy > r2
            }
        }
    }
}

fn monos_of(curve: &Curve, out: &mut Vec<Mono>) {
    match *curve {
        Curve::Line { a, b } => {
            if a[1] != b[1] {
                out.push(Mono {
                    y0: a[1].min(b[1]),
                    y1: a[1].max(b[1]),
                    kind: MonoKind::Line { a, b },
                });
            }
        }
        Curve::Arc {
            c, r, t0, sweep, ..
        } => {
            let mut cuts = vec![0.0];
            cuts.extend(curve.quadrant_breaks());
            cuts.push(1.0);
            for w in cuts.windows(2) {
                let y_at = |s: f64| {
                    if s == 0.0 {
                        curve.start()[1]
                    } else if s == 1.0 {
                        curve.end()[1]
                    } else {
                        // An extreme angle: exactly the top or bottom.
                        let t = t0 + s * sweep;
                        if t.sin() > 0.0 { c[1] + r } else { c[1] - r }
                    }
                };
                let (ya, yb) = (y_at(w[0]), y_at(w[1]));
                if ya == yb {
                    continue;
                }
                let mid = t0 + 0.5 * (w[0] + w[1]) * sweep;
                let r2 = r * r;
                let kind = if mid.cos() >= 0.0 {
                    MonoKind::Right { c, r2 }
                } else {
                    MonoKind::Left { c, r2 }
                };
                out.push(Mono {
                    y0: ya.min(yb),
                    y1: ya.max(yb),
                    kind,
                });
            }
        }
    }
}

/// Closed loops of curves; membership by crossing parity.
#[derive(Clone, Debug)]
pub struct Shape {
    pub loops: Vec<Vec<Curve>>,
    pub bbox: Bbox,
    monos: Vec<Mono>,
    /// Pieces per horizontal band, for shapes with many pieces.
    bands: Vec<Vec<u32>>,
    band_lo: f64,
    band_h: f64,
}

impl Shape {
    #[must_use]
    pub fn new(loops: Vec<Vec<Curve>>) -> Self {
        let mut monos = Vec::new();
        let mut bbox: Option<Bbox> = None;
        for c in loops.iter().flatten() {
            monos_of(c, &mut monos);
            let b = c.bbox();
            bbox = Some(bbox.map_or(b, |x| bbox_union(x, b)));
        }
        let bbox = bbox.unwrap_or([[0.0; 2]; 2]);
        let mut shape = Self {
            loops,
            bbox,
            monos,
            bands: Vec::new(),
            band_lo: bbox[0][1],
            band_h: 1.0,
        };
        if shape.monos.len() > 32 {
            let nb = (shape.monos.len() as f64).sqrt().ceil() as usize;
            let h = ((bbox[1][1] - bbox[0][1]) / nb as f64).max(1e-300);
            shape.band_h = h;
            shape.bands = vec![Vec::new(); nb];
            for (k, m) in shape.monos.iter().enumerate() {
                let b0 = shape.band(m.y0);
                let b1 = shape.band(m.y1);
                for b in &mut shape.bands[b0..=b1] {
                    b.push(k as u32);
                }
            }
        }
        shape
    }

    fn band(&self, y: f64) -> usize {
        (((y - self.band_lo) / self.band_h).floor().max(0.0) as usize).min(self.bands.len() - 1)
    }

    #[must_use]
    pub fn contains(&self, p: Pt) -> bool {
        if !bbox_contains(&self.bbox, p) {
            return false;
        }
        let test = |m: &Mono| m.y0 <= p[1] && p[1] < m.y1 && m.left_of(p);
        let count = if self.bands.is_empty() {
            self.monos.iter().filter(|m| test(m)).count()
        } else {
            self.bands[self.band(p[1])]
                .iter()
                .filter(|&&k| test(&self.monos[k as usize]))
                .count()
        };
        count % 2 == 1
    }

    /// Signed area by Green's theorem.
    #[must_use]
    pub fn area(&self) -> f64 {
        self.loops.iter().flatten().map(Curve::x_dy).sum()
    }
}

/// How a solid combines into its conductor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Add,
    Cut,
    Restore,
    /// Removes copper of every class (drills, barrels).
    Cutout,
}

#[derive(Clone, Debug)]
pub struct Solid {
    pub shape: Shape,
    pub role: Role,
    /// Class group: cuts and restores act on adds of the same group.
    pub group: u32,
}

/// The copper of one net on one slice.
#[derive(Clone, Debug)]
pub struct Conductor {
    pub solids: Vec<Solid>,
    groups: usize,
    grid: BoxGrid,
}

impl Conductor {
    #[must_use]
    pub fn new(solids: Vec<Solid>) -> Self {
        let groups = solids
            .iter()
            .map(|s| s.group as usize + 1)
            .max()
            .unwrap_or(0);
        let grid = BoxGrid::new(solids.iter().map(|s| s.shape.bbox).collect());
        Self {
            solids,
            groups,
            grid,
        }
    }

    #[must_use]
    pub fn contains(&self, p: Pt) -> bool {
        let mut flags = vec![[false; 3]; self.groups];
        for k in self.grid.at_point(p) {
            let s = &self.solids[k];
            let slot = match s.role {
                Role::Add => 0,
                Role::Cut => 1,
                Role::Restore => 2,
                Role::Cutout => 3,
            };
            if slot < 3 && flags[s.group as usize][slot] {
                continue;
            }
            if s.shape.contains(p) {
                if slot == 3 {
                    return false;
                }
                flags[s.group as usize][slot] = true;
            }
        }
        flags.iter().any(|f| f[0] && (!f[1] || f[2]))
    }

    /// The solids whose bounding box meets `window`: inside the window the
    /// same copper (a solid that contains no point of the window sets no
    /// flag there, so leaving it out changes no membership in it).
    #[must_use]
    pub fn within(&self, window: &crate::kernel::curve::Bbox) -> Self {
        let kept = self
            .solids
            .iter()
            .filter(|s| crate::kernel::curve::bbox_overlap(&s.shape.bbox, window))
            .cloned()
            .collect();
        Self::new(kept)
    }

    /// Every curve of every solid.
    pub fn curves(&self) -> impl Iterator<Item = &Curve> {
        self.solids
            .iter()
            .flat_map(|s| s.shape.loops.iter().flatten())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn square(x0: f64, y0: f64, w: f64) -> Vec<Curve> {
        let p = [[x0, y0], [x0 + w, y0], [x0 + w, y0 + w], [x0, y0 + w]];
        (0..4)
            .map(|k| Curve::Line {
                a: p[k],
                b: p[(k + 1) % 4],
            })
            .collect()
    }

    #[test]
    fn square_with_a_hole() {
        let hole = vec![Curve::arc([0.5, 0.5], 0.2, 0.0, -TAU)];
        let s = Shape::new(vec![square(0.0, 0.0, 1.0), hole]);
        assert!(s.contains([0.1, 0.1]));
        assert!(!s.contains([0.5, 0.5]));
        assert!(s.contains([0.5, 0.29]));
        assert!(!s.contains([0.5, 0.31]));
        assert!(!s.contains([1.1, 0.5]));
        assert!((s.area() - (1.0 - std::f64::consts::PI * 0.04)).abs() < 1e-14);
    }

    #[test]
    fn roles_combine_per_group() {
        let solids = vec![
            Solid {
                shape: Shape::new(vec![square(0.0, 0.0, 1.0)]),
                role: Role::Add,
                group: 0,
            },
            Solid {
                shape: Shape::new(vec![square(0.4, 0.4, 0.2)]),
                role: Role::Cut,
                group: 0,
            },
            Solid {
                shape: Shape::new(vec![square(0.45, 0.45, 0.1)]),
                role: Role::Add,
                group: 1,
            },
        ];
        let c = Conductor::new(solids);
        assert!(c.contains([0.2, 0.2]));
        assert!(!c.contains([0.42, 0.42]));
        assert!(c.contains([0.5, 0.5]));
    }
}
