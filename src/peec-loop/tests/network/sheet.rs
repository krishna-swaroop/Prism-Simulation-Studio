//! Copper sheets: square cells, a node at
//! each cell centre and a branch across each face two cells share, a
//! zero-thickness sheet bar from centre to centre as wide as the shared
//! part of the face (the quadtree rule for unequal neighbours), with
//! resistance `length / (σ t width)`.
//!
//! Cells are a uniform grid ([`Sheet::covering`]) or a quadtree graded
//! towards focus points ([`Sheet::graded`]): a cell splits while it is
//! nearer a focus than [`GROW`] times its size, down to the finest size,
//! so the mesh is fine where current enters or leaves the sheet (post feet,
//! where the field is singular) and coarse elsewhere. Barrels join a sheet
//! at the cells within their contact radius (merged into one node).

use peec_loop::network::{Branch, Network};
use peec_loop::{Axis, Bar, Barrel, KernelError};
use std::collections::HashMap;

/// A cell splits while nearer a focus than this many cell sizes.
pub const GROW: f64 = 2.0;
/// Cells on the copper's edge split down to this many finest units.
const EDGE_UNITS: i64 = 4;

/// One conductor layer's cells, in integer units of the finest size.
#[derive(Clone, Debug, PartialEq)]
pub struct Sheet {
    /// Height of the sheet (m): the copper's centre.
    pub z: f64,
    /// Thickness (m) and conductivity (S/m).
    pub t: f64,
    pub sigma: f64,
    /// The unit grid's origin (m) and unit (m).
    pub origin: [f64; 2],
    pub unit: f64,
    /// Cells: lower-left corner and side, in units.
    pub cells: Vec<([i64; 2], i64)>,
}

/// A sheet's nodes in a network.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Placed {
    /// Each cell's centre (m), half side (m) and node.
    cells: Vec<([f64; 2], f64, usize)>,
    z: f64,
}

/// Window, coarse and finest cell size (m).
pub type Grading = (([f64; 2], [f64; 2]), (f64, f64));

impl Sheet {
    fn centre(&self, (lo, n): ([i64; 2], i64)) -> [f64; 2] {
        let h = n as f64 / 2.0;
        [
            self.origin[0] + (lo[0] as f64 + h) * self.unit,
            self.origin[1] + (lo[1] as f64 + h) * self.unit,
        ]
    }

    /// The cells of `[x0, x1] × [y0, y1]` (m) on a uniform grid of `pitch`
    /// where `inside` holds at the cell centre.
    #[must_use]
    pub fn covering(
        z: f64,
        (t, sigma): (f64, f64),
        (lo, hi): ([f64; 2], [f64; 2]),
        pitch: f64,
        inside: &dyn Fn([f64; 2]) -> bool,
    ) -> Self {
        let n = [
            ((hi[0] - lo[0]) / pitch).ceil().max(1.0) as i64,
            ((hi[1] - lo[1]) / pitch).ceil().max(1.0) as i64,
        ];
        let mut s = Self {
            z,
            t,
            sigma,
            origin: lo,
            unit: pitch,
            cells: Vec::new(),
        };
        for i in 0..n[0] {
            for j in 0..n[1] {
                if inside(s.centre(([i, j], 1))) {
                    s.cells.push(([i, j], 1));
                }
            }
        }
        s
    }

    /// A quadtree over the window, graded towards `foci` (m) from `coarse`
    /// to `fine` cells, kept where `inside` holds at the cell centre; cells
    /// on the copper's edge split to `EDGE_UNITS` finest units.
    #[must_use]
    pub fn graded(
        z: f64,
        (t, sigma): (f64, f64),
        ((lo, hi), (coarse, fine)): Grading,
        foci: &[[f64; 2]],
        inside: &dyn Fn([f64; 2]) -> bool,
    ) -> Self {
        let levels = (coarse / fine).log2().ceil().max(0.0) as u32;
        let top = 1_i64 << levels;
        let span = top as f64 * fine;
        let n = [
            ((hi[0] - lo[0]) / span).ceil().max(1.0) as i64,
            ((hi[1] - lo[1]) / span).ceil().max(1.0) as i64,
        ];
        let mut s = Self {
            z,
            t,
            sigma,
            origin: lo,
            unit: fine,
            cells: Vec::new(),
        };
        let mut stack: Vec<([i64; 2], i64)> = (0..n[0])
            .flat_map(|i| (0..n[1]).map(move |j| ([i * top, j * top], top)))
            .collect();
        while let Some((c, size)) = stack.pop() {
            if size > 1 && s.splits((c, size), foci, inside) {
                let h = size / 2;
                stack.extend(
                    [[0, 0], [h, 0], [0, h], [h, h]].map(|d| ([c[0] + d[0], c[1] + d[1]], h)),
                );
            } else if inside(s.centre((c, size))) {
                s.cells.push((c, size));
            }
        }
        s
    }

    fn splits(
        &self,
        (c, size): ([i64; 2], i64),
        foci: &[[f64; 2]],
        inside: &dyn Fn([f64; 2]) -> bool,
    ) -> bool {
        let p = self.centre((c, size));
        let side = size as f64 * self.unit;
        let near = foci
            .iter()
            .any(|f| (f[0] - p[0]).hypot(f[1] - p[1]) < GROW * side + side / 2.0);
        if near {
            return true;
        }
        // on the copper's edge: corners and centre disagree
        let at = |dx: f64, dy: f64| inside([p[0] + dx * side, p[1] + dy * side]);
        let corners = [
            at(-0.5, -0.5),
            at(0.5, -0.5),
            at(-0.5, 0.5),
            at(0.5, 0.5),
            at(0.0, 0.0),
        ];
        size > EDGE_UNITS && corners.iter().any(|&v| v != corners[0])
    }

    /// Adds the sheet's nodes and branches to `net`.
    ///
    /// # Errors
    /// A malformed bar.
    pub fn add_to(&self, net: &mut Network) -> Result<Placed, KernelError> {
        let first = net.nodes;
        net.nodes += self.cells.len();
        // cells by their left and bottom edges, for the face search
        let mut by_x: HashMap<i64, Vec<usize>> = HashMap::new();
        let mut by_y: HashMap<i64, Vec<usize>> = HashMap::new();
        for (k, (c, _)) in self.cells.iter().enumerate() {
            by_x.entry(c[0]).or_default().push(k);
            by_y.entry(c[1]).or_default().push(k);
        }
        for (a, &(c, n)) in self.cells.iter().enumerate() {
            for (axis, edges) in [(Axis::X, &by_x), (Axis::Y, &by_y)] {
                let (k, o) = if axis == Axis::X { (0, 1) } else { (1, 0) };
                for &b in edges.get(&(c[k] + n)).into_iter().flatten() {
                    let (d, m) = self.cells[b];
                    let (from, to) = (c[o].max(d[o]), (c[o] + n).min(d[o] + m));
                    if to > from {
                        net.branches
                            .push(self.face((a, b), axis, (from, to), first)?);
                    }
                }
            }
        }
        let cells = self
            .cells
            .iter()
            .enumerate()
            .map(|(k, &(c, n))| (self.centre((c, n)), n as f64 * self.unit / 2.0, first + k))
            .collect();
        Ok(Placed { cells, z: self.z })
    }

    /// The branch across the face of cells `a` → `b` along `axis`, over the
    /// shared span `[from, to]` (units) of the other coordinate.
    fn face(
        &self,
        (a, b): (usize, usize),
        axis: Axis,
        (from, to): (i64, i64),
        first: usize,
    ) -> Result<Branch, KernelError> {
        let (p, q) = (self.centre(self.cells[a]), self.centre(self.cells[b]));
        let (k, o) = if axis == Axis::X { (0, 1) } else { (1, 0) };
        let lo = self.origin[o] + from as f64 * self.unit;
        let hi = self.origin[o] + to as f64 * self.unit;
        let mut min = [0.0, 0.0, self.z];
        let mut max = [0.0, 0.0, self.z];
        min[k] = p[k];
        max[k] = q[k];
        min[o] = lo;
        max[o] = hi;
        let r = (q[k] - p[k]) / (self.sigma * self.t * (hi - lo));
        Ok(Branch {
            element: Some(Bar::new(min, max, axis)?.into()),
            nodes: [first + a, first + b],
            r,
        })
    }
}

impl Placed {
    /// The node of the cell holding `p`.
    #[must_use]
    pub fn at(&self, p: [f64; 2]) -> Option<usize> {
        self.cells
            .iter()
            .find(|(c, h, _)| (p[0] - c[0]).abs() <= *h && (p[1] - c[1]).abs() <= *h)
            .map(|x| x.2)
    }

    /// The nodes of the cells whose centres lie within `r` of `p` (at least
    /// the cell holding `p`).
    #[must_use]
    pub fn within(&self, p: [f64; 2], r: f64) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .cells
            .iter()
            .filter(|(c, _, _)| (c[0] - p[0]).hypot(c[1] - p[1]) <= r)
            .map(|x| x.2)
            .collect();
        out.extend(self.at(p));
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The nodes of the cells whose centres satisfy `pick`.
    #[must_use]
    pub fn select(&self, pick: &dyn Fn([f64; 2]) -> bool) -> Vec<usize> {
        self.cells
            .iter()
            .filter(|(c, _, _)| pick(*c))
            .map(|x| x.2)
            .collect()
    }
}

/// Merges `nodes` into one (the first): every branch and port end on one
/// of them is moved to it, and branches inside the merged node are left
/// out. Returns the merged node.
///
/// A merged node is a contact (a via's land, a pad): the copper inside it
/// is the contact itself, not sheet. Kept, its branches would be shorted
/// at both ends, closed loops whose induced currents lower the inductance
/// (a two-via plane pair: −1.1 %). The DC engine leaves links inside one
/// unknown out the same way.
#[must_use]
pub fn merge(net: &mut Network, nodes: &[usize]) -> Option<usize> {
    let (&keep, rest) = nodes.split_first()?;
    let moved = |n: &mut usize| {
        if rest.contains(n) {
            *n = keep;
        }
    };
    for b in &mut net.branches {
        b.nodes.iter_mut().for_each(moved);
    }
    for p in &mut net.ports {
        p.iter_mut().for_each(moved);
    }
    net.branches.retain(|b| b.nodes[0] != b.nodes[1]);
    Some(keep)
}

/// A vertical barrel between two nodes (`z[0]` at `nodes[0]`): a tube of
/// `r_inner..r_outer` (m), resistance from its wall at DC.
///
/// # Errors
/// A malformed barrel.
pub fn barrel(
    net: &mut Network,
    centre: [f64; 2],
    (z, nodes): ([f64; 2], [usize; 2]),
    (r_inner, r_outer): (f64, f64),
    sigma: f64,
) -> Result<(), KernelError> {
    let area = std::f64::consts::PI * (r_outer * r_outer - r_inner * r_inner);
    let r = if area > 0.0 {
        (z[1] - z[0]).abs() / (sigma * area)
    } else {
        0.0
    };
    let (lo, hi, n) = if z[0] <= z[1] {
        (z[0], z[1], nodes)
    } else {
        (z[1], z[0], [nodes[1], nodes[0]])
    };
    net.branches.push(Branch {
        element: Some(Barrel::new(centre, [lo, hi], r_inner, r_outer)?.into()),
        nodes: n,
        r,
    });
    Ok(())
}
