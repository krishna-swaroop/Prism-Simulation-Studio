//! The background mesh: points of a graded quadtree joined by Delaunay. It
//! ignores the copper, which cuts it; only port circles get points of their
//! own, so the field round a port is resolved evenly.

use crate::kernel::curve::{Pt, dist};
use crate::kernel::mesh::BgMesh;
use crate::policy::GRADING;
use spade::{DelaunayTriangulation, Point2, Triangulation};

/// What the mesh covers and how fine it is, m.
#[derive(Clone, Debug, Default)]
pub struct BgSpec {
    pub lo: Pt,
    pub hi: Pt,
    /// Largest element size.
    pub h_max: f64,
    /// Port circles `(centre, radius)`.
    pub circles: Vec<(Pt, f64)>,
    /// Size sources `(centre, size)`; the size grows away from each.
    pub sizes: Vec<(Pt, f64)>,
}

/// Points on each port circle.
const CIRCLE_POINTS: usize = 12;

/// Size sources in buckets, so a cell asks only those that can refine it.
struct SizeField<'a> {
    spec: &'a BgSpec,
    sources: Vec<(Pt, f64)>,
    cell: f64,
    buckets: std::collections::HashMap<(i64, i64), Vec<u32>>,
}

impl<'a> SizeField<'a> {
    fn new(spec: &'a BgSpec) -> Self {
        let mut sources = spec.sizes.clone();
        let chord = std::f64::consts::TAU / CIRCLE_POINTS as f64;
        sources.extend(spec.circles.iter().map(|&(c, r)| (c, r * chord)));
        // past this distance no source is finer than h_max
        let cell = spec.h_max / GRADING;
        let mut buckets: std::collections::HashMap<(i64, i64), Vec<u32>> =
            std::collections::HashMap::new();
        for (k, (p, _)) in sources.iter().enumerate() {
            buckets
                .entry(Self::key(cell, *p))
                .or_default()
                .push(k as u32);
        }
        Self {
            spec,
            sources,
            cell,
            buckets,
        }
    }

    fn key(cell: f64, p: Pt) -> (i64, i64) {
        ((p[0] / cell).floor() as i64, (p[1] / cell).floor() as i64)
    }

    /// The size wanted at the point of the square `(centre, side)` nearest
    /// to each source.
    fn at(&self, c: Pt, side: f64) -> f64 {
        let (i, j) = Self::key(self.cell, c);
        let reach = 1 + (side / self.cell).ceil() as i64;
        let mut h = self.spec.h_max;
        for a in i - reach..=i + reach {
            for b in j - reach..=j + reach {
                for &k in self.buckets.get(&(a, b)).into_iter().flatten() {
                    let (p, s) = self.sources[k as usize];
                    let gap = |q: usize| ((p[q] - c[q]).abs() - 0.5 * side).max(0.0);
                    h = h.min(s + GRADING * gap(0).hypot(gap(1)));
                }
            }
        }
        h
    }
}

/// The mesh of `spec`.
///
/// # Errors
/// A point the triangulation cannot take.
pub fn background(spec: &BgSpec) -> Result<BgMesh, String> {
    let field = SizeField::new(spec);
    // Shifted off the board's round coordinates: a mesh line along a copper
    // edge makes slivers.
    let origin = [
        spec.lo[0] - 0.381_966 * spec.h_max,
        spec.lo[1] - 0.236_068 * spec.h_max,
    ];
    let count = |k: usize| ((spec.hi[k] - origin[k]) / spec.h_max).ceil().max(1.0) as usize;
    let mut stack: Vec<(Pt, f64)> = (0..count(0))
        .flat_map(|i| (0..count(1)).map(move |j| (i, j)))
        .map(|(i, j)| {
            let at = |k: usize, n: usize| origin[k] + (n as f64 + 0.5) * spec.h_max;
            ([at(0, i), at(1, j)], spec.h_max)
        })
        .collect();
    let mut points: Vec<Pt> = Vec::new();
    while let Some((c, side)) = stack.pop() {
        let q = 0.25 * side;
        if field.at(c, side) < 0.75 * side {
            stack.extend(
                [[-q, -q], [q, -q], [-q, q], [q, q]].map(|d| ([c[0] + d[0], c[1] + d[1]], 2.0 * q)),
            );
        } else {
            let e = 0.5 * side;
            points.extend([[-e, -e], [e, -e], [-e, e], [e, e]].map(|d| [c[0] + d[0], c[1] + d[1]]));
        }
    }
    let chord = std::f64::consts::TAU / CIRCLE_POINTS as f64;
    points.retain(|&p| {
        spec.circles
            .iter()
            .all(|&(c, r)| (dist(p, c) - r).abs() > 0.6 * r * chord)
    });
    for &(c, r) in &spec.circles {
        points.extend((0..CIRCLE_POINTS).map(|k| {
            let t = (k as f64 + 0.5) * chord;
            [c[0] + r * t.cos(), c[1] + r * t.sin()]
        }));
    }
    triangulate(&mut points)
}

fn triangulate(points: &mut Vec<Pt>) -> Result<BgMesh, String> {
    // shared corners differ in the last bits
    let snap = |x: f64| (x * 1e12).round();
    points.sort_by(|a, b| {
        (snap(a[0]), snap(a[1]))
            .partial_cmp(&(snap(b[0]), snap(b[1])))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    points.dedup_by(|a, b| snap(a[0]) == snap(b[0]) && snap(a[1]) == snap(b[1]));
    let input = points.iter().map(|p| Point2::new(p[0], p[1])).collect();
    let t = DelaunayTriangulation::<Point2<f64>>::bulk_load(input).map_err(|e| e.to_string())?;
    let p = t
        .vertices()
        .map(|v| [v.position().x, v.position().y])
        .collect();
    let tri = t
        .inner_faces()
        .map(|f| f.vertices().map(|v| v.index() as u32))
        .collect();
    Ok(BgMesh::new(p, tri))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mesh_fills_its_box_and_is_fine_where_asked() {
        let spec = BgSpec {
            lo: [0.0, 0.0],
            hi: [20e-3, 10e-3],
            h_max: 2e-3,
            circles: vec![([5e-3, 5e-3], 0.15e-3)],
            sizes: vec![([12e-3, 5e-3], 0.3e-3)],
        };
        let m = background(&spec).unwrap_or_else(|e| panic!("{e}"));
        let area: f64 = m.affine.iter().map(|a| 0.5 * a.det).sum();
        assert!(area > 20e-3 * 10e-3, "{area}");
        assert!(m.affine.iter().all(|a| a.det > 0.0));
        let near = |c: Pt| {
            m.affine
                .iter()
                .filter(|a| dist(a.p0, c) < 0.3e-3)
                .map(|a| a.diam)
                .fold(0.0, f64::max)
        };
        assert!(near([12e-3, 5e-3]) < 0.7e-3);
        assert!(near([5e-3, 5e-3]) < 0.4e-3);
        assert!(m.affine.iter().all(|a| a.diam < 1.5 * 2e-3));
    }
}
