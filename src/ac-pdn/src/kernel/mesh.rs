//! Background triangulations: straight-edged triangles that ignore the
//! copper, with the edge structure and affine maps the cut kernel needs.

use crate::kernel::curve::{Bbox, Pt, dist, sub};

pub const NONE: u32 = u32::MAX;

/// The affine map of one triangle, `x = p0 + J ξ`.
#[derive(Clone, Copy, Debug)]
pub struct Affine {
    pub p0: Pt,
    pub j: [[f64; 2]; 2],
    pub jinv: [[f64; 2]; 2],
    pub det: f64,
    /// Longest edge.
    pub diam: f64,
}

impl Affine {
    #[must_use]
    pub fn new(p: [Pt; 3]) -> Self {
        let (a, b) = (sub(p[1], p[0]), sub(p[2], p[0]));
        let det = a[0] * b[1] - a[1] * b[0];
        let jinv = [[b[1] / det, -b[0] / det], [-a[1] / det, a[0] / det]];
        let diam = dist(p[0], p[1]).max(dist(p[1], p[2])).max(dist(p[2], p[0]));
        Self {
            p0: p[0],
            j: [[a[0], b[0]], [a[1], b[1]]],
            jinv,
            det,
            diam,
        }
    }

    /// Reference coordinates of `x`.
    #[must_use]
    pub fn to_ref(&self, x: Pt) -> Pt {
        let d = sub(x, self.p0);
        [
            self.jinv[0][0] * d[0] + self.jinv[0][1] * d[1],
            self.jinv[1][0] * d[0] + self.jinv[1][1] * d[1],
        ]
    }

    #[must_use]
    pub fn to_phys(&self, r: Pt) -> Pt {
        [
            self.p0[0] + self.j[0][0] * r[0] + self.j[0][1] * r[1],
            self.p0[1] + self.j[1][0] * r[0] + self.j[1][1] * r[1],
        ]
    }
}

/// A triangulation with unique edges. Triangle `t` has edge `t2e[t][k]`
/// from vertex `k` to vertex `k + 1`; edge `e` joins `edges[e][0] <
/// edges[e][1]` and has the triangle that walks it in that direction
/// (counter-clockwise) on the left, `e2t[e][0]`, and the other on the right.
#[derive(Clone, Debug)]
pub struct BgMesh {
    pub p: Vec<Pt>,
    pub t: Vec<[u32; 3]>,
    pub edges: Vec<[u32; 2]>,
    pub t2e: Vec<[u32; 3]>,
    pub e2t: Vec<[u32; 2]>,
    pub affine: Vec<Affine>,
}

impl BgMesh {
    /// Builds the edge structure; triangles are made counter-clockwise and
    /// zero-area triangles are dropped.
    #[must_use]
    pub fn new(p: Vec<Pt>, t: Vec<[u32; 3]>) -> Self {
        let mut tris = Vec::with_capacity(t.len());
        for mut tri in t {
            let q = tri.map(|v| p[v as usize]);
            let det = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1])
                - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]);
            if det == 0.0 {
                continue;
            }
            if det < 0.0 {
                tri.swap(1, 2);
            }
            tris.push(tri);
        }
        let mut keys: Vec<([u32; 2], u32, u8)> = Vec::with_capacity(3 * tris.len());
        for (ti, tri) in tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                keys.push(([a.min(b), a.max(b)], ti as u32, k as u8));
            }
        }
        keys.sort_unstable();
        let mut edges: Vec<[u32; 2]> = Vec::new();
        let mut e2t: Vec<[u32; 2]> = Vec::new();
        let mut t2e = vec![[NONE; 3]; tris.len()];
        for (key, ti, k) in keys {
            if edges.last() != Some(&key) {
                edges.push(key);
                e2t.push([NONE; 2]);
            }
            let e = edges.len() - 1;
            t2e[ti as usize][k as usize] = e as u32;
            let tri = tris[ti as usize];
            let forward = tri[k as usize] < tri[(k as usize + 1) % 3];
            e2t[e][usize::from(!forward)] = ti;
        }
        let affine = tris
            .iter()
            .map(|tri| Affine::new(tri.map(|v| p[v as usize])))
            .collect();
        Self {
            p,
            t: tris,
            edges,
            t2e,
            e2t,
            affine,
        }
    }

    /// The elements `keep` marks, with unused vertices dropped (order kept).
    #[must_use]
    pub fn subset(&self, keep: &[bool]) -> Self {
        let mut used = vec![false; self.p.len()];
        for (t, tri) in self.t.iter().enumerate() {
            if keep[t] {
                for &v in tri {
                    used[v as usize] = true;
                }
            }
        }
        let mut id = vec![u32::MAX; self.p.len()];
        let mut p = Vec::new();
        for (v, &u) in used.iter().enumerate() {
            if u {
                id[v] = p.len() as u32;
                p.push(self.p[v]);
            }
        }
        let t = self
            .t
            .iter()
            .zip(keep)
            .filter(|(_, k)| **k)
            .map(|(tri, _)| tri.map(|v| id[v as usize]))
            .collect();
        Self::new(p, t)
    }

    #[must_use]
    pub fn nv(&self) -> usize {
        self.p.len()
    }

    /// P2 nodes: vertices, then one per edge.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.p.len() + self.edges.len()
    }

    #[must_use]
    pub fn node_pos(&self, node: u32) -> Pt {
        let n = node as usize;
        if n < self.p.len() {
            self.p[n]
        } else {
            let [a, b] = self.edges[n - self.p.len()];
            let (pa, pb) = (self.p[a as usize], self.p[b as usize]);
            [(pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0]
        }
    }

    /// Global P2 node ids of triangle `t` in local order.
    #[must_use]
    pub fn nodes6(&self, t: usize) -> [u32; 6] {
        let tri = self.t[t];
        let nv = self.p.len() as u32;
        let e = self.t2e[t];
        [tri[0], tri[1], tri[2], nv + e[0], nv + e[1], nv + e[2]]
    }

    #[must_use]
    pub fn corners(&self, t: usize) -> [Pt; 3] {
        self.t[t].map(|v| self.p[v as usize])
    }

    #[must_use]
    pub fn tri_bbox(&self, t: usize) -> Bbox {
        let c = self.corners(t);
        [
            [
                c[0][0].min(c[1][0]).min(c[2][0]),
                c[0][1].min(c[1][1]).min(c[2][1]),
            ],
            [
                c[0][0].max(c[1][0]).max(c[2][0]),
                c[0][1].max(c[1][1]).max(c[2][1]),
            ],
        ]
    }

    /// Minimum angle (degrees) and shortest edge over the triangles `which`.
    #[must_use]
    pub fn quality(&self, which: impl Iterator<Item = usize>) -> (f64, f64) {
        let mut min_angle = f64::INFINITY;
        let mut min_edge = f64::INFINITY;
        for t in which {
            let c = self.corners(t);
            for k in 0..3 {
                let (o, a, b) = (c[k], c[(k + 1) % 3], c[(k + 2) % 3]);
                let (u, v) = (sub(a, o), sub(b, o));
                let ang = (u[0] * v[1] - u[1] * v[0])
                    .abs()
                    .atan2(u[0] * v[0] + u[1] * v[1]);
                min_angle = min_angle.min(ang.to_degrees());
                min_edge = min_edge.min(dist(o, a));
            }
        }
        (min_angle, min_edge)
    }
}

/// Axis-aligned right-triangle grid covering `[x0, x1] × [y0, y1]` with
/// its origin shifted by `shift`, diagonals alternating.
#[must_use]
pub fn structured(lo: Pt, hi: Pt, h: f64, shift: Pt) -> BgMesh {
    let i0 = ((lo[0] - shift[0]) / h).floor() as i64 - 1;
    let i1 = ((hi[0] - shift[0]) / h).ceil() as i64 + 1;
    let j0 = ((lo[1] - shift[1]) / h).floor() as i64 - 1;
    let j1 = ((hi[1] - shift[1]) / h).ceil() as i64 + 1;
    let (nx, ny) = ((i1 - i0 + 1) as usize, (j1 - j0 + 1) as usize);
    let mut p = Vec::with_capacity(nx * ny);
    for i in 0..nx {
        for j in 0..ny {
            p.push([
                shift[0] + h * (i0 + i as i64) as f64,
                shift[1] + h * (j0 + j as i64) as f64,
            ]);
        }
    }
    let id = |i: usize, j: usize| (i * ny + j) as u32;
    let mut t = Vec::with_capacity(2 * nx * ny);
    for i in 0..nx - 1 {
        for j in 0..ny - 1 {
            let (v00, v10, v01, v11) = (id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j + 1));
            if (i + j) % 2 == 1 {
                t.push([v00, v10, v01]);
                t.push([v10, v11, v01]);
            } else {
                t.push([v00, v10, v11]);
                t.push([v00, v11, v01]);
            }
        }
    }
    BgMesh::new(p, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_edges_have_two_sides_inside() {
        let m = structured([0.0, 0.0], [1.0, 1.0], 0.25, [0.01, 0.02]);
        let interior = m
            .e2t
            .iter()
            .filter(|e| e[0] != NONE && e[1] != NONE)
            .count();
        let boundary = m
            .e2t
            .iter()
            .filter(|e| (e[0] == NONE) != (e[1] == NONE))
            .count();
        assert_eq!(interior + boundary, m.edges.len());
        for (t, a) in m.affine.iter().enumerate() {
            assert!(a.det > 0.0, "triangle {t}");
            let r = a.to_ref(m.corners(t)[2]);
            assert!((r[0]).abs() < 1e-14 && (r[1] - 1.0).abs() < 1e-14);
        }
    }
}
