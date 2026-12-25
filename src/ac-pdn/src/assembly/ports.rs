//! Ports and posts on the multilayer core: excitation vectors, and the
//! plain multilayer sweep.

use super::constraint::*;
use super::core::*;
use crate::kernel::curve::{Curve, Pt, bbox_overlap, bbox_union};
use crate::kernel::cut::{CutMesh, cut_element, edge_intervals};
use crate::kernel::mesh::BgMesh;
use crate::kernel::poly::{basis_at, element_integrals};
use crate::kernel::region::Region;
use crate::kernel::shape::{Conductor, Shape};
use sim_numerics::Complex64;

/// A port across a gap: current enters conductor `upper` over `patch` and
/// leaves conductor `lower` over the same patch.
pub struct MlPort {
    pub upper: usize,
    pub lower: usize,
    pub patch: Conductor,
}

/// A post port: a conductor of radius `r` joining conductors `upper` and
/// `lower` through their gap, excited around its circle (the cavity-model
/// port, as a barrel in the single gap).
#[derive(Clone, Copy, Debug)]
pub struct MlPost {
    pub upper: usize,
    pub lower: usize,
    pub centre: Pt,
    pub r: f64,
}

impl MlPost {
    pub(crate) fn disk(&self) -> Conductor {
        Conductor::new(vec![crate::kernel::shape::Solid {
            shape: Shape::new(vec![vec![Curve::arc(
                self.centre,
                self.r,
                0.0,
                std::f64::consts::TAU,
            )]]),
            role: crate::kernel::shape::Role::Add,
            group: 0,
        }])
    }
}

/// Post port vectors: `b = ∮ (φ_upper − φ_lower) ds / (2π r)` over the arcs
/// of the post's circle bounding its gap; per post the recovered
/// circumference over `2π r` (1 when the whole circle bounds the gap).
#[must_use]
pub fn post_vectors(
    core: &Core,
    c: &MlConstraint,
    gaps: &[Gap],
    posts: &[MlPost],
) -> (Vec<Vec<(usize, Complex64)>>, Vec<f64>) {
    let on = pieces_on_posts(core, gaps, posts);
    let mut cols = Vec::with_capacity(posts.len());
    let mut check = Vec::with_capacity(posts.len());
    for (post, pieces) in posts.iter().zip(&on) {
        let mut full = Vec::new();
        let mut length = 0.0;
        for &k in pieces {
            length += arc_weights(core.mesh, &core.pieces[k as usize], post, &mut full);
        }
        cols.push(restrict(c, full));
        check.push(length / (std::f64::consts::TAU * post.r));
    }
    (cols, check)
}

/// Whether `arc` is part of `post`'s circle.
fn on_post(arc: &crate::kernel::curve::Curve, post: &MlPost) -> bool {
    let Curve::Arc { c: o, r, .. } = *arc else {
        return false;
    };
    let tol = 1e-9 * post.r;
    crate::kernel::curve::dist(o, post.centre) <= tol && (r - post.r).abs() <= tol
}

/// Per post, the gap pieces (ascending) with an arc of its circle in its
/// gap: posts hashed on a grid, so each arc looks at a few posts instead
/// of each post scanning every piece.
fn pieces_on_posts(core: &Core, gaps: &[Gap], posts: &[MlPost]) -> Vec<Vec<u32>> {
    let mut on = vec![Vec::new(); posts.len()];
    let Some(cell) = posts.iter().map(|p| 2.0 * p.r).reduce(f64::max) else {
        return on;
    };
    let key = |x: Pt| ((x[0] / cell).floor() as i64, (x[1] / cell).floor() as i64);
    let mut grid: std::collections::HashMap<(usize, usize, i64, i64), Vec<u32>> =
        std::collections::HashMap::new();
    for (i, p) in posts.iter().enumerate() {
        let (x, y) = key(p.centre);
        grid.entry((p.upper, p.lower, x, y))
            .or_default()
            .push(i as u32);
    }
    for (k, gp) in core.pieces.iter().enumerate() {
        let gap = &gaps[gp.gap as usize];
        for arc in &gp.arcs {
            let Curve::Arc { c: o, .. } = *arc else {
                continue;
            };
            let (x, y) = key(o);
            let near = (-1..=1)
                .flat_map(|a| (-1..=1).map(move |b| (x + a, y + b)))
                .filter_map(|(i, j)| grid.get(&(gap.upper, gap.lower, i, j)))
                .flatten();
            for &i in near {
                let list = &mut on[i as usize];
                if list.last() != Some(&(k as u32)) && on_post(arc, &posts[i as usize]) {
                    list.push(k as u32);
                }
            }
        }
    }
    on
}

/// Adds the piece's share of a post vector to `full`; returns the arc
/// length it found on the post's circle.
fn arc_weights(mesh: &BgMesh, gp: &GapPiece, post: &MlPost, full: &mut Vec<(u32, f64)>) -> f64 {
    let aff = &mesh.affine[gp.elem as usize];
    let (t12, w12) = crate::kernel::poly::gauss12();
    let mut length = 0.0;
    for arc in &gp.arcs {
        let Curve::Arc {
            c: o, r, t0, sweep, ..
        } = *arc
        else {
            continue;
        };
        if !on_post(arc, post) {
            continue;
        }
        let nsub = (sweep.abs() / std::f64::consts::FRAC_PI_4).ceil().max(1.0) as usize;
        let h = sweep / nsub as f64;
        for k in 0..nsub {
            for (t, w) in t12.iter().zip(w12) {
                let th = t0 + h * (k as f64 + t);
                let x = aff.to_ref([o[0] + r * th.cos(), o[1] + r * th.sin()]);
                let ds = w * r * h.abs();
                length += ds;
                let phi = basis_at(x[0], x[1]);
                for i in 0..6 {
                    let v = phi[i] * ds / (std::f64::consts::TAU * post.r);
                    full.push((gp.dofs[i], v));
                    full.push((gp.dofs[6 + i], -v));
                }
            }
        }
    }
    length
}

/// The piece of element `e` containing the centroid of `sub`.
fn owner_piece(cm: &CutMesh, e: usize, sub: &crate::kernel::cut::Piece) -> usize {
    let list = &cm.elem_pieces[e];
    if list.len() == 1 {
        return list[0] as usize;
    }
    let m = &sub.mom;
    let r = [
        sub.centre[0] + m[1][0] / m[0][0],
        sub.centre[1] + m[0][1] / m[0][0],
    ];
    let x = cm.mesh.affine[e].to_phys(r);
    list.iter()
        .copied()
        .find(|&p| {
            let loops = &cm.pieces[p as usize].loops;
            !loops.is_empty() && Shape::new(loops.clone()).contains(x)
        })
        .unwrap_or(list[0]) as usize
}

/// The parts of `patch ∩ Ω` in each piece: `(piece, area, ∫ φ_i)`.
#[must_use]
fn patch_parts(cm: &CutMesh, with_patch: &Region) -> Vec<(usize, f64, [f64; 6])> {
    let mesh = cm.mesh;
    let mut out = Vec::new();
    let bb = with_patch.curves.iter().map(Curve::bbox).reduce(bbox_union);
    let Some(bb) = bb else {
        return out;
    };
    for e in 0..mesh.t.len() {
        if cm.elem_pieces[e].is_empty() || !bbox_overlap(&mesh.tri_bbox(e), &bb) {
            continue;
        }
        let ivs = |k: usize| {
            let tri = mesh.t[e];
            let forward = tri[k] < tri[(k + 1) % 3];
            let [a, b] = mesh.edges[mesh.t2e[e][k] as usize];
            (
                edge_intervals(mesh.p[a as usize], mesh.p[b as usize], with_patch),
                forward,
            )
        };
        let sub = cut_element(mesh, e, with_patch, &ivs);
        let det = mesh.affine[e].det.abs();
        for piece in sub.pieces {
            let ints = element_integrals(piece.centre, &piece.mom);
            let owner = owner_piece(cm, e, &piece);
            out.push((owner, det * piece.mom[0][0], ints.lin.map(|v| det * v)));
        }
    }
    out
}

/// Port vectors on the reduced unknowns; per port the two patch areas.
#[must_use]
pub fn port_vectors(
    core: &Core,
    c: &MlConstraint,
    ports: &[MlPort],
) -> (Vec<Vec<(usize, Complex64)>>, Vec<[f64; 2]>) {
    let mut cols = Vec::new();
    let mut areas = Vec::new();
    for port in ports {
        let mut full = Vec::new();
        let mut area = [0.0; 2];
        for (s, (k, sign)) in [(port.upper, 1.0), (port.lower, -1.0)]
            .into_iter()
            .enumerate()
        {
            let cm = &core.cms[k];
            let with_patch = cm.region.and(port.patch.clone());
            let parts = patch_parts(cm, &with_patch);
            let total: f64 = parts.iter().map(|p| p.1).sum();
            area[s] = total;
            for (owner, _, lin) in &parts {
                for i in 0..6 {
                    let d = core.off[k] + cm.dofmap[*owner][i] as usize;
                    full.push((d as u32, sign * lin[i] / total));
                }
            }
        }
        cols.push(restrict(c, full));
        areas.push(area);
    }
    (cols, areas)
}

/// `Cᵀ v` for a sparse `v` given as contributions `(unknown, value)`;
/// summed in the order a dense accumulation over ascending unknowns would
/// (stable sorts), so the result is the same to the bit.
fn restrict(c: &MlConstraint, mut full: Vec<(u32, f64)>) -> Vec<(usize, Complex64)> {
    full.sort_by_key(|e| e.0);
    let mut out: Vec<(u32, f64)> = Vec::new();
    let mut k = 0;
    while k < full.len() {
        let d = full[k].0;
        let mut v = 0.0;
        while k < full.len() && full[k].0 == d {
            v += full[k].1;
            k += 1;
        }
        if v != 0.0 {
            out.extend(c.rows[d as usize].iter().map(|&(f, w)| (f, w * v)));
        }
    }
    out.sort_by_key(|e| e.0);
    let mut cols = Vec::new();
    let mut k = 0;
    while k < out.len() {
        let f = out[k].0;
        let mut v = 0.0;
        while k < out.len() && out[k].0 == f {
            v += out[k].1;
            k += 1;
        }
        if v != 0.0 {
            cols.push((f as usize, Complex64::new(v, 0.0)));
        }
    }
    cols
}
