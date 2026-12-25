//! Small cuts by aggregation: pieces with at least `η` of their
//! element are roots; every other piece is attached to its nearest root of
//! the same connected copper by breadth-first search over linked pieces,
//! and unknowns that appear only in non-root pieces are slaved to the root
//! element's polynomial at their node. No unknown is dropped: a connected
//! component without a root (an island smaller than `η` of every element
//! it touches) gets its largest piece promoted to root, and that is
//! counted. An island whose largest piece is below [`SLIVER`] of its
//! element is a numerical artefact (an arc and a mesh edge that nearly
//! coincide, where the link to the neighbouring copper is not found): it is
//! attached to the largest root in an element sharing a vertex with it,
//! because promoted it would be a root without stiffness.

use crate::kernel::cut::CutMesh;
use crate::kernel::poly::basis_at;
use std::collections::VecDeque;

/// The spec's threshold.
pub const ETA: f64 = 0.25;

/// Islands whose largest piece covers less than this share of its element
/// are attached to a neighbouring root instead of being promoted.
pub const SLIVER: f64 = 1e-6;

/// `x_full = C x_free`: per full unknown, its free unknowns and weights.
#[derive(Clone, Debug, Default)]
pub struct Constraint {
    pub rows: Vec<Vec<(u32, f64)>>,
    pub nfree: usize,
    pub stats: AggStats,
    /// Per piece: a root (its own polynomial), and the piece it is
    /// aggregated to (itself for a root, `u32::MAX` when not kept).
    pub piece_root: Vec<bool>,
    pub piece_owner: Vec<u32>,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct AggStats {
    pub roots: usize,
    pub aggregated_pieces: usize,
    pub slaved_unknowns: usize,
    pub promoted_islands: usize,
    /// Sliver islands attached to a root in a neighbouring element.
    pub attached_slivers: usize,
    pub max_hops: usize,
    /// Connected components of the region's pieces, and those dropped
    /// because no port touches them (decoupled blocks of the system).
    pub components: usize,
    pub dropped_components: usize,
    pub dropped_pieces: usize,
}

/// No stabilisation: every unknown of a kept piece free.
#[must_use]
pub fn identity(cm: &CutMesh, keep: &[bool]) -> Constraint {
    let mut used = vec![false; cm.ndof];
    for (p, d) in cm.dofmap.iter().enumerate() {
        if keep[p] {
            for &x in d {
                used[x as usize] = true;
            }
        }
    }
    let mut nfree = 0u32;
    let rows = used
        .iter()
        .map(|&u| {
            if u {
                nfree += 1;
                vec![(nfree - 1, 1.0)]
            } else {
                Vec::new()
            }
        })
        .collect();
    Constraint {
        rows,
        nfree: nfree as usize,
        stats: AggStats {
            roots: keep.iter().filter(|&&k| k).count(),
            ..AggStats::default()
        },
        piece_root: keep.to_vec(),
        piece_owner: (0..keep.len())
            .map(|p| if keep[p] { p as u32 } else { u32::MAX })
            .collect(),
    }
}

/// Connected component of every piece (through shared edge stretches),
/// numbered from 0 in order of first piece.
#[must_use]
pub fn components(cm: &CutMesh) -> (Vec<u32>, usize) {
    let adj = adjacency(cm);
    let n = cm.pieces.len();
    let mut comp = vec![u32::MAX; n];
    let mut count = 0u32;
    for s in 0..n {
        if comp[s] != u32::MAX {
            continue;
        }
        comp[s] = count;
        let mut stack = vec![s];
        while let Some(u) = stack.pop() {
            for &v in &adj[u] {
                if comp[v as usize] == u32::MAX {
                    comp[v as usize] = count;
                    stack.push(v as usize);
                }
            }
        }
        count += 1;
    }
    (comp, count as usize)
}

pub(crate) fn adjacency(cm: &CutMesh) -> Vec<Vec<u32>> {
    let mut adj = vec![Vec::new(); cm.pieces.len()];
    for &[a, b, _] in &cm.links {
        adj[a as usize].push(b);
        adj[b as usize].push(a);
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    adj
}

/// Roots, with the largest piece of every root-less component promoted.
pub(crate) fn roots(
    cm: &CutMesh,
    adj: &[Vec<u32>],
    eta: f64,
    keep: &[bool],
    stats: &mut AggStats,
    slivers: &mut Vec<Vec<usize>>,
) -> Vec<bool> {
    let n = cm.pieces.len();
    let mut root: Vec<bool> = cm
        .pieces
        .iter()
        .zip(keep)
        .map(|(p, &k)| k && p.frac >= eta)
        .collect();
    let mut comp = vec![false; n];
    for s in 0..n {
        if comp[s] || !keep[s] {
            continue;
        }
        let mut members = vec![s];
        comp[s] = true;
        let mut head = 0;
        while head < members.len() {
            let u = members[head];
            head += 1;
            for &v in &adj[u] {
                if !comp[v as usize] {
                    comp[v as usize] = true;
                    members.push(v as usize);
                }
            }
        }
        if !members.iter().any(|&m| root[m]) {
            let largest = members
                .iter()
                .map(|&m| cm.pieces[m].frac)
                .fold(0.0, f64::max);
            if largest < SLIVER {
                slivers.push(members);
                continue;
            }
            let best = members
                .iter()
                .copied()
                .max_by(|&a, &b| {
                    cm.pieces[a]
                        .frac
                        .total_cmp(&cm.pieces[b].frac)
                        .then(b.cmp(&a))
                })
                .unwrap_or(s);
            root[best] = true;
            stats.promoted_islands += 1;
        }
    }
    root
}

/// Per element, the elements sharing at least one vertex with it.
pub(crate) fn vertex_neighbours(cm: &CutMesh) -> Vec<Vec<u32>> {
    let t = &cm.mesh.t;
    let mut at: Vec<Vec<u32>> = vec![Vec::new(); cm.mesh.p.len()];
    for (e, tri) in t.iter().enumerate() {
        for &v in tri {
            at[v as usize].push(e as u32);
        }
    }
    t.iter()
        .map(|tri| {
            let mut out: Vec<u32> = tri
                .iter()
                .flat_map(|&v| at[v as usize].iter().copied())
                .collect();
            out.sort_unstable();
            out.dedup();
            out
        })
        .collect()
}

/// The largest root piece in an element sharing a vertex with a member.
pub(crate) fn neighbour_root(
    cm: &CutMesh,
    near: &[Vec<u32>],
    root: &[bool],
    members: &[usize],
) -> Option<usize> {
    members
        .iter()
        .flat_map(|&m| near[cm.pieces[m].elem as usize].iter())
        .flat_map(|&e| cm.elem_pieces[e as usize].iter().map(|&p| p as usize))
        .filter(|&p| root[p])
        .max_by(|&a, &b| {
            cm.pieces[a]
                .frac
                .total_cmp(&cm.pieces[b].frac)
                .then(b.cmp(&a))
        })
}

#[must_use]
pub fn aggregate(cm: &CutMesh, eta: f64, keep: &[bool]) -> Constraint {
    let n = cm.pieces.len();
    let adj = adjacency(cm);
    let mut stats = AggStats::default();
    let mut slivers = Vec::new();
    let mut root = roots(cm, &adj, eta, keep, &mut stats, &mut slivers);
    let mut owner = vec![u32::MAX; n];
    let mut hops = vec![0usize; n];
    let mut queue = VecDeque::new();
    for p in 0..n {
        if root[p] {
            owner[p] = p as u32;
            queue.push_back(p);
        }
    }
    let near = vertex_neighbours(cm);
    for members in slivers {
        match neighbour_root(cm, &near, &root, &members) {
            Some(r) => {
                for &m in &members {
                    owner[m] = r as u32;
                }
                stats.attached_slivers += 1;
            }
            None => {
                let best = members
                    .iter()
                    .copied()
                    .max_by(|&a, &b| {
                        cm.pieces[a]
                            .frac
                            .total_cmp(&cm.pieces[b].frac)
                            .then(b.cmp(&a))
                    })
                    .unwrap_or(members[0]);
                root[best] = true;
                owner[best] = best as u32;
                queue.push_back(best);
                stats.promoted_islands += 1;
            }
        }
    }
    while let Some(u) = queue.pop_front() {
        for &v in &adj[u] {
            let v = v as usize;
            if owner[v] == u32::MAX {
                owner[v] = owner[u];
                hops[v] = hops[u] + 1;
                queue.push_back(v);
            }
        }
    }
    let mut free = vec![false; cm.ndof];
    for p in (0..n).filter(|&p| root[p]) {
        for &d in &cm.dofmap[p] {
            free[d as usize] = true;
        }
    }
    let mut fid = vec![u32::MAX; cm.ndof];
    let mut nfree = 0u32;
    for d in 0..cm.ndof {
        if free[d] {
            fid[d] = nfree;
            nfree += 1;
        }
    }
    let mut rows: Vec<Vec<(u32, f64)>> = (0..cm.ndof)
        .map(|d| {
            if free[d] {
                vec![(fid[d], 1.0)]
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut bad: Vec<usize> = (0..n).filter(|&p| !root[p] && keep[p]).collect();
    bad.sort_by(|&a, &b| {
        cm.pieces[b]
            .frac
            .total_cmp(&cm.pieces[a].frac)
            .then(a.cmp(&b))
    });
    for &p in &bad {
        let r = owner[p] as usize;
        let aff = &cm.mesh.affine[cm.pieces[r].elem as usize];
        for &d in &cm.dofmap[p] {
            let d = d as usize;
            if !rows[d].is_empty() {
                continue;
            }
            let x = aff.to_ref(cm.mesh.node_pos(cm.dof_node[d]));
            let w = basis_at(x[0], x[1]);
            rows[d] = (0..6)
                .map(|k| (fid[cm.dofmap[r][k] as usize], w[k]))
                .collect();
            stats.slaved_unknowns += 1;
        }
    }
    stats.roots = root.iter().filter(|&&r| r).count();
    stats.aggregated_pieces = keep.iter().filter(|&&k| k).count() - stats.roots;
    stats.max_hops = hops.iter().copied().max().unwrap_or(0);
    let piece_owner = (0..n)
        .map(|p| if keep[p] { owner[p] } else { u32::MAX })
        .collect();
    Constraint {
        rows,
        nfree: nfree as usize,
        stats,
        piece_root: root,
        piece_owner,
    }
}
