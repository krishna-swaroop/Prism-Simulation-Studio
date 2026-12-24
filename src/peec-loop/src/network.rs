//! The PEEC circuit.
//!
//! A [`Network`] is nodes, conductor branches and ports. A branch carries
//! current from `nodes[0]` to `nodes[1]` along the positive axis of its
//! element, with series resistance `r` and partial inductances from
//! [`crate::kernel`] to every other branch. A port is a pair of nodes where
//! something outside the copper is connected; it has no geometry, so it
//! adds no partial inductance (FastHenry's `.external` convention).
//!
//! Mesh analysis on a fundamental loop basis: a spanning forest of the
//! edges and one loop per chord, with `M L_p Mᵀ` formed once.
//! [`crate::multiport`] makes the loops run through the ports and solves.

use crate::kernel::{Element, KernelError, evaluate};

/// A conductor branch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Branch {
    /// The element; its current runs from `nodes[0]` to `nodes[1]` along
    /// the element's positive axis. `None`: a resistive branch with no
    /// partial inductance (a refined mesh's hanging-face correction).
    pub element: Option<Element>,
    pub nodes: [usize; 2],
    /// Series resistance (Ω).
    pub r: f64,
}

/// Nodes, branches and ports.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Network {
    pub nodes: usize,
    pub branches: Vec<Branch>,
    /// Ports as `[plus, minus]` nodes.
    pub ports: Vec<[usize; 2]>,
}

/// A failure to build or solve.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum NetworkError {
    #[error("branch {0}: {1}")]
    Kernel(usize, KernelError),
    #[error("branch {0} names a node out of range")]
    Node(usize),
    #[error("port {0} has no conductor path between its nodes")]
    Open(usize),
    #[error("singular loop matrix at {0} Hz")]
    Singular(f64),
}

/// A loop as signed branch indices (ports excluded).
pub(crate) type Loop = Vec<(usize, f64)>;

/// The partial inductance matrix of `branches` (row-major), in parallel.
///
/// # Errors
/// A kernel failure, with the first branch of the pair.
pub fn partial_inductances(branches: &[Branch]) -> Result<Vec<f64>, NetworkError> {
    use rayon::prelude::*;
    let n = branches.len();
    let rows: Vec<Result<Vec<f64>, NetworkError>> = (0..n)
        .into_par_iter()
        .map(|i| {
            (i..n)
                .map(|j| match (&branches[i].element, &branches[j].element) {
                    (Some(a), Some(b)) => evaluate(a, b)
                        .map(|e| e.value)
                        .map_err(|e| NetworkError::Kernel(i, e)),
                    _ => Ok(0.0),
                })
                .collect()
        })
        .collect();
    let mut l = vec![0.0; n * n];
    for (i, row) in rows.into_iter().enumerate() {
        for (k, v) in row?.into_iter().enumerate() {
            let j = i + k;
            l[i * n + j] = v;
            l[j * n + i] = v;
        }
    }
    Ok(l)
}

/// A spanning forest: each node's parent `(node, branch, sign)` (sign +1
/// when the branch runs parent → child) and depth.
pub(crate) struct Forest {
    parent: Vec<Option<(usize, usize, f64)>>,
    depth: Vec<usize>,
    root: Vec<usize>,
}

pub(crate) fn forest(nodes: usize, edges: &[[usize; 2]]) -> (Forest, Vec<bool>) {
    let mut adj: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); nodes];
    for (b, &[a, c]) in edges.iter().enumerate() {
        adj[a].push((c, b, 1.0));
        adj[c].push((a, b, -1.0));
    }
    let mut f = Forest {
        parent: vec![None; nodes],
        depth: vec![0; nodes],
        root: vec![usize::MAX; nodes],
    };
    let mut in_tree = vec![false; edges.len()];
    for start in 0..nodes {
        if f.root[start] != usize::MAX {
            continue;
        }
        f.root[start] = start;
        let mut queue = std::collections::VecDeque::from([start]);
        while let Some(u) = queue.pop_front() {
            for &(v, b, s) in &adj[u] {
                if f.root[v] == usize::MAX {
                    f.root[v] = start;
                    f.parent[v] = Some((u, b, s));
                    f.depth[v] = f.depth[u] + 1;
                    in_tree[b] = true;
                    queue.push_back(v);
                }
            }
        }
    }
    (f, in_tree)
}

impl Forest {
    /// The tree path from `from` to `to` as signed branches (sign +1 when
    /// the walk follows the branch), or `None` across components.
    pub(crate) fn path(&self, mut from: usize, mut to: usize) -> Option<Loop> {
        if self.root[from] != self.root[to] {
            return None;
        }
        let (mut up, mut down) = (Vec::new(), Vec::new());
        while from != to {
            if self.depth[from] >= self.depth[to] {
                let (p, b, s) = self.parent[from]?;
                up.push((b, -s));
                from = p;
            } else {
                let (p, b, s) = self.parent[to]?;
                down.push((b, s));
                to = p;
            }
        }
        up.extend(down.into_iter().rev());
        Some(up)
    }
}

/// The fundamental loop of every edge outside the tree.
pub(crate) fn chords(f: &Forest, in_tree: &[bool], edges: &[[usize; 2]]) -> Vec<Loop> {
    let outside = edges.iter().enumerate().filter(|(b, _)| !in_tree[*b]);
    outside
        .map(|(b, &[from, to])| {
            // the chord, then back from its end to its start through the tree
            let mut lp = vec![(b, 1.0)];
            lp.extend(f.path(to, from).unwrap_or_default());
            lp
        })
        .collect()
}

/// `M A Mᵀ` for a dense symmetric `a` (side `n`) and sparse loops.
pub(crate) fn project(a: &[f64], n: usize, lps: &[Loop]) -> Vec<f64> {
    use rayon::prelude::*;
    // rows of M A, then their products with each loop
    let ma: Vec<Vec<f64>> = lps
        .par_iter()
        .map(|lp| {
            let mut row = vec![0.0; n];
            for &(b, s) in lp {
                for (r, v) in row.iter_mut().zip(&a[b * n..(b + 1) * n]) {
                    *r += s * v;
                }
            }
            row
        })
        .collect();
    let m = lps.len();
    let rows: Vec<Vec<f64>> = ma
        .par_iter()
        .map(|row| {
            lps.iter()
                .map(|lp| lp.iter().map(|&(b, s)| s * row[b]).sum())
                .collect()
        })
        .collect();
    let mut out = vec![0.0; m * m];
    for (i, row) in rows.into_iter().enumerate() {
        out[i * m..(i + 1) * m].copy_from_slice(&row);
    }
    out
}
