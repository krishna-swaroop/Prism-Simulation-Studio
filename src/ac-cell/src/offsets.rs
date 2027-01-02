//! Plate offsets: the nodal unknowns' change of variables that keeps the
//! planes' own paths well conditioned.
//!
//! A plate join's admittance `1 / (Z_m k)` grows without bound as the
//! plate's mutual impedance falls with the skin depth, while the arms on
//! its nodes stay of the order of the cavity. Stamped on node voltages,
//! the joins land on the same diagonals and couplings as the arms, whose
//! much smaller entries lose their low bits in the sums: the port matrix
//! then carries the joins' round-off, amplified by their ratio to the
//! arms (up to about 1e6 just before the plates are merged).
//!
//! So each group of nodes the joins connect is solved as one root's
//! voltage and every other node's offset from it: `V(c) = U(r) + U(c)`,
//! the matrix taking `Tᵀ A T`. A join stamps on its nodes' offsets only,
//! never on a root, so the joins' large entries stay in the block of the
//! offsets, which their elimination reduces to small corrections on the
//! rest; every other branch on `c` sees `U(c) + U(r)`. A group holding a
//! grounded node takes it as its root. The transform is unimodular (its
//! inverse is `U(c) = V(c) − V(r)`), the port columns transform with it,
//! and the port matrix is the same: only its round-off changes.

use crate::circuit::Val;
use crate::floating::Floating;
use crate::prep::Leaf;
use crate::solve::Kind;
use std::collections::BTreeMap;

/// The offsets of a prepared circuit: per node, the root its unknown is
/// offset from (`u32::MAX`: none).
#[derive(Clone)]
pub(crate) struct Offsets {
    root: Vec<u32>,
    /// The floating conductors' common voltages (`None`: on the nodes).
    common: Option<Commons>,
}

/// The common voltages: per node its dense piece id (`u32::MAX`: joined
/// to the reference), and per dense piece id its voltage as nodes whose
/// unknowns are common voltages, with their coefficients.
#[derive(Clone)]
struct Commons {
    piece: Vec<u32>,
    voltage: Vec<Vec<(u32, f64)>>,
}

impl Offsets {
    /// The offsets of `branches` on nodes with unknowns `index` (`u32::MAX`:
    /// grounded): the joins (a plane's own paths, alone or in series or
    /// parallel with each other) group the nodes, each group rooted at its
    /// grounded node if it has one, else at its first node.
    pub(crate) fn new(
        branches: &[(Vec<(u32, f64)>, Kind)],
        leaves: &[Leaf],
        index: &[u32],
    ) -> Self {
        let n = index.len();
        let grounded = |a: u32| index.get(a as usize).is_none_or(|&i| i == u32::MAX);
        let mut up: Vec<u32> = (0..n as u32).collect();
        for (t, kind) in branches {
            if let ([(a, sa), (b, sb)], Kind::Net(v)) = (&t[..], kind)
                && *sa == -*sb
                && (*a as usize) < n
                && (*b as usize) < n
                && !(grounded(*a) && grounded(*b))
                && plate_path(v, leaves)
            {
                let (ra, rb) = (find(&mut up, *a), find(&mut up, *b));
                if ra != rb {
                    // a grounded node, else the lower one, stays the root
                    let a_first = grounded(ra) || (!grounded(rb) && ra < rb);
                    let (keep, lose) = if a_first { (ra, rb) } else { (rb, ra) };
                    up[lose as usize] = keep;
                }
            }
        }
        let root = (0..n as u32)
            .map(|c| {
                let r = find(&mut up, c);
                if r == c { u32::MAX } else { r }
            })
            .collect();
        Self { root, common: None }
    }

    /// These offsets with a common voltage per free piece of `f`
    /// ([`crate::floating::pieces`]): the unknown of the piece's first node
    /// that is no offset becomes the voltage every node of the piece shares,
    /// `V(c) = U(common) + …`, so a branch stamps on it the sum of its
    /// coefficients over the piece. A given piece's nodes share the
    /// combination that gives it, and keep all their unknowns. A piece holds
    /// whole groups of joined nodes, so that first node exists.
    pub(crate) fn with_commons(self, f: Floating) -> Self {
        let mut first: BTreeMap<u32, u32> = BTreeMap::new();
        for (n, (&p, &r)) in f.piece.iter().zip(&self.root).enumerate() {
            if p != u32::MAX && r == u32::MAX {
                first.entry(p).or_insert(n as u32);
            }
        }
        let mut dense_of: std::collections::HashMap<u32, u32> =
            std::collections::HashMap::with_capacity(first.len());
        let mut voltage: Vec<Vec<(u32, f64)>> = Vec::with_capacity(first.len());
        let node = |&(p, s): &(u32, f64)| Some((*first.get(&p)?, s));
        for &p in first.keys() {
            let own = vec![(p, 1.0)];
            let on = f.given.get(&p).unwrap_or(&own);
            dense_of.insert(p, voltage.len() as u32);
            voltage.push(on.iter().filter_map(node).collect());
        }
        let piece: Vec<u32> = f
            .piece
            .into_iter()
            .map(|p| dense_of.get(&p).copied().unwrap_or(u32::MAX))
            .collect();
        Self {
            root: self.root,
            common: Some(Commons { piece, voltage }),
        }
    }

    /// Matrix unknowns (`index[u]`) that hold free floating conductors'
    /// common voltages (sorted, deduplicated).
    pub(crate) fn common_unknowns(&self, index: &[u32]) -> Vec<usize> {
        let Some(c) = &self.common else {
            return Vec::new();
        };
        let mut out: Vec<usize> = c
            .voltage
            .iter()
            .flatten()
            .filter_map(|&(u, _)| index.get(u as usize).copied())
            .filter(|&i| i != u32::MAX)
            .map(|i| i as usize)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// How many unknowns are offsets.
    #[cfg(test)]
    fn count(&self) -> usize {
        self.root.iter().filter(|&&p| p != u32::MAX).count()
    }

    /// `terms` (node, coefficient) on the unknowns: each offset node also
    /// on its root, equal nodes merged and cancelled ones dropped, sorted
    /// by node. The coefficients are small integers, so the merge is
    /// exact.
    pub(crate) fn expand(&self, terms: &[(u32, f64)]) -> Vec<(u32, f64)> {
        let mut acc: Vec<(u32, f64)> = Vec::with_capacity(terms.len() * 2);
        let add = |buf: &mut Vec<(u32, f64)>, k: u32, v: f64| {
            if let Some(e) = buf.iter_mut().find(|e| e.0 == k) {
                e.1 += v;
            } else {
                buf.push((k, v));
            }
        };
        for &(n, s) in terms {
            add(&mut acc, n, s);
            if let Some(&r) = self.root.get(n as usize).filter(|&&r| r != u32::MAX) {
                add(&mut acc, r, s);
            }
        }
        if let Some(c) = &self.common {
            // a common voltage's node carries it alone, not a node's own
            let mut sums: Vec<(u32, f64)> = Vec::new();
            for &(n, s) in terms {
                if let Some(&p) = c.piece.get(n as usize).filter(|&&p| p != u32::MAX) {
                    for &(u, k) in &c.voltage[p as usize] {
                        add(&mut sums, u, s * k);
                    }
                }
            }
            for (u, v) in sums {
                if let Some(e) = acc.iter_mut().find(|e| e.0 == u) {
                    e.1 = v;
                } else {
                    acc.push((u, v));
                }
            }
        }
        acc.retain(|e| e.1 != 0.0);
        acc.sort_unstable_by_key(|e| e.0);
        acc
    }
}

/// The root of `a` in the forest `up`, its path compressed.
fn find(up: &mut [u32], a: u32) -> u32 {
    let mut r = a;
    while up[r as usize] != r {
        r = up[r as usize];
    }
    let mut c = a;
    while up[c as usize] != r {
        let next = up[c as usize];
        up[c as usize] = r;
        c = next;
    }
    r
}

/// Whether `v` is made of the planes' own paths only.
fn plate_path(v: &Val, leaves: &[Leaf]) -> bool {
    match v {
        Val::Leaf(i) => matches!(
            leaves.get(*i as usize),
            Some(Leaf::Kind(Kind::Lateral { .. }))
        ),
        Val::Scale(_, v) => plate_path(v, leaves),
        Val::Series(vs) | Val::Parallel(vs) => {
            !vs.is_empty() && vs.iter().all(|v| plate_path(v, leaves))
        }
        Val::Zero => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn join(a: u32, b: u32) -> (Vec<(u32, f64)>, Kind) {
        (vec![(a, 1.0), (b, -1.0)], Kind::Net(Val::Leaf(0)))
    }

    fn lateral() -> Vec<Leaf> {
        vec![Leaf::Kind(Kind::Lateral {
            pair: [0, 1],
            upper: true,
            k: 1.0,
        })]
    }

    #[test]
    fn a_group_is_offset_from_its_root() {
        // a chain 0-1-2 and a node 3 off the joins
        let o = Offsets::new(&[join(1, 0), join(2, 1)], &lateral(), &[0, 1, 2, 3]);
        assert_eq!(o.count(), 2);
        // the joins stamp on offsets only
        assert_eq!(o.expand(&[(1, 1.0), (0, -1.0)]), vec![(1, 1.0)]);
        assert_eq!(o.expand(&[(2, 1.0), (1, -1.0)]), vec![(1, -1.0), (2, 1.0)]);
        // an arm from node 2 to node 3 sees the root too
        assert_eq!(
            o.expand(&[(2, 1.0), (3, -1.0)]),
            vec![(0, 1.0), (2, 1.0), (3, -1.0)]
        );
    }

    #[test]
    fn a_grounded_node_is_the_root() {
        // node 1 grounded: node 0 offset from it, its terms unchanged on
        // the unknowns (the ground carries none)
        let o = Offsets::new(&[join(0, 1)], &lateral(), &[0, u32::MAX]);
        assert_eq!(o.count(), 1);
        assert_eq!(o.expand(&[(0, 1.0), (1, -1.0)]), vec![(0, 1.0)]);
    }

    #[test]
    fn a_floating_piece_has_one_common_voltage() {
        // nodes 1 and 0 joined by a plate, 2 on the same copper, 3 apart
        let o = Offsets::new(&[join(1, 0)], &lateral(), &[0, 1, 2, 3]).with_commons(Floating {
            piece: vec![2, 2, 2, u32::MAX],
            given: BTreeMap::new(),
        });
        // copper within the piece never touches the common voltage (node 0)
        assert_eq!(o.expand(&[(1, 1.0), (0, -1.0)]), vec![(1, 1.0)]);
        assert_eq!(o.expand(&[(1, 1.0), (2, -1.0)]), vec![(1, 1.0), (2, -1.0)]);
        // a cavity off the piece sees it once
        assert_eq!(
            o.expand(&[(2, 1.0), (3, -1.0)]),
            vec![(0, 1.0), (2, 1.0), (3, -1.0)]
        );
    }

    #[test]
    fn a_given_piece_takes_the_others_voltages() {
        // four pieces of a node each, V0 = V1 + V2 − V3
        let o = Offsets::new(&[], &[], &[0, 1, 2, 3]).with_commons(Floating {
            piece: vec![0, 1, 2, 3],
            given: [(0, vec![(1, 1.0), (2, 1.0), (3, -1.0)])].into(),
        });
        // the arm that gives it touches no common voltage
        let arm = [(0, 1.0), (1, -1.0), (2, -1.0), (3, 1.0)];
        assert_eq!(o.expand(&arm), vec![(0, 1.0)]);
        let cavity = [(0, 1.0), (1, -1.0)];
        assert_eq!(o.expand(&cavity), vec![(0, 1.0), (2, 1.0), (3, -1.0)]);
    }

    #[test]
    fn other_branches_are_not_joins() {
        let shunt = vec![Leaf::Kind(Kind::Fixed { y: 1.0 })];
        let o = Offsets::new(&[join(0, 1)], &shunt, &[0, 1]);
        assert_eq!(o.count(), 0);
    }
}
