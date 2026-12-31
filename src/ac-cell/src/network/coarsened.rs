//! The shorts of coarsened cells. On a layer, a tree node whose
//! coarsening level (the lower of its levels above and below) is under
//! its own level is no conductor of its own there. Each of its sides that
//! lies on the same side of its ancestor at that level is shorted to the
//! ancestor's side node, one short per net of the node. Each other side is
//! shorted to the edge node it shares with every coarsened node across it
//! that has the net, where both nodes' metal reaches the shared side. The
//! nodes across a side are the node at the same level there (or the
//! deepest one holding that place), its ancestors short of a common one,
//! and every descendant of it along the side. An edge node belongs to the
//! coarser of the two nodes, or between equals to the one with the lower
//! column (east–west) or row (north–south). Every node of the tree takes
//! part, leaf or not, whether or not it emits sections.

use super::{Ids, Input, Key};
use crate::cells::{Form, Node};
use std::collections::{HashMap, VecDeque};

/// Our side for each of east, north, west and south (the tree's `y` up).
const OURS: [usize; 4] = [0, 3, 2, 1];

/// The index step to the neighbour across east, north, west and south.
const STEP: [[i64; 2]; 4] = [[1, 0], [0, 1], [-1, 0], [0, -1]];

/// The tree's nodes and their lookups.
struct Tree<'a> {
    nodes: &'a [Node],
    at: HashMap<(u8, [i64; 2]), usize>,
    leaf: Vec<bool>,
    /// The emitter a node is (a leaf or a coarse cell), if any.
    emitter: Vec<Option<usize>>,
}

impl<'a> Tree<'a> {
    fn new(x: &Input<'a>) -> Self {
        let n = x.cells.leaves.len();
        let coarse = x
            .cells
            .coarse
            .iter()
            .enumerate()
            .map(|(c, co)| (co.node, n + c));
        Self::of(&x.cells.nodes, coarse)
    }

    /// The tree of `nodes` (pre-order), its coarse cells given as (node,
    /// emitter) pairs.
    fn of(nodes: &'a [Node], coarse: impl Iterator<Item = (usize, usize)>) -> Self {
        let leaf: Vec<bool> = (0..nodes.len())
            .map(|i| nodes.get(i + 1).is_none_or(|n| n.level <= nodes[i].level))
            .collect();
        let mut emitter = vec![None; nodes.len()];
        // the leaves are the tree's leaf nodes in the same (pre-)order
        for (k, i) in (0..nodes.len()).filter(|&i| leaf[i]).enumerate() {
            emitter[i] = Some(k);
        }
        for (node, e) in coarse {
            emitter[node] = Some(e);
        }
        let at = nodes
            .iter()
            .enumerate()
            .map(|(i, nd)| ((nd.level, nd.ij), i))
            .collect();
        Self {
            nodes,
            at,
            leaf,
            emitter,
        }
    }

    /// The index of node `i`'s ancestor (or itself) at `level`.
    fn index_at(&self, i: usize, level: u8) -> [i64; 2] {
        let nd = &self.nodes[i];
        let d = u32::from(nd.level - level);
        [nd.ij[0] >> d, nd.ij[1] >> d]
    }

    /// The node at `level` and `ij`, or its deepest ancestor in the tree.
    fn at_or_above(&self, mut level: u8, mut ij: [i64; 2]) -> Option<usize> {
        while level >= 1 {
            if let Some(&k) = self.at.get(&(level, ij)) {
                return Some(k);
            }
            level -= 1;
            ij = [ij[0] >> 1, ij[1] >> 1];
        }
        None
    }

    fn parent(&self, i: usize) -> Option<usize> {
        let level = self.nodes[i].level;
        (level > 1)
            .then(|| self.at.get(&(level - 1, self.index_at(i, level - 1))))
            .flatten()
            .copied()
    }

    /// Whether `a` is a strict ancestor of `c`.
    fn is_ancestor(&self, a: usize, c: usize) -> bool {
        let (la, lc) = (self.nodes[a].level, self.nodes[c].level);
        la < lc && self.index_at(c, la) == self.nodes[a].ij
    }

    /// Whether node `c`'s side `s` lies on the same side of its ancestor
    /// at `level`.
    fn on_ancestor_side(&self, c: usize, level: u8, s: usize) -> bool {
        let nd = &self.nodes[c];
        let d = u32::from(nd.level - level);
        let a = self.index_at(c, level);
        match s {
            0 => nd.ij[0] == ((a[0] + 1) << d) - 1,
            1 => nd.ij[1] == ((a[1] + 1) << d) - 1,
            2 => nd.ij[0] == a[0] << d,
            _ => nd.ij[1] == a[1] << d,
        }
    }

    /// Every node across side `s` of node `c`.
    fn across(&self, c: usize, s: usize) -> Vec<usize> {
        let nd = &self.nodes[c];
        let ij = [nd.ij[0] + STEP[s][0], nd.ij[1] + STEP[s][1]];
        let Some(n) = self.at_or_above(nd.level, ij) else {
            return Vec::new();
        };
        if n == c || self.is_ancestor(n, c) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut up = self.parent(n);
        while let Some(p) = up.filter(|&p| !self.is_ancestor(p, c)) {
            out.push(p);
            up = self.parent(p);
        }
        let mut queue = VecDeque::from([n]);
        while let Some(t) = queue.pop_front() {
            out.push(t);
            if !self.leaf[t] {
                queue.extend(self.facing(t, s));
            }
        }
        out
    }

    /// Node `t`'s two children on its side facing back across `s`.
    fn facing(&self, t: usize, s: usize) -> impl Iterator<Item = usize> + '_ {
        let [i, j] = self.nodes[t].ij;
        let level = self.nodes[t].level + 1;
        let kids: [[i64; 2]; 2] = match s {
            0 => [[2 * i, 2 * j], [2 * i, 2 * j + 1]],
            1 => [[2 * i, 2 * j], [2 * i + 1, 2 * j]],
            2 => [[2 * i + 1, 2 * j], [2 * i + 1, 2 * j + 1]],
            _ => [[2 * i, 2 * j + 1], [2 * i + 1, 2 * j + 1]],
        };
        kids.into_iter()
            .filter_map(move |ij| self.at.get(&(level, ij)).copied())
    }

    /// The owner of the edge between `c` and `d` across `c`'s side `s`,
    /// and the side it is on.
    fn edge_owner(&self, c: usize, d: usize, s: usize) -> (usize, usize) {
        let (a, b) = (&self.nodes[c], &self.nodes[d]);
        let k = s % 2;
        if a.level < b.level || (a.level == b.level && a.ij[k] < b.ij[k]) {
            (c, s)
        } else {
            (d, (s + 2) % 4)
        }
    }

    /// Node `i`'s coarsening level on slice `r`, when under its own.
    fn coarsened(&self, i: usize, r: usize) -> Option<u8> {
        let nd = &self.nodes[i];
        let m = nd.ca.get(r)?.min(nd.cb.get(r)?);
        (*m < nd.level).then_some(*m)
    }

    fn form(&self, i: usize, l: usize) -> Option<Form> {
        self.nodes[i].forms.get(l).copied().flatten()
    }

    fn side(&self, i: usize, l: usize, s: usize) -> Key {
        let (lu, su) = (l as u16, OURS[s] as u8);
        self.emitter[i].map_or(Key::NodeSide(i as u32, lu, su), |e| {
            Key::Side(e as u32, lu, su)
        })
    }

    fn edge(&self, i: usize, l: usize, s: usize) -> Key {
        let (lu, su) = (l as u16, OURS[s] as u8);
        self.emitter[i].map_or(Key::NodeEdge(i as u32, lu, su), |e| {
            Key::Edge(e as u32, lu, su)
        })
    }
}

/// The shorts of every coarsened node of the tree.
pub(super) fn shorts(x: &Input, ids: &mut Ids) -> Vec<[u32; 2]> {
    let t = Tree::new(x);
    let mut out = Vec::new();
    for c in 0..t.nodes.len() {
        let mut near: [Option<Vec<usize>>; 4] = Default::default();
        for l in 0..x.layers.len() {
            node_shorts(&t, (x, ids), (c, l), &mut near, &mut out);
        }
    }
    out
}

/// Node `c`'s shorts on layer `l` (`near`: its nodes across each side,
/// found once).
fn node_shorts(
    t: &Tree,
    (x, ids): (&Input, &mut Ids),
    (c, l): (usize, usize),
    near: &mut [Option<Vec<usize>>; 4],
    out: &mut Vec<[u32; 2]>,
) {
    let (Some(f), Some(&r)) = (t.form(c, l), x.rank.get(l)) else {
        return;
    };
    let Some(m) = t.coarsened(c, r) else {
        return;
    };
    let Some(a) = t.at.get(&(m, t.index_at(c, m))).copied() else {
        return;
    };
    for s in 0..4 {
        if t.on_ancestor_side(c, m, s) {
            out.push([ids.get(t.side(c, l, s)), ids.get(t.side(a, l, s))]);
            continue;
        }
        if !f.touch[OURS[s]] {
            continue;
        }
        for &d in near[s].get_or_insert_with(|| t.across(c, s)).iter() {
            let reaches = t.form(d, l).is_some_and(|g| g.touch[OURS[(s + 2) % 4]]);
            if reaches && t.coarsened(d, r).is_some() {
                let (o, os) = t.edge_owner(c, d, s);
                out.push([ids.get(t.side(c, l, s)), ids.get(t.edge(o, l, os))]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(level: u8, ij: [i64; 2]) -> Node {
        Node {
            level,
            ij,
            ca: vec![level],
            cb: vec![level],
            forms: Vec::new(),
        }
    }

    /// A root, its four children, and the second child's four (pre-order).
    fn tree() -> Vec<Node> {
        let mut v = vec![node(1, [0, 0]), node(2, [0, 0]), node(2, [1, 0])];
        v.extend([[2, 0], [3, 0], [2, 1], [3, 1]].map(|ij| node(3, ij)));
        v.extend([node(2, [0, 1]), node(2, [1, 1])]);
        v
    }

    #[test]
    fn sides_on_an_ancestor_follow_the_index() {
        let nodes = tree();
        let t = Tree::of(&nodes, std::iter::empty());
        // (3, [2, 0]): the south-west child of (2, [1, 0])
        assert!(t.on_ancestor_side(3, 1, 3));
        assert!(!t.on_ancestor_side(3, 1, 2));
        assert!(t.on_ancestor_side(3, 2, 2));
        // (3, [3, 1]): north-east in (2, [1, 0]), east only in the root
        assert!(t.on_ancestor_side(6, 2, 1));
        assert!(!t.on_ancestor_side(6, 1, 1));
        assert!(t.on_ancestor_side(6, 1, 0));
    }

    #[test]
    fn across_a_side_runs_down_the_facing_children() {
        let nodes = tree();
        let t = Tree::of(&nodes, std::iter::empty());
        let mut east = t.across(1, 0);
        east.sort_unstable();
        assert_eq!(east, vec![2, 3, 5]);
        // from a fine cell to a coarser neighbour, which owns the edge
        assert_eq!(t.across(3, 2), vec![1]);
        assert_eq!(t.edge_owner(3, 1, 2), (1, 0));
        // equal levels: the lower column owns
        assert_eq!(t.edge_owner(2, 1, 2), (1, 0));
        assert_eq!(t.edge_owner(1, 2, 0), (1, 0));
    }

    #[test]
    fn leaves_and_coarse_cells_are_emitters() {
        let nodes = tree();
        let t = Tree::of(&nodes, [(2, 99)].into_iter());
        let e: Vec<_> = t.emitter.clone();
        assert_eq!(
            e,
            vec![
                None,
                Some(0),
                Some(99),
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                Some(6)
            ]
        );
    }
}
