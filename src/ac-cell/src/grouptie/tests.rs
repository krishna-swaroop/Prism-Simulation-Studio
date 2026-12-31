use super::*;
use crate::pathgraph::NO_STEP;

/// An undirected graph of lateral edges `(a, b, weight)` on `n` nodes.
fn graph(n: usize, edges: &[(u32, u32, f64)]) -> CsrGraph {
    let mut raw = Vec::with_capacity(edges.len() * 2);
    for &(a, b, w) in edges {
        raw.push((a, b, w, NO_STEP));
        raw.push((b, a, w, NO_STEP));
    }
    CsrGraph::from_directed(n, &raw, Vec::new())
}

#[test]
fn a_contact_hangs_from_the_nearest_contact_already_joined() {
    // 2 is reached from the seed 0 directly (1.5 < 1 + 0.6), but once 1
    // has joined, 1 is the joined contact nearest to it
    let g = graph(3, &[(0, 1, 1.0), (0, 2, 1.5), (1, 2, 0.6)]);
    let ok = vec![true; 3];
    let mut ws = Search::default();
    let parent = tree(&mut ws, (&g, &ok), 0, &[0, 1, 2]).unwrap_or_default();
    assert_eq!(parent.get(&0), Some(&0));
    assert_eq!(parent.get(&1), Some(&0));
    assert_eq!(parent.get(&2), Some(&1));
}

#[test]
fn an_unreached_contact_gives_no_tree() {
    let g = graph(3, &[(0, 1, 1.0)]);
    let ok = vec![true; 3];
    let mut ws = Search::default();
    assert!(tree(&mut ws, (&g, &ok), 0, &[0, 1, 2]).is_none());
}

#[test]
fn a_connection_needs_a_chain_not_seen_before() {
    let (p, q, r) = ([1, 2], [3, 4], [5, 6]);
    // contacts 0 (the seed) to 5; numbered in reverse, so walked 5 → 0
    let parent: HashMap<u32, u32> = HashMap::from([(0, 0), (1, 0), (2, 0), (3, 1), (4, 2), (5, 4)]);
    let chain: HashMap<u32, Chain> = HashMap::from([
        (0, vec![p]),
        (1, vec![q, p]),
        (2, vec![q, p]),
        (3, vec![q, p]),
        (4, vec![r, p]),
        (5, vec![q, p]),
    ]);
    let rank = [5, 4, 3, 2, 1, 0];
    let got: Vec<(u32, u32, Chain, Chain)> = pairs(&parent, &rank, &chain);
    let want = vec![
        // its own chain is new
        (5, 4, vec![q], vec![r]),
        // its own chain is new
        (4, 2, vec![r], vec![q]),
        // 3 and 1 end on the same steps: no connection
        // its own chain was seen, its parent's (empty) is new
        (2, 0, vec![q], vec![]),
        // 1 brings nothing new
    ];
    assert_eq!(got, want);
}

#[test]
fn a_connection_is_the_contact_chain_less_the_parent_chain() {
    let got = combination(&vec![[1, 2], [2, 3]], &vec![[4, 3]]);
    assert_eq!(got, vec![(1, 1.0), (4, -1.0)]);
}

const MM: f64 = 1e6;

/// One plane `w × h` mm with `pads` (centre in mm, 0.3 mm across).
fn plane(w: f64, h: f64, pads: &[[f64; 2]]) -> Cells {
    let r = vec![[0.0, 0.0], [w * MM, 0.0], [w * MM, h * MM], [0.0, h * MM]];
    let pads = pads
        .iter()
        .map(|c| crate::copper::Pad {
            centre: [c[0] * MM, c[1] * MM],
            r: 0.15 * MM,
        })
        .collect();
    let layer = crate::copper::Layer {
        slice: "copper.in1".into(),
        net: "GND".into(),
        copper: vec![vec![r]],
        pads,
    };
    crate::cells::build(&[layer], 1, None).unwrap_or_else(|_| unreachable!())
}

/// The leaves' `y`-up boxes in walk order.
fn walked(c: &Cells) -> Vec<[f64; 4]> {
    let pos = walk(c);
    let mut by: Vec<usize> = (0..c.leaves.len()).collect();
    by.sort_unstable_by_key(|&k| pos[k]);
    by.into_iter().map(|k| c.leaves[k].m).collect()
}

#[test]
fn the_walk_takes_roots_by_x_then_y() {
    let c = plane(3.0, 3.0, &[]);
    assert_eq!(c.leaves.len(), 4);
    let m = walked(&c);
    let mut want = m.clone();
    want.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    assert_eq!(m, want);
}

#[test]
fn the_walk_takes_children_low_y_first() {
    let c = plane(1.5, 1.5, &[[0.4, 0.4], [1.1, 1.1]]);
    assert!(c.leaves.iter().all(|l| l.level == 2));
    let m = walked(&c);
    let mut want = m.clone();
    want.sort_by(|a, b| a[1].total_cmp(&b[1]).then(a[0].total_cmp(&b[0])));
    assert_eq!(m, want);
}
