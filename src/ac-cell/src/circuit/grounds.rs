//! One reference node per component of every branch left (a two-port as
//! `t0–t1` and `t2–t3`, each live post's steps); unknowns in node order.
//!
//! Any reference node gives the same exact answer, but not the same
//! rounding: a node on a
//! distant plane, held to the board only by its cavities' capacitance,
//! floats at a large potential under any excitation, and the stiff copper
//! networks then carry that potential on every node, so their stamps'
//! roundoff sets a floor far above the small differences a transfer
//! impedance between rails is made of. So the reference goes on the
//! component's largest piece joined at DC (every branch but the cavities'
//! shunts, the via strings' steps included), at that piece's node of most
//! branches (ties: the lowest).

use super::{Net, Val, find, join};
use std::collections::HashMap;

/// The branches of each kind the grounding sees: every one, and those that
/// conduct at DC.
fn pairs(n: &Net, twos: &[([u32; 4], Val)]) -> (Vec<[u32; 2]>, Vec<[u32; 2]>) {
    let mut all = Vec::new();
    let mut dc = Vec::new();
    for o in n.ones.iter().filter(|o| o.live && o.t[0] != o.t[1]) {
        all.push(o.t);
        if o.v.conducts(&n.dc) {
            dc.push(o.t);
        }
    }
    for (t, _) in twos {
        all.push([t[0], t[1]]);
        all.push([t[2], t[3]]);
    }
    // a via's string conducts between its steps' nodes; a port's does not
    let mut via = vec![false; n.posts.len()];
    for (posts, _) in n.strings.iter().filter(|s| !s.1) {
        for &p in posts {
            if let Some(v) = via.get_mut(p) {
                *v = true;
            }
        }
    }
    for s in n.steps.iter().filter(|s| s.live) {
        all.push(s.t);
        if via.get(s.post).copied().unwrap_or(false) {
            dc.push(s.t);
        }
    }
    (all, dc)
}

/// Per component root, its reference: the node of most branches (ties:
/// the lowest) among `pool(v)` nodes, `pool` the component's chosen piece.
fn most_branches(
    uf: &mut [u32],
    d: &[u32],
    pool: &mut dyn FnMut(u32, u32) -> bool,
) -> HashMap<u32, u32> {
    let mut best: HashMap<u32, u32> = HashMap::new();
    for v in (0..d.len() as u32).filter(|&v| d[v as usize] > 0) {
        let r = find(uf, v);
        if !pool(r, v) {
            continue;
        }
        let e = best.entry(r).or_insert(v);
        if d[v as usize] > d[*e as usize] {
            *e = v;
        }
    }
    best
}

/// Per component root, the root of its largest DC piece (ties: the piece
/// met first in node order).
fn largest_pieces(uf: &mut [u32], gal: &mut [u32], d: &[u32]) -> HashMap<u32, u32> {
    let mut size: HashMap<u32, usize> = HashMap::new();
    for v in (0..d.len() as u32).filter(|&v| d[v as usize] > 0) {
        *size.entry(find(gal, v)).or_default() += 1;
    }
    let mut piece: HashMap<u32, u32> = HashMap::new();
    for v in (0..d.len() as u32).filter(|&v| d[v as usize] > 0) {
        let (r, g) = (find(uf, v), find(gal, v));
        let e = piece.entry(r).or_insert(g);
        if size[&g] > size[e] {
            *e = g;
        }
    }
    piece
}

/// Each node's unknown (`u32::MAX`: a reference, or on no branch) and the
/// unknowns.
pub(super) fn references(n: &Net, twos: &[([u32; 4], Val)]) -> (Vec<u32>, usize) {
    let nodes = n.nodes();
    let (all, dc) = pairs(n, twos);
    let mut uf: Vec<u32> = (0..nodes as u32).collect();
    let mut d = vec![0u32; nodes];
    for &[a, b] in &all {
        join(&mut uf, a, b);
        d[a as usize] += 1;
        d[b as usize] += 1;
    }
    let mut gal: Vec<u32> = (0..nodes as u32).collect();
    for &[a, b] in &dc {
        join(&mut gal, a, b);
    }
    let piece = largest_pieces(&mut uf, &mut gal, &d);
    let best = most_branches(&mut uf, &d, &mut |r, v| {
        piece.get(&r) == Some(&find(&mut gal, v))
    });
    let mut index = vec![u32::MAX; nodes];
    let mut next = 0u32;
    for v in 0..nodes as u32 {
        if d[v as usize] > 0 && best.get(&find(&mut uf, v)) != Some(&v) {
            index[v as usize] = next;
            next += 1;
        }
    }
    (index, next as usize)
}
