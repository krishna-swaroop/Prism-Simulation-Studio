//! Floating conductors: the pieces of copper no DC path joins to the
//! reference (a rail with its parts off the matrix, a distant plane, a
//! copper island).
//!
//! A floating conductor's common voltage is held only by its cavities'
//! capacitance, an admittance that falls with frequency, while its copper
//! puts up to about 1e7 S on the same diagonals. On node voltages the
//! capacitance is then lost in the rounding of the assembled matrix itself
//! (about 1e-9 S), which no refinement and no resistor added and taken out
//! again can recover: near 10 kHz the matrix is singular to working
//! precision.
//!
//! Which voltages float is a question of what the DC paths hold. A wire
//! or a via holds its ends together. A section's arm (four terminals)
//! holds the voltage between two plates at one end to that at the other,
//! and nothing else: the two plates of one end may still shift together.
//! So every DC path is one equation on the pieces' voltages; those between
//! two pieces join them, and the few left over give a piece's voltage as a
//! combination of others'.
//!
//! So each floating conductor is solved as its common voltage and its nodes'
//! offsets from it
//! ([`crate::offsets::Offsets::with_commons`]). Its copper's branches
//! cancel on the common voltage exactly, their coefficients being small
//! integers, and what is left there is the capacitance alone. The change of
//! variables is unimodular whatever the grouping, so a wrong one costs
//! conditioning, never the answer.

use crate::prep::Leaf;
use crate::solve::Kind;
use crate::system::Terms;
use std::collections::{BTreeMap, BTreeSet};

const NONE: u32 = u32::MAX;

/// Union-find over the nodes and one last element, the ground.
struct Pieces {
    up: Vec<u32>,
    ground: u32,
}

impl Pieces {
    fn find(&mut self, mut a: u32) -> u32 {
        while self.up[a as usize] != a {
            self.up[a as usize] = self.up[self.up[a as usize] as usize];
            a = self.up[a as usize];
        }
        a
    }

    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        // the ground, the highest, stays a root
        self.up[a.min(b) as usize] = a.max(b);
    }

    /// Joins what a DC path on `terms` holds at one voltage. Returns
    /// whether the path still ties three or more pieces, to be seen again
    /// once others have joined.
    fn hold(&mut self, terms: &[(u32, f64)], on: &mut Vec<(u32, f64)>) -> bool {
        on.clear();
        for &(n, s) in terms {
            let p = self.find(n);
            match on.iter_mut().find(|x| x.0 == p) {
                Some(x) => x.1 += s,
                None => on.push((p, s)),
            }
        }
        on.retain(|x| x.1 != 0.0 && x.0 != self.ground);
        match on[..] {
            [] => false,
            [(a, _)] => {
                self.join(a, self.ground);
                false
            }
            [(a, sa), (b, sb)] if sa == -sb => {
                self.join(a, b);
                false
            }
            _ => true,
        }
    }
}

/// The floating copper: per node its piece (named by one of its nodes;
/// `u32::MAX`: joined to the reference at DC), and the pieces whose voltage
/// others give, each as pieces and integer coefficients.
pub(crate) struct Floating {
    pub piece: Vec<u32>,
    pub given: BTreeMap<u32, Vec<(u32, f64)>>,
}

/// The floating copper of `branches` and the via sections' windings `vias`
/// at DC, `index` the unknowns (`u32::MAX`: grounded).
pub(crate) fn pieces(
    (branches, leaves): (&[(Terms, Kind)], &[Leaf]),
    vias: &[&[(u32, f64)]],
    index: &[u32],
) -> Floating {
    let ground = index.len() as u32;
    let mut p = Pieces {
        up: (0..=ground).collect(),
        ground,
    };
    for (n, _) in index.iter().enumerate().filter(|(_, i)| **i == NONE) {
        p.join(n as u32, ground);
    }
    let dc: Vec<bool> = leaves.iter().map(Leaf::conducts).collect();
    let conducts = |kind: &Kind| match kind {
        Kind::Net(v) => v.conducts(&dc),
        Kind::Shunt { .. } => false,
        _ => true,
    };
    let mut rest: Vec<&[(u32, f64)]> = Vec::new();
    let mut on: Vec<(u32, f64)> = Vec::with_capacity(8);
    for t in vias.iter().copied().chain(
        branches
            .iter()
            .filter(|b| conducts(&b.1))
            .map(|b| b.0.as_slice()),
    ) {
        if let [(a, sa), (b, sb)] = *t
            && sa == -sb
        {
            p.join(a, b);
        } else if p.hold(t, &mut on) {
            rest.push(t);
        }
    }
    // each pass joins more, until the paths left tie nothing further
    loop {
        let before = rest.len();
        rest.retain(|t| p.hold(t, &mut on));
        if rest.len() == before {
            break;
        }
    }
    let ground = p.find(ground);
    let mut on = |n: u32| Some(p.find(n)).filter(|&r| r != ground);
    let left: BTreeSet<Vec<(u32, i64)>> = rest
        .iter()
        .map(|t| {
            let terms = t.iter().filter_map(|&(n, s)| Some((on(n)?, s as i64)));
            sum(terms)
        })
        .collect();
    let piece = (0..index.len() as u32)
        .map(|n| on(n).unwrap_or(NONE))
        .collect();
    Floating {
        piece,
        given: solve(left),
    }
}

/// `terms` with equal pieces merged and cancelled ones dropped.
fn sum(terms: impl Iterator<Item = (u32, i64)>) -> Vec<(u32, i64)> {
    let mut m: BTreeMap<u32, i64> = BTreeMap::new();
    for (p, s) in terms {
        *m.entry(p).or_default() += s;
    }
    m.into_iter().filter(|e| e.1 != 0).collect()
}

/// The pieces the equations `Σ s V = 0` of `left` give from the others, by
/// elimination on unit coefficients (an equation with none is left out).
fn solve(left: BTreeSet<Vec<(u32, i64)>>) -> BTreeMap<u32, Vec<(u32, f64)>> {
    let mut given: BTreeMap<u32, Vec<(u32, i64)>> = BTreeMap::new();
    let put = |row: &[(u32, i64)], given: &BTreeMap<u32, Vec<(u32, i64)>>| {
        sum(row.iter().flat_map(|&(p, s)| match given.get(&p) {
            Some(v) => v.iter().map(|&(q, c)| (q, s * c)).collect(),
            None => vec![(p, s)],
        }))
    };
    for row in left {
        let row = put(&row, &given);
        let Some(&(p, s)) = row.iter().find(|e| e.1.abs() == 1) else {
            continue;
        };
        let others = row.iter().filter(|e| e.0 != p);
        let v: Vec<(u32, i64)> = others.map(|&(q, c)| (q, -c * s)).collect();
        given.insert(p, v);
        given = given.iter().map(|(&q, v)| (q, put(v, &given))).collect();
    }
    let real = |v: Vec<(u32, i64)>| v.into_iter().map(|(q, c)| (q, c as f64)).collect();
    given.into_iter().map(|(p, v)| (p, real(v))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Val;

    /// Leaf 0 conducts, leaf 1 is a cavity's shunt.
    fn leaves() -> Vec<Leaf> {
        let shunt = Kind::Shunt {
            pair: [0, 1],
            area: 1.0,
            edge: 0.0,
        };
        vec![Leaf::Kind(Kind::Fixed { y: 1.0 }), Leaf::Kind(shunt)]
    }

    fn net(t: &[(u32, f64)], leaf: u32) -> (Terms, Kind) {
        (t.to_vec(), Kind::Net(Val::Leaf(leaf)))
    }

    /// A section's arm between the plate pairs (0, 1) and (2, 3).
    const ARM: [(u32, f64); 4] = [(0, 1.0), (1, -1.0), (2, -1.0), (3, 1.0)];

    #[test]
    fn a_cavity_does_not_join_and_an_arm_joins_plates_beside_joined_ones() {
        // plate 1-3 one piece of copper: the arm then joins 0 and 2
        let plate = net(&[(1, 1.0), (3, -1.0)], 0);
        let shunt = net(&[(0, 1.0), (1, -1.0)], 1);
        let p = pieces(
            (&[net(&ARM, 0), shunt, plate], &leaves()),
            &[],
            &[0, 1, 2, NONE],
        );
        assert_eq!(p.piece[0], p.piece[2]);
        assert_ne!(p.piece[0], NONE);
        assert_eq!((p.piece[1], p.piece[3]), (NONE, NONE));
        assert!(p.given.is_empty());
    }

    #[test]
    fn an_arm_alone_leaves_each_end_free_to_shift() {
        // V0 − V1 = V2 − V3 and no more: three voltages float
        let p = pieces((&[net(&ARM, 0)], &leaves()), &[], &[0, 1, 2, 3]);
        assert_eq!(p.piece, vec![0, 1, 2, 3]);
        assert_eq!(p.given.len(), 1);
        assert_eq!(p.given[&0], vec![(1, 1.0), (2, 1.0), (3, -1.0)]);
    }

    #[test]
    fn given_pieces_rest_on_free_ones_only() {
        let rows = [
            vec![(0, 1), (1, -1), (2, -1)],
            vec![(1, 1), (3, -1), (4, -1)],
            vec![(2, 2), (5, -2)],
        ];
        let g = solve(rows.into_iter().collect());
        assert_eq!(g[&0], vec![(2, 1.0), (3, 1.0), (4, 1.0)]);
        assert_eq!(g[&1], vec![(3, 1.0), (4, 1.0)]);
        // no unit coefficient: left out
        assert_eq!(g.len(), 2);
    }

    #[test]
    fn a_via_through_a_plane_joins_its_ends_only() {
        // steps 0→1 and 1→2 of one string: the winding leaves node 1 out
        let via: &[(u32, f64)] = &[(0, 1.0), (2, -1.0)];
        let p = pieces((&[], &leaves()), &[via], &[0, 1, 2]).piece;
        assert_eq!(p[0], p[2]);
        assert_ne!(p[0], p[1]);
    }

    #[test]
    fn a_path_over_three_pieces_waits_for_the_others() {
        // 0 − 1 + 2 = 0 ties nothing until 1 and 2 are found joined
        let wide: &[(u32, f64)] = &[(0, 1.0), (1, -1.0), (2, 1.0), (3, -1.0)];
        let link: &[(u32, f64)] = &[(1, 1.0), (2, -1.0)];
        let p = pieces((&[], &leaves()), &[wide, link], &[0, 1, 2, 3]).piece;
        assert_eq!(p[0], p[3]);
        assert_eq!(p[1], p[2]);
        assert_ne!(p[0], p[1]);
    }
}
