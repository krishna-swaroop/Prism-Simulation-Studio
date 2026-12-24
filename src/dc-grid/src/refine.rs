//! Local refinement of the background grid: a quadtree per base cell and
//! plane. A split cell is replaced by the four cells of the next level
//! ([`crate::cutcell::children`]); leaves are the cells that are not split.
//!
//! The tree is balanced across cell sides to a chosen jump: with a jump of
//! `k`, a fragment's neighbours are at most `k` levels finer or coarser
//! than it (`k = 1` is the usual 2:1 balance).

use std::collections::HashSet;

/// Split cells, keyed `(plane, level, ix, iy)`.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Refinement {
    split: HashSet<(u32, u8, i64, i64)>,
}

const SIDE_OFFSETS: [[i64; 2]; 4] = [[-1, 0], [1, 0], [0, -1], [0, 1]];

impl Refinement {
    /// Whether cell `cell` of `level` on `plane` is split.
    #[must_use]
    pub fn is_split(&self, plane: u32, level: u8, cell: [i64; 2]) -> bool {
        !self.split.is_empty() && self.split.contains(&(plane, level, cell[0], cell[1]))
    }

    /// Splits a cell; its ancestors must already be split (it is a leaf).
    pub fn split(&mut self, plane: u32, level: u8, cell: [i64; 2]) -> bool {
        self.split.insert((plane, level, cell[0], cell[1]))
    }

    /// Merges a split cell's four leaves back into it.
    pub fn unsplit(&mut self, plane: u32, level: u8, cell: [i64; 2]) -> bool {
        self.split.remove(&(plane, level, cell[0], cell[1]))
    }

    /// Every split cell, `(plane, level, ix, iy)`, in no particular order.
    pub fn cells(&self) -> impl Iterator<Item = (u32, u8, i64, i64)> + '_ {
        self.split.iter().copied()
    }

    /// Deepest leaf level.
    #[must_use]
    pub fn max_level(&self) -> u8 {
        self.split.iter().map(|k| k.1 + 1).max().unwrap_or(0)
    }

    /// Splits coarser cells until leaves across a side differ by at most
    /// `jump` levels: for every split cell of level `l`, the ancestor at
    /// level `l - jump` of each side neighbour is split.
    pub fn balance(&mut self, jump: u8) {
        let jump = jump.max(1);
        let mut work: Vec<(u32, u8, i64, i64)> = self.split.iter().copied().collect();
        while let Some((plane, level, ix, iy)) = work.pop() {
            if level < jump {
                continue;
            }
            for [ox, oy] in SIDE_OFFSETS {
                // Arithmetic shift: the ancestor index, also for negative cells.
                let up = (plane, level - jump, (ix + ox) >> jump, (iy + oy) >> jump);
                if self.split.insert(up) {
                    work.push(up);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balance_splits_coarse_side_neighbours() {
        let mut r = Refinement::default();
        r.split(0, 0, [0, 0]);
        r.split(0, 1, [1, 1]);
        r.split(0, 2, [3, 3]);
        r.balance(1);
        // Level-2 cell (3,3) needs level-1 cells (2,1) and (1,2) present,
        // so base cells (1,0) and (0,1) are split.
        assert!(r.is_split(0, 0, [1, 0]) && r.is_split(0, 0, [0, 1]));
        // The new level-1 cell (2,1) needs (2,2), so base (1,1) splits too;
        // nothing further out does.
        assert!(r.is_split(0, 0, [1, 1]));
        assert!(!r.is_split(0, 0, [2, 0]) && !r.is_split(0, 0, [-1, 0]));
        assert_eq!(r.max_level(), 3);
    }

    #[test]
    fn a_larger_jump_splits_fewer_cells() {
        let mut deep = Refinement::default();
        deep.split(0, 0, [0, 0]);
        deep.split(0, 1, [1, 1]);
        deep.split(0, 2, [3, 3]);
        let mut loose = deep.clone();
        deep.balance(1);
        loose.balance(2);
        assert!(loose.split.len() < deep.split.len());
        // Level-2 cell (3,3) with jump 2 needs base ancestors of its
        // neighbours split: (3,3)'s neighbours (4,3) and (3,4) lie in base (1,0) and (0,1).
        assert!(loose.is_split(0, 0, [1, 0]) && loose.is_split(0, 0, [0, 1]));
        assert!(!loose.is_split(0, 0, [1, 1]));
    }

    #[test]
    fn balance_is_per_plane() {
        let mut r = Refinement::default();
        r.split(3, 0, [0, 0]);
        r.split(3, 1, [0, 0]);
        r.balance(1);
        assert!(r.is_split(3, 0, [-1, 0]) && r.is_split(3, 0, [0, -1]));
        assert!(!r.is_split(0, 0, [-1, 0]));
    }
}
