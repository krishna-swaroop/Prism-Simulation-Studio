//! The gap blocks: per gap a stiffness and a mass matrix on one shared
//! pattern ([`MlBlocks`]).

use super::constraint::*;
use super::core::*;
use crate::terms::{SlotSums, Term};
use sim_numerics::Complex64;
use sim_numerics::sparse::{SparseError, SymPattern};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Per gap, the stiffness and mass of `u` on the reduced unknowns, on one
/// shared pattern.
#[derive(Clone)]
pub struct MlBlocks {
    pub pattern: Arc<SymPattern>,
    pub k: Vec<Term>,
    pub m: Vec<Term>,
}

/// The reduced unknowns of a gap piece and, for each, its weights on the
/// piece's twelve local unknowns (upper conductor then lower).
pub(crate) fn local_basis(c: &MlConstraint, gp: &GapPiece) -> Vec<(u32, [f64; 12])> {
    let mut out: BTreeMap<u32, [f64; 12]> = BTreeMap::new();
    for i in 0..12 {
        for &(f, w) in &c.rows[gp.dofs[i] as usize] {
            out.entry(f).or_insert([0.0; 12])[i] += w;
        }
    }
    out.into_iter().collect()
}

/// `[[K, −K], [−K, K]]` of a piece's matrix `a`.
fn signed12(a: &[[f64; 6]; 6]) -> [[f64; 12]; 12] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let s = if (i < 6) == (j < 6) { 1.0 } else { -1.0 };
            s * a[i % 6][j % 6]
        })
    })
}

fn quad(a: &[f64; 12], l: &[[f64; 12]; 12], b: &[f64; 12]) -> f64 {
    (0..12)
        .map(|i| a[i] * (0..12).map(|j| l[i][j] * b[j]).sum::<f64>())
        .sum()
}

fn pattern(
    core: &Core,
    c: &MlConstraint,
    extra: &[Vec<(usize, Complex64)>],
) -> Result<Arc<SymPattern>, SparseError> {
    let key = |i: usize, j: usize| ((i as u64) << 32) | j as u64;
    let mut keys: Vec<u64> = Vec::new();
    let mut limit = 1usize << 24;
    for b in extra {
        for &(i, _) in b {
            keys.extend(b.iter().filter(|(j, _)| i <= *j).map(|&(j, _)| key(i, j)));
        }
    }
    for gp in &core.pieces {
        let basis = local_basis(c, gp);
        for &(fa, _) in &basis {
            keys.extend(
                basis
                    .iter()
                    .filter(|&&(fb, _)| fa <= fb)
                    .map(|&(fb, _)| key(fa as usize, fb as usize)),
            );
        }
        // Compact when the list has doubled since the last compaction.
        if keys.len() > limit {
            keys.sort_unstable();
            keys.dedup();
            limit = (2 * keys.len()).max(1 << 24);
        }
    }
    keys.sort_unstable();
    keys.dedup();
    let entries = keys
        .into_iter()
        .map(|k| ((k >> 32) as usize, (k & 0xffff_ffff) as usize));
    Ok(Arc::new(SymPattern::from_entries(c.nfree, entries)?))
}

/// Assembles the blocks of `ngaps` gaps.
pub fn assemble(core: &Core, c: &MlConstraint, ngaps: usize) -> Result<MlBlocks, SparseError> {
    assemble_with(core, c, ngaps, &[])
}

/// [`assemble`] on a pattern that also holds every `b bᵀ` of `extra`
/// (barrel spans, [`crate::assembly::via`]).
pub fn assemble_with(
    core: &Core,
    c: &MlConstraint,
    ngaps: usize,
    extra: &[Vec<(usize, Complex64)>],
) -> Result<MlBlocks, SparseError> {
    let pattern = pattern(core, c, extra)?;
    // one gap at a time, summed per slot into one scratch the gaps share;
    // a gap's pieces in their order, so every entry sums in the order the
    // pieces come
    let mut order: Vec<u32> = (0..core.pieces.len() as u32).collect();
    order.sort_by_key(|&p| core.pieces[p as usize].gap);
    let (mut sk, mut sm) = (
        SlotSums::new(Arc::clone(&pattern)),
        SlotSums::new(Arc::clone(&pattern)),
    );
    let (mut k, mut m) = (Vec::with_capacity(ngaps), Vec::with_capacity(ngaps));
    let mut at = 0;
    for g in 0..ngaps {
        while let Some(&p) = order.get(at) {
            let gp = &core.pieces[p as usize];
            if gp.gap as usize != g {
                break;
            }
            at += 1;
            let basis = local_basis(c, gp);
            let (lk, lm) = (signed12(&gp.k), signed12(&gp.m));
            for (fa, wa) in &basis {
                for (fb, wb) in basis.iter().filter(|(fb, _)| fa <= fb) {
                    let (a, b) = (*fa as usize, *fb as usize);
                    sk.add(a, b, quad(wa, &lk, wb))?;
                    sm.add(a, b, quad(wa, &lm, wb))?;
                }
            }
        }
        // a piece adds to its stiffness and mass at the same entries: the
        // two keep one index
        let (tk, mut tm) = (sk.take(), sm.take());
        tm.share_index(&tk);
        k.push(tk);
        m.push(tm);
    }
    if let Some(&p) = order.get(at) {
        let g = core.pieces[p as usize].gap as usize;
        return Err(SparseError::Dimension {
            expected: ngaps,
            found: g + 1,
        });
    }
    Ok(MlBlocks { pattern, k, m })
}
