//! The terms of bridged holes ([`crate::perforation`]).
//!
//! Over a hole's disc the column's series matrix gains the hole's sheet: with
//! `l` on the plane between two cavities, `jωμ₀ l` on both diagonals and
//! `−jωμ₀ l` between them, since the sheet carries the difference of the two
//! cavities' currents. The term is the inverse of that matrix less the one
//! the planes already have, over the disc's part of every element.

use crate::assembly::transfer::{column_admittance, uq};
use crate::assembly::{Core, Gap, GapPiece, MlConstraint, MlPost, gap_piece, local_basis};
use crate::kernel::curve::{Curve, dist};
use crate::kernel::cut::CutMesh;
use crate::kernel::region::Region;
use crate::kernel::shape::{Conductor, Role, Shape, Solid};
use crate::material::{Series, crowding};
use crate::perforation::Column;
use crate::policy::MU0;
use crate::terms::{Term, TermBuilder};
use sim_numerics::Complex64;
use sim_numerics::sparse::{SparseError, SymPattern};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Which entry of a column's matrices a term carries.
#[derive(Clone, Copy, Debug)]
pub enum Part {
    /// Cavities `i ≤ j` of a column's series admittance.
    Series(usize, usize),
    /// Cavity `i`'s shunt admittance.
    Shunt(usize),
}

struct Chain {
    gaps: Vec<usize>,
    /// `L_v / μ₀` of each plane, top first.
    sheet: Vec<f64>,
    /// Share of the capacitance each cavity loses.
    lost: Vec<f64>,
}

impl Chain {
    /// The sheet of plane `p`'s hole. Beside the rim the copper has a voltage
    /// of its own, the share `1 − m` of the cavity's, `m = jωμ₀h / Z_ser`, and
    /// only the rest makes flux: the sheet is `jωμ₀ l / m²`. It is the closed
    /// form's with the loss of the current crowded round the hole, and blocks
    /// the plane at direct current. There a plane whose neighbours are whole
    /// loses its own share only: a third of the pair still carries.
    fn sheet_of(&self, p: usize, gaps: &[Gap], w: f64) -> Complex64 {
        let l = self.sheet[p];
        if l == 0.0 {
            return Complex64::new(0.0, 0.0);
        }
        let beside = [p.checked_sub(1), (p < self.gaps.len()).then_some(p)];
        // two cavities share the sheet's current by their heights
        let y = |f: &dyn Fn(usize) -> Complex64| -> Complex64 {
            let g = beside.iter().flatten().map(|&i| self.gaps[i]);
            g.map(|g| f(g).inv()).sum::<Complex64>().inv()
        };
        let field = y(&|g| Complex64::new(w * MU0 * gaps[g].stack.h, 0.0)).re;
        let whole = y(&|g| gaps[g].stack.series(w));
        let sheet = Complex64::new(0.0, w * MU0 * l);
        let more = sheet * (crowding(whole, field) - 1.0);
        let next = [p.checked_sub(1), Some(p + 1)];
        let alone = !next
            .iter()
            .flatten()
            .any(|&q| self.sheet.get(q).is_some_and(|&x| x > 0.0));
        let most = Complex64::new(2.0 * whole.re, 0.0);
        sheet
            + if alone {
                more * most / (more + most)
            } else {
                more
            }
    }
}

/// The hole terms of a model.
pub struct Holes {
    chains: Vec<Chain>,
    /// `(chain, one gap piece per cavity)`.
    pieces: Vec<(usize, Vec<GapPiece>)>,
}

fn disc(c: [f64; 2], r: f64, role: Role) -> Solid {
    Solid {
        shape: Shape::new(vec![vec![Curve::arc(c, r, 0.0, std::f64::consts::TAU)]]),
        role,
        group: 0,
    }
}

impl Holes {
    /// Cuts every column's discs, less the barrels in them.
    #[must_use]
    pub fn new(
        core: &Core,
        (columns, gaps, posts): (&[Column], &[Gap], &[MlPost]),
        threads: usize,
    ) -> Self {
        let gap_of: BTreeMap<(usize, usize), usize> = gaps
            .iter()
            .enumerate()
            .map(|(g, x)| ((x.upper, x.lower), g))
            .collect();
        let mut out = Self {
            chains: Vec::new(),
            pieces: Vec::new(),
        };
        for col in columns {
            let chain: Option<Vec<usize>> = col
                .planes
                .windows(2)
                .map(|w| gap_of.get(&(w[0], w[1])).copied())
                .collect();
            let Some(chain) = chain.filter(|c| !c.is_empty()) else {
                continue;
            };
            let mut solids = Vec::new();
            for (k, &(c, r, inner)) in col.discs.iter().enumerate() {
                let g = k as u32;
                let own = |s: Solid| Solid { group: g, ..s };
                solids.push(own(disc(c, r, Role::Add)));
                if inner > 0.0 {
                    solids.push(own(disc(c, inner, Role::Cut)));
                }
                let mut inside: Vec<&MlPost> =
                    posts.iter().filter(|p| dist(p.centre, c) < r).collect();
                inside.dedup_by(|a, b| dist(a.centre, b.centre) < 1e-9);
                solids.extend(
                    inside
                        .into_iter()
                        .map(|p| own(disc(p.centre, p.r, Role::Cut))),
                );
            }
            let region = Region::new(vec![Conductor::new(solids)]);
            let cut = CutMesh::new_with(core.mesh, &region, threads, true);
            let at = out.chains.len();
            for p in &cut.pieces {
                let per: Option<Vec<GapPiece>> = chain
                    .iter()
                    .map(|&g| gap_piece(core.mesh, &core.cms, &core.off, (g, &gaps[g]), p))
                    .collect();
                out.pieces.extend(per.map(|x| (at, x)));
            }
            out.chains.push(chain_of(col, chain, gaps));
        }
        out
    }

    /// Pattern entries of the terms, as [`crate::assembly::transfer::entries`].
    #[must_use]
    pub fn entries(&self, c: &MlConstraint) -> Vec<Vec<(usize, Complex64)>> {
        self.pieces
            .iter()
            .map(|(_, per)| {
                let mut fs: Vec<usize> = per
                    .iter()
                    .flat_map(|gp| local_basis(c, gp).into_iter().map(|(f, _)| f as usize))
                    .collect();
                fs.sort_unstable();
                fs.dedup();
                fs.into_iter()
                    .map(|f| (f, Complex64::new(1.0, 0.0)))
                    .collect()
            })
            .collect()
    }

    /// The terms on `pattern`, each with its chain and part.
    ///
    /// # Errors
    /// An entry outside the pattern.
    pub fn terms(
        &self,
        c: &MlConstraint,
        pattern: &Arc<SymPattern>,
    ) -> Result<Vec<(usize, Part, Term)>, SparseError> {
        let mut out = Vec::new();
        for (ci, chain) in self.chains.iter().enumerate() {
            let mine: Vec<(Vec<_>, &Vec<GapPiece>)> = self
                .pieces
                .iter()
                .filter(|(k, _)| *k == ci)
                .map(|(_, per)| (per.iter().map(|gp| local_basis(c, gp)).collect(), per))
                .collect();
            let n = chain.gaps.len();
            for i in 0..n {
                for j in i..n {
                    let mut t = TermBuilder::new(Arc::clone(pattern));
                    for (bases, per) in &mine {
                        pair(&mut t, (&bases[i], &bases[j]), &per[0].k, i == j)?;
                    }
                    out.push((ci, Part::Series(i, j), t.finish()));
                }
                let mut t = TermBuilder::new(Arc::clone(pattern));
                for (bases, per) in &mine {
                    pair(&mut t, (&bases[i], &bases[i]), &per[0].m, true)?;
                }
                out.push((ci, Part::Shunt(i), t.finish()));
            }
        }
        Ok(out)
    }

    /// The weight of a term at `w`.
    #[must_use]
    pub fn weight(&self, (ci, part): (usize, Part), gaps: &[Gap], w: f64) -> Complex64 {
        let chain = &self.chains[ci];
        match part {
            Part::Shunt(i) => -chain.lost[i] * gaps[chain.gaps[i]].stack.shunt(w),
            Part::Series(i, j) => {
                let n = chain.gaps.len();
                let none = vec![Complex64::new(0.0, 0.0); n + 1];
                let sheet: Vec<Complex64> = (0..=n).map(|p| chain.sheet_of(p, gaps, w)).collect();
                let with = column_admittance(&chain.gaps, gaps, (&sheet, w));
                let base = column_admittance(&chain.gaps, gaps, (&none, w));
                with[i * n + j] - base[i * n + j]
            }
        }
    }
}

/// Adds `∫ ∇u_i · ∇v_j` (or `∫ u_i v_i`) of one piece, symmetrised.
fn pair(
    t: &mut TermBuilder,
    (a, b): (&[(u32, [f64; 12])], &[(u32, [f64; 12])]),
    m: &[[f64; 6]; 6],
    same: bool,
) -> Result<(), SparseError> {
    for (fa, wa) in a {
        for (fb, wb) in b {
            if same && fa > fb {
                continue;
            }
            let v = uq(wa, m, wb);
            t.add(
                *fa as usize,
                *fb as usize,
                if !same && fa == fb { 2.0 * v } else { v },
            )?;
        }
    }
    Ok(())
}

fn chain_of(col: &Column, chain: Vec<usize>, gaps: &[Gap]) -> Chain {
    let mut lost = vec![0.0f64; chain.len()];
    for (p, a) in col.holes.iter().enumerate() {
        let Some(a) = a else { continue };
        // the nearer cavity loses the most field to the hole
        let beside = [p.checked_sub(1), (p < chain.len()).then_some(p)];
        let near = beside
            .into_iter()
            .flatten()
            .min_by(|&x, &y| gaps[chain[x]].stack.h.total_cmp(&gaps[chain[y]].stack.h));
        if let Some(i) = near {
            lost[i] = (lost[i] + a.lost).min(1.0);
        }
    }
    Chain {
        gaps: chain,
        sheet: col
            .holes
            .iter()
            .map(|a| a.map_or(0.0, |a| a.sheet))
            .collect(),
        lost,
    }
}

/// The sheet of every plane of a column, added to its series matrix `z`.
pub(crate) fn add_sheets(z: &mut [Complex64], n: usize, sheet: &[Complex64]) {
    for (p, &x) in sheet.iter().enumerate() {
        let (above, below) = (p.checked_sub(1), (p < n).then_some(p));
        for i in [above, below].into_iter().flatten() {
            z[i * n + i] += x;
        }
        if let (Some(a), Some(b)) = (above, below) {
            z[a * n + b] -= x;
            z[b * n + a] -= x;
        }
    }
}
