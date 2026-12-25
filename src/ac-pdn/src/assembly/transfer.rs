//! Plane transfer impedance: coupled gaps through finite-thickness copper
//! ([`column_admittance`]).
//!
//! A plane `P` of thickness `t` between gap `a` (above) and gap `b` (below)
//! carries `J_a` on its top face and `−J_b` on its bottom face; with the slab
//! relations `E₁ = Z_s J₁ + Z_t J₂`, `E₂ = Z_t J₁ + Z_s J₂` the gaps' laws
//! become
//!
//! `−∇u_a = Z_ser,a J_a − Z_t(P) J_b`, `−∇u_b = Z_ser,b J_b − Z_t(P) J_a`.
//!
//! At a point, the gaps stacked there (a *chain*: each gap's lower conductor
//! is the next one's upper) have a tridiagonal series matrix `Z_col(ω)`,
//! `Z_ser` on the diagonal (as today) and `−Z_t` of the shared plane between
//! neighbours. The stiffness becomes `Σ_{g,h} [Z_col⁻¹]_{gh} ∫ ∇u_g · ∇v_h`.
//! The gap blocks already carry `1/Z_ser`; this module adds, per chain
//! class (the gaps a chain holds) and per pair of its gaps, the block
//! `∫ ∇u_g · ∇v_h` over the class's elements, weighted by
//! `ΔY = Z_col⁻¹ − diag(1/Z_ser)` (zero when the planes are thick, so the
//! model reduces to the present one at high frequency).
//!
//! One potential per conductor stays exact: the voltage across copper is
//! negligible. A **face split** (two potentials per conductor, the faces
//! joined by `1/Z_t` per square, each with its own lateral sheet) is the
//! higher-fidelity model, since it resolves current redistribution between
//! the faces in-plane (at plane edges, antipads, where the column changes);
//! it doubles the conductor unknowns and needs face-aware aggregation, and
//! is left for later.
//!
//! **Classes.** At a point the coupled column is every analysed conductor
//! present there (any two present neighbours form a gap). A class is such a
//! set of three or more conductors; its region is one clause, all of them
//! present and none of the others (nor the post disks cut from its gaps),
//! cut by the same machinery as the gaps, so cut elements at plane edges
//! and antipads get their exact share. Within slab theory the coupling is
//! then exact everywhere; what slab theory leaves out is the current
//! crossing between faces around an edge, within about a copper thickness
//! of it (the face split's domain).

use crate::assembly::{Core, Gap, MlConstraint, local_basis};
use crate::material::Series;
use crate::terms::{Term, TermBuilder};
use sim_numerics::Complex64;
use sim_numerics::sparse::{SparseError, SymPattern};
use std::collections::BTreeMap;
use std::sync::Arc;

/// The pieces of every column class: per class its gaps (top to bottom)
/// and, per piece of its region, one gap piece per gap.
pub struct ClassPieces {
    pub classes: Vec<Vec<usize>>,
    /// `(class, gap pieces in chain order)`.
    pub pieces: Vec<(usize, Vec<crate::assembly::GapPiece>)>,
}

impl ClassPieces {
    /// Finds the classes (the conductors present at each gap piece) and
    /// cuts each class's region.
    #[must_use]
    pub fn new(
        core: &Core,
        regions: &crate::assembly::Regions,
        gaps: &[Gap],
        threads: usize,
    ) -> Self {
        let n = regions.active.len();
        let gap_of: BTreeMap<(usize, usize), usize> = gaps
            .iter()
            .enumerate()
            .map(|(g, x)| ((x.upper, x.lower), g))
            .collect();
        let mut sets: std::collections::BTreeSet<Vec<usize>> = std::collections::BTreeSet::new();
        // every conductor piece's interior point: the conductors present there
        for cm in &core.cms {
            for p in &cm.pieces {
                let e = p.elem as usize;
                let x = crate::assembly::interior_point(core.mesh, p);
                let present: Vec<usize> = (0..n)
                    .filter(|&k| crate::assembly::owner_in(&core.cms[k], e, x).is_some())
                    .collect();
                if present.len() >= 3 {
                    sets.insert(present);
                }
            }
        }
        let mut out = Self {
            classes: Vec::new(),
            pieces: Vec::new(),
        };
        if regions.gaps.is_empty() {
            return out;
        }
        for set in sets {
            let Some(chain) = set
                .windows(2)
                .map(|w| gap_of.get(&(w[0], w[1])).copied())
                .collect::<Option<Vec<usize>>>()
            else {
                continue;
            };
            let disks: Vec<usize> = regions
                .gaps
                .iter()
                .filter(|(g, _)| chain.contains(g))
                .flat_map(|(_, r)| r.global_clauses().into_iter().flat_map(|c| c.none))
                .filter(|&k| k >= n)
                .collect();
            let clause = crate::kernel::region::Clause {
                all: set.clone(),
                any: Vec::new(),
                none: (0..n).filter(|k| !set.contains(k)).chain(disks).collect(),
            };
            let region =
                crate::kernel::region::Region::union_of(&regions.all, &[clause], regions.scale);
            if region.curves.is_empty() || region.area() <= 0.0 {
                continue;
            }
            let ci = out.classes.len();
            out.classes.push(chain.clone());
            let cm = crate::kernel::cut::CutMesh::new_with(core.mesh, &region, threads, true);
            for piece in &cm.pieces {
                let per: Option<Vec<crate::assembly::GapPiece>> = chain
                    .iter()
                    .map(|&g| {
                        crate::assembly::gap_piece(
                            core.mesh,
                            &core.cms,
                            &core.off,
                            (g, &gaps[g]),
                            piece,
                        )
                    })
                    .collect();
                if let Some(per) = per {
                    out.pieces.push((ci, per));
                }
            }
        }
        out
    }
}

/// `Σ (wa_u)ᵢ K_ij (wb_u)_j`, `u` = upper − lower of the twelve local weights.
pub(crate) fn uq(wa: &[f64; 12], k: &[[f64; 6]; 6], wb: &[f64; 12]) -> f64 {
    let mut s = 0.0;
    for i in 0..6 {
        let a = wa[i] - wa[6 + i];
        if a == 0.0 {
            continue;
        }
        for j in 0..6 {
            s += a * k[i][j] * (wb[j] - wb[6 + j]);
        }
    }
    s
}

/// Extra pattern entries: per class piece, every free unknown of its gap
/// pieces (for [`crate::assembly::assemble_with`]'s `extra`).
#[must_use]
pub fn entries(cp: &ClassPieces, c: &MlConstraint) -> Vec<Vec<(usize, Complex64)>> {
    cp.pieces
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

/// The coupled-gap terms: per class (its gaps) and per pair `(i ≤ j)` of
/// them, `∫ ∇u_gi · ∇v_gj` (symmetrised) over the class's elements.
pub struct Transfer {
    pub classes: Vec<Vec<usize>>,
    /// `(class, i, j, block)`.
    pub terms: Vec<(usize, usize, usize, Term)>,
}

impl Transfer {
    /// Assembles the terms on `pattern` (which must hold [`entries`]).
    ///
    /// # Errors
    /// An entry outside the pattern.
    pub fn new(
        cp: &ClassPieces,
        c: &MlConstraint,
        pattern: &Arc<SymPattern>,
    ) -> Result<Self, SparseError> {
        let mut index: BTreeMap<(usize, usize, usize), usize> = BTreeMap::new();
        let mut terms: Vec<(usize, usize, usize, TermBuilder)> = Vec::new();
        for (ci, per) in &cp.pieces {
            let bases: Vec<_> = per.iter().map(|gp| local_basis(c, gp)).collect();
            let k = &per[0].k;
            for i in 0..per.len() {
                for j in i..per.len() {
                    let t = *index.entry((*ci, i, j)).or_insert_with(|| {
                        terms.push((*ci, i, j, TermBuilder::new(Arc::clone(pattern))));
                        terms.len() - 1
                    });
                    let m = &mut terms[t].3;
                    for (fa, wa) in &bases[i] {
                        for (fb, wb) in &bases[j] {
                            if i == j && fa > fb {
                                continue;
                            }
                            let v = uq(wa, k, wb);
                            let v = if i != j && fa == fb { 2.0 * v } else { v };
                            m.add(*fa as usize, *fb as usize, v)?;
                        }
                    }
                }
            }
        }
        Ok(Self {
            classes: cp.classes.clone(),
            terms: terms
                .into_iter()
                .map(|(c, i, j, b)| (c, i, j, b.finish()))
                .collect(),
        })
    }

    /// Weight of term `t` at `w`: the entry of `Z_col⁻¹ − diag(1/Z_ser)`.
    #[must_use]
    pub fn weight(&self, t: usize, gaps: &[Gap], w: f64) -> Complex64 {
        let Some((ci, i, j, _)) = self.terms.get(t) else {
            return Complex64::new(0.0, 0.0);
        };
        let m = self.classes[*ci].len();
        let none = vec![Complex64::new(0.0, 0.0); m + 1];
        let y = column_admittance(&self.classes[*ci], gaps, (&none, w));
        let mut v = y[i * m + j];
        if i == j {
            v -= 1.0 / gaps[self.classes[*ci][*i]].stack.series(w);
        }
        v
    }
}

/// Whether any transfer weight can be non-zero: some gap has a plane of
/// finite thickness under it. Thick and ideal planes have `Z_t = 0`, every
/// column admittance is then diagonal and every transfer weight zero, so
/// the terms are left out altogether (their pattern entries too).
#[must_use]
pub fn carries_weight(gaps: &[Gap]) -> bool {
    gaps.iter().any(|g| g.stack.thickness[1].is_some())
}

/// `Z_t` of the plane shared by gap `a` (above) and gap `b` (below): from
/// `a`'s lower plane thickness; zero for thick or ideal planes.
fn transfer_of(a: &Gap, w: f64) -> Complex64 {
    a.stack.thickness[1]
        .and_then(|t| {
            pi_board::material::copper::plane_surface_impedance(1.0 / a.stack.sigma, t, w).ok()
        })
        .map_or(Complex64::new(0.0, 0.0), |z| z.z_tr)
}

/// `Z_col⁻¹` of a chain of gaps (row-major), each plane with the extra sheet
/// impedance of [`crate::assembly::holes`].
#[must_use]
pub fn column_admittance(
    chain: &[usize],
    gaps: &[Gap],
    (sheet, w): (&[Complex64], f64),
) -> Vec<Complex64> {
    let m = chain.len();
    let mut z = vec![Complex64::new(0.0, 0.0); m * m];
    for (i, &g) in chain.iter().enumerate() {
        z[i * m + i] = gaps[g].stack.series(w);
        if i + 1 < m {
            let zt = transfer_of(&gaps[g], w);
            z[i * m + i + 1] = -zt;
            z[(i + 1) * m + i] = -zt;
        }
    }
    super::holes::add_sheets(&mut z, m, sheet);
    let mut eye = vec![Complex64::new(0.0, 0.0); m * m];
    for i in 0..m {
        eye[i * m + i] = Complex64::new(1.0, 0.0);
    }
    sim_numerics::dense::solve(z, eye, m, m)
        .unwrap_or_else(|| vec![Complex64::new(0.0, 0.0); m * m])
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_board::material::{Dielectric, Stack};

    fn gap(upper: usize, lower: usize) -> Gap {
        Gap {
            upper,
            lower,
            stack: Stack {
                h: 100e-6,
                er: 4.3,
                tand: 0.02,
                sigma: 5.8e7,
                thickness: [Some(35e-6); 2],
                dielectric: Dielectric::Constant,
                layers: Vec::new(),
            },
        }
    }

    #[test]
    fn transfer_is_the_sheet_resistance_at_dc_and_vanishes_above() {
        let rho = 1.0 / 5.8e7;
        let t = 35e-6;
        let dc = transfer_of(&gap(0, 1), std::f64::consts::TAU * 1.0);
        assert!(
            (dc.re / (rho / t) - 1.0).abs() < 1e-6 && dc.im.abs() < 1e-6 * dc.re,
            "{dc}"
        );
        // well above the skin-depth crossover: Z_t → 0, Z_s → (1+j) ρ/δ
        let w = std::f64::consts::TAU * 1e10;
        let hf = pi_board::material::copper::plane_surface_impedance(rho, t, w)
            .unwrap_or_else(|e| panic!("{e:?}"));
        let delta = (2.0 * rho / (w * 4e-7 * std::f64::consts::PI)).sqrt();
        assert!(hf.z_tr.norm() < 1e-6 * hf.z_self.norm());
        assert!(
            (hf.z_self - Complex64::new(rho / delta, rho / delta)).norm() < 1e-6 * hf.z_self.norm()
        );
    }

    #[test]
    fn a_plane_with_no_net_current_has_no_field_at_dc() {
        // two gaps sharing plane 1, equal gap currents: plane 1 carries none,
        // so the series matrix maps J = [1, 1] to Z_ser J − Z_t J without the
        // shared plane's resistance: Σ_j Z_col[i][j] = jωμ₀h + Z_s(other face)
        let gaps = vec![gap(0, 1), gap(1, 2)];
        let w = std::f64::consts::TAU * 1.0;
        let y = column_admittance(&[0, 1], &gaps, (&[Complex64::new(0.0, 0.0); 3], w));
        // invert back: Z_col = Y⁻¹, row sums
        let z = sim_numerics::dense::solve(
            y,
            vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            2,
            1,
        )
        .unwrap_or_default();
        let zs = pi_board::material::copper::plane_surface_impedance(1.0 / 5.8e7, 35e-6, w)
            .unwrap_or_else(|e| panic!("{e:?}"));
        let expect = Complex64::new(0.0, w * 4e-7 * std::f64::consts::PI * 100e-6) + zs.z_self;
        // z = Z_col · [1, 1]: each row is Z_ser − Z_t = jωμ₀h + Z_s(own face) + Z_s − Z_t
        for v in &z {
            // at 1 Hz, Z_s − Z_t = (ρ/t)(γt)²/2 is left: a relative 3e-7
            assert!((v - expect).norm() < 1e-6 * expect.norm(), "{v} {expect}");
        }
    }
}
