//! The nodal system: conductor branches from the mesh, barrel branches,
//! shunt sources and current loads, with the negative graph-Laplacian sign.
//!
//! Row `i` states Kirchhoff's current law at unknown `i`:
//! `sum_j g_ij (V_j - V_i) - V_i / R_pin = -V_source / R_pin + I_load`,
//! so the diagonal is `-(sum_j g_ij + 1/R_pin)`. Off-diagonal conductances
//! are positive except the fine-to-fine corrections at hanging faces of a
//! refined mesh, which are negative.

use crate::mesh::{Hanging, Mesh};
use std::collections::BTreeMap;

/// A conductance between two unknowns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Branch {
    pub a: u32,
    pub b: u32,
    pub conductance_s: f64,
}

/// A source pad: a shunt `R_pin` to an ideal `voltage_v`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shunt {
    pub unknown: u32,
    pub conductance_s: f64,
    pub voltage_v: f64,
    /// Index of the setup source it belongs to.
    pub source: usize,
}

/// A load pad drawing `current_a` (already signed and divided over pads).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Injection {
    pub unknown: u32,
    pub current_a: f64,
    /// Index of the setup load it belongs to.
    pub load: usize,
}

/// `g_ij = 1 / ((rho_i / t_i) * alpha_i_to_j + (rho_j / t_j) * alpha_j_to_i)`.
#[must_use]
pub fn conductance(sheet_i: f64, alpha_i_to_j: f64, sheet_j: f64, alpha_j_to_i: f64) -> f64 {
    1.0 / (sheet_i * alpha_i_to_j + sheet_j * alpha_j_to_i)
}

/// One branch per link of the mesh, with each plane's sheet resistance
/// (ohms per square) from `sheet_of_plane`. Links inside one unknown
/// (a pad or via contact) are left out.
#[must_use]
pub fn conductor_branches(mesh: &Mesh, sheet_of_plane: &[f64]) -> Vec<Branch> {
    conductor_branches_with_share(mesh, sheet_of_plane, HANGING_CORRECTION_SHARE)
}

/// [`conductor_branches`] with the hanging corrections capped at `share`
/// of each unknown's positive conductance (0 drops them).
#[must_use]
pub fn conductor_branches_with_share(
    mesh: &Mesh,
    sheet_of_plane: &[f64],
    share: f64,
) -> Vec<Branch> {
    conductor_branches_by_fragment(mesh, &fragment_sheets(mesh, sheet_of_plane, None), share)
}

/// Sheet resistance of every fragment, ohms per square: its plane's,
/// times `factor[i]` when a per-fragment factor is given (the
/// electro-thermal resistivity ratio `rho(T_i) / rho(T_board)`).
#[must_use]
pub fn fragment_sheets(mesh: &Mesh, sheet_of_plane: &[f64], factor: Option<&[f64]>) -> Vec<f64> {
    mesh.fragments
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let sheet = sheet_of_plane[f.plane as usize];
            factor.and_then(|k| k.get(i)).map_or(sheet, |k| sheet * k)
        })
        .collect()
}

/// [`conductor_branches_with_share`] with a sheet resistance per fragment
/// ([`fragment_sheets`]).
#[must_use]
pub fn conductor_branches_by_fragment(
    mesh: &Mesh,
    sheet_of_fragment: &[f64],
    share: f64,
) -> Vec<Branch> {
    let mut branches = Vec::with_capacity(usize::try_from(mesh.links).unwrap_or(0));
    for (i, neighbours) in mesh.neighbours.iter().enumerate() {
        let sheet_i = sheet_of_fragment[i];
        for n in neighbours.iter().filter(|n| (n.other as usize) > i) {
            let (a, b) = (mesh.unknown_of[i], mesh.unknown_of[n.other as usize]);
            if a == b {
                continue;
            }
            let sheet_j = sheet_of_fragment[n.other as usize];
            branches.push(Branch {
                a,
                b,
                conductance_s: conductance(sheet_i, n.alpha_out, sheet_j, n.alpha_in),
            });
        }
    }
    let mut positive = vec![0.0f64; mesh.unknowns as usize];
    for branch in &branches {
        positive[branch.a as usize] += branch.conductance_s;
        positive[branch.b as usize] += branch.conductance_s;
    }
    let sheets: Vec<f64> = mesh
        .hanging
        .iter()
        .map(|face| sheet_of_fragment[face.coarse as usize])
        .collect();
    let hanging = corrections(&mesh.hanging, &sheets, &mesh.unknown_of, &positive, share);
    branches.extend(hanging);
    branches
}

/// Share of an unknown's positive conductance that a hanging face's
/// negative corrections may take from it.
pub const HANGING_CORRECTION_SHARE: f64 = 0.5;

/// The negative fine-to-fine branches of every hanging face
/// ([`crate::mesh::Hanging`]), from each face's sheet resistance, the
/// unknown of each fragment and each unknown's positive conductance.
///
/// A fine fragment that is a thin sliver of copper can have so little
/// conductance of its own that the face's negative corrections outweigh it:
/// the system is then indefinite and its solution unphysical (a floating
/// sliver at kilovolts). The corrections are scaled so that, summed over
/// every face an unknown borders, they take at most `share` (by default
/// [`HANGING_CORRECTION_SHARE`]) of its positive conductance. A fragment on
/// a corner, or a merged contact node, borders several faces; a cap per
/// face let their corrections add up past the unknown's own conductance.
/// Each face keeps one scale, the smallest its unknowns allow, so its
/// correction stays a weighted mean; a regular face keeps it whole.
fn corrections(
    hanging: &[Hanging],
    sheets: &[f64],
    unknown_of: &[u32],
    positive: &[f64],
    share: f64,
) -> Vec<Branch> {
    let mut faces: Vec<Vec<Branch>> = Vec::with_capacity(hanging.len());
    let mut raw = vec![0.0f64; positive.len()];
    for (face, &sheet) in hanging.iter().zip(sheets) {
        let total: f64 = face.fine.iter().map(|f| f.1).sum::<f64>() / sheet;
        let mut branches = Vec::new();
        for (k, &(fk, gk)) in face.fine.iter().enumerate() {
            for &(fl, gl) in &face.fine[k + 1..] {
                let (a, b) = (unknown_of[fk as usize], unknown_of[fl as usize]);
                if a != b {
                    let g = (gk / sheet) * (gl / sheet) / total;
                    raw[a as usize] += g;
                    raw[b as usize] += g;
                    branches.push(Branch {
                        a,
                        b,
                        conductance_s: -g,
                    });
                }
            }
        }
        faces.push(branches);
    }
    let allowed = |u: u32| {
        let taken = raw[u as usize];
        if taken > 0.0 {
            (share * positive[u as usize] / taken).min(1.0)
        } else {
            1.0
        }
    };
    let mut out = Vec::with_capacity(faces.iter().map(Vec::len).sum());
    for mut branches in faces {
        let scale = branches
            .iter()
            .flat_map(|b| [allowed(b.a), allowed(b.b)])
            .fold(1.0f64, f64::min)
            .max(0.0);
        if scale < 1.0 {
            for branch in &mut branches {
                branch.conductance_s *= scale;
            }
        }
        out.extend(branches);
    }
    out
}

/// The assembled system in merged triplet form.
#[derive(Clone, Debug, PartialEq)]
pub struct System {
    pub size: usize,
    /// (row, column, value), sorted by column then row, duplicates summed.
    pub entries: Vec<(usize, usize, f64)>,
    pub rhs: Vec<f64>,
}

/// Stamps branches, shunts and injections.
#[must_use]
pub fn assemble(
    size: usize,
    branches: &[Branch],
    shunts: &[Shunt],
    injections: &[Injection],
) -> System {
    // Triplets sorted and merged: far cheaper than an ordered map at the
    // hundreds of thousands of stamps an adaptive mesh makes.
    let mut stamps: Vec<(usize, usize, f64)> =
        Vec::with_capacity(4 * branches.len() + shunts.len());
    for branch in branches.iter().filter(|b| b.a != b.b) {
        let (a, b, g) = (branch.a as usize, branch.b as usize, branch.conductance_s);
        stamps.extend([(a, b, g), (a, a, -g), (b, a, g), (b, b, -g)]);
    }
    for shunt in shunts {
        let u = shunt.unknown as usize;
        stamps.push((u, u, -shunt.conductance_s));
    }
    stamps.sort_unstable_by_key(|&(row, column, _)| (column, row));
    let mut entries: Vec<(usize, usize, f64)> = Vec::with_capacity(stamps.len() / 2);
    for (row, column, value) in stamps {
        match entries.last_mut() {
            Some(last) if last.0 == row && last.1 == column => last.2 += value,
            _ => entries.push((row, column, value)),
        }
    }
    System {
        size,
        entries,
        rhs: rhs(size, shunts, injections),
    }
}

/// The right-hand side alone: shunts' driven currents and injections. The
/// matrix does not depend on either's values, so a new set of them needs
/// only this.
#[must_use]
pub fn rhs(size: usize, shunts: &[Shunt], injections: &[Injection]) -> Vec<f64> {
    let mut rhs = vec![0.0; size];
    for shunt in shunts {
        rhs[shunt.unknown as usize] -= shunt.conductance_s * shunt.voltage_v;
    }
    for injection in injections {
        rhs[injection.unknown as usize] += injection.current_a;
    }
    rhs
}

impl System {
    /// `A x - b`.
    #[must_use]
    pub fn residual(&self, x: &[f64]) -> Vec<f64> {
        let mut r: Vec<f64> = self.rhs.iter().map(|b| -b).collect();
        for &(row, column, value) in &self.entries {
            r[row] += value * x[column];
        }
        r
    }

    /// `||A x - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)`.
    #[must_use]
    pub fn relative_residual(&self, x: &[f64]) -> f64 {
        let mut row_sums = vec![0.0; self.size];
        for &(row, _, value) in &self.entries {
            row_sums[row] += value.abs();
        }
        let norm = |v: &[f64]| v.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        let scale = norm(&row_sums) * norm(x) + norm(&self.rhs);
        let residual = norm(&self.residual(x));
        if scale == 0.0 {
            residual
        } else {
            residual / scale
        }
    }
}

/// Connected groups of unknowns that carry no source.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Partition {
    /// Unknowns kept, in order; the index is the reduced unknown.
    pub kept: Vec<u32>,
    /// Groups with neither a source nor a load.
    pub islands: Vec<Vec<u32>>,
    /// Groups with a load but no source: the system would be singular.
    pub unsupplied: Vec<Vec<u32>>,
}

/// Splits unknowns into groups joined by branches, and classifies each.
#[must_use]
pub fn partition(
    size: usize,
    branches: &[Branch],
    shunts: &[Shunt],
    injections: &[Injection],
) -> Partition {
    let mut parent: Vec<usize> = (0..size).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for branch in branches {
        let (ra, rb) = (
            find(&mut parent, branch.a as usize),
            find(&mut parent, branch.b as usize),
        );
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    let mut groups: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for u in 0..size {
        let root = find(&mut parent, u);
        groups
            .entry(root)
            .or_default()
            .push(u32::try_from(u).unwrap_or(u32::MAX));
    }
    let mut supplied = vec![false; size];
    let mut loaded = vec![false; size];
    for shunt in shunts {
        supplied[find(&mut parent, shunt.unknown as usize)] = true;
    }
    for injection in injections {
        loaded[find(&mut parent, injection.unknown as usize)] = true;
    }
    let mut result = Partition::default();
    for (root, members) in groups {
        if supplied[root] {
            result.kept.extend(members);
        } else if loaded[root] {
            result.unsupplied.push(members);
        } else {
            result.islands.push(members);
        }
    }
    result.kept.sort_unstable();
    result
}

#[cfg(test)]
mod tests {
    use super::{HANGING_CORRECTION_SHARE, corrections};
    use crate::mesh::Hanging;

    #[test]
    fn corrections_are_capped_per_unknown_over_every_face_it_borders() {
        // Fragment 0 is a sliver on a corner: it is fine in two faces (one
        // per coarse neighbour) and has little conductance of its own. Each
        // face alone stays within the share; together they used not to.
        let faces = [
            Hanging {
                coarse: 9,
                fine: vec![(0, 1.0), (1, 1.0)],
            },
            Hanging {
                coarse: 8,
                fine: vec![(0, 1.0), (2, 1.0)],
            },
        ];
        let unknown_of = [0, 1, 2];
        let positive = [1.6, 10.0, 10.0];
        let branches = corrections(
            &faces,
            &[1.0, 1.0],
            &unknown_of,
            &positive,
            HANGING_CORRECTION_SHARE,
        );
        let taken: f64 = branches
            .iter()
            .filter(|b| b.a == 0 || b.b == 0)
            .map(|b| -b.conductance_s)
            .sum();
        assert!(taken > 0.0);
        assert!(
            taken <= HANGING_CORRECTION_SHARE * positive[0] * (1.0 + 1e-12),
            "corrections take {taken} S of the sliver's {} S",
            positive[0]
        );
        // A face whose unknowns can all afford it keeps its corrections whole.
        let roomy = corrections(
            &faces[..1],
            &[1.0],
            &unknown_of,
            &[10.0, 10.0, 10.0],
            HANGING_CORRECTION_SHARE,
        );
        assert_eq!(roomy[0].conductance_s, -0.5);
    }
}
