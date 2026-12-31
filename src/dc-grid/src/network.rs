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

/// Per-fragment positive coarse-to-fine conductances of a hanging face,
/// using each link's actual temperature-scaled sheet resistances.
///
/// Fine fragments merged into the coarse unknown stay in the list so the
/// face's total conductance `G` and the resulting `-g_k g_l / G` branch
/// between the merged unknown and the remaining fine unknowns match the
/// exact hanging-face stencil.
pub(crate) fn hanging_face_conductances(
    mesh: &Mesh,
    sheet_of_fragment: &[f64],
    face: &Hanging,
) -> Vec<(u32, f64)> {
    let c = face.coarse as usize;
    let sheet_c = sheet_of_fragment[c];
    face.fine
        .iter()
        .filter_map(|&(fk, _)| {
            let fki = fk as usize;
            let n = mesh.neighbours[c].iter().find(|n| n.other == fk)?;
            let g = conductance(sheet_c, n.alpha_out, sheet_of_fragment[fki], n.alpha_in);
            Some((fk, g))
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
    let live: Vec<(u32, Vec<(u32, f64)>)> = mesh
        .hanging
        .iter()
        .map(|face| {
            let fine = hanging_face_conductances(mesh, sheet_of_fragment, face);
            (mesh.unknown_of[face.coarse as usize], fine)
        })
        .collect();
    // Subtract each hanging face's own coarse-to-fine branches when sizing the
    // dead-end guard: only branches whose endpoints are distinct unknowns
    // appear in `positive`.
    let mut face_pos = vec![0.0f64; mesh.unknowns as usize];
    for (uc, fine) in &live {
        if fine.len() < 2 {
            continue;
        }
        for &(fk, g) in fine {
            let ufk = mesh.unknown_of[fk as usize];
            if ufk != *uc {
                face_pos[*uc as usize] += g;
                face_pos[ufk as usize] += g;
            }
        }
    }
    let external: Vec<f64> = positive
        .iter()
        .zip(&face_pos)
        .map(|(&p, &fp)| (p - fp).max(0.0))
        .collect();
    let hanging = corrections_from_actual(&live, &mesh.unknown_of, (&positive, &external), share);
    branches.extend(hanging);
    branches
}

/// Share of an unknown's positive conductance that hanging-face negative
/// corrections may take from it.
pub const HANGING_CORRECTION_SHARE: f64 = 0.5;

fn face_correction_branches(
    uc: u32,
    fine: &[(u32, f64)],
    unknown_of: &[u32],
    (raw_fine, raw_coarse): (&mut [f64], &mut [f64]),
) -> Vec<Branch> {
    let total: f64 = fine.iter().map(|f| f.1).sum();
    if fine.len() < 2 || total <= 0.0 {
        return Vec::new();
    }
    let mut branches = Vec::new();
    for (k, &(fk, gk)) in fine.iter().enumerate() {
        let a = unknown_of[fk as usize];
        for &(fl, gl) in &fine[k + 1..] {
            let b = unknown_of[fl as usize];
            if a == b {
                continue;
            }
            let g = gk * gl / total;
            raw_fine[a as usize] += g;
            raw_fine[b as usize] += g;
            if let Some(slot) = raw_coarse.get_mut(uc as usize) {
                *slot += g;
            }
            branches.push(Branch {
                a,
                b,
                conductance_s: -g,
            });
        }
    }
    branches
}

/// Negative fine-to-fine correction branches computed from actual per-fragment
/// coarse-to-fine conductances `live` (`(coarse_unknown, [(fine_frag, g)])`),
/// capped by `share * positive` on fine endpoints and by each participating
/// unknown's external conductance so dead-end or weakly attached slivers never
/// lose Schur-complement stiffness while regular interior faces keep `scale = 1`.
fn corrections_from_actual(
    live: &[(u32, Vec<(u32, f64)>)],
    unknown_of: &[u32],
    (positive, external): (&[f64], &[f64]),
    share: f64,
) -> Vec<Branch> {
    let mut faces: Vec<(u32, Vec<Branch>)> = Vec::with_capacity(live.len());
    let mut raw_fine = vec![0.0f64; positive.len()];
    let mut raw_coarse = vec![0.0f64; positive.len()];
    for (uc, fine) in live {
        let branches =
            face_correction_branches(*uc, fine, unknown_of, (&mut raw_fine, &mut raw_coarse));
        if !branches.is_empty() {
            faces.push((*uc, branches));
        }
    }
    scale_corrections(faces, (&raw_fine, &raw_coarse), (positive, external), share)
}

fn scale_corrections(
    faces: Vec<(u32, Vec<Branch>)>,
    (raw_fine, raw_coarse): (&[f64], &[f64]),
    (positive, external): (&[f64], &[f64]),
    share: f64,
) -> Vec<Branch> {
    let allowed_fine = |u: u32| {
        let idx = u as usize;
        let taken = raw_fine.get(idx).copied().unwrap_or(0.0);
        if taken > 0.0 {
            let cap_pos = share * positive.get(idx).copied().unwrap_or(0.0);
            let cap_ext = external.get(idx).copied().unwrap_or(0.0);
            (cap_pos.min(cap_ext) / taken).min(1.0)
        } else {
            1.0
        }
    };
    let allowed_coarse = |u: u32| {
        let idx = u as usize;
        let taken = raw_coarse.get(idx).copied().unwrap_or(0.0);
        if taken > 0.0 {
            (external.get(idx).copied().unwrap_or(0.0) / taken).min(1.0)
        } else {
            1.0
        }
    };
    let mut out = Vec::with_capacity(faces.iter().map(|(_, b)| b.len()).sum());
    for (uc, mut branches) in faces {
        let mut scale = allowed_coarse(uc);
        for b in &branches {
            scale = scale.min(allowed_fine(b.a)).min(allowed_fine(b.b));
        }
        scale = scale.max(0.0);
        if scale < 1.0 {
            for branch in &mut branches {
                branch.conductance_s *= scale;
            }
        }
        out.extend(branches);
    }
    out
}

/// The negative fine-to-fine branches of every hanging face
/// ([`crate::mesh::Hanging`]), from each face's sheet resistance, the
/// unknown of each fragment and each unknown's positive conductance.
#[cfg(test)]
fn corrections(
    hanging: &[Hanging],
    sheets: &[f64],
    unknown_of: &[u32],
    positive: &[f64],
    share: f64,
) -> Vec<Branch> {
    let live: Vec<(u32, Vec<(u32, f64)>)> = hanging
        .iter()
        .zip(sheets)
        .map(|(face, &sheet)| {
            let uc = unknown_of
                .get(face.coarse as usize)
                .copied()
                .unwrap_or(u32::MAX);
            let fine = face.fine.iter().map(|&(fk, gk)| (fk, gk / sheet)).collect();
            (uc, fine)
        })
        .collect();
    corrections_from_actual(&live, unknown_of, (positive, positive), share)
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
