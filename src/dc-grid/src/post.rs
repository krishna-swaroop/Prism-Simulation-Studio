//! Fields derived from the solved fragment voltages: local voltage
//! gradient, current density, and Joule power.

use crate::mesh::{Mesh, Neighbour};
use crate::network::{Branch, hanging_face_conductances};
use std::collections::HashMap;

/// A fragment whose neighbours spread less than this share as far across a
/// line as along it has no gradient across that line.
pub const MIN_SPREAD: f64 = 0.03;

/// Weighted least-squares sums for one fragment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moments {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub p: f64,
    pub q: f64,
}

/// The least-squares gradient from the sums; where the neighbours lie on
/// one line ([`MIN_SPREAD`]), the smallest gradient that fits: along it.
#[must_use]
pub fn solve_moments(m: &Moments) -> [f64; 2] {
    let Moments { a, b, c, p, q } = *m;
    // the moment matrix's eigenvalues, the larger first
    let (mean, half) = (0.5 * (a + c), (0.5 * (a - c)).hypot(b));
    let (most, least) = (mean + half, mean - half);
    if most <= 0.0 {
        return [0.0, 0.0];
    }
    if least > MIN_SPREAD * MIN_SPREAD * most {
        let det = a * c - b * b;
        return [(p * c - q * b) / det, (q * a - p * b) / det];
    }
    // the unit vector along the line
    let v = if a >= c { [most - c, b] } else { [b, most - a] };
    let n = v[0].hypot(v[1]);
    let v = [v[0] / n, v[1] / n];
    let along = (v[0] * p + v[1] * q) / most;
    [along * v[0], along * v[1]]
}

/// Voltage gradient at fragment `i`, V/m.
#[must_use]
pub fn gradient(mesh: &Mesh, voltages: &[f64], i: usize) -> [f64; 2] {
    let here = mesh.fragments[i].point_m;
    let mut m = Moments::default();
    for n in &mesh.neighbours[i] {
        let there = mesh.fragments[n.other as usize].point_m;
        let (dx, dy) = (there[0] - here[0], there[1] - here[1]);
        let dv = voltages[n.other as usize] - voltages[i];
        let w = 1.0 / n.alpha_out;
        m.a += w * dx * dx;
        m.b += w * dx * dy;
        m.c += w * dy * dy;
        m.p += w * dx * dv;
        m.q += w * dy * dv;
    }
    solve_moments(&m)
}

/// Gradient of every fragment.
#[must_use]
pub fn gradients(mesh: &Mesh, voltages: &[f64]) -> Vec<[f64; 2]> {
    (0..mesh.fragments.len())
        .map(|i| gradient(mesh, voltages, i))
        .collect()
}

/// Current density magnitude, A/m^2: the area-weighted RMS gradient
/// magnitude over the fragment and its one-ring neighbours, divided by the
/// fragment's effective resistivity.
#[must_use]
pub fn current_density(mesh: &Mesh, gradients: &[[f64; 2]], resistivity_ohm_m: &[f64]) -> Vec<f64> {
    (0..mesh.fragments.len())
        .map(|i| {
            if mesh.neighbours[i].is_empty() {
                return 0.0;
            }
            let ring =
                std::iter::once(i).chain(mesh.neighbours[i].iter().map(|n| n.other as usize));
            let (mut weighted, mut area) = (0.0, 0.0);
            for k in ring {
                let g = gradients[k];
                weighted += mesh.fragments[k].area_m2 * (g[0] * g[0] + g[1] * g[1]);
                area += mesh.fragments[k].area_m2;
            }
            (weighted / area).sqrt() / resistivity_ohm_m[i]
        })
        .collect()
}

/// Half-resistances of a link seen from fragment `i`:
/// `r_i = (rho_i/t) * alpha_j_to_i`, `r_j = (rho_j/t) * alpha_i_to_j`.
#[must_use]
pub fn half_resistances(sheet_i: f64, sheet_j: f64, n: &Neighbour) -> (f64, f64) {
    (sheet_i * n.alpha_in, sheet_j * n.alpha_out)
}

/// Joule power assigned to each fragment, W:
/// `Q_i = sum_j (V_j - V_i)^2 * r_i / (r_i + r_j)^2`, plus half of each
/// (negative) hanging-face correction branch the fragment is on, so the
/// fragments' powers add up to the conductor loss.
#[must_use]
pub fn joule_power(mesh: &Mesh, voltages: &[f64], sheet_of_plane: &[f64]) -> Vec<f64> {
    joule_power_by_fragment(
        mesh,
        voltages,
        &crate::network::fragment_sheets(mesh, sheet_of_plane, None),
    )
}

/// [`joule_power`] with a sheet resistance per fragment.
#[must_use]
pub fn joule_power_by_fragment(
    mesh: &Mesh,
    voltages: &[f64],
    sheet_of_fragment: &[f64],
) -> Vec<f64> {
    let mut unknown_v = vec![0.0; mesh.unknowns as usize];
    for (i, &u) in mesh.unknown_of.iter().enumerate() {
        if let (Some(slot), Some(&v)) = (unknown_v.get_mut(u as usize), voltages.get(i)) {
            *slot = v;
        }
    }
    let branches = crate::network::conductor_branches_by_fragment(
        mesh,
        sheet_of_fragment,
        crate::network::HANGING_CORRECTION_SHARE,
    );
    branch_joule_by_fragment(mesh, &unknown_v, sheet_of_fragment, (&branches, 0))
        .unwrap_or_else(|| link_power(mesh, voltages, sheet_of_fragment))
}

fn link_power(mesh: &Mesh, voltages: &[f64], sheet_of_fragment: &[f64]) -> Vec<f64> {
    (0..mesh.fragments.len())
        .map(|i| {
            let sheet_i = sheet_of_fragment[i];
            mesh.neighbours[i]
                .iter()
                .map(|n| {
                    let sheet_j = sheet_of_fragment[n.other as usize];
                    let (ri, rj) = half_resistances(sheet_i, sheet_j, n);
                    let dv = voltages[n.other as usize] - voltages[i];
                    dv * dv * ri / ((ri + rj) * (ri + rj))
                })
                .sum()
        })
        .collect()
}

/// Joule power per fragment, W, apportioned from the solved conductor
/// branches (the mesh links in [`crate::network::conductor_branches`]
/// order, then the hanging corrections, then the barrel branches), so the
/// fragments' sum plus the barrels' is the solution's `copper_loss_w`
/// whatever share of the hanging corrections the solve kept.
///
/// Ordinary links divide `g dV^2` between their two fragments by half-
/// resistance. Each active hanging face is scored as a single positive
/// semidefinite multi-terminal element:
/// `G (V_c - V_bar)^2 + sum_{k<l} (g_k g_l / G + g_corr_kl) (V_k - V_l)^2`,
/// which equals the exact algebraic sum of its coarse-to-fine and negative
/// fine-to-fine branches while guaranteeing every fragment's power is
/// non-negative. `None` when the branches do not line up with the mesh.
#[must_use]
pub fn branch_joule_by_fragment(
    mesh: &Mesh,
    unknown_v: &[f64],
    sheet_of_fragment: &[f64],
    (branches, barrels): (&[Branch], usize),
) -> Option<Vec<f64>> {
    let mut power = vec![0.0; mesh.fragments.len()];
    // Identify links belonging to active hanging faces (those with >= 2 live
    // fine fragments) so they are scored jointly with their correction branches.
    let active_faces: Vec<(usize, Vec<(u32, f64)>)> = mesh
        .hanging
        .iter()
        .filter_map(|face| {
            let fine = hanging_face_conductances(mesh, sheet_of_fragment, face);
            (fine.len() >= 2).then_some((face.coarse as usize, fine))
        })
        .collect();
    let mut hanging_links: HashMap<(usize, usize), (f64, f64, f64)> = HashMap::new();
    for (c, fine) in &active_faces {
        let uc = mesh.unknown_of[*c];
        for &(fk, _) in fine {
            let fki = fk as usize;
            if mesh.unknown_of[fki] != uc {
                hanging_links.insert(((*c).min(fki), (*c).max(fki)), (0.0, 0.0, 0.0));
            }
        }
    }
    let mut k = 0;
    for (i, neighbours) in mesh.neighbours.iter().enumerate() {
        let sheet_i = sheet_of_fragment[i];
        for n in neighbours.iter().filter(|n| (n.other as usize) > i) {
            let j = n.other as usize;
            if mesh.unknown_of[i] == mesh.unknown_of[j] {
                continue;
            }
            let br = branches.get(k)?;
            k += 1;
            let sheet_j = sheet_of_fragment[j];
            let (ri, rj) = half_resistances(sheet_i, sheet_j, n);
            if let Some(slot) = hanging_links.get_mut(&(i, j)) {
                *slot = (br.conductance_s, ri, rj);
            } else {
                let p = branch_loss(br, unknown_v);
                power[i] += p * ri / (ri + rj);
                power[j] += p * rj / (ri + rj);
            }
        }
    }
    for (c, fine) in &active_faces {
        k = add_hanging_face_joule(
            mesh,
            unknown_v,
            (branches, k),
            (*c, fine),
            &hanging_links,
            &mut power,
        )?;
    }
    (k + barrels == branches.len()).then_some(power)
}

fn branch_loss(b: &Branch, unknown_v: &[f64]) -> f64 {
    let dv = unknown_v[b.a as usize] - unknown_v[b.b as usize];
    let p = b.conductance_s * dv * dv;
    if p.is_finite() { p } else { 0.0 }
}

fn add_hanging_face_joule(
    mesh: &Mesh,
    unknown_v: &[f64],
    (branches, k): (&[Branch], usize),
    (c, fine): (usize, &[(u32, f64)]),
    hanging_links: &HashMap<(usize, usize), (f64, f64, f64)>,
    power: &mut [f64],
) -> Option<usize> {
    let uc = mesh.unknown_of[c];
    let vc = unknown_v[uc as usize];
    let mut g_total = 0.0;
    let mut v_weighted = 0.0;
    let mut entries: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(fine.len());
    for &(fk_u32, g_actual) in fine {
        let fk = fk_u32 as usize;
        let ufk = mesh.unknown_of[fk];
        let (g, rc, rk) = if ufk == uc {
            (g_actual, 0.5, 0.5)
        } else {
            let &(g, r0, r1) = hanging_links.get(&(c.min(fk), c.max(fk)))?;
            let (rc, rk) = if c < fk { (r0, r1) } else { (r1, r0) };
            (g, rc, rk)
        };
        let vk = unknown_v[ufk as usize];
        g_total += g;
        v_weighted += g * vk;
        entries.push((fk, g, rc, rk, vk));
    }
    if g_total > 0.0 {
        let dv_norm = vc - v_weighted / g_total;
        for &(fk, g, rc, rk, _) in &entries {
            let p_norm = g * dv_norm * dv_norm;
            if p_norm.is_finite() && p_norm > 0.0 {
                power[c] += p_norm * rc / (rc + rk);
                power[fk] += p_norm * rk / (rc + rk);
            }
        }
    }
    add_transverse_joule(mesh, (branches, k), &entries, g_total, power)
}

fn add_transverse_joule(
    mesh: &Mesh,
    (branches, mut k): (&[Branch], usize),
    entries: &[(usize, f64, f64, f64, f64)],
    g_total: f64,
    power: &mut [f64],
) -> Option<usize> {
    for (m, &(fk, gk, _, _, vk)) in entries.iter().enumerate() {
        for &(fl, gl, _, _, vl) in &entries[m + 1..] {
            if mesh.unknown_of[fk] == mesh.unknown_of[fl] {
                continue;
            }
            let br = branches.get(k)?;
            k += 1;
            let g_rem = if g_total > 0.0 {
                (gk * gl / g_total + br.conductance_s).max(0.0)
            } else {
                0.0
            };
            let dv = vk - vl;
            let p_trans = g_rem * dv * dv;
            if p_trans.is_finite() && p_trans > 0.0 {
                power[fk] += 0.5 * p_trans;
                power[fl] += 0.5 * p_trans;
            }
        }
    }
    Some(k)
}

/// Areal loss density, W/m^2: `Q_i / area_i`, zero on a zero-area fragment.
#[must_use]
pub fn areal_density(mesh: &Mesh, joule_w: &[f64]) -> Vec<f64> {
    mesh.fragments
        .iter()
        .zip(joule_w)
        .map(|(f, q)| if f.area_m2 > 0.0 { q / f.area_m2 } else { 0.0 })
        .collect()
}

/// Power density, W/m^3: `Q_i / (area_i * thickness)`, zero when either is zero.
#[must_use]
pub fn power_density(mesh: &Mesh, joule_w: &[f64], thickness_of_plane: &[f64]) -> Vec<f64> {
    mesh.fragments
        .iter()
        .zip(joule_w)
        .map(|(f, q)| {
            let volume = f.area_m2 * thickness_of_plane[f.plane as usize];
            if volume == 0.0 { 0.0 } else { q / volume }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn well_conditioned_moments_solve_the_normal_equations() {
        // Exact plane V = 2x + 3y sampled at (1,0), (0,1), (-1,0), (0,-1), unit weights.
        let m = Moments {
            a: 2.0,
            b: 0.0,
            c: 2.0,
            p: 4.0,
            q: 6.0,
        };
        assert_eq!(solve_moments(&m), [2.0, 3.0]);
    }

    #[test]
    fn neighbours_on_one_line_give_the_gradient_along_it() {
        // V = 2x + 3y seen at (±1, 0), then at (0, ±1), then at ±(1, 1)
        let sums = |at: [f64; 2]| {
            let mut m = Moments::default();
            for s in [1.0, -1.0] {
                let (x, y) = (s * at[0], s * at[1]);
                let v = 2.0 * x + 3.0 * y;
                m.a += x * x;
                m.b += x * y;
                m.c += y * y;
                m.p += x * v;
                m.q += y * v;
            }
            solve_moments(&m)
        };
        assert_eq!(sums([1.0, 0.0]), [2.0, 0.0]);
        assert_eq!(sums([0.0, 1.0]), [0.0, 3.0]);
        let g = sums([1.0, 1.0]);
        assert!(
            (g[0] - 2.5).abs() < 1e-12 && (g[1] - 2.5).abs() < 1e-12,
            "{g:?}"
        );
        assert_eq!(solve_moments(&Moments::default()), [0.0, 0.0]);
    }

    #[test]
    fn hanging_face_joule_is_non_negative_and_conserves_branch_power() {
        use crate::cutcell::{Fragment, Side};
        use crate::grid::Descriptor;
        use crate::mesh::{Hanging, Mesh};
        use crate::network::conductor_branches_by_fragment;
        use crate::refine::Refinement;
        use std::collections::BTreeMap;

        // Coarse frag 0 connected to fine frags 1 & 2 across a hanging face,
        // plus an external frag 3 connected to 0, 1, 2 so the correction is active.
        let frag = |plane: u32, level: u8, cell: [i64; 2], pt: [f64; 2]| Fragment {
            plane,
            level,
            cell,
            area_m2: 1e-6,
            centroid_m: pt,
            point_m: pt,
            outline: None,
            sides: crate::cutcell::Sides::Full,
        };
        let nb = |other: u32, side: Side| Neighbour {
            other,
            side,
            alpha_out: 0.5,
            alpha_in: 0.5,
            shared_m: 1e-3,
        };
        let fragments = vec![
            frag(0, 0, [0, 0], [0.0, 0.0]),
            frag(0, 1, [2, 0], [1e-3, -0.5e-3]),
            frag(0, 1, [2, 1], [1e-3, 0.5e-3]),
            frag(0, 0, [1, 0], [2e-3, 0.0]),
        ];
        let neighbours = vec![
            vec![nb(1, Side::Right), nb(2, Side::Right), nb(3, Side::Left)],
            vec![nb(0, Side::Left), nb(3, Side::Right)],
            vec![nb(0, Side::Left), nb(3, Side::Right)],
            vec![nb(0, Side::Right), nb(1, Side::Left), nb(2, Side::Left)],
        ];
        let hanging = vec![Hanging {
            coarse: 0,
            fine: vec![(1, 1.0), (2, 1.0)],
        }];
        let mesh = Mesh {
            grid: Descriptor {
                origin_x_m: 0.0,
                origin_y_m: 0.0,
                dx_m: 1e-3,
                dy_m: 1e-3,
                nx: 4,
                ny: 4,
            },
            pitch: crate::grid::Pitch {
                pitch_m: 1e-3,
                target_m: 1e-3,
                min_m: 1e-4,
                rule: crate::grid::PitchRule::Budget,
            },
            bbox_area_m2: 1e-4,
            budget: 100,
            windows: Vec::new(),
            fragments,
            neighbours,
            links: 5,
            clamped_factors: 0,
            stats: crate::cutcell::CutStats::default(),
            unknown_of: vec![0, 1, 2, 3],
            unknowns: 4,
            pads: BTreeMap::new(),
            pad_spread: BTreeMap::new(),
            ambiguous_pads: BTreeMap::new(),
            via_contacts: BTreeMap::new(),
            operation_of: vec![None; 4],
            refinement: Refinement::default(),
            hanging,
            uncovered_m2: vec![0.0; 4],
            joins: vec![false; 4],
            via_feature_m: vec![f64::INFINITY; 4],
            pad_feature_m: vec![f64::INFINITY; 4],
        };
        let sheets = vec![1e-3; 4];
        let branches = conductor_branches_by_fragment(&mesh, &sheets, 0.5);
        // Strong transverse difference V1 - V2 = 2 V with V0 = (V1 + V2)/2 = 3 V:
        // old code gave coarse +1000 W and fine -500 W each; new code is >= 0 everywhere.
        let voltages = [3.0, 4.0, 2.0, 3.0];
        let power = branch_joule_by_fragment(&mesh, &voltages, &sheets, (&branches, 0))
            .expect("branch joule");
        assert!(
            power.iter().all(|&p| p >= 0.0),
            "expected non-negative fragment power, got {power:?}"
        );
        let exact: f64 = branches
            .iter()
            .map(|b| {
                let dv = voltages[b.a as usize] - voltages[b.b as usize];
                b.conductance_s * dv * dv
            })
            .sum();
        let sum: f64 = power.iter().sum();
        assert!(
            (sum - exact).abs() <= 1e-9 * exact.abs().max(1.0),
            "sum {sum} != exact {exact}"
        );
    }
}
