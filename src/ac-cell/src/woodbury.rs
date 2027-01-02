//! Bare-first differential port-basis Schur complement for evaluating every
//! part set (`main`, `bare`, `nominal`, ...) from a single sparse `LDLᵀ`
//! factorisation of the bare nodal matrix.
//!
//! A floating rail without its parts has a large common-mode impedance
//! `Z_cm = 1 / (jωC)` (up to `10⁸ Ω` at 1 kHz) shared by every port on the
//! rail, while the copper between ports is milliohms. In the raw port basis
//! `B`, `Z_bare = Bᵀ A⁻¹ B` buries those milliohms in the low bits of `Z_cm`.
//!
//! Because `Offsets::with_commons` already isolates each floating piece's
//! common voltage into a single matrix unknown `u`, forming sparse
//! differential port columns `b̃_j = b_j − (s_j / s_r) b_r` (exact zero on
//! `u`) before `port_matrix` gives `Z̃ = B̃ᵀ A_bare⁻¹ B̃` with `Z_cm` confined
//! to the single base port `r` per floating piece and full 16-digit precision
//! on every differential entry.
//!
//! For each loaded part set at frequency `f`, `Z̃` is rebased in `O(n²)` from
//! fixed base `r` to the lowest-impedance active stamped port `b` on each
//! floating piece without touching `Z̃_rr`, and the Schur complement is solved
//! in the diagonally equilibrated difference basis with a strict residual and
//! perturbation-amplification guard. Any frequency that trips the guard falls
//! back to stamping parts and refactoring directly.

use faer::Mat;
use faer::linalg::solvers::Solve;
use sim_numerics::Complex64;
use sim_numerics::sparse::{SparseColumns, SparseError};
use std::collections::HashMap;

/// Max stamped parts eligible for the bare-first differential Schur complement.
pub(crate) const MAX_PARTS: usize = 512;
/// Relative error cap for bare and loaded Schur-complement outputs (matches
/// `refine::ADJOINT_TOL`, ~1e-4 dB on self-impedance and < 0.01 dB at −20 dB).
/// Because `base_err >= 1e-14`, `bound = (base_err + rel_res + step_err²) * amp <= ERR_TOL`
/// automatically rejects amplifications above `1e9`.
pub(crate) const ERR_TOL: f64 = 1e-5;

/// Per-group solve plan shared across all frequencies of one `Circuit`.
pub(crate) struct SolvePlan {
    pub(crate) cols: Vec<SparseColumns>,
    /// Differential port basis over `(open ++ stamped)` when bare-first
    /// Schur complement is active.
    pub(crate) bare_diff: Option<DiffBasis>,
}

/// Linear combination of up to two indices `(index, coeff)`.
#[derive(Clone, Copy)]
struct Terms2 {
    len: usize,
    items: [(usize, f64); 2],
}

impl Terms2 {
    const fn empty() -> Self {
        Self {
            len: 0,
            items: [(0, 0.0); 2],
        }
    }

    const fn one(i: usize, c: f64) -> Self {
        Self {
            len: 1,
            items: [(i, c), (0, 0.0)],
        }
    }

    const fn two(i: usize, ci: f64, j: usize, cj: f64) -> Self {
        Self {
            len: 2,
            items: [(i, ci), (j, cj)],
        }
    }

    fn slice(&self) -> &[(usize, f64)] {
        &self.items[..self.len]
    }
}

/// Differential port basis over `all_ports = [open[0..p], stamped[0..m]]`
/// (`n = p + m`) for bare-first Schur complement on floating conductors.
pub(crate) struct DiffBasis {
    pub(crate) b_diff: SparseColumns,
    pub(crate) stamped: Vec<usize>,
    pub(crate) p: usize,
    /// Fixed base port index (`0..n`) for each floating group `g`.
    group_base: Vec<usize>,
    /// Floating group id of port `idx`, if it touches one common-mode unknown.
    group_of: Vec<Option<usize>>,
    /// Coefficient of port `idx` on its group's common-mode unknown (`1.0` if ungrouped).
    scale: Vec<f64>,
}

/// Finds the single common-mode unknown `(row, coeff)` touched by column `col`
/// of `b`, or `None` if grounded or touching multiple common-mode unknowns.
fn single_common(b: &SparseColumns, col: usize, common: &[usize]) -> Option<(usize, f64)> {
    if common.is_empty() {
        return None;
    }
    let (rows, vals) = b.column(col);
    let mut found: Option<(usize, f64)> = None;
    for (&r, &v) in rows.iter().zip(vals) {
        if common.binary_search(&r).is_ok() && v.norm() != 0.0 {
            if found.is_some() || v.im != 0.0 || !v.re.is_finite() {
                return None;
            }
            found = Some((r, v.re));
        }
    }
    found
}

/// Forms `col(k) - alpha * col(base_k)` with `drop_row` cancelled exactly.
fn diff_column(
    b: &SparseColumns,
    (k, base_k): (usize, usize),
    alpha: f64,
    drop_row: usize,
) -> Vec<(usize, Complex64)> {
    let mut acc: HashMap<usize, Complex64> = HashMap::new();
    let (r1, v1) = b.column(k);
    for (&r, &v) in r1.iter().zip(v1) {
        if r != drop_row {
            *acc.entry(r).or_default() += v;
        }
    }
    let (r2, v2) = b.column(base_k);
    for (&r, &v) in r2.iter().zip(v2) {
        if r != drop_row {
            *acc.entry(r).or_default() -= v * alpha;
        }
    }
    let mut entries: Vec<(usize, Complex64)> = acc
        .into_iter()
        .filter(|(_, v)| v.re != 0.0 || v.im != 0.0)
        .collect();
    entries.sort_unstable_by_key(|&(r, _)| r);
    entries
}

/// Raw column `k` of `b` as `(row, value)` pairs.
fn raw_column(b: &SparseColumns, k: usize) -> Vec<(usize, Complex64)> {
    let (rows, vals) = b.column(k);
    rows.iter().copied().zip(vals.iter().copied()).collect()
}

impl DiffBasis {
    /// Builds the differential port basis for `(open ++ stamped)` given the
    /// sorted list of floating common-mode matrix unknowns `common`.
    pub(crate) fn new(
        b: &SparseColumns,
        open: &[usize],
        stamped: &[usize],
        common: &[usize],
    ) -> Result<Self, SparseError> {
        let p = open.len();
        let all: Vec<usize> = open.iter().chain(stamped).copied().collect();
        let n = all.len();
        let mut group_id: HashMap<usize, usize> = HashMap::new();
        let mut group_u: Vec<usize> = Vec::new();
        let mut group_members: Vec<Vec<usize>> = Vec::new();
        let mut group_of = vec![None; n];
        let mut scale = vec![1.0f64; n];
        for (idx, &k) in all.iter().enumerate() {
            if let Some((u, s)) = single_common(b, k, common) {
                let g = *group_id.entry(u).or_insert_with(|| {
                    let id = group_u.len();
                    group_u.push(u);
                    group_members.push(Vec::new());
                    id
                });
                group_of[idx] = Some(g);
                scale[idx] = s;
                group_members[g].push(idx);
            }
        }
        let group_base: Vec<usize> = group_members
            .iter()
            .map(|m| m.iter().copied().find(|&i| i >= p).unwrap_or(m[0]))
            .collect();
        let cols: Vec<Vec<(usize, Complex64)>> = (0..n)
            .map(|idx| match group_of[idx] {
                Some(g) if group_base[g] != idx => {
                    let r = group_base[g];
                    diff_column(b, (all[idx], all[r]), scale[idx] / scale[r], group_u[g])
                }
                _ => raw_column(b, all[idx]),
            })
            .collect();
        let b_diff = SparseColumns::new(b.n(), &cols)?;
        Ok(Self {
            b_diff,
            stamped: stamped.to_vec(),
            p,
            group_base,
            group_of,
            scale,
        })
    }

    fn n(&self) -> usize {
        self.p + self.stamped.len()
    }

    /// Original port `idx` expressed in the `B_diff` basis.
    fn orig_expr(&self, idx: usize) -> Terms2 {
        match self.group_of[idx] {
            Some(g) if self.group_base[g] != idx => {
                let r = self.group_base[g];
                Terms2::two(idx, 1.0, r, self.scale[idx] / self.scale[r])
            }
            _ => Terms2::one(idx, 1.0),
        }
    }

    /// Extracts the `p × p` bare open-port matrix from `z_tilde = B̃ᵀ A_bare⁻¹ B̃`.
    pub(crate) fn bare_open(
        &self,
        z_tilde: &[Complex64],
        direct_err: f64,
        series_open: &[Complex64],
    ) -> Option<Vec<Complex64>> {
        if !direct_err.is_finite() || direct_err > ERR_TOL {
            return None;
        }
        let (p, n) = (self.p, self.n());
        let exprs: Vec<Terms2> = (0..p).map(|i| self.orig_expr(i)).collect();
        let mut out = vec![Complex64::default(); p * p];
        for i in 0..p {
            for j in i..p {
                let mut v = bilinear(z_tilde, n, exprs[i], exprs[j]);
                if i == j {
                    v += series_open[i];
                }
                if !v.is_finite() {
                    return None;
                }
                out[i * p + j] = v;
                out[j * p + i] = v;
            }
        }
        Some(out)
    }

    /// Selects the lowest-impedance active stamped port `(port_idx, active_pos)`
    /// per floating group `g`.
    fn choose_active_bases(&self, active: &[(usize, Complex64)]) -> Vec<Option<(usize, usize)>> {
        let mut best: Vec<Option<(usize, usize, f64)>> = vec![None; self.group_base.len()];
        for (a, &(ma, zt)) in active.iter().enumerate() {
            let idx = self.p + ma;
            let Some(g) = self.group_of[idx] else {
                continue;
            };
            let mag = zt.norm();
            if mag.is_finite() && best[g].is_none_or(|(_, _, cur)| mag < cur) {
                best[g] = Some((idx, a, mag));
            }
        }
        best.into_iter()
            .map(|b| b.map(|(idx, a, _)| (idx, a)))
            .collect()
    }

    /// Expresses port `idx` (with `active_pos = Some(a)` if active stamped) in
    /// the rebased `B'` coordinates as `(expr_in_tilde, col_of_P_on_S)`.
    fn rebased_port(
        &self,
        idx: usize,
        active_pos: Option<usize>,
        active_bases: &[Option<(usize, usize)>],
    ) -> (Terms2, Terms2) {
        let own_p = active_pos.map_or_else(Terms2::empty, |a| Terms2::one(a, 1.0));
        let Some(g) = self.group_of[idx] else {
            return (Terms2::one(idx, 1.0), own_p);
        };
        let Some((b_idx, b_act)) = active_bases[g] else {
            return (self.orig_expr(idx), own_p);
        };
        let r = self.group_base[g];
        let s_b = self.scale[b_idx];
        if idx == b_idx {
            let expr = if b_idx == r {
                Terms2::one(r, 1.0)
            } else {
                Terms2::two(b_idx, 1.0, r, s_b / self.scale[r])
            };
            return (expr, own_p);
        }
        let beta = self.scale[idx] / s_b;
        let expr = if idx == r {
            Terms2::one(b_idx, -beta)
        } else if b_idx == r {
            Terms2::one(idx, 1.0)
        } else {
            Terms2::two(idx, 1.0, b_idx, -beta)
        };
        let ps = match active_pos {
            Some(a) => Terms2::two(a, 1.0, b_act, -beta),
            None => Terms2::one(b_act, -beta),
        };
        (expr, ps)
    }

    /// Attaches active stamped parts `active = [(ma, z_part + series)]` onto
    /// `z_tilde = B̃ᵀ A_bare⁻¹ B̃`, returning the `p × p` loaded open-port
    /// matrix or `None` if accuracy guards require a direct refactor.
    pub(crate) fn bare_attach(
        &self,
        z_tilde: &[Complex64],
        direct_err: f64,
        active: &[(usize, Complex64)],
        series_open: &[Complex64],
    ) -> Option<Vec<Complex64>> {
        if !direct_err.is_finite() {
            return None;
        }
        if active.is_empty() {
            return self.bare_open(z_tilde, direct_err, series_open);
        }
        if active.iter().any(|&(_, z)| !z.is_finite()) {
            return None;
        }
        let active_bases = self.choose_active_bases(active);
        let open_ports: Vec<(Terms2, Terms2)> = (0..self.p)
            .map(|i| self.rebased_port(i, None, &active_bases))
            .collect();
        let active_ports: Vec<(Terms2, Terms2)> = active
            .iter()
            .enumerate()
            .map(|(a, &(ma, _))| self.rebased_port(self.p + ma, Some(a), &active_bases))
            .collect();
        let zt: Vec<Complex64> = active.iter().map(|&(_, z)| z).collect();
        let (k_oo, k_so, h) = assemble_blocks(z_tilde, self.n(), &open_ports, &active_ports, &zt);
        let (x, rel_res, step_err) = solve_equilibrated(&h, &k_so)?;
        let z_out = schur_output(&k_oo, &k_so, &x, series_open)?;
        let amp = diff_perturbation_amp(z_tilde, self.n(), &open_ports, &active_ports, &x, &z_out)?;
        let base_err = direct_err.max(1e-14);
        let bound = (base_err + rel_res + step_err * step_err) * amp;
        (bound <= ERR_TOL).then_some(z_out)
    }
}

/// Evaluates `aᵀ Z̃ b` for up to 2-term combinations `a`, `b`.
#[inline]
fn bilinear(z_tilde: &[Complex64], n: usize, a: Terms2, b: Terms2) -> Complex64 {
    let mut sum = Complex64::default();
    for &(ia, ca) in a.slice() {
        let row = ia * n;
        for &(ib, cb) in b.slice() {
            sum += z_tilde[row + ib] * (ca * cb);
        }
    }
    sum
}

/// Evaluates `(Pᵀ diag(zt) P)_{u,v}` from the sparse `S`-columns `pa`, `pb`.
#[inline]
fn part_bilinear(pa: Terms2, pb: Terms2, zt: &[Complex64]) -> Complex64 {
    let mut sum = Complex64::default();
    for &(ia, wa) in pa.slice() {
        for &(ib, wb) in pb.slice() {
            if ia == ib {
                sum += zt[ia] * (wa * wb);
            }
        }
    }
    sum
}

/// Assembles `(K'_OO, K'_SO, H' = K'_SS)` in the rebased coordinates.
fn assemble_blocks(
    z_tilde: &[Complex64],
    n: usize,
    open_ports: &[(Terms2, Terms2)],
    active_ports: &[(Terms2, Terms2)],
    zt: &[Complex64],
) -> (Mat<Complex64>, Mat<Complex64>, Mat<Complex64>) {
    let (p, q) = (open_ports.len(), active_ports.len());
    let mut k_oo = Mat::<Complex64>::zeros(p, p);
    for i in 0..p {
        for j in i..p {
            let v = bilinear(z_tilde, n, open_ports[i].0, open_ports[j].0)
                + part_bilinear(open_ports[i].1, open_ports[j].1, zt);
            k_oo[(i, j)] = v;
            k_oo[(j, i)] = v;
        }
    }
    let mut k_so = Mat::<Complex64>::zeros(q, p);
    for a in 0..q {
        for j in 0..p {
            k_so[(a, j)] = bilinear(z_tilde, n, active_ports[a].0, open_ports[j].0)
                + part_bilinear(active_ports[a].1, open_ports[j].1, zt);
        }
    }
    let mut h = Mat::<Complex64>::zeros(q, q);
    for a in 0..q {
        for b in a..q {
            let v = bilinear(z_tilde, n, active_ports[a].0, active_ports[b].0)
                + part_bilinear(active_ports[a].1, active_ports[b].1, zt);
            h[(a, b)] = v;
            h[(b, a)] = v;
        }
    }
    (k_oo, k_so, h)
}

/// Residual `R = rhs - H * X` and `(rel_res, x_max)`, rejecting non-finite `X`.
fn residual_matrix(
    h: &Mat<Complex64>,
    x: &Mat<Complex64>,
    rhs: &Mat<Complex64>,
    (h_max, rhs_max): (f64, f64),
) -> Option<(Mat<Complex64>, f64, f64)> {
    let (q, p) = (x.nrows(), x.ncols());
    let mut r = Mat::<Complex64>::zeros(q, p);
    let (mut x_max, mut res_max) = (0.0f64, 0.0f64);
    for a in 0..q {
        for j in 0..p {
            let xv = x[(a, j)];
            if !xv.is_finite() {
                return None;
            }
            x_max = x_max.max(xv.norm());
            let hx: Complex64 = (0..q).map(|b| h[(a, b)] * x[(b, j)]).sum();
            let rv = rhs[(a, j)] - hx;
            r[(a, j)] = rv;
            res_max = res_max.max(rv.norm());
        }
    }
    Some((
        r,
        res_max / (h_max * x_max + rhs_max).max(f64::MIN_POSITIVE),
        x_max,
    ))
}

/// Builds symmetric diagonal equilibration `(d, D H D, D K_SO, h_max, rhs_max)`.
fn equilibrate_system(
    h: &Mat<Complex64>,
    k_so: &Mat<Complex64>,
) -> (Vec<f64>, Mat<Complex64>, Mat<Complex64>, f64, f64) {
    let (q, p) = (k_so.nrows(), k_so.ncols());
    let d: Vec<f64> = (0..q)
        .map(|a| {
            let m = h[(a, a)].norm();
            if m > 0.0 && m.is_finite() {
                1.0 / m.sqrt()
            } else {
                1.0
            }
        })
        .collect();
    let mut h_hat = Mat::<Complex64>::zeros(q, q);
    let mut h_max = 0.0f64;
    for a in 0..q {
        for b in 0..q {
            let v = h[(a, b)] * (d[a] * d[b]);
            h_hat[(a, b)] = v;
            h_max = h_max.max(v.norm());
        }
    }
    let mut rhs_hat = Mat::<Complex64>::zeros(q, p);
    let mut rhs_max = 0.0f64;
    for a in 0..q {
        for j in 0..p {
            let v = k_so[(a, j)] * d[a];
            rhs_hat[(a, j)] = v;
            rhs_max = rhs_max.max(v.norm());
        }
    }
    (d, h_hat, rhs_hat, h_max, rhs_max)
}

/// Adds `dx` into `x_hat`, returning `max |dx|` or `None` on non-finite entry.
fn apply_correction(x_hat: &mut Mat<Complex64>, dx: &Mat<Complex64>) -> Option<f64> {
    let mut dx_max = 0.0f64;
    for a in 0..x_hat.nrows() {
        for j in 0..x_hat.ncols() {
            let dv = dx[(a, j)];
            if !dv.is_finite() {
                return None;
            }
            dx_max = dx_max.max(dv.norm());
            x_hat[(a, j)] += dv;
        }
    }
    Some(dx_max)
}

/// Unscales `x = diag(d) * x_hat`, rejecting non-finite entries.
fn unscale_solution(x_hat: &Mat<Complex64>, d: &[f64]) -> Option<Mat<Complex64>> {
    let (q, p) = (x_hat.nrows(), x_hat.ncols());
    let mut x = Mat::<Complex64>::zeros(q, p);
    for a in 0..q {
        for j in 0..p {
            let xv = x_hat[(a, j)] * d[a];
            if !xv.is_finite() {
                return None;
            }
            x[(a, j)] = xv;
        }
    }
    Some(x)
}

/// Solves `H X = K_SO` using symmetric diagonal equilibration `D H D` and one
/// iterative refinement step, returning `(X, rel_res, step_err)`.
fn solve_equilibrated(
    h: &Mat<Complex64>,
    k_so: &Mat<Complex64>,
) -> Option<(Mat<Complex64>, f64, f64)> {
    let (d, h_hat, rhs_hat, h_max, rhs_max) = equilibrate_system(h, k_so);
    let lu = h_hat.partial_piv_lu();
    let mut x_hat = lu.solve(&rhs_hat);
    let (r, _, x_max) = residual_matrix(&h_hat, &x_hat, &rhs_hat, (h_max, rhs_max))?;
    let dx = lu.solve(&r);
    let dx_max = apply_correction(&mut x_hat, &dx)?;
    let (_, rel_res, _) = residual_matrix(&h_hat, &x_hat, &rhs_hat, (h_max, rhs_max))?;
    let step_err = dx_max / x_max.max(f64::MIN_POSITIVE);
    if step_err > 1e-6 {
        return None;
    }
    let x = unscale_solution(&x_hat, &d)?;
    Some((x, rel_res, step_err))
}

/// Symmetrised Schur complement `K'_OO − K'_OS X + diag(series_open)`.
fn schur_output(
    k_oo: &Mat<Complex64>,
    k_so: &Mat<Complex64>,
    x: &Mat<Complex64>,
    series_open: &[Complex64],
) -> Option<Vec<Complex64>> {
    let (q, p) = (k_so.nrows(), k_so.ncols());
    let mut z_out = vec![Complex64::default(); p * p];
    for i in 0..p {
        for j in i..p {
            let mut s_ij = Complex64::default();
            let mut s_ji = Complex64::default();
            for a in 0..q {
                s_ij += k_so[(a, i)] * x[(a, j)];
                s_ji += k_so[(a, j)] * x[(a, i)];
            }
            let mut v = k_oo[(i, j)] - (s_ij + s_ji) * 0.5;
            if i == j {
                v += series_open[i];
            }
            if !v.is_finite() {
                return None;
            }
            z_out[i * p + j] = v;
            z_out[j * p + i] = v;
        }
    }
    Some(z_out)
}

/// Exact first-order perturbation amplification bound from `Z̃` through
/// rebasing and Schur complement onto `z_out`:
/// `dZ_out = Uᵀ (dZ̃) U` where `U = O - A X`, so combining coefficients on each
/// `Z̃` index before taking magnitudes preserves exact Kirchhoff cancellation
/// on shared rebased anchor ports.
fn diff_perturbation_amp(
    z_tilde: &[Complex64],
    n: usize,
    open_ports: &[(Terms2, Terms2)],
    active_ports: &[(Terms2, Terms2)],
    x: &Mat<Complex64>,
    z_out: &[Complex64],
) -> Option<f64> {
    let s: Vec<f64> = (0..n).map(|k| z_tilde[k * n + k].norm().sqrt()).collect();
    let p = open_ports.len();
    let mut u = vec![Complex64::default(); n];
    let mut t = Vec::with_capacity(p);
    for (i, &(open_expr, _)) in open_ports.iter().enumerate() {
        u.fill(Complex64::default());
        for &(k, c) in open_expr.slice() {
            u[k] += Complex64::new(c, 0.0);
        }
        for (a, &(act_expr, _)) in active_ports.iter().enumerate() {
            let xai = x[(a, i)];
            for &(k, c) in act_expr.slice() {
                u[k] -= xai * c;
            }
        }
        let ti: f64 = u.iter().zip(&s).map(|(uk, &sk)| uk.norm() * sk).sum();
        t.push(ti);
    }
    let mut worst = 0.0f64;
    for i in 0..p {
        let di = z_out[i * p + i].norm();
        for j in i..p {
            let scale = (di * z_out[j * p + j].norm()).sqrt();
            let num = t[i] * t[j];
            if scale == 0.0 {
                if num > 0.0 {
                    return None;
                }
            } else {
                worst = worst.max(num / scale);
            }
        }
    }
    Some(worst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::DenseSolveCore;

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    /// Floating rail nodal matrix in `Offsets::with_commons` basis:
    /// unknown 0 = common-mode voltage (shunt `y_cm`),
    /// unknowns 1..=3 = differential nodes joined by milliohm copper.
    fn floating_nodal_y(y_cm: Complex64) -> Mat<Complex64> {
        let mut y = Mat::<Complex64>::zeros(4, 4);
        y[(0, 0)] = y_cm;
        // Copper network among differential offsets (node 0 of rail has offset 0,
        // nodes 1,2,3 have unknowns 1,2,3)
        let g = [c(800.0, -50.0), c(600.0, -40.0), c(500.0, -30.0)];
        let g_cross = c(300.0, -20.0);
        for k in 0..3 {
            y[(k + 1, k + 1)] += g[k];
        }
        y[(1, 1)] += g_cross;
        y[(2, 2)] += g_cross;
        y[(1, 2)] -= g_cross;
        y[(2, 1)] -= g_cross;
        // Small coupling from offsets to common-mode capacitance
        for k in 1..4 {
            let yc = y_cm * 0.25;
            y[(0, k)] += yc;
            y[(k, 0)] += yc;
            y[(k, k)] += yc;
        }
        y
    }

    /// Reference loaded impedance by stamping parts directly into nodal `Y`.
    fn direct_nodal_solve(
        y_bare: &Mat<Complex64>,
        b: &SparseColumns,
        open: &[usize],
        stamped: &[usize],
        active: &[(usize, Complex64)],
        series_open: &[Complex64],
    ) -> Vec<Complex64> {
        let n = y_bare.nrows();
        let mut y = y_bare.clone();
        for &(ma, zt) in active {
            let (rows, vals) = b.column(stamped[ma]);
            let yp = c(1.0, 0.0) / zt;
            for (&ri, &vi) in rows.iter().zip(vals) {
                for (&rj, &vj) in rows.iter().zip(vals) {
                    y[(ri, rj)] += vi * vj * yp;
                }
            }
        }
        let inv = y.partial_piv_lu().inverse();
        let p = open.len();
        let mut out = vec![Complex64::default(); p * p];
        for i in 0..p {
            let (ri, vi) = b.column(open[i]);
            for j in 0..p {
                let (rj, vj) = b.column(open[j]);
                let mut sum = Complex64::default();
                for (&a, &va) in ri.iter().zip(vi) {
                    for (&b_idx, &vb) in rj.iter().zip(vj) {
                        sum += va * inv[(a, b_idx)] * vb;
                    }
                }
                if i == j {
                    sum += series_open[i];
                }
                out[i * p + j] = sum;
            }
        }
        let _ = n;
        out
    }

    fn dense_port_matrix(y_bare: &Mat<Complex64>, b: &SparseColumns) -> Vec<Complex64> {
        let inv = y_bare.partial_piv_lu().inverse();
        let m = b.ncols();
        let mut out = vec![Complex64::default(); m * m];
        for i in 0..m {
            let (ri, vi) = b.column(i);
            for j in 0..m {
                let (rj, vj) = b.column(j);
                let mut sum = Complex64::default();
                for (&a, &va) in ri.iter().zip(vi) {
                    for (&b_idx, &vb) in rj.iter().zip(vj) {
                        sum += va * inv[(a, b_idx)] * vb;
                    }
                }
                out[i * m + j] = sum;
            }
        }
        out
    }

    #[test]
    fn bare_first_diff_basis_keeps_milliohms_on_floating_100meg_rail() {
        // 100 MΩ common-mode impedance at low frequency (y_cm = 1e-8 j S)
        // with milliohm copper and a 2 mΩ regulator + 10 mΩ capacitor.
        let y_bare = floating_nodal_y(c(1e-10, 1e-8));
        // 4 ports on the floating rail: port 0 at rail root, ports 1..3 at offsets 1..3
        // Include non-unit weights (-1.0, 2.0) to verify general scaling.
        let cols = vec![
            vec![(0, c(1.0, 0.0))],
            vec![(0, c(-1.0, 0.0)), (1, c(-1.0, 0.0))],
            vec![(0, c(1.0, 0.0)), (2, c(1.0, 0.0))],
            vec![(0, c(2.0, 0.0)), (3, c(2.0, 0.0))],
        ];
        let b = SparseColumns::new(4, &cols).unwrap();
        let open = [0usize, 1];
        let stamped = [2usize, 3];
        let series_open = [c(1e-4, 2e-4), c(1.5e-4, 1e-4)];
        let diff = DiffBasis::new(&b, &open, &stamped, &[0]).unwrap();
        let z_tilde = dense_port_matrix(&y_bare, &diff.b_diff);

        // 1. Bare extraction
        let got_bare = diff
            .bare_attach(&z_tilde, 1e-15, &[], &series_open)
            .expect("bare extraction");
        let want_bare = direct_nodal_solve(&y_bare, &b, &open, &stamped, &[], &series_open);
        for (g, w) in got_bare.iter().zip(&want_bare) {
            assert!((g - w).norm() < 1e-12 * w.norm(), "{g} vs {w}");
        }

        // 2. Loaded with regulator on stamped[1] (NOT fixed base stamped[0]) and cap on stamped[0]
        // Tests dynamic rebasing from r = stamped[0] to b = stamped[1] with non-unit weight 2.0!
        let active_cases = [
            vec![(0usize, c(0.05, -10.0)), (1usize, c(2e-3, 1e-5))],
            vec![(0usize, c(2e-3, 1e-5)), (1usize, c(0.05, -10.0))],
            vec![(1usize, c(3e-3, 5e-5))],
        ];
        for active in active_cases {
            let got = diff
                .bare_attach(&z_tilde, 1e-15, &active, &series_open)
                .expect("loaded bare-first attach must succeed");
            let want = direct_nodal_solve(&y_bare, &b, &open, &stamped, &active, &series_open);
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).norm() < 1e-11 * w.norm().max(1e-6),
                    "mismatch: got={g}, want={w}"
                );
            }
        }
    }

    #[test]
    fn rejects_non_finite_and_excessive_error() {
        let y_bare = floating_nodal_y(c(1e-3, 1e-2));
        let cols = vec![
            vec![(0, c(1.0, 0.0))],
            vec![(0, c(1.0, 0.0)), (1, c(1.0, 0.0))],
        ];
        let b = SparseColumns::new(4, &cols).unwrap();
        let diff = DiffBasis::new(&b, &[0], &[1], &[0]).unwrap();
        let z_tilde = dense_port_matrix(&y_bare, &diff.b_diff);
        assert!(
            diff.bare_attach(&z_tilde, 1e-3, &[(0, c(0.1, 0.0))], &[c(0.0, 0.0)])
                .is_none()
        );
        assert!(
            diff.bare_attach(&z_tilde, 1e-15, &[(0, c(f64::NAN, 0.0))], &[c(0.0, 0.0)])
                .is_none()
        );
    }
}
