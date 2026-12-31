//! Main-first Woodbury / Schur-complement evaluation of variant part sets from
//! one `main` port matrix solve (`(open ++ stamped) × (open ++ stamped)`),
//! plus sweep-level solve plans.

use faer::Mat;
use faer::linalg::solvers::Solve;
use sim_numerics::Complex64;
use sim_numerics::sparse::SparseColumns;

/// Max stamped parts eligible for the main-first Woodbury Schur complement.
pub(crate) const MAX_PARTS: usize = 128;
/// Max allowable perturbation amplification `t_i · t_j / sqrt(|Z_var,ii||Z_var,jj|)`.
const MAX_AMP: f64 = 100.0;
/// Relative error estimate cap for bare variants (matches `refine::DIRECT_TOL`).
pub(crate) const BARE_ERR_TOL: f64 = 1e-6;
/// Relative error estimate cap for loaded variants (matches `parts` strict check).
pub(crate) const LOADED_ERR_TOL: f64 = 1e-12;

/// Per-group solve plan shared across all frequencies of one `Circuit`.
pub(crate) struct SolvePlan {
    pub(crate) cols: Vec<SparseColumns>,
    /// Combined `(open ++ stamped)` columns when main-first Woodbury is active.
    pub(crate) woodbury: Option<(SparseColumns, Vec<usize>)>,
}

/// Computes `ΔZ = (Y_var - Y_main)^{-1}` per changed stamped port.
pub(crate) fn delta_impedances(
    main_z: &[Option<Complex64>],
    var_z: &[Option<Complex64>],
) -> Vec<(usize, Complex64)> {
    let mut delta = Vec::new();
    for (idx, (&zm, &zv)) in main_z.iter().zip(var_z).enumerate() {
        let d = match (zm, zv) {
            (Some(a), Some(b)) if a != b => {
                let dy = (1.0 / b) - (1.0 / a);
                if dy.norm() == 0.0 {
                    continue;
                }
                1.0 / dy
            }
            (Some(a), None) => -a,
            (None, Some(b)) => b,
            _ => continue,
        };
        delta.push((idx, d));
    }
    delta
}

/// Extracts the leading `p × p` open-port block from an `n × n` matrix and
/// adds `series_open` to the diagonal.
pub(crate) fn extract_open_block(
    z_all: &[Complex64],
    n: usize,
    series_open: &[Complex64],
) -> Vec<Complex64> {
    let p = series_open.len();
    let mut z = vec![Complex64::default(); p * p];
    for i in 0..p {
        z[i * p..(i + 1) * p].copy_from_slice(&z_all[i * n..i * n + p]);
        z[i * p + i] += series_open[i];
    }
    z
}

/// Builds `(H, Z_SO, h_max, rhs_max)` where `H = Z_SS + diag(d)`.
fn build_system(
    z_all: &[Complex64],
    (p, n): (usize, usize),
    active: &[(usize, Complex64)],
) -> (Mat<Complex64>, Mat<Complex64>, f64, f64) {
    let q = active.len();
    let mut h = Mat::<Complex64>::zeros(q, q);
    let mut h_max = 0.0f64;
    for (a, &(ma, da)) in active.iter().enumerate() {
        let row = (p + ma) * n;
        for (b, &(mb, _)) in active.iter().enumerate() {
            let v = z_all[row + p + mb] + if a == b { da } else { Complex64::default() };
            h[(a, b)] = v;
            h_max = h_max.max(v.norm());
        }
    }
    let mut z_so = Mat::<Complex64>::zeros(q, p);
    let mut rhs_max = 0.0f64;
    for (a, &(ma, _)) in active.iter().enumerate() {
        let row = (p + ma) * n;
        for j in 0..p {
            let v = z_all[row + j];
            z_so[(a, j)] = v;
            rhs_max = rhs_max.max(v.norm());
        }
    }
    (h, z_so, h_max, rhs_max)
}

/// Computes residual `R = Z_SO - H * X` and checks finiteness of `X`,
/// returning `(R, rel_res, x_max)`.
fn residual_matrix(
    h: &Mat<Complex64>,
    x: &Mat<Complex64>,
    z_so: &Mat<Complex64>,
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
            let rv = z_so[(a, j)] - hx;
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

/// First-order perturbation amplification bound `max_{i,j} (t_i · t_j) / scale_{ij}`
/// where `t_i = sqrt(|Z_ii|) + sum_a sqrt(|Z_{p+ma,p+ma}|) |X_{ai}|`.
/// Simultaneously bounds both output cancellation and Schur-complement
/// near-singularity (`dZ_var = dZ_OO - dZ_OS X - X^T dZ_SO + X^T dZ_SS X`),
/// while remaining invariant to arbitrary component impedance scaling.
fn perturbation_amp(
    z_all: &[Complex64],
    z_out: &[Complex64],
    (p, n): (usize, usize),
    delta: &[(usize, Complex64)],
    x: &Mat<Complex64>,
) -> Option<f64> {
    let s_s: Vec<f64> = delta
        .iter()
        .map(|&(ma, _)| z_all[(p + ma) * n + (p + ma)].norm().sqrt())
        .collect();
    let t: Vec<f64> = (0..p)
        .map(|i| {
            let si = z_all[i * n + i].norm().sqrt();
            let sx: f64 = s_s
                .iter()
                .enumerate()
                .map(|(a, &sa)| sa * x[(a, i)].norm())
                .sum();
            si + sx
        })
        .collect();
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

/// Computes `Z_var = Z_OO - Z_OS (Z_SS + diag(d))^{-1} Z_SO + diag(series_open)`
/// from a base `(p + m) × (p + m)` matrix `z_all` (with measured direct
/// error `direct_err`), returning `None` if Schur-complement perturbation
/// amplification or solve correction exceeds `err_tol`.
pub(crate) fn update(
    z_all: &[Complex64],
    (direct_err, err_tol): (f64, f64),
    (p, m): (usize, usize),
    delta: &[(usize, Complex64)],
    series_open: &[Complex64],
) -> Option<Vec<Complex64>> {
    let n = p + m;
    let (h, z_so, h_max, rhs_max) = build_system(z_all, (p, n), delta);
    let lu = h.partial_piv_lu();
    let mut x = lu.solve(&z_so);
    let (r, _, x_max) = residual_matrix(&h, &x, &z_so, (h_max, rhs_max))?;
    let dx = lu.solve(&r);
    let mut dx_max = 0.0f64;
    for a in 0..delta.len() {
        for j in 0..p {
            let d = dx[(a, j)];
            if !d.is_finite() {
                return None;
            }
            dx_max = dx_max.max(d.norm());
            x[(a, j)] += d;
        }
    }
    let (_, rel_res, _) = residual_matrix(&h, &x, &z_so, (h_max, rhs_max))?;
    let step_err = dx_max / x_max.max(f64::MIN_POSITIVE);
    if step_err > 1e-6 {
        return None;
    }
    let z_out = assemble_schur(z_all, (p, n), delta, &x, series_open)?;
    let amp = perturbation_amp(z_all, &z_out, (p, n), delta, &x)?;
    let base_err = (direct_err * 2.0).max(1e-14);
    let bound = (base_err + rel_res + step_err * step_err) * amp;
    let max_own = (0..p)
        .map(|i| z_out[i * p + i].norm())
        .fold(0.0f64, f64::max);
    let ohm_ok = bound * max_own <= crate::refine::DIRECT_OHM;
    (amp <= MAX_AMP && bound <= err_tol && ohm_ok).then_some(z_out)
}

/// Assembles symmetrised `Z_OO - Z_OS X + diag(series_open)`.
fn assemble_schur(
    z_all: &[Complex64],
    (p, n): (usize, usize),
    active: &[(usize, Complex64)],
    x: &Mat<Complex64>,
    series_open: &[Complex64],
) -> Option<Vec<Complex64>> {
    let mut z_out = vec![Complex64::default(); p * p];
    for i in 0..p {
        for j in i..p {
            let mut s_ij = Complex64::default();
            let mut s_ji = Complex64::default();
            for (a, &(ma, _)) in active.iter().enumerate() {
                s_ij += z_all[i * n + p + ma] * x[(a, j)];
                s_ji += z_all[j * n + p + ma] * x[(a, i)];
            }
            let mut v = z_all[i * n + j] - (s_ij + s_ji) * 0.5;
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

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::DenseSolveCore;

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    /// Reference port impedance `(Y + diag(y_parts))^{-1}[0..p, 0..p] + diag(series_open)`.
    fn dense_z(
        y_base: &Mat<Complex64>,
        p: usize,
        part_z: &[Option<Complex64>],
        series_open: &[Complex64],
    ) -> Vec<Complex64> {
        let mut y = y_base.clone();
        for (a, &zp) in part_z.iter().enumerate() {
            if let Some(z) = zp {
                y[(p + a, p + a)] += c(1.0, 0.0) / z;
            }
        }
        let z_full = y.partial_piv_lu().inverse();
        let mut out = vec![Complex64::default(); p * p];
        for i in 0..p {
            for j in 0..p {
                out[i * p + j] = z_full[(i, j)] + if i == j { series_open[i] } else { c(0.0, 0.0) };
            }
        }
        out
    }

    fn symmetric_y() -> Mat<Complex64> {
        let mut y = Mat::<Complex64>::zeros(4, 4);
        let vals = [
            (0, 0, c(1.2, 0.5)),
            (1, 1, c(1.5, 0.4)),
            (2, 2, c(2.0, 0.6)),
            (3, 3, c(1.8, 0.3)),
            (0, 1, c(-0.2, -0.05)),
            (0, 2, c(-0.5, -0.1)),
            (0, 3, c(-0.3, -0.08)),
            (1, 2, c(-0.4, -0.07)),
            (1, 3, c(-0.45, -0.09)),
            (2, 3, c(-0.35, -0.06)),
        ];
        for (i, j, v) in vals {
            y[(i, j)] = v;
            y[(j, i)] = v;
        }
        y
    }

    fn flat_mat(m: &Mat<Complex64>) -> Vec<Complex64> {
        let n = m.nrows();
        (0..n * n).map(|k| m[(k / n, k % n)]).collect()
    }

    #[test]
    fn matches_dense_inverse_for_changed_opened_added_and_unchanged_parts() {
        let y_base = symmetric_y();
        let series_open = [c(0.02, 0.01), c(0.03, -0.005)];
        let main_z = [Some(c(0.4, -0.2)), None];
        let mut y_main = y_base.clone();
        if let Some(z0) = main_z[0] {
            y_main[(2, 2)] += c(1.0, 0.0) / z0;
        }
        let z_all = flat_mat(&y_main.partial_piv_lu().inverse());
        let cases = [
            [Some(c(0.4, -0.2)), None],              // unchanged
            [Some(c(0.9, 0.15)), None],              // changed
            [None, None],                            // opened (bare)
            [Some(c(0.4, -0.2)), Some(c(0.6, 0.1))], // added
            [None, Some(c(0.5, -0.3))],              // opened + added
        ];
        for var_z in cases {
            let delta = delta_impedances(&main_z, &var_z);
            let got = if delta.is_empty() {
                extract_open_block(&z_all, 4, &series_open)
            } else {
                update(
                    &z_all,
                    (1e-15, LOADED_ERR_TOL),
                    (2, 2),
                    &delta,
                    &series_open,
                )
                .expect("well-conditioned update must succeed")
            };
            let want = dense_z(&y_base, 2, &var_z, &series_open);
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).norm() < 1e-12 * w.norm().max(1.0), "{g} vs {w}");
            }
        }
    }

    #[test]
    fn rejects_near_singular_and_absolute_ohm_violations() {
        // Removing a huge capacitor from a tiny-capacitance bare rail makes H near-singular.
        let mut y_bare = Mat::<Complex64>::zeros(2, 2);
        let (y_shunt, y_wire) = (c(1e-9, 1e-7), c(10.0, 0.0));
        y_bare[(0, 0)] = y_shunt + y_wire;
        y_bare[(1, 1)] = y_shunt + y_wire;
        y_bare[(0, 1)] = -y_wire;
        y_bare[(1, 0)] = -y_wire;
        let z_cap = c(1e-3, -1.0);
        let mut y_main = y_bare.clone();
        y_main[(1, 1)] += c(1.0, 0.0) / z_cap;
        let z_all = flat_mat(&y_main.partial_piv_lu().inverse());
        let delta = delta_impedances(&[Some(z_cap)], &[None]);
        assert!(
            update(
                &z_all,
                (1e-10, BARE_ERR_TOL),
                (1, 1),
                &delta,
                &[c(0.0, 0.0)]
            )
            .is_none()
        );

        // High-ohm bare port (`|Zii| = 1e4 Ω`) with `direct_err = 1e-8` violates DIRECT_OHM (1e-5 Ω).
        let z_hi = [c(1e4, 0.0), c(1e2, 0.0), c(1e2, 0.0), c(1e4, 0.0)];
        let d_hi = vec![(0, c(-2e4, 0.0))];
        assert!(update(&z_hi, (1e-8, BARE_ERR_TOL), (1, 1), &d_hi, &[c(0.0, 0.0)]).is_none());
        // Zero and non-finite impedances cleanly fall back without panicking.
        let d_nan = vec![(0, c(f64::NAN, 0.0))];
        assert!(update(&z_hi, (1e-15, BARE_ERR_TOL), (1, 1), &d_nan, &[c(0.0, 0.0)]).is_none());
        let d_zero = delta_impedances(&[Some(c(0.0, 0.0))], &[Some(c(1.0, 0.0))]);
        assert!(
            update(
                &z_hi,
                (1e-15, BARE_ERR_TOL),
                (1, 1),
                &d_zero,
                &[c(0.0, 0.0)]
            )
            .is_none()
        );
    }
}
