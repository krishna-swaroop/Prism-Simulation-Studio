//! Small dense solvers used across the engines (part networks, reduced
//! models, fits): complex elimination with partial pivoting, a real 4 × 4,
//! and column-scaled least squares.

use crate::Complex64;
use faer::Mat;
use faer::linalg::solvers::SolveLstsq;

/// Row, from `k` down, of the largest entry of column `k` (the pivot of
/// elimination step `k`) of a row-major `n × n` matrix; `None` when that
/// entry is zero.
#[inline]
fn pivot_row(a: &[Complex64], n: usize, k: usize) -> Option<usize> {
    let p = (k..n).max_by(|&i, &j| a[i * n + k].norm().total_cmp(&a[j * n + k].norm()))?;
    (a[p * n + k].norm() != 0.0).then_some(p)
}

/// Swaps rows `i` and `j` of a row-major matrix of `width` columns.
#[inline]
fn swap_rows(a: &mut [Complex64], width: usize, i: usize, j: usize) {
    for c in 0..width {
        a.swap(i * width + c, j * width + c);
    }
}

/// `x = a⁻¹ b` for a small dense complex matrix (Gaussian elimination with
/// partial pivoting), `a` row-major `n × n`, `b` row-major `n × m`.
pub fn solve(
    mut a: Vec<Complex64>,
    mut b: Vec<Complex64>,
    n: usize,
    m: usize,
) -> Option<Vec<Complex64>> {
    for k in 0..n {
        let p = pivot_row(&a, n, k)?;
        if p != k {
            swap_rows(&mut a, n, k, p);
            swap_rows(&mut b, m, k, p);
        }
        for i in k + 1..n {
            let f = a[i * n + k] / a[k * n + k];
            for j in k..n {
                let v = a[k * n + j];
                a[i * n + j] -= f * v;
            }
            for j in 0..m {
                let v = b[k * m + j];
                b[i * m + j] -= f * v;
            }
        }
    }
    for k in (0..n).rev() {
        for j in 0..m {
            let mut v = b[k * m + j];
            for i in k + 1..n {
                v -= a[k * n + i] * b[i * m + j];
            }
            b[k * m + j] = v / a[k * n + k];
        }
    }
    Some(b)
}

/// Least squares `a x ≈ b` with column scaling; `x` has `a.ncols()` rows.
pub fn lstsq_scaled(mut a: Mat<f64>, b: &Mat<f64>) -> Vec<f64> {
    let n = a.ncols();
    let scale: Vec<f64> = (0..n)
        .map(|j| {
            let s = (0..a.nrows())
                .map(|i| a[(i, j)] * a[(i, j)])
                .sum::<f64>()
                .sqrt();
            if s > 0.0 { s } else { 1.0 }
        })
        .collect();
    for j in 0..n {
        for i in 0..a.nrows() {
            a[(i, j)] /= scale[j];
        }
    }
    let x = a.col_piv_qr().solve_lstsq(b);
    (0..n).map(|j| x[(j, 0)] / scale[j]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lu_solves_a_small_complex_system() {
        let c = |re, im| Complex64::new(re, im);
        let a0 = vec![c(0.0, 1.0), c(2.0, 0.0), c(1.0, 0.0), c(1.0, -1.0)];
        let x0 = vec![c(1.0, 2.0), c(-3.0, 0.5)];
        let b0: Vec<Complex64> = (0..2)
            .map(|i| (0..2).map(|j| a0[i * 2 + j] * x0[j]).sum())
            .collect();
        for (u, v) in solve(a0, b0, 2, 1).unwrap().iter().zip(&x0) {
            assert!((u - v).norm() < 1e-14);
        }
    }
}
