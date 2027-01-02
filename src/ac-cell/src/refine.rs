//! The port matrix `Z = Bᵀ A⁻¹ B`, checked against its own residual.
//!
//! The nodal matrix holds admittances from a few µS (a small cavity's
//! shunt) up to kS (a plane's lateral, a barrel), and a transfer impedance
//! between rails is a few mΩ against hundreds of Ω on the diagonal. On the
//! unknowns the sweep solves for ([`crate::offsets`], [`crate::floating`])
//! the factor gives those well enough, and nothing more is needed. One
//! further solve, of all the ports driven at once, tells whether it did.
//!
//! Where it did not, the solutions are corrected by their residuals and
//! `Z` is taken by the adjoint estimate. For symmetric `A`,
//! `Z = Bᵀx + xᵀr + rᵀA⁻¹r` exactly, `x` the computed solution and
//! `r = B − A x` its residual, summed in double-double (as in
//! mixed-precision refinement, Higham, *Accuracy and Stability of Numerical
//! Algorithms*, 2nd ed., §12.1), so the first two terms leave an error
//! quadratic in the solve's.

use sim_numerics::Complex64;
use sim_numerics::sparse::{Factorization, SparseColumns, SparseError, SymMatrix};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// The port matrix is kept when the check finds an error below this, as a
/// fraction of `sqrt(|Zii| · |Zjj|)`: a transfer impedance a thousandth of
/// the ports' own is then right to 0.1 % (0.01 dB). A board's errors are
/// below 1e-10 up to 20 MHz and rise to a few 1e-7 at 1 GHz, where its
/// plates are a billion times stiffer than the thinnest gaps between them.
const DIRECT_TOL: f64 = 1e-6;

/// And below this in ohms, at the largest `|Zii|`: fitting parts takes
/// milliohms out of a bare board's kilohms.
pub(crate) const DIRECT_OHM: f64 = 1e-5;

/// The adjoint estimate is kept when every entry of its correction `xᵀr` is
/// below this fraction of `sqrt(|Zii| · |Zjj|)`. The term it drops,
/// `rᵀA⁻¹r`, is usually about the square of that fraction; that is not a
/// bound, since near a resonance `A` is indefinite and `xᵀr` can cancel
/// where `rᵀA⁻¹r` does not.
const ADJOINT_TOL: f64 = 1e-5;

/// Most correction solves per frequency.
const MAX_CORRECTIONS: usize = 4;

/// `s + e = a + b` exactly.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// A double-double accumulator of a real sum.
#[derive(Clone, Copy, Default)]
struct Acc {
    hi: f64,
    lo: f64,
}

impl Acc {
    fn add(&mut self, v: f64) {
        let (s, e) = two_sum(self.hi, v);
        self.hi = s;
        self.lo += e;
    }

    /// Adds `a · b` with its rounding error.
    fn add_prod(&mut self, a: f64, b: f64) {
        let p = a * b;
        self.add(p);
        self.lo += a.mul_add(b, -p);
    }

    fn value(self) -> f64 {
        self.hi + self.lo
    }
}

/// The real and imaginary parts of a complex sum.
#[derive(Clone, Copy, Default)]
struct Sum(Acc, Acc);

impl Sum {
    fn subtract_prod(&mut self, a: Complex64, x: Complex64) {
        self.0.add_prod(-a.re, x.re);
        self.0.add_prod(a.im, x.im);
        self.1.add_prod(-a.re, x.im);
        self.1.add_prod(-a.im, x.re);
    }
}

/// `b − A x` for one column, each row's sum in double-double.
pub(crate) fn residual(a: &SymMatrix, x: &[Complex64], b: &[Complex64]) -> Vec<Complex64> {
    let p = a.pattern();
    let (ptr, rows, values) = (p.col_ptr(), p.row_idx(), a.values());
    let mut sums = vec![Sum::default(); a.n()];
    for (sum, b) in sums.iter_mut().zip(b) {
        sum.0.add(b.re);
        sum.1.add(b.im);
    }
    for j in 0..a.n() {
        for slot in ptr[j]..ptr[j + 1] {
            let (i, v) = (rows[slot], values[slot]);
            sums[i].subtract_prod(v, x[j]);
            if i != j {
                sums[j].subtract_prod(v, x[i]);
            }
        }
    }
    let value = |s: &Sum| Complex64::new(s.0.value(), s.1.value());
    sums.iter().map(value).collect()
}

fn dot(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Accumulates `-A x` into 4-column double-double `sums` in one matrix scan.
fn accum_block4(a: &SymMatrix, x: &[Complex64], c0: usize, sums: &mut [[Sum; 4]]) {
    let n = a.n();
    let pat = a.pattern();
    let (ptr, rows, values) = (pat.col_ptr(), pat.row_idx(), a.values());
    let x0 = &x[c0 * n..(c0 + 1) * n];
    let x1 = &x[(c0 + 1) * n..(c0 + 2) * n];
    let x2 = &x[(c0 + 2) * n..(c0 + 3) * n];
    let x3 = &x[(c0 + 3) * n..(c0 + 4) * n];
    for j in 0..n {
        let (xj0, xj1, xj2, xj3) = (x0[j], x1[j], x2[j], x3[j]);
        let mut sj = sums[j];
        for slot in ptr[j]..ptr[j + 1] {
            let (i, v) = (rows[slot], values[slot]);
            if i == j {
                sj[0].subtract_prod(v, xj0);
                sj[1].subtract_prod(v, xj1);
                sj[2].subtract_prod(v, xj2);
                sj[3].subtract_prod(v, xj3);
            } else {
                let si = &mut sums[i];
                si[0].subtract_prod(v, xj0);
                si[1].subtract_prod(v, xj1);
                si[2].subtract_prod(v, xj2);
                si[3].subtract_prod(v, xj3);
                sj[0].subtract_prod(v, x0[i]);
                sj[1].subtract_prod(v, x1[i]);
                sj[2].subtract_prod(v, x2[i]);
                sj[3].subtract_prod(v, x3[i]);
            }
        }
        sums[j] = sj;
    }
}

/// Accumulates `-A x` into `m < 4` trailing columns in one matrix scan.
fn accum_tail(a: &SymMatrix, x: &[Complex64], (c0, m): (usize, usize), sums: &mut [[Sum; 4]]) {
    let n = a.n();
    let pat = a.pattern();
    let (ptr, rows, values) = (pat.col_ptr(), pat.row_idx(), a.values());
    for j in 0..n {
        for slot in ptr[j]..ptr[j + 1] {
            let (i, v) = (rows[slot], values[slot]);
            for k in 0..m {
                let xk = &x[(c0 + k) * n..(c0 + k + 1) * n];
                sums[i][k].subtract_prod(v, xk[j]);
                if i != j {
                    sums[j][k].subtract_prod(v, xk[i]);
                }
            }
        }
    }
}

/// `b − A x` for columns `col_offset..col_offset+m` in blocks of 4, scanning
/// `a` once per block and seeding directly from sparse `b`.
fn residual_slice(
    a: &SymMatrix,
    x: &[Complex64],
    b: &SparseColumns,
    (col_offset, ncols): (usize, usize),
    r: &mut [Complex64],
) {
    const BLK: usize = 4;
    let n = a.n();
    let mut sums = vec![[Sum::default(); BLK]; n];
    let mut c0 = 0;
    while c0 < ncols {
        let m = (ncols - c0).min(BLK);
        for s in &mut sums {
            s[..m].fill(Sum::default());
        }
        for (k, local) in (c0..c0 + m).enumerate() {
            let (b_rows, b_vals) = b.column(col_offset + local);
            for (&row, &val) in b_rows.iter().zip(b_vals) {
                sums[row][k].0.add(val.re);
                sums[row][k].1.add(val.im);
            }
        }
        if m == BLK {
            accum_block4(a, x, c0, &mut sums);
        } else {
            accum_tail(a, x, (c0, m), &mut sums);
        }
        for k in 0..m {
            let dst = &mut r[(c0 + k) * n..(c0 + k + 1) * n];
            for (d, s) in dst.iter_mut().zip(&sums) {
                *d = Complex64::new(s[k].0.value(), s[k].1.value());
            }
        }
        c0 += m;
    }
}

/// `b − A x` for all columns in blocks of 4, scanning `a` once per block
/// and seeding directly from sparse `b` (bit-identical to per-column `residual`).
fn residual_many(a: &SymMatrix, x: &[Complex64], b: &SparseColumns, r: &mut [Complex64]) {
    residual_slice(a, x, b, (0, b.ncols()), r);
}

/// Builds dense column-major RHS for columns `c0..c0+m` of sparse `b`.
fn dense_slice(b: &SparseColumns, c0: usize, m: usize) -> Vec<Complex64> {
    let n = b.n();
    let mut out = vec![ZERO; n * m];
    for local in 0..m {
        let (rows, vals) = b.column(c0 + local);
        let base = local * n;
        for (&row, &val) in rows.iter().zip(vals) {
            out[base + row] = val;
        }
    }
    out
}

/// Refines one chunk `c0..c0+m` of sparse `b` and writes `Bᵀ X` (plus diagonal
/// adjoint correction) into `out[:, c0..c0+m]`. Returns `Some(worst)` when the
/// chunk reached `MAX_CORRECTIONS` without converging within `ADJOINT_TOL * 0.1`.
fn refine_one_chunk(
    f: &Factorization,
    a: &SymMatrix,
    b: &SparseColumns,
    (c0, m): (usize, usize),
    out: &mut [Complex64],
) -> Result<Option<f64>, SparseError> {
    let (n, p) = (a.n(), b.ncols());
    let mut buf = dense_slice(b, c0, m);
    let mut x = f.solve(&buf, m)?;
    let mut unconverged = None;
    for step in 0..=MAX_CORRECTIONS {
        residual_slice(a, &x, b, (c0, m), &mut buf);
        let worst = chunk_diag_err(b, (&x, &buf), (c0, m), n);
        if worst <= ADJOINT_TOL * 0.1 {
            break;
        }
        if step == MAX_CORRECTIONS {
            unconverged = Some(worst);
            break;
        }
        let dx = f.solve(&buf, m)?;
        x.iter_mut().zip(dx).for_each(|(xi, d)| *xi += d);
    }
    for i in 0..p {
        let (rows, vals) = b.column(i);
        for local in 0..m {
            let xk = &x[local * n..(local + 1) * n];
            let mut sum: Complex64 = rows.iter().zip(vals).map(|(&r, &v)| v * xk[r]).sum();
            if i == c0 + local {
                sum += dot(xk, &buf[local * n..(local + 1) * n]);
            }
            out[i * p + (c0 + local)] = sum;
        }
    }
    Ok(unconverged)
}

fn chunk_diag_err(
    b: &SparseColumns,
    (x, r): (&[Complex64], &[Complex64]),
    (c0, m): (usize, usize),
    n: usize,
) -> f64 {
    let mut worst = 0.0f64;
    for local in 0..m {
        let xk = &x[local * n..(local + 1) * n];
        let rk = &r[local * n..(local + 1) * n];
        let (b_rows, b_vals) = b.column(c0 + local);
        let zii: Complex64 = b_rows
            .iter()
            .zip(b_vals)
            .map(|(&row, &v)| v * xk[row])
            .sum();
        let corr = dot(xk, rk);
        let denom = (zii + corr).norm();
        if denom > 0.0 {
            worst = worst.max(corr.norm() / denom);
        }
    }
    worst
}

/// Merges two optional unconverged refinement errors, keeping the larger
/// (preserving NaN if either is NaN).
pub(crate) fn merge_unconverged(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if x.is_nan() || y.is_nan() {
            f64::NAN
        } else {
            x.max(y)
        }),
        (x, y) => x.or(y),
    }
}

/// Memory-bounded chunked iterative refinement for large port counts (`p > 16`):
/// refines at most `CHUNK` columns at a time so peak scratch stays bounded at
/// `3 × CHUNK × n × 16` bytes instead of `3 × p × n × 16` bytes.
fn refined_chunked(
    f: &Factorization,
    a: &SymMatrix,
    b: &SparseColumns,
) -> Result<(Vec<Complex64>, Option<f64>), SparseError> {
    const CHUNK: usize = 16;
    let p = b.ncols();
    let mut out = vec![ZERO; p * p];
    let mut unconverged = None;
    let mut c0 = 0;
    while c0 < p {
        let m = (p - c0).min(CHUNK);
        let chunk_err = refine_one_chunk(f, a, b, (c0, m), &mut out)?;
        unconverged = merge_unconverged(unconverged, chunk_err);
        c0 += m;
    }
    for i in 0..p {
        for j in (i + 1)..p {
            let avg = (out[i * p + j] + out[j * p + i]) * 0.5;
            out[i * p + j] = avg;
            out[j * p + i] = avg;
        }
    }
    Ok((out, unconverged))
}

fn refined(
    f: &Factorization,
    a: &SymMatrix,
    b: &SparseColumns,
) -> Result<(Vec<Complex64>, Option<f64>), SparseError> {
    if b.ncols() > 16 {
        return refined_chunked(f, a, b);
    }
    let (n, p) = (a.n(), b.ncols());
    let mut buf = b.to_dense();
    let mut x = f.solve(&buf, p)?;
    let mut c_mat = faer::Mat::<Complex64>::zeros(p, p);
    let mut best: Option<(f64, Vec<Complex64>)> = None;
    for _ in 0..=MAX_CORRECTIONS {
        residual_many(a, &x, b, &mut buf);
        let x_mat = faer::MatRef::from_column_major_slice(&x, n, p);
        let r_mat = faer::MatRef::from_column_major_slice(&buf, n, p);
        faer::linalg::matmul::matmul(
            c_mat.as_mut(),
            faer::Accum::Replace,
            x_mat.transpose(),
            r_mat,
            Complex64::new(1.0, 0.0),
            faer::Par::Seq,
        );
        let plain = b.transpose_times(&x, p);
        let half = |i: usize, j: usize| (plain[i * p + j] + c_mat[(i, j)]) * 0.5;
        let z: Vec<Complex64> = (0..p * p)
            .map(|k| half(k / p, k % p) + half(k % p, k / p))
            .collect();
        let size = |i: usize| z[i * p + i].norm();
        let mut worst = 0.0f64;
        for i in 0..p {
            let si = size(i);
            for j in 0..p {
                let cn = c_mat[(i, j)].norm();
                if cn != 0.0 {
                    worst = worst.max(cn / (si * size(j)).sqrt());
                }
            }
        }
        if best.as_ref().is_some_and(|b| worst >= b.0) {
            break;
        }
        best = Some((worst, z));
        if worst <= ADJOINT_TOL {
            break;
        }
        let dx = f.solve(&buf, p)?;
        x.iter_mut().zip(dx).for_each(|(x, d)| *x += d);
    }
    Ok((best.map(|b| b.1).unwrap_or_default(), None))
}

/// Checks an already-computed `p × p` port matrix `z` against a single
/// golden-phase combination `w` solved via `solve_1col`, returning `Some(error)`
/// when the relative error is within `DIRECT_TOL` (for differential port bases,
/// `bare_attach` checks `DIRECT_OHM` on the loaded output `Z_out`).
pub(crate) fn check_direct_diff(
    z: &[Complex64],
    a: &SymMatrix,
    b: &SparseColumns,
    mut solve_1col: impl FnMut(&[Complex64]) -> Result<Vec<Complex64>, SparseError>,
) -> Result<Option<f64>, SparseError> {
    let p = b.ncols();
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let w: Vec<Complex64> = (0..p)
        .map(|i| {
            let size = z[i * p + i].norm().sqrt();
            let inv = if size > 0.0 { 1.0 / size } else { 1.0 };
            Complex64::from_polar(inv, golden * (i * i) as f64)
        })
        .collect();
    let mut rhs = vec![ZERO; a.n()];
    for (c, &wc) in w.iter().enumerate() {
        let (rows, values) = b.column(c);
        for (&r, &v) in rows.iter().zip(values) {
            rhs[r] += v * wc;
        }
    }
    let x = solve_1col(&rhs)?;
    let exact = dot(&rhs, &x) + dot(&x, &residual(a, &x, &rhs));
    let found: Complex64 = z
        .chunks(p)
        .zip(&w)
        .map(|(row, &wi)| wi * dot(row, &w))
        .sum();
    let error = (found - exact).norm();
    Ok((error <= DIRECT_TOL).then_some(error))
}

/// Returns `Some((Z, error))` when the fast direct `port_matrix` passes the
/// relative accuracy check on a differential port basis.
pub(crate) fn port_matrix_direct_diff(
    f: &Factorization,
    a: &SymMatrix,
    b: &SparseColumns,
) -> Result<Option<(Vec<Complex64>, f64)>, SparseError> {
    let z = f.port_matrix(b)?;
    let err = check_direct_diff(&z, a, b, |rhs| f.solve(rhs, 1))?;
    Ok(err.map(|e| (z, e)))
}

/// Returns `Some((Z, error))` when the fast direct `port_matrix` passes both
/// relative and absolute ohm accuracy checks, or `None` when iterative
/// refinement is needed.
pub(crate) fn port_matrix_direct(
    f: &Factorization,
    a: &SymMatrix,
    b: &SparseColumns,
) -> Result<Option<(Vec<Complex64>, f64)>, SparseError> {
    let z = f.port_matrix(b)?;
    let Some(error) = check_direct_diff(&z, a, b, |rhs| f.solve(rhs, 1))? else {
        return Ok(None);
    };
    let p = b.ncols();
    let max_own = (0..p).map(|i| z[i * p + i].norm()).fold(0.0f64, f64::max);
    Ok((error * max_own <= DIRECT_OHM).then_some((z, error)))
}

/// The port matrix `Bᵀ A⁻¹ B` (row-major `p × p`), `f` the factor of `a`,
/// together with `Some(worst)` when chunked refinement did not converge.
///
/// # Errors
/// A solve.
pub(crate) fn port_matrix_checked(
    f: &Factorization,
    a: &SymMatrix,
    b: &SparseColumns,
) -> Result<(Vec<Complex64>, Option<f64>), SparseError> {
    if let Some((z, _)) = port_matrix_direct(f, a, b)? {
        return Ok((z, None));
    }
    refined(f, a, b)
}

/// The port matrix `Bᵀ A⁻¹ B` (row-major `p × p`), `f` the factor of `a`.
///
/// # Errors
/// A solve.
pub(crate) fn port_matrix(
    f: &Factorization,
    a: &SymMatrix,
    b: &SparseColumns,
) -> Result<Vec<Complex64>, SparseError> {
    Ok(port_matrix_checked(f, a, b)?.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_numerics::sparse::{SymPattern, SymbolicAnalysis};
    use std::sync::Arc;

    /// A stiff conductance `g` between two nodes, each with a small
    /// capacitive leg `y`: the port matrix is the exact one, corrected or
    /// not, though the direct one misses it.
    #[test]
    fn the_port_matrix_is_the_exact_inverse() {
        let c = |re: f64, im: f64| Complex64::new(re, im);
        let pattern = Arc::new(SymPattern::from_entries(2, [(0, 1)]).unwrap());
        let (g, y) = (c(1e6, 0.0), c(0.0, 1e-6));
        let mut a = SymMatrix::zeros(Arc::clone(&pattern));
        for (i, j, v) in [(0, 0, g + y), (1, 1, g + y), (0, 1, -g)] {
            a.add(i, j, v).unwrap();
        }
        let sym = SymbolicAnalysis::new(pattern, &[]).unwrap();
        let f = Factorization::new(&sym, &a).unwrap();
        let port = |k: usize| vec![(k, c(1.0, 0.0))];
        let b = SparseColumns::new(2, &[port(0), port(1)]).unwrap();
        // Z = Y⁻¹ with det = (g + y)² − g² = y (2g + y)
        let det = y * (g * 2.0 + y);
        let want = [(g + y) / det, g / det];
        for z in [port_matrix(&f, &a, &b), refined(&f, &a, &b).map(|(z, _)| z)] {
            let z = z.unwrap();
            assert!((z[0] - want[0]).norm() < 1e-12 * want[0].norm());
            assert!((z[1] - want[1]).norm() < 1e-12 * want[1].norm());
        }
    }

    #[test]
    fn residual_many_is_bit_identical_to_per_column_residual() {
        let c = |re: f64, im: f64| Complex64::new(re, im);
        let n = 12;
        let mut entries = Vec::new();
        for i in 0..n {
            if i + 1 < n {
                entries.push((i, i + 1));
            }
            if i + 3 < n {
                entries.push((i, i + 3));
            }
        }
        let pattern = Arc::new(SymPattern::from_entries(n, entries).unwrap());
        let mut a = SymMatrix::zeros(Arc::clone(&pattern));
        for i in 0..n {
            a.add(i, i, c(2.5 + i as f64 * 0.1, -0.3 * i as f64))
                .unwrap();
            if i + 1 < n {
                a.add(i, i + 1, c(-0.7, 0.15)).unwrap();
            }
            if i + 3 < n {
                a.add(i, i + 3, c(-0.2, -0.05)).unwrap();
            }
        }
        for p in [1usize, 3, 4, 7] {
            let cols: Vec<Vec<(usize, Complex64)>> = (0..p)
                .map(|k| {
                    vec![
                        (k % n, c(1.0, 0.25 * k as f64)),
                        ((k * 3 + 1) % n, c(-0.5, 0.1)),
                    ]
                })
                .collect();
            let b = SparseColumns::new(n, &cols).unwrap();
            let b_dense = b.to_dense();
            let x: Vec<Complex64> = (0..n * p)
                .map(|k| c((k as f64 * 0.37).sin(), (k as f64 * 0.71).cos()))
                .collect();
            let mut many = vec![ZERO; n * p];
            residual_many(&a, &x, &b, &mut many);
            for col in 0..p {
                let single = residual(
                    &a,
                    &x[col * n..(col + 1) * n],
                    &b_dense[col * n..(col + 1) * n],
                );
                for (got, want) in many[col * n..(col + 1) * n].iter().zip(&single) {
                    assert_eq!(got.re.to_bits(), want.re.to_bits());
                    assert_eq!(got.im.to_bits(), want.im.to_bits());
                }
            }
        }
    }

    #[test]
    fn refine_one_chunk_reports_non_convergence() {
        let c = |re: f64, im: f64| Complex64::new(re, im);
        let pattern = Arc::new(SymPattern::from_entries(2, [(0, 1)]).unwrap());
        let mut a = SymMatrix::zeros(Arc::clone(&pattern));
        let mut a_mismatched = SymMatrix::zeros(Arc::clone(&pattern));
        for (i, j, v) in [
            (0, 0, c(10.0, 0.0)),
            (1, 1, c(10.0, 0.0)),
            (0, 1, c(-1.0, 0.0)),
        ] {
            a.add(i, j, v).unwrap();
        }
        // Factor a matrix far enough from `a` that fixed-iteration refinement diverges.
        for (i, j, v) in [
            (0, 0, c(3.0, 0.0)),
            (1, 1, c(3.0, 0.0)),
            (0, 1, c(-1.0, 0.0)),
        ] {
            a_mismatched.add(i, j, v).unwrap();
        }
        let sym = SymbolicAnalysis::new(pattern, &[]).unwrap();
        let f_bad = Factorization::new(&sym, &a_mismatched).unwrap();
        let b = SparseColumns::new(2, &[vec![(0, c(1.0, 0.0))], vec![(1, c(1.0, 0.0))]]).unwrap();
        let mut out = vec![ZERO; 4];
        let unconv = refine_one_chunk(&f_bad, &a, &b, (0, 2), &mut out).unwrap();
        assert!(
            unconv.is_some_and(|w| w > ADJOINT_TOL * 0.1),
            "expected non-convergence report, got {unconv:?}"
        );
    }
}
