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
const DIRECT_OHM: f64 = 1e-5;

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

/// `Z` of `f`, the factor of `a`, and its error at one combination of the
/// ports: `|wᵀ Z w − wᵀ A⁻¹ w|`, the weights `w` of the size
/// `1 / sqrt(|Zii|)`, their phases quadratic in the port: neither errors that
/// are alike at every port nor ones that add up to nothing cancel over them.
fn direct(
    f: &Factorization,
    a: &SymMatrix,
    b: &SparseColumns,
) -> Result<(Vec<Complex64>, f64), SparseError> {
    let p = b.ncols();
    let z = f.port_matrix(b)?;
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let weight = |i: usize| {
        let size = z[i * p + i].norm().sqrt();
        let size = if size > 0.0 { 1.0 / size } else { 1.0 };
        Complex64::from_polar(size, golden * (i * i) as f64)
    };
    let w: Vec<Complex64> = (0..p).map(weight).collect();
    let mut rhs = vec![ZERO; a.n()];
    for (c, w) in w.iter().enumerate() {
        let (rows, values) = b.column(c);
        for (&r, v) in rows.iter().zip(values) {
            rhs[r] += v * w;
        }
    }
    let x = f.solve(&rhs, 1)?;
    let exact = dot(&rhs, &x) + dot(&x, &residual(a, &x, &rhs));
    let rows = z.chunks(p).zip(&w);
    let found: Complex64 = rows.map(|(row, wi)| wi * dot(row, &w)).sum();
    Ok((z, (found - exact).norm()))
}

/// `Z` by the adjoint estimate `Bᵀx + xᵀr`, symmetrised, the solutions
/// corrected by `A⁻¹r` until its correction term is within [`ADJOINT_TOL`]
/// or grows (the estimate before is then the result).
fn refined(
    f: &Factorization,
    a: &SymMatrix,
    b: &SparseColumns,
) -> Result<Vec<Complex64>, SparseError> {
    let (n, p) = (a.n(), b.ncols());
    let rhs = b.to_dense();
    let mut x = f.solve(&rhs, p)?;
    let mut best: Option<(f64, Vec<Complex64>)> = None;
    for _ in 0..=MAX_CORRECTIONS {
        let columns = x.chunks(n).zip(rhs.chunks(n));
        let r: Vec<Complex64> = columns.flat_map(|(x, b)| residual(a, x, b)).collect();
        let c = |i: usize, j: usize| dot(&x[i * n..][..n], &r[j * n..][..n]);
        let c: Vec<Complex64> = (0..p * p).map(|k| c(k / p, k % p)).collect();
        let plain = b.transpose_times(&x, p);
        let half = |i: usize, j: usize| (plain[i * p + j] + c[i * p + j]) * 0.5;
        let z: Vec<Complex64> = (0..p * p)
            .map(|k| half(k / p, k % p) + half(k % p, k / p))
            .collect();
        let size = |i: usize| z[i * p + i].norm();
        let part = |(k, c): (usize, &Complex64)| match c.norm() {
            0.0 => 0.0,
            c => c / (size(k / p) * size(k % p)).sqrt(),
        };
        let worst = c.iter().enumerate().map(part).fold(0.0, f64::max);
        if best.as_ref().is_some_and(|b| worst >= b.0) {
            break;
        }
        best = Some((worst, z));
        if worst <= ADJOINT_TOL {
            break;
        }
        let dx = f.solve(&r, p)?;
        x.iter_mut().zip(dx).for_each(|(x, d)| *x += d);
    }
    Ok(best.map(|b| b.1).unwrap_or_default())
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
    let (z, error) = direct(f, a, b)?;
    let own = (0..b.ncols()).map(|i| z[i * (b.ncols() + 1)].norm());
    if error <= DIRECT_TOL && error * own.fold(0.0, f64::max) <= DIRECT_OHM {
        return Ok(z);
    }
    refined(f, a, b)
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
        for z in [port_matrix(&f, &a, &b), refined(&f, &a, &b)] {
            let z = z.unwrap();
            assert!((z[0] - want[0]).norm() < 1e-12 * want[0].norm());
            assert!((z[1] - want[1]).norm() < 1e-12 * want[1].norm());
        }
    }
}
