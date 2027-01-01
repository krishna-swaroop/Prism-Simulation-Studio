//! The check after every factorisation (`sparse` module docs, "Checks").

use super::{SparseError, SymMatrix};
use crate::Complex64;

/// Unit roundoff of `f64`.
const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// Solves the probe with `solve` and checks its backward error and the
/// bound it puts on the condition number.
///
/// # Errors
/// A condition number whose reciprocal is less than `least`, by default
/// `√n u`, and a backward error past its bound.
pub(crate) fn verify(
    a: &SymMatrix,
    least: Option<f64>,
    solve: impl Fn(&[Complex64]) -> Result<Vec<Complex64>, SparseError>,
) -> Result<(), SparseError> {
    let n = a.n();
    if n == 0 {
        return Ok(());
    }
    let b = probe(n);
    let x = solve(&b)?;
    let mut ax = vec![Complex64::new(0.0, 0.0); n];
    a.mul_vec(&x, &mut ax)?;
    let d = diagonal_scale(a);
    let rcond = 1.0 / (scaled_norm_inf(a, &d) * growth(&x, &b, &d));
    let least = least.unwrap_or((n as f64).sqrt() * UNIT_ROUNDOFF);
    if rcond.is_nan() || rcond < least {
        return Err(SparseError::Singular { rcond });
    }
    let backward_error = backward_error(&ax, &x, &b, a.norm_inf());
    let three_nu = 3.0 * n as f64 * UNIT_ROUNDOFF;
    let bound = three_nu / (1.0 - three_nu);
    if backward_error > bound {
        return Err(SparseError::NumericallyBroken {
            backward_error,
            bound,
        });
    }
    Ok(())
}

/// `‖D⁻¹ x‖₁ / ‖D b‖₁` for `A x = b`: a lower bound on `‖(D A D)⁻¹‖₁`.
fn growth(x: &[Complex64], b: &[Complex64], d: &[f64]) -> f64 {
    let num: f64 = x.iter().zip(d).map(|(v, s)| v.norm() / s).sum();
    let den: f64 = b.iter().zip(d).map(|(v, s)| v.norm() * s).sum();
    num / den
}

/// Normwise backward error `‖b − A x‖∞ / (‖A‖∞ ‖x‖∞ + ‖b‖∞)` of one column.
/// A non-finite value anywhere gives an infinite error, never a small one.
fn backward_error(ax: &[Complex64], x: &[Complex64], b: &[Complex64], norm_a: f64) -> f64 {
    let largest = |values: &mut dyn Iterator<Item = f64>| {
        values.fold(
            0.0f64,
            |m, v| if v.is_nan() { f64::INFINITY } else { m.max(v) },
        )
    };
    let r = largest(&mut ax.iter().zip(b).map(|(axi, bi)| (bi - axi).norm()));
    let size = norm_a * largest(&mut x.iter().map(|v| v.norm()))
        + largest(&mut b.iter().map(|v| v.norm()));
    let error = if size > 0.0 { r / size } else { r };
    if error.is_finite() {
        error
    } else {
        f64::INFINITY
    }
}

/// A fixed pseudo-random complex vector, real and imaginary parts uniform in
/// `[−1, 1)` (SplitMix64, seed 0). Its bilinear product with any fixed mode
/// is a sum of two independent real components, so it falls below `δ` times
/// its typical size with probability of order `δ²`; a `±1` vector would miss
/// a mode on four entries with probability 6/16.
fn probe(n: usize) -> Vec<Complex64> {
    let mut state = 0u64;
    let mut unit = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    (0..n).map(|_| Complex64::new(unit(), unit())).collect()
}

/// `dᵢ = |aᵢᵢ|^{-1/2}` (1 where the diagonal is zero or not finite).
fn diagonal_scale(a: &SymMatrix) -> Vec<f64> {
    let p = a.pattern();
    let (cp, vals) = (p.col_ptr(), a.values());
    (0..a.n())
        .map(|j| {
            // the diagonal is always present, first in its column
            let m = vals[cp[j]].norm();
            if m > 0.0 && m.is_finite() {
                1.0 / m.sqrt()
            } else {
                1.0
            }
        })
        .collect()
}

/// `‖D A D‖∞`.
fn scaled_norm_inf(a: &SymMatrix, d: &[f64]) -> f64 {
    let p = a.pattern();
    let (cp, ri, vals) = (p.col_ptr(), p.row_idx(), a.values());
    let mut sums = vec![0.0f64; a.n()];
    for j in 0..a.n() {
        for slot in cp[j]..cp[j + 1] {
            let i = ri[slot];
            let v = vals[slot].norm() * d[i] * d[j];
            sums[j] += v;
            if i != j {
                sums[i] += v;
            }
        }
    }
    sums.into_iter().fold(0.0, f64::max)
}
