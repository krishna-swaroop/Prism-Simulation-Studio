//! The check after every factorisation (`sparse` module docs, "Checks").

use super::{SparseError, SymMatrix};
use crate::Complex64;

/// Unit roundoff of `f64`.
const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// Solves the probe with `solve` and checks its backward error and the
/// bound it puts on the condition number.
pub(crate) fn verify(
    a: &SymMatrix,
    solve: impl Fn(&[Complex64]) -> Result<Vec<Complex64>, SparseError>,
) -> Result<(), SparseError> {
    let n = a.n();
    if n == 0 {
        return Ok(());
    }
    let b = probe(n);
    let x = solve(&b)?;
    let d = diagonal_scale(a);
    let (ax, scaled_norm) = verify_pass(a, &x, &d);
    let rcond = 1.0 / (scaled_norm * growth(&x, &b, &d));
    if rcond.is_nan() || rcond < (n as f64).sqrt() * UNIT_ROUNDOFF {
        return Err(SparseError::Singular { rcond });
    }
    let backward_error = scaled_backward_error(&ax, &x, &b, &d, scaled_norm);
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

/// Computes `A x` and `‖D A D‖∞` in one pass over the lower triangle.
fn verify_pass(a: &SymMatrix, x: &[Complex64], d: &[f64]) -> (Vec<Complex64>, f64) {
    let n = a.n();
    let p = a.pattern();
    let (cp, ri, vals) = (p.col_ptr(), p.row_idx(), a.values());
    let zero = Complex64::new(0.0, 0.0);
    let mut ax = vec![zero; n];
    let mut scaled_norm = vec![0.0f64; n];
    for j in 0..n {
        let (xj, dj) = (x[j], d[j]);
        let mut axj = zero;
        let mut snj = 0.0f64;
        for slot in cp[j]..cp[j + 1] {
            let (i, v) = (ri[slot], vals[slot]);
            let sv = v.norm() * d[i] * dj;
            snj += sv;
            if i == j {
                axj += v * xj;
            } else {
                ax[i] += v * xj;
                axj += v * x[i];
                scaled_norm[i] += sv;
            }
        }
        ax[j] += axj;
        scaled_norm[j] += snj;
    }
    let norm_dad = scaled_norm.into_iter().fold(0.0, f64::max);
    (ax, norm_dad)
}

/// `‖D⁻¹ x‖₁ / ‖D b‖₁` for `A x = b`: a lower bound on `‖(D A D)⁻¹‖₁`.
fn growth(x: &[Complex64], b: &[Complex64], d: &[f64]) -> f64 {
    let num: f64 = x.iter().zip(d).map(|(v, s)| v.norm() / s).sum();
    let den: f64 = b.iter().zip(d).map(|(v, s)| v.norm() * s).sum();
    num / den
}

/// Normwise backward error of the diagonally equilibrated system
/// `(D A D)(D⁻¹ x) = D b`:
/// `‖D(b − A x)‖∞ / (‖D A D‖∞ ‖D⁻¹ x‖∞ + ‖D b‖∞)`.
/// A non-finite value anywhere gives an infinite error, never a small one.
fn scaled_backward_error(
    ax: &[Complex64],
    x: &[Complex64],
    b: &[Complex64],
    d: &[f64],
    scaled_norm: f64,
) -> f64 {
    let largest = |values: &mut dyn Iterator<Item = f64>| {
        values.fold(
            0.0f64,
            |m, v| if v.is_nan() { f64::INFINITY } else { m.max(v) },
        )
    };
    let r = largest(
        &mut ax
            .iter()
            .zip(b)
            .zip(d)
            .map(|((axi, bi), di)| (bi - axi).norm() * di),
    );
    let xn = largest(&mut x.iter().zip(d).map(|(v, di)| v.norm() / di));
    let bn = largest(&mut b.iter().zip(d).map(|(v, di)| v.norm() * di));
    let size = scaled_norm * xn + bn;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::SymPattern;
    use std::sync::Arc;

    #[test]
    fn equilibrated_backward_error_tolerates_scale_mismatch_and_catches_broken_solves() {
        // Stiff row (1e8) beside weak row (1e-2): exact solution perturbed by
        // ~1e-16 in the scaled frame has a small equilibrated backward error
        // even when its unscaled residual would look inflated by row scale.
        let pat = Arc::new(SymPattern::from_entries(2, [(0, 0), (1, 1), (0, 1)]).expect("pattern"));
        let mut a = SymMatrix::zeros(pat);
        a.add(0, 0, Complex64::new(1e8, 0.0)).expect("a00");
        a.add(1, 1, Complex64::new(1e-2, 0.0)).expect("a11");
        a.add(0, 1, Complex64::new(1.0, 0.0)).expect("a01");
        let b = probe(2);
        let det = Complex64::new(1e8, 0.0) * Complex64::new(1e-2, 0.0) - Complex64::new(1.0, 0.0);
        let x_exact = vec![
            (Complex64::new(1e-2, 0.0) * b[0] - b[1]) / det,
            (Complex64::new(1e8, 0.0) * b[1] - b[0]) / det,
        ];
        // Perturb row 0 by 1e-16 relative to its scaled magnitude (1e-12 unscaled on b[0])
        verify(&a, |_| {
            Ok(vec![
                x_exact[0] + Complex64::new(1e-20, 0.0),
                x_exact[1] + Complex64::new(1e-15, 0.0),
            ])
        })
        .expect("scaled-accurate solve must pass");
        // A genuinely corrupted solve must still be rejected as NumericallyBroken
        let err = verify(&a, |_| {
            Ok(vec![
                x_exact[0],
                x_exact[1] * Complex64::new(1.0 + 1e-6, 0.0),
            ])
        });
        assert!(
            matches!(err, Err(SparseError::NumericallyBroken { .. })),
            "expected NumericallyBroken, got {err:?}"
        );
    }
}
