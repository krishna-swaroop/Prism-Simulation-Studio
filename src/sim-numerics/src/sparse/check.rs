//! The check after every factorisation (`sparse` module docs, "Checks").

use super::{SparseError, SymMatrix};
use crate::Complex64;

/// Unit roundoff of `f64`.
const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// Minimum effective row degree used for the refined-probe bound so tiny
/// diagonal matrices do not fail on a single ulp of rounding.
const MIN_REFINED_DEGREE: usize = 10;

/// Higham's `γ_k = k u / (1 − k u)`.
fn gamma(k: usize) -> f64 {
    let ku = k as f64 * UNIT_ROUNDOFF;
    ku / (1.0 - ku)
}

/// Returns the fixed pseudo-random complex verification right-hand side of
/// length `n` (SplitMix64, seed 0).
#[must_use]
pub(crate) fn probe_vec(n: usize) -> Vec<Complex64> {
    probe(n)
}

/// Checks an already-computed solution `x` to `A x = b` (`b = probe_vec(n)`)
/// using the exact equilibrated backward-error and reciprocal-condition gate,
/// invoking `solve` only if one iterative-refinement step is required.
pub(crate) fn verify_with_x(
    a: &SymMatrix,
    b: &[Complex64],
    x: &[Complex64],
    mut solve: impl FnMut(&[Complex64]) -> Result<Vec<Complex64>, SparseError>,
) -> Result<(), SparseError> {
    let n = a.n();
    if n == 0 {
        return Ok(());
    }
    let (d, max_deg) = row_scale_and_degree(a);
    let (ax, scaled_norm) = verify_pass(a, x, &d);
    let rcond = 1.0 / (scaled_norm * growth(x, b, &d));
    if rcond.is_nan() || rcond < (n as f64).sqrt() * UNIT_ROUNDOFF {
        return Err(SparseError::Singular { rcond });
    }
    let bound = gamma(3 * n);
    let backward_error = scaled_backward_error(&ax, x, b, &d, scaled_norm);
    if backward_error <= bound {
        return Ok(());
    }
    // One step of fixed-precision iterative refinement (Higham Thm 12.1):
    // a valid factor with modest pivot growth refines to row-degree roundoff,
    // whereas a genuinely broken factor still misses the stricter refined bound.
    let residual: Vec<Complex64> = b.iter().zip(&ax).map(|(bi, axi)| bi - axi).collect();
    let dx = solve(&residual)?;
    let x_refined: Vec<Complex64> = x.iter().zip(&dx).map(|(xi, dxi)| xi + dxi).collect();
    let ax_refined = matvec(a, &x_refined);
    let refined_error = scaled_backward_error(&ax_refined, &x_refined, b, &d, scaled_norm);
    let refined_bound = gamma(3 * max_deg.max(MIN_REFINED_DEGREE).min(n));
    if refined_error <= refined_bound {
        return Ok(());
    }
    Err(SparseError::NumericallyBroken {
        backward_error: refined_error,
        bound: refined_bound,
    })
}

/// Solves the probe with `solve` and checks its backward error and the
/// bound it puts on the condition number.
pub(crate) fn verify(
    a: &SymMatrix,
    mut solve: impl FnMut(&[Complex64]) -> Result<Vec<Complex64>, SparseError>,
) -> Result<(), SparseError> {
    let n = a.n();
    if n == 0 {
        return Ok(());
    }
    let b = probe(n);
    let x = solve(&b)?;
    verify_with_x(a, &b, &x, solve)
}

/// Fast complex modulus avoiding libm `hypot` on normal magnitudes while
/// falling back to `Complex64::norm` near exponent extremes or non-finite values.
#[inline]
fn fast_norm(v: Complex64) -> f64 {
    let s = v.re * v.re + v.im * v.im;
    if s > 1e-300 && s < 1e300 {
        s.sqrt()
    } else if s == 0.0 {
        0.0
    } else {
        v.norm()
    }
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
            let sv = fast_norm(v) * d[i] * dj;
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

/// Computes `A x` for symmetric lower-triangle storage `a`.
fn matvec(a: &SymMatrix, x: &[Complex64]) -> Vec<Complex64> {
    let n = a.n();
    let p = a.pattern();
    let (cp, ri, vals) = (p.col_ptr(), p.row_idx(), a.values());
    let zero = Complex64::new(0.0, 0.0);
    let mut ax = vec![zero; n];
    for j in 0..n {
        let xj = x[j];
        let mut axj = zero;
        for slot in cp[j]..cp[j + 1] {
            let (i, v) = (ri[slot], vals[slot]);
            if i == j {
                axj += v * xj;
            } else {
                ax[i] += v * xj;
                axj += v * x[i];
            }
        }
        ax[j] += axj;
    }
    ax
}

/// `‖D⁻¹ x‖₁ / ‖D b‖₁` for `A x = b`: a lower bound on `‖(D A D)⁻¹‖₁`.
fn growth(x: &[Complex64], b: &[Complex64], d: &[f64]) -> f64 {
    let num: f64 = x.iter().zip(d).map(|(&v, &s)| fast_norm(v) / s).sum();
    let den: f64 = b.iter().zip(d).map(|(&v, &s)| fast_norm(v) * s).sum();
    num / den
}

/// Normwise backward error of the equilibrated system `(D A D)(D⁻¹ x) = D b`:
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
            .map(|((&axi, &bi), &di)| fast_norm(bi - axi) * di),
    );
    let xn = largest(&mut x.iter().zip(d).map(|(&v, &di)| fast_norm(v) / di));
    let bn = largest(&mut b.iter().zip(d).map(|(&v, &di)| fast_norm(v) * di));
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

#[inline]
fn is_extreme_sq(m2: f64, v: Complex64) -> bool {
    m2 >= 1e300 || !m2.is_finite() || (m2 == 0.0 && (v.re != 0.0 || v.im != 0.0))
}

#[inline]
fn inv_fourth_root(m2: f64) -> f64 {
    if m2 > 0.0 && m2.is_finite() {
        1.0 / m2.sqrt().sqrt()
    } else {
        1.0
    }
}

/// Symmetric one-pass infinity-norm equilibration `dᵢ = (maxⱼ |aᵢⱼ|)^{-1/2}`
/// (1 where the row is zero or non-finite), and the maximum number of nonzeros
/// in any row of the full symmetric matrix.
fn row_scale_and_degree(a: &SymMatrix) -> (Vec<f64>, usize) {
    let n = a.n();
    let p = a.pattern();
    let (cp, ri, vals) = (p.col_ptr(), p.row_idx(), a.values());
    let mut rmax_sq = vec![0.0f64; n];
    let mut deg = vec![0usize; n];
    let mut extreme = false;
    for j in 0..n {
        let mut rj = rmax_sq[j];
        let mut dj = deg[j];
        for slot in cp[j]..cp[j + 1] {
            let (i, v) = (ri[slot], vals[slot]);
            let m2 = v.re * v.re + v.im * v.im;
            extreme |= is_extreme_sq(m2, v);
            rj = rj.max(m2);
            dj += 1;
            if i != j {
                rmax_sq[i] = rmax_sq[i].max(m2);
                deg[i] += 1;
            }
        }
        rmax_sq[j] = rj;
        deg[j] = dj;
    }
    let max_deg = deg.into_iter().max().unwrap_or(1);
    if extreme {
        return (row_scale_exact(a), max_deg);
    }
    let scale = rmax_sq.into_iter().map(inv_fourth_root).collect();
    (scale, max_deg)
}

/// Exact fallback for matrices containing entries near `f64` overflow/underflow.
fn row_scale_exact(a: &SymMatrix) -> Vec<f64> {
    let n = a.n();
    let p = a.pattern();
    let (cp, ri, vals) = (p.col_ptr(), p.row_idx(), a.values());
    let mut rmax = vec![0.0f64; n];
    for j in 0..n {
        for slot in cp[j]..cp[j + 1] {
            let (i, m) = (ri[slot], vals[slot].norm());
            if m > rmax[i] {
                rmax[i] = m;
            }
            if i != j && m > rmax[j] {
                rmax[j] = m;
            }
        }
    }
    rmax.into_iter()
        .map(|m| {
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

    fn solve_2x2(
        a00: Complex64,
        a01: Complex64,
        a11: Complex64,
        rhs: &[Complex64],
    ) -> Vec<Complex64> {
        let det = a00 * a11 - a01 * a01;
        vec![
            (a11 * rhs[0] - a01 * rhs[1]) / det,
            (a00 * rhs[1] - a01 * rhs[0]) / det,
        ]
    }

    #[test]
    fn equilibrated_backward_error_handles_high_and_low_frequency_scaling() {
        // High-frequency scale mismatch: stiff row (1e8) beside weak row (1e-2).
        let pat = Arc::new(SymPattern::from_entries(2, [(0, 0), (1, 1), (0, 1)]).expect("pattern"));
        let mut high = SymMatrix::zeros(Arc::clone(&pat));
        let (h00, h11, h01) = (
            Complex64::new(1e8, 0.0),
            Complex64::new(1e-2, 0.0),
            Complex64::new(1.0, 0.0),
        );
        high.add(0, 0, h00).expect("a00");
        high.add(1, 1, h11).expect("a11");
        high.add(0, 1, h01).expect("a01");
        verify(&high, |rhs| Ok(solve_2x2(h00, h01, h11, rhs)))
            .expect("high-frequency scaled solve must pass");

        // Low-frequency weak-diagonal saddle-point row: |a00| = 1e-8 << |a01| = 1
        // coupled to a stiff plane row |a11| = 1e4 (diagonal scaling would blow
        // up row 0 by 1e4 and inflate its residual).
        let mut low = SymMatrix::zeros(pat);
        let (l00, l11, l01) = (
            Complex64::new(0.0, 1e-8),
            Complex64::new(1e4, 0.0),
            Complex64::new(1.0, 0.0),
        );
        low.add(0, 0, l00).expect("l00");
        low.add(1, 1, l11).expect("l11");
        low.add(0, 1, l01).expect("l01");
        verify(&low, |rhs| {
            let mut x = solve_2x2(l00, l01, l11, rhs);
            // Tiny rounding in the weak row's residual (1e-13 * |x1|) would
            // trip |a00|^{-1/2} scaling but is well below row-max scaling.
            x[1] += Complex64::new(1e-16, 0.0);
            Ok(x)
        })
        .expect("low-frequency weak-diagonal solve must pass");
    }

    #[test]
    fn refinement_accepts_borderline_factor_and_refuses_broken_factor() {
        // Large diagonal matrix (n = 20_000) where γ_{3n} ≈ 6.7e-12 while the
        // refined row-degree bound is γ_{30} ≈ 3.3e-15.
        let n = 20_000;
        let pat = Arc::new(SymPattern::from_entries(n, (0..n).map(|i| (i, i))).expect("pattern"));
        let mut a = SymMatrix::zeros(pat);
        for i in 0..n {
            a.add(i, i, Complex64::new(1.0 + (i % 7) as f64, 0.1))
                .expect("diag");
        }
        // Mild factor perturbation (1e-10, slightly above γ_{3n}): one IR step
        // drops backward error to ~(1e-10)^2 = 1e-20 << γ_{30}, so it passes.
        verify(&a, |rhs| {
            Ok((0..n)
                .map(|i| rhs[i] / (Complex64::new(1.0 + (i % 7) as f64, 0.1) * (1.0 + 1e-10)))
                .collect())
        })
        .expect("borderline factor that refines to roundoff must pass");

        // Genuinely broken factor (1e-6 perturbation): even after one IR step,
        // backward error is ~(1e-6)^2 = 1e-12 >> γ_{30} = 3.3e-15, so it fails.
        let err = verify(&a, |rhs| {
            Ok((0..n)
                .map(|i| rhs[i] / (Complex64::new(1.0 + (i % 7) as f64, 0.1) * (1.0 + 1e-6)))
                .collect())
        });
        assert!(
            matches!(err, Err(SparseError::NumericallyBroken { .. })),
            "broken 1e-6 factor must still be refused, got {err:?}"
        );
    }
}
