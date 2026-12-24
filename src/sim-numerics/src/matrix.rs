//! Small dense complex square matrices for port-level algebra, with an LU
//! solve by partial pivoting. Port matrices are tens to a few hundred ports;
//! this is not a general linear algebra library.

use crate::Complex64;

/// A square complex matrix, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct CMatrix {
    n: usize,
    data: Vec<Complex64>,
}

/// A linear system whose matrix is singular to working precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("matrix is singular to working precision (pivot column {column})")]
pub struct Singular {
    /// Column at which no usable pivot was found.
    pub column: usize,
}

impl CMatrix {
    /// The `n × n` zero matrix.
    #[must_use]
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![Complex64::new(0.0, 0.0); n * n],
        }
    }

    /// The `n × n` identity.
    #[must_use]
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n);
        for i in 0..n {
            m.data[i * n + i] = Complex64::new(1.0, 0.0);
        }
        m
    }

    /// Builds from a function of `(row, column)`.
    pub fn from_fn(n: usize, mut f: impl FnMut(usize, usize) -> Complex64) -> Self {
        let mut data = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                data.push(f(i, j));
            }
        }
        Self { n, data }
    }

    /// Dimension.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// Row-major entries.
    #[must_use]
    pub fn as_slice(&self) -> &[Complex64] {
        &self.data
    }

    /// Entry `(i, j)`. Out-of-range indices are a caller bug and return zero.
    #[must_use]
    pub fn get(&self, i: usize, j: usize) -> Complex64 {
        if i < self.n && j < self.n {
            self.data[i * self.n + j]
        } else {
            Complex64::new(0.0, 0.0)
        }
    }

    /// Sets entry `(i, j)`; out-of-range indices are ignored.
    pub fn set(&mut self, i: usize, j: usize, value: Complex64) {
        if i < self.n && j < self.n {
            self.data[i * self.n + j] = value;
        }
    }

    /// `self + alpha * I`.
    #[must_use]
    pub fn add_identity(&self, alpha: f64) -> Self {
        let mut m = self.clone();
        for i in 0..self.n {
            m.data[i * self.n + i] += alpha;
        }
        m
    }

    /// `alpha * I - self`.
    #[must_use]
    pub fn identity_minus(&self, alpha: f64) -> Self {
        let mut m = self.map(|v| -v);
        for i in 0..self.n {
            m.data[i * self.n + i] += alpha;
        }
        m
    }

    /// Entry-wise map.
    #[must_use]
    pub fn map(&self, f: impl Fn(Complex64) -> Complex64) -> Self {
        Self {
            n: self.n,
            data: self.data.iter().map(|&v| f(v)).collect(),
        }
    }

    /// `D M D` for the diagonal `D = diag(d)`: entry `(i, j)` times `d_i d_j`.
    #[must_use]
    pub fn scale_symmetric(&self, d: &[f64]) -> Self {
        Self::from_fn(self.n, |i, j| {
            self.get(i, j) * d.get(i).copied().unwrap_or(0.0) * d.get(j).copied().unwrap_or(0.0)
        })
    }

    /// Largest entry modulus.
    #[must_use]
    pub fn max_abs(&self) -> f64 {
        self.data.iter().map(|v| v.norm()).fold(0.0, f64::max)
    }

    /// Solves `self * X = rhs` by LU with partial pivoting. Never forms an
    /// inverse. A pivot below `n * eps * max|a_ij|` is reported as singular.
    pub fn solve(&self, rhs: &Self) -> Result<Self, Singular> {
        let n = self.n;
        let mut a = self.data.clone();
        let mut b = rhs.data.clone();
        let tiny = (n as f64) * f64::EPSILON * self.max_abs();
        for k in 0..n {
            let p = pivot_row(&a, n, k);
            if a[p * n + k].norm() <= tiny || a[p * n + k].norm() == 0.0 {
                return Err(Singular { column: k });
            }
            if p != k {
                swap_rows(&mut a, n, p, k);
                swap_rows(&mut b, n, p, k);
            }
            eliminate(&mut a, &mut b, n, k);
        }
        back_substitute(&a, &mut b, n);
        Ok(Self { n, data: b })
    }
}

/// Row index in `k..n` with the largest modulus in column `k`.
fn pivot_row(a: &[Complex64], n: usize, k: usize) -> usize {
    let mut p = k;
    for i in k + 1..n {
        if a[i * n + k].norm() > a[p * n + k].norm() {
            p = i;
        }
    }
    p
}

fn swap_rows(m: &mut [Complex64], n: usize, r1: usize, r2: usize) {
    for j in 0..n {
        m.swap(r1 * n + j, r2 * n + j);
    }
}

/// Eliminates column `k` below the pivot in `a` and applies it to `b`.
fn eliminate(a: &mut [Complex64], b: &mut [Complex64], n: usize, k: usize) {
    let pivot = a[k * n + k];
    for i in k + 1..n {
        let factor = a[i * n + k] / pivot;
        a[i * n + k] = Complex64::new(0.0, 0.0);
        for j in k + 1..n {
            let akj = a[k * n + j];
            a[i * n + j] -= factor * akj;
        }
        for j in 0..n {
            let bkj = b[k * n + j];
            b[i * n + j] -= factor * bkj;
        }
    }
}

/// Upper-triangular back substitution in place on every column of `b`.
fn back_substitute(a: &[Complex64], b: &mut [Complex64], n: usize) {
    for i in (0..n).rev() {
        let inv = Complex64::new(1.0, 0.0) / a[i * n + i];
        for j in 0..n {
            let mut acc = b[i * n + j];
            for k in i + 1..n {
                acc -= a[i * n + k] * b[k * n + j];
            }
            b[i * n + j] = acc * inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    #[test]
    fn solve_pivots() {
        // the leading entry is zero: [[0, 2], [4, 1]] x = [2, 5]
        let a = CMatrix::from_fn(2, |i, j| c([0.0, 2.0, 4.0, 1.0][2 * i + j], 0.0));
        let b = CMatrix::from_fn(2, |i, _| c([2.0, 5.0][i], 0.0));
        assert_eq!(
            a.solve(&b).unwrap(),
            CMatrix::from_fn(2, |_, _| c(1.0, 0.0))
        );
    }

    #[test]
    fn singular_is_reported() {
        let a = CMatrix::from_fn(2, |_, _| c(1.0, 0.0));
        assert_eq!(a.solve(&CMatrix::identity(2)), Err(Singular { column: 1 }));
        assert!(CMatrix::zeros(2).solve(&CMatrix::identity(2)).is_err());
    }
}
