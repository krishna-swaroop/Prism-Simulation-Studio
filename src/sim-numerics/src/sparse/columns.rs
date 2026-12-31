//! Sparse right-hand sides (port excitations).

use rslab::SparseRhs;

use super::SparseError;
use crate::Complex64;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// An `n × ncols` matrix stored by sparse columns: column `c` is a list of
/// `(row, value)` pairs. Port excitations are of this kind: a port's
/// right-hand side is nonzero only on the few unknowns of its pads.
/// Repeated rows within a column add up.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseColumns {
    rhs: SparseRhs<Complex64>,
}

impl SparseColumns {
    /// Builds `n`-row columns from `(row, value)` lists.
    ///
    /// # Errors
    /// [`SparseError::OutOfBounds`] if a row is `≥ n`.
    pub fn new(n: usize, columns: &[Vec<(usize, Complex64)>]) -> Result<Self, SparseError> {
        let mut col_ptr = Vec::with_capacity(columns.len() + 1);
        col_ptr.push(0);
        let mut rows = Vec::new();
        let mut values = Vec::new();
        for (c, column) in columns.iter().enumerate() {
            for &(row, value) in column {
                if row >= n {
                    return Err(SparseError::OutOfBounds { row, column: c, n });
                }
                rows.push(row);
                values.push(value);
            }
            col_ptr.push(rows.len());
        }
        let rhs = SparseRhs::new(n, col_ptr, rows, values)?;
        Ok(Self { rhs })
    }

    /// Rows `n`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.rhs.n()
    }

    /// Columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.rhs.ncols()
    }

    /// Column `c`: its rows and values.
    ///
    /// # Panics
    /// If `c ≥ ncols`.
    #[must_use]
    pub fn column(&self, c: usize) -> (&[usize], &[Complex64]) {
        self.rhs.column(c)
    }

    /// The dense column-major `n × ncols` matrix.
    #[must_use]
    pub fn to_dense(&self) -> Vec<Complex64> {
        self.rhs.to_dense()
    }

    /// `Bᵀ X` (row-major `ncols × k`) for dense column-major `X` (`n × k`).
    /// Transpose, not conjugate transpose.
    #[must_use]
    pub fn transpose_times(&self, x: &[Complex64], k: usize) -> Vec<Complex64> {
        let p = self.ncols();
        let n = self.n();
        let mut out = vec![ZERO; p * k];
        for i in 0..p {
            let (rows, values) = self.column(i);
            for j in 0..k {
                let xj = &x[j * n..(j + 1) * n];
                out[i * k + j] = rows.iter().zip(values).map(|(&r, &v)| v * xj[r]).sum();
            }
        }
        out
    }

    /// The underlying rslab sparse right-hand side.
    pub(crate) fn as_rslab(&self) -> &SparseRhs<Complex64> {
        &self.rhs
    }
}
