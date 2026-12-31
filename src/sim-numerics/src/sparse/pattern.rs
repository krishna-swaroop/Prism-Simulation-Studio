//! A fixed symmetric sparsity pattern and complex symmetric values on it.

use std::sync::Arc;

use rslab::CscMatrix;

use super::SparseError;
use crate::Complex64;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// The sparsity pattern of an `n × n` symmetric matrix.
///
/// Stored as the lower triangle in compressed columns (column `j` holds the
/// sorted rows `i ≥ j`); every diagonal entry is present, first in its
/// column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymPattern {
    n: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
}

impl SymPattern {
    /// Builds the pattern of an `n × n` symmetric matrix from entry
    /// positions. `(i, j)` and `(j, i)` name the same entry; duplicates are
    /// merged; the diagonal is always included.
    ///
    /// # Errors
    /// [`SparseError::OutOfBounds`] if an index is `≥ n`.
    pub fn from_entries(
        n: usize,
        entries: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<Self, SparseError> {
        const HUB_DEDUP: usize = 4096;
        let mut cols: Vec<Vec<usize>> = (0..n).map(|d| vec![d]).collect();
        let mut next_dedup = vec![HUB_DEDUP; n];
        for (row, column) in entries {
            if row >= n || column >= n {
                return Err(SparseError::OutOfBounds { row, column, n });
            }
            let (c, r) = (row.min(column), row.max(column));
            let col = &mut cols[c];
            col.push(r);
            if col.len() >= next_dedup[c] {
                col.sort_unstable();
                col.dedup();
                next_dedup[c] = (col.len() * 2).max(HUB_DEDUP);
            }
        }
        let mut col_ptr = Vec::with_capacity(n + 1);
        col_ptr.push(0);
        let mut total = 0usize;
        for col in &mut cols {
            col.sort_unstable();
            col.dedup();
            total += col.len();
            col_ptr.push(total);
        }
        let mut row_idx = Vec::with_capacity(total);
        for col in cols {
            row_idx.extend(col);
        }
        Ok(Self {
            n,
            col_ptr,
            row_idx,
        })
    }

    /// Dimension `n`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// Stored (lower-triangle) entries.
    #[must_use]
    pub fn nnz_lower(&self) -> usize {
        self.row_idx.len()
    }

    /// Lower-triangle column pointers (length `n + 1`).
    #[must_use]
    pub fn col_ptr(&self) -> &[usize] {
        &self.col_ptr
    }

    /// Lower-triangle row indices, sorted within each column.
    #[must_use]
    pub fn row_idx(&self) -> &[usize] {
        &self.row_idx
    }

    /// The value slot of entry `(i, j)` (same as `(j, i)`), if present.
    #[must_use]
    pub fn slot(&self, i: usize, j: usize) -> Option<usize> {
        let (row, column) = (i.max(j), i.min(j));
        if row >= self.n {
            return None;
        }
        let start = self.col_ptr[column];
        self.row_idx[start..self.col_ptr[column + 1]]
            .binary_search(&row)
            .ok()
            .map(|offset| start + offset)
    }

    fn checked_slot(&self, row: usize, column: usize) -> Result<usize, SparseError> {
        if row >= self.n || column >= self.n {
            return Err(SparseError::OutOfBounds {
                row,
                column,
                n: self.n,
            });
        }
        self.slot(row, column)
            .ok_or(SparseError::NotInPattern { row, column })
    }
}

/// A complex symmetric matrix on a fixed [`SymPattern`]; one value per
/// lower-triangle slot.
#[derive(Clone, Debug)]
pub struct SymMatrix {
    pattern: Arc<SymPattern>,
    a: CscMatrix<Complex64>,
}

impl SymMatrix {
    /// The zero matrix on `pattern`.
    #[must_use]
    pub fn zeros(pattern: Arc<SymPattern>) -> Self {
        let a = CscMatrix {
            n: pattern.n,
            col_ptr: pattern.col_ptr.clone(),
            row_idx: pattern.row_idx.clone(),
            values: vec![ZERO; pattern.nnz_lower()],
        };
        Self { pattern, a }
    }

    /// Resets all stored values to zero, keeping the pattern and buffers.
    pub fn clear(&mut self) {
        self.a.values.fill(ZERO);
    }

    /// Adds `value` to entry `(row, column)` (and so to `(column, row)`).
    ///
    /// # Errors
    /// [`SparseError::OutOfBounds`] or [`SparseError::NotInPattern`].
    pub fn add(&mut self, row: usize, column: usize, value: Complex64) -> Result<(), SparseError> {
        let slot = self.pattern.checked_slot(row, column)?;
        self.a.values[slot] += value;
        Ok(())
    }

    /// The pattern.
    #[must_use]
    pub fn pattern(&self) -> &Arc<SymPattern> {
        &self.pattern
    }

    /// Dimension `n`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.pattern.n()
    }

    /// Lower-triangle values, in pattern slot order.
    #[must_use]
    pub fn values(&self) -> &[Complex64] {
        &self.a.values
    }

    /// Mutable lower-triangle values, in pattern slot order.
    pub fn values_mut(&mut self) -> &mut [Complex64] {
        &mut self.a.values
    }

    /// `y = A x`.
    ///
    /// # Errors
    /// [`SparseError::Dimension`] if `x` or `y` is not of length `n`.
    pub fn mul_vec(&self, x: &[Complex64], y: &mut [Complex64]) -> Result<(), SparseError> {
        let n = self.n();
        check_len(x.len(), n)?;
        check_len(y.len(), n)?;
        y.fill(ZERO);
        let p = &self.pattern;
        for j in 0..n {
            let xj = x[j];
            let mut yj = ZERO;
            for slot in p.col_ptr[j]..p.col_ptr[j + 1] {
                let i = p.row_idx[slot];
                let a = self.a.values[slot];
                if i == j {
                    yj += a * xj;
                } else {
                    y[i] += a * xj;
                    yj += a * x[i];
                }
            }
            y[j] += yj;
        }
        Ok(())
    }

    /// `‖A‖∞` (equal to `‖A‖₁` by symmetry), with `|z|` the modulus.
    #[must_use]
    pub fn norm_inf(&self) -> f64 {
        let n = self.n();
        let p = &self.pattern;
        let mut sums = vec![0.0f64; n];
        for j in 0..n {
            for slot in p.col_ptr[j]..p.col_ptr[j + 1] {
                let i = p.row_idx[slot];
                let a = self.a.values[slot].norm();
                sums[j] += a;
                if i != j {
                    sums[i] += a;
                }
            }
        }
        sums.into_iter().fold(0.0, f64::max)
    }

    /// The matrix as rslab takes it.
    pub(crate) fn csc(&self) -> &CscMatrix<Complex64> {
        &self.a
    }
}

pub(crate) fn check_len(found: usize, expected: usize) -> Result<(), SparseError> {
    if found == expected {
        Ok(())
    } else {
        Err(SparseError::Dimension { expected, found })
    }
}
