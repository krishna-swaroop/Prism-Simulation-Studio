//! Errors of the sparse solve.

/// Why an assembly, factorisation or solve failed.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SparseError {
    /// An index is outside the `n × n` matrix.
    #[error("entry ({row}, {column}) is outside the {n}x{n} matrix")]
    OutOfBounds {
        /// Row index.
        row: usize,
        /// Column index.
        column: usize,
        /// Matrix dimension.
        n: usize,
    },
    /// An entry is not part of the fixed sparsity pattern.
    #[error("entry ({row}, {column}) is not in the sparsity pattern")]
    NotInPattern {
        /// Row index.
        row: usize,
        /// Column index.
        column: usize,
    },
    /// Two objects that must share one pattern do not.
    #[error("sparsity pattern differs from the one analysed")]
    PatternMismatch,
    /// A vector or block has the wrong length.
    #[error("expected length {expected}, found {found}")]
    Dimension {
        /// Required length.
        expected: usize,
        /// Supplied length.
        found: usize,
    },
    /// The estimated reciprocal condition number is that of a singular matrix.
    #[error("matrix is singular to working precision (estimated rcond {rcond:e})")]
    Singular {
        /// Estimated reciprocal 1-norm condition number.
        rcond: f64,
    },
    /// A probe solve's backward error exceeds the bound of a stable method.
    #[error("factorisation is numerically broken: backward error {backward_error:e} > {bound:e}")]
    NumericallyBroken {
        /// Measured normwise backward error.
        backward_error: f64,
        /// The bound.
        bound: f64,
    },
    /// The backend reported an error (a zero pivot, structural singularity).
    #[error("sparse backend: {0}")]
    Backend(String),
}
