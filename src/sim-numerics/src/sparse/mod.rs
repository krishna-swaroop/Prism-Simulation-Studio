//! Sparse complex symmetric solves.
//!
//! The frequency-domain systems of the PI engines are complex symmetric
//! (`A = Aᵀ`, not Hermitian). The pieces:
//!
//! - [`SymPattern`] and [`SymMatrix`]: a fixed symmetric sparsity pattern and
//!   values added into it. Only one triangle is stored, so the matrix is
//!   symmetric by construction.
//! - [`SymbolicAnalysis`]: the fill-reducing ordering (approximate minimum
//!   fill) and the factor structure, computed once per pattern and shared by
//!   every frequency.
//! - [`Factorization`]: one matrix's factor, with a block (multi-column)
//!   solve and the port matrix of sparse right-hand sides
//!   ([`SparseColumns`], port excitations).
//!
//! # Factorisation
//!
//! [rslab](https://github.com/milanofthe/rslab)'s supernodal complex
//! symmetric `LDLᵀ`: the matrix is scaled by its largest entries and
//! pivoted within each supernode (Bunch–Kaufman). A supernode with no pivot
//! left is an error, never a changed matrix.
//!
//! # Checks
//!
//! After every factorisation one fixed pseudo-random right-hand side is
//! solved.
//!
//! - The normwise backward error, `‖b − A x‖∞ / (‖A‖∞ ‖x‖∞ + ‖b‖∞)`, must
//!   not exceed `γ_3n = 3nu/(1−3nu)` (`u` the unit roundoff; Higham,
//!   *Accuracy and Stability of Numerical Algorithms*, 2nd ed., Thm 9.4 and
//!   §9.4). A stable factorisation stays well inside it; one that exceeds it
//!   has suffered element growth ([`SparseError::NumericallyBroken`]).
//! - `‖x‖₁ / ‖b‖₁` is a lower bound on `‖A⁻¹‖₁`, short of it by about `√n`
//!   where one mode is near singular (the share of a random vector along it),
//!   so `1 / (‖A‖₁ · bound)` is an upper bound on the reciprocal condition
//!   number. Below `√n u` the matrix is taken as singular to working
//!   precision ([`SparseError::Singular`]).
//!   It is taken on `D A D` with `D = diag(|aᵢᵢ|)^{-1/2}`, so unknowns that
//!   differ widely in scale (a floating conductor's potential held only by
//!   its capacitance) do not count as a singular matrix.
//!
//! # Determinism and parallelism
//!
//! Everything runs on the calling thread, so results are bit-identical from
//! run to run; the sweep solves several frequencies at once instead. rslab's
//! own threads split the updates inside large supernodes, which changes the
//! last digits with the thread count.

mod check;
mod columns;
mod error;
mod factor;
mod pattern;

pub use columns::SparseColumns;
pub use error::SparseError;
pub use factor::{Factorization, Pool, SymbolicAnalysis};
pub use pattern::{SymMatrix, SymPattern};
