//! Sparse complex symmetric solves.
//!
//! The frequency-domain systems of the PI engines are complex symmetric
//! (`A = Aᵀ`, not Hermitian). The pieces:
//!
//! - [`SymPattern`] and [`SymMatrix`]: a fixed symmetric sparsity pattern and
//!   values added into it. Only one triangle is stored, so the matrix is
//!   symmetric by construction.
//! - [`SymbolicAnalysis`]: the fill-reducing ordering (AMD for small graphs,
//!   nested dissection for larger ones) and the factor structure, computed once
//!   per pattern and shared by every frequency.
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
//! solved and checked in the symmetrically row-equilibrated frame
//! `(D A D)(D⁻¹ x) = D b`, where `dᵢ = (maxⱼ |aᵢⱼ|)^{-1/2}` (one-pass
//! infinity-norm equilibration, matching `rslab`'s scaling and remaining
//! well-scaled on weak- or zero-diagonal saddle-point rows where
//! `|aᵢᵢ| ≪ maxⱼ |aᵢⱼ|`).
//!
//! - The equilibrated normwise backward error
//!   `‖D(b − A x)‖∞ / (‖D A D‖∞ ‖D⁻¹ x‖∞ + ‖D b‖∞)` is compared against
//!   `γ_3n = 3nu/(1−3nu)` (`u` the unit roundoff; Higham, *Accuracy and
//!   Stability of Numerical Algorithms*, 2nd ed., Thm 9.4 and §9.4).
//!   If the unrefined solve exceeds `γ_3n` (which can happen with modest
//!   Bunch–Kaufman pivot growth or multi-hop scaling mismatch), one step of
//!   fixed-precision iterative refinement is run on the probe and checked
//!   against the stricter row-degree bound `γ_{3p}` (`p = max(max_deg, 10)`
//!   capped at `n`, Higham Thm 12.1 / §12.1): a healthy factor refines to
//!   working-precision roundoff, while a factor with real element growth or
//!   corrupted pivots still fails ([`SparseError::NumericallyBroken`]).
//! - `‖D⁻¹ x‖₁ / ‖D b‖₁` is a lower bound on `‖(D A D)⁻¹‖₁`, short of it by
//!   about `√n` where one mode is near singular (the share of a random vector
//!   along it), so `1 / (‖D A D‖∞ · bound)` is an upper bound on the
//!   reciprocal condition number. Below `√n u` the matrix is taken as singular
//!   to working precision ([`SparseError::Singular`]). Evaluating it on
//!   `D A D` ensures unknowns that differ widely in scale (such as a floating
//!   conductor held only by its capacitance) do not count as singular.
//!
//! # Determinism and parallelism
//!
//! Each factorisation runs on the calling thread or on a lent thread pool
//! ([`with_pool`], [`with_lent_threads`]). Both tree-level and supernode
//! kernel parallelism are enabled so memory-limited large boards utilize inner
//! threads on large fronts; the sweep also solves independent frequencies in
//! parallel. Sums run in any order, so two runs agree to rounding, not bit for
//! bit.

mod check;
mod columns;
mod error;
mod factor;
mod gpu;
mod pattern;

pub use columns::SparseColumns;
pub use error::SparseError;
pub use factor::{
    Factorization, LentPool, SymbolicAnalysis, current_pool, with_lent_threads, with_pool,
};
pub use gpu::{
    GpuBatchSolver, GpuMemoryEstimate, gpu_available, gpu_device_buffer_bytes,
    gpu_free_memory_bytes, gpu_host_buffer_bytes, gpu_shared_memory,
};
pub use pattern::{SymMatrix, SymPattern};
