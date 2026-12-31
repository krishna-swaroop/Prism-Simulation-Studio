//! Dense products and factors on a stated number of threads. The library's
//! own operators would start threads of their own on every one of ours.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::linalg::evd;
use faer::linalg::lu::partial_pivoting as lu;
use faer::linalg::matmul::matmul;
use faer::{Accum, Conj, Mat, MatMut, Par, Spec};
use sim_numerics::Complex64;

pub(super) fn par(threads: usize) -> Par {
    if threads > 1 {
        Par::rayon(threads)
    } else {
        Par::Seq
    }
}

/// `aᵀ b`.
pub(super) fn times(a: &Mat<f64>, b: &Mat<f64>, threads: usize) -> Mat<f64> {
    let mut to = Mat::zeros(a.ncols(), b.ncols());
    matmul(
        to.as_mut(),
        Accum::Replace,
        a.transpose(),
        b,
        1.0,
        par(threads),
    );
    to
}

/// `a b`.
pub(super) fn product(a: &Mat<f64>, b: &Mat<f64>, threads: usize) -> Mat<f64> {
    let mut to = Mat::zeros(a.nrows(), b.ncols());
    matmul(to.as_mut(), Accum::Replace, a, b, 1.0, par(threads));
    to
}

/// `to += a b`.
pub(super) fn add_product(to: MatMut<'_, f64>, a: &Mat<f64>, b: &Mat<f64>, threads: usize) {
    matmul(to, Accum::Add, a, b, 1.0, par(threads));
}

/// `to += k aᵀ b`, on this thread.
pub(super) fn add(to: &mut Mat<f64>, a: &Mat<f64>, b: &Mat<f64>, k: f64) {
    matmul(to.as_mut(), Accum::Add, a.transpose(), b, k, Par::Seq);
}

/// The values, growing, and vectors of the symmetric matrix of which `m` holds
/// the lower triangle.
pub(super) fn eigen(m: &Mat<f64>, threads: usize) -> Result<(Vec<f64>, Mat<f64>), String> {
    let (n, par) = (m.nrows(), par(threads));
    let mut s = faer::Col::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let yes = evd::ComputeEigenvectors::Yes;
    let size = evd::self_adjoint_evd_scratch::<f64>(n, yes, par, Spec::default());
    let mut memory = MemBuffer::new(size);
    evd::self_adjoint_evd(
        m.as_ref(),
        s.as_mut().as_diagonal_mut(),
        Some(u.as_mut()),
        par,
        MemStack::new(&mut memory),
        Spec::default(),
    )
    .map_err(|e| format!("{e:?}"))?;
    Ok((s.iter().copied().collect(), u))
}

/// The Cholesky factor in place of a symmetric matrix.
pub(super) fn lower(q: &mut Mat<f64>, threads: usize) -> Result<(), String> {
    use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
    let par = par(threads);
    let size = cholesky_in_place_scratch::<f64>(q.nrows(), par, Spec::default());
    let mut memory = MemBuffer::new(size);
    cholesky_in_place(
        q.as_mut(),
        LltRegularization::default(),
        par,
        MemStack::new(&mut memory),
        Spec::default(),
    )
    .map(|_| ())
    .map_err(|e| format!("{e:?}"))
}

/// `a⁻¹ b` on this thread; `a` is overwritten.
pub(super) fn solve(a: &mut Mat<Complex64>, b: &Mat<Complex64>) -> Mat<Complex64> {
    let n = a.nrows();
    let (mut to, mut back) = (vec![0usize; n], vec![0usize; n]);
    let mut x = b.clone();
    let factor =
        lu::factor::lu_in_place_scratch::<usize, Complex64>(n, n, Par::Seq, Spec::default());
    let solve = lu::solve::solve_in_place_scratch::<usize, Complex64>(n, b.ncols(), Par::Seq);
    let mut memory = MemBuffer::new(factor.or(solve));
    let stack = MemStack::new(&mut memory);
    let (_, rows) = lu::factor::lu_in_place(
        a.as_mut(),
        &mut to,
        &mut back,
        Par::Seq,
        stack,
        Spec::default(),
    );
    let (l, u) = (a.as_ref(), a.as_ref());
    lu::solve::solve_in_place_with_conj(l, u, rows, Conj::No, x.as_mut(), Par::Seq, stack);
    x
}
