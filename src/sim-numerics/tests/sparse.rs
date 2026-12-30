//! The sparse complex symmetric solve against dense solves, its
//! pivoting, checks and port matrix.

#![allow(clippy::unwrap_used, reason = "integration test crate")]

use std::f64::consts::PI;
use std::sync::Arc;

use sim_numerics::Complex64;
use sim_numerics::dense;
use sim_numerics::sparse::{
    Factorization, SparseColumns, SparseError, SymMatrix, SymPattern, SymbolicAnalysis,
};

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

/// Deterministic pseudo-random numbers in `[-1, 1)` (SplitMix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn complex(&mut self) -> Complex64 {
        let mut unit = || (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0;
        c(unit(), unit())
    }

    fn block(&mut self, len: usize) -> Vec<Complex64> {
        (0..len).map(|_| self.complex()).collect()
    }
}

fn matrix(n: usize, entries: &[(usize, usize, Complex64)]) -> SymMatrix {
    let pattern = SymPattern::from_entries(n, entries.iter().map(|e| (e.0, e.1))).unwrap();
    let mut a = SymMatrix::zeros(Arc::new(pattern));
    for &(i, j, v) in entries {
        a.add(i, j, v).unwrap();
    }
    a
}

/// `K − k² I` for the graph Laplacian `K` of a `side × side` grid with open
/// edges, `k²` complex. Its cavity modes are `4 − 2cos(πp/side) −
/// 2cos(πq/side)`.
fn cavity(side: usize, k2: Complex64) -> SymMatrix {
    let mut entries = Vec::new();
    for x in 0..side {
        for y in 0..side {
            let i = x * side + y;
            entries.push((i, i, -k2));
            for (j, inside) in [(i + side, x + 1 < side), (i + 1, y + 1 < side)] {
                if inside {
                    let one = c(1.0, 0.0);
                    entries.extend([(i, i, one), (j, j, one), (i, j, -one)]);
                }
            }
        }
    }
    matrix(side * side, &entries)
}

/// Random values, about nine entries a row, `shift` on the diagonal.
fn random_matrix(n: usize, shift: f64, seed: u64) -> SymMatrix {
    let mut rng = Random(seed);
    let mut entries = Vec::new();
    for i in 0..n {
        entries.push((i, i, rng.complex() + shift));
        for _ in 0..4 {
            let j = rng.next() as usize % n;
            if j != i {
                entries.push((i, j, rng.complex()));
            }
        }
    }
    matrix(n, &entries)
}

fn solve(a: &SymMatrix, b: &[Complex64], ncols: usize) -> Vec<Complex64> {
    let sym = SymbolicAnalysis::new(Arc::clone(a.pattern()), &[]).unwrap();
    let f = Factorization::new(&sym, a).unwrap();
    f.solve(b, ncols).unwrap()
}

/// Largest entry of `b − A x` over the largest of `b`.
fn residual(a: &SymMatrix, x: &[Complex64], b: &[Complex64]) -> f64 {
    let n = a.n();
    let largest = |v: &mut dyn Iterator<Item = f64>| v.fold(0.0, f64::max);
    let mut worst = 0.0f64;
    for (x, b) in x.chunks(n).zip(b.chunks(n)) {
        let mut ax = vec![c(0.0, 0.0); n];
        a.mul_vec(x, &mut ax).unwrap();
        worst = worst.max(largest(&mut ax.iter().zip(b).map(|(p, q)| (p - q).norm())));
    }
    worst / largest(&mut b.iter().map(|v| v.norm()))
}

fn failure(a: &SymMatrix) -> SparseError {
    let sym = SymbolicAnalysis::new(Arc::clone(a.pattern()), &[]).unwrap();
    Factorization::new(&sym, a).err().unwrap()
}

#[test]
fn a_pattern_merges_both_triangles_and_refuses_strays() {
    let outside = SymPattern::from_entries(3, [(0, 3)]).unwrap_err();
    assert!(matches!(
        outside,
        SparseError::OutOfBounds { column: 3, .. }
    ));
    let pattern = SymPattern::from_entries(3, [(0, 2), (2, 0), (1, 0)]).unwrap();
    assert_eq!(pattern.nnz_lower(), 5);
    let mut a = SymMatrix::zeros(Arc::new(pattern));
    assert_eq!(
        a.add(1, 2, c(1.0, 0.0)).unwrap_err(),
        SparseError::NotInPattern { row: 1, column: 2 }
    );
    a.add(2, 0, c(1.0, 2.0)).unwrap();
    a.add(0, 2, c(1.0, 0.0)).unwrap();
    let mut y = vec![c(0.0, 0.0); 3];
    a.mul_vec(&[c(1.0, 0.0), c(0.0, 0.0), c(0.0, 0.0)], &mut y)
        .unwrap();
    assert_eq!(y[2], c(2.0, 2.0));
}

#[test]
fn agrees_with_a_dense_solve() {
    let n = 60;
    let a = random_matrix(n, 3.0, 11);
    // the dense matrix, column by column from products with unit vectors
    let mut full = vec![c(0.0, 0.0); n * n];
    for j in 0..n {
        let mut unit = vec![c(0.0, 0.0); n];
        unit[j] = c(1.0, 0.0);
        a.mul_vec(&unit, &mut full[j * n..(j + 1) * n]).unwrap();
    }
    let b = Random(12).block(n);
    let want = dense::solve(full, b.clone(), n, 1).unwrap();
    for (x, w) in solve(&a, &b, 1).iter().zip(&want) {
        assert!((x - w).norm() < 1e-11, "{x} vs {w}");
    }
}

#[test]
fn residuals_are_small_near_a_resonance_too() {
    let side = 24;
    let mode = 2.0 - 2.0 * (PI / side as f64).cos();
    for k2 in [c(0.3, -0.003), c(mode * (1.0 + 1e-6), 0.0)] {
        let a = cavity(side, k2);
        let b = Random(3).block(3 * a.n());
        let x = solve(&a, &b, 3);
        // the solution grows as 1/distance to the mode
        let size = x.iter().map(|v| v.norm()).fold(1.0, f64::max);
        assert!(residual(&a, &x, &b) < 1e-13 * size, "k² = {k2}");
    }
}

/// `[[0, 1], [1, 0]]` has no `LDLᵀ` without pivoting, `[[δ, 1], [1, 1]]`
/// one with growth `1/δ`, and a leaf with a zero diagonal is eliminated
/// first.
#[test]
fn a_matrix_that_needs_pivoting_is_pivoted() {
    let one = c(1.0, 0.0);
    let swap = matrix(2, &[(0, 1, one)]);
    let growth = matrix(2, &[(0, 0, c(1e-15, 0.0)), (0, 1, one), (1, 1, one)]);
    let n = 300;
    let mut entries = vec![(n, 7, one)];
    entries.extend((0..n).map(|i| (i, i, c(3.0, 0.1 * i as f64 / n as f64))));
    entries.extend((0..n - 9).map(|i| (i, i + 9, c(-0.7, 0.2))));
    let leaf = matrix(n + 1, &entries);
    for a in [swap, growth, leaf] {
        let b = Random(5).block(21 * a.n());
        assert!(residual(&a, &solve(&a, &b, 21), &b) < 1e-13);
    }
}

#[test]
fn singular_matrices_are_errors() {
    // the constant is in the null space of the open grid
    let floating = failure(&cavity(8, c(0.0, 0.0)));
    assert!(
        matches!(floating, SparseError::Singular { .. }),
        "{floating:?}"
    );
    // an isolated unknown with a zero diagonal
    let three = [
        (0, 0, c(2.0, 0.0)),
        (0, 1, c(1.0, 1.0)),
        (1, 1, c(3.0, 0.0)),
    ];
    failure(&matrix(3, &three));
}

/// Conductances across twelve decades (a floating body held only by a
/// capacitance) are not a singular matrix: the check scales by the diagonal.
#[test]
fn widely_scaled_unknowns_are_not_singular() {
    let entries: Vec<_> = (0..40)
        .map(|i| (i, i, c(10f64.powi(i as i32 / 2 - 15), 0.0)))
        .collect();
    let a = matrix(40, &entries);
    let b = vec![c(1.0, 0.0); 40];
    assert!(residual(&a, &solve(&a, &b, 1), &b) < 1e-14);
}

#[test]
fn another_pattern_or_length_is_refused() {
    let a = cavity(4, c(0.3, -0.1));
    let other = SymbolicAnalysis::new(Arc::clone(cavity(5, c(0.3, 0.0)).pattern()), &[]).unwrap();
    let e = Factorization::new(&other, &a).err().unwrap();
    assert_eq!(e, SparseError::PatternMismatch);
    let sym = SymbolicAnalysis::new(Arc::clone(a.pattern()), &[]).unwrap();
    let f = Factorization::new(&sym, &a).unwrap();
    assert!(f.solve(&[c(1.0, 0.0); 3], 1).is_err());
    let short = SparseColumns::new(3, &[vec![(0, c(1.0, 0.0))]]).unwrap();
    assert!(f.port_matrix(&short).is_err());
    assert!(SparseColumns::new(3, &[vec![(3, c(1.0, 0.0))]]).is_err());
}

/// The port matrix is `Bᵀ` times the solution for `B`, symmetric, and the
/// same bits every time.
#[test]
fn a_port_matrix_agrees_with_the_solution() {
    let a = cavity(28, c(0.3, -0.003));
    let (n, p) = (a.n(), 45);
    let mut rng = Random(11);
    let columns: Vec<Vec<(usize, Complex64)>> = (0..p)
        .map(|p| {
            let r = (p * 7919) % (n - 3);
            (0..3).map(|i| (r + i, rng.complex())).collect()
        })
        .collect();
    let b = SparseColumns::new(n, &columns).unwrap();
    let sym = SymbolicAnalysis::new(Arc::clone(a.pattern()), &[]).unwrap();
    let f = Factorization::new(&sym, &a).unwrap();
    let z = f.port_matrix(&b).unwrap();
    let want = b.transpose_times(&f.solve(&b.to_dense(), p).unwrap(), p);
    let size = want.iter().map(|v| v.norm()).fold(0.0, f64::max);
    for i in 0..p {
        for j in 0..p {
            assert_eq!(z[i * p + j], z[j * p + i]);
            assert!((z[i * p + j] - want[i * p + j]).norm() < 1e-13 * size);
        }
    }
    let again = Factorization::new(&sym, &a).unwrap();
    assert_eq!(again.port_matrix(&b).unwrap(), z);
}

#[test]
fn lent_pool_matches_single_thread_for_new_refactor_solve_and_port_matrix() {
    use sim_numerics::sparse::{current_pool, with_lent_threads, with_pool};
    let a = cavity(50, c(0.3, -0.003));
    let a2 = cavity(50, c(0.45, -0.005));
    let (n, p) = (a.n(), 8);
    let mut rng = Random(29);
    let cols: Vec<Vec<(usize, Complex64)>> = (0..p)
        .map(|k| {
            vec![
                ((k * 311) % n, c(1.0, 0.0)),
                (((k + 1) * 521) % n, rng.complex()),
            ]
        })
        .collect();
    let b = SparseColumns::new(n, &cols).unwrap();
    let rhs = Random(31).block(2 * n);
    let sym = SymbolicAnalysis::new(Arc::clone(a.pattern()), &[]).unwrap();

    let run = |threads: usize| {
        with_pool(threads, || {
            let pool = current_pool();
            with_lent_threads(&pool, threads, || {
                let mut f = Factorization::new(&sym, &a).unwrap();
                let x1 = f.solve(&rhs, 2).unwrap();
                let z1 = f.port_matrix(&b).unwrap();
                f.refactor(&sym, &a2).unwrap();
                let x2 = f.solve(&rhs, 2).unwrap();
                let z2 = f.port_matrix(&b).unwrap();
                (x1, z1, x2, z2)
            })
        })
    };

    let (x1_1, z1_1, x2_1, z2_1) = run(1);
    for t in [2usize, 8] {
        let (x1, z1, x2, z2) = run(t);
        for (got, want) in [(&x1, &x1_1), (&z1, &z1_1), (&x2, &x2_1), (&z2, &z2_1)] {
            let scale = want.iter().map(|v| v.norm()).fold(1.0, f64::max);
            for (g, w) in got.iter().zip(want.iter()) {
                assert!((g - w).norm() <= 1e-13 * scale, "t={t}: {g} vs {w}");
            }
        }
    }
}
