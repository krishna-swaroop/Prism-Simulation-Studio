//! Polynomials of degree at most 4 in reference coordinates `(ξ, η)`, the
//! six-node (P2) basis, and element integrals from monomial moments.
//!
//! A piece of an element is described by its moments about a centre `c`
//! (a point on one of its loops, in reference coordinates):
//! `μ_ab = ∫ (ξ − c_ξ)^a (η − c_η)^b`. Every integrand of the P2 mass and
//! stiffness matrices is a polynomial of degree ≤ 4, so the matrices are
//! exact linear combinations of the moments. The basis is re-expanded about
//! `c` before the products are taken, so the entries of a tiny piece far
//! from the reference origin are computed without cancellation.

use std::sync::OnceLock;

/// Degree bound plus one.
pub const D: usize = 5;
/// `p[a][b]` is the coefficient of `ξ^a η^b`; entries with `a + b > 4`
/// stay zero.
pub type Poly = [[f64; D]; D];

/// Local node order: vertices 0, 1, 2, then the mid-edge nodes of edges
/// (0,1), (1,2), (2,0).
pub const REF_NODES: [[f64; 2]; 6] = [
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.0],
    [0.5, 0.0],
    [0.5, 0.5],
    [0.0, 0.5],
];

#[must_use]
pub fn mul(p: &Poly, q: &Poly) -> Poly {
    let mut r = [[0.0; D]; D];
    for a in 0..D {
        for b in 0..D - a {
            if p[a][b] == 0.0 {
                continue;
            }
            for c in 0..D - a - b {
                for d in 0..D - a - b - c {
                    r[a + c][b + d] += p[a][b] * q[c][d];
                }
            }
        }
    }
    r
}

#[must_use]
pub fn dxi(p: &Poly) -> Poly {
    let mut r = [[0.0; D]; D];
    for a in 1..D {
        for b in 0..D - a {
            r[a - 1][b] = p[a][b] * a as f64;
        }
    }
    r
}

#[must_use]
pub fn deta(p: &Poly) -> Poly {
    let mut r = [[0.0; D]; D];
    for a in 0..D {
        for b in 1..D - a {
            r[a][b - 1] = p[a][b] * b as f64;
        }
    }
    r
}

fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
}

/// `q(x, y) = p(c_ξ + x, c_η + y)`.
#[must_use]
pub fn shift(p: &Poly, c: [f64; 2]) -> Poly {
    let mut r = [[0.0; D]; D];
    for a in 0..D {
        for b in 0..D - a {
            if p[a][b] == 0.0 {
                continue;
            }
            for i in 0..=a {
                let ci = binomial(a, i) * c[0].powi((a - i) as i32);
                for j in 0..=b {
                    r[i][j] += p[a][b] * ci * binomial(b, j) * c[1].powi((b - j) as i32);
                }
            }
        }
    }
    r
}

#[must_use]
pub fn eval(p: &Poly, x: f64, y: f64) -> f64 {
    let mut s = 0.0;
    let mut xa = 1.0;
    for row in p {
        let mut yb = 1.0;
        for &c in row {
            s += c * xa * yb;
            yb *= y;
        }
        xa *= x;
    }
    s
}

/// `Σ p_ab μ_ab`: the integral of `p` (expanded about the moments' centre).
#[must_use]
pub fn integrate(p: &Poly, m: &Poly) -> f64 {
    let mut s = 0.0;
    for a in 0..D {
        for b in 0..D - a {
            s += p[a][b] * m[a][b];
        }
    }
    s
}

fn factorial(n: usize) -> f64 {
    (1..=n).fold(1.0, |acc, k| acc * k as f64)
}

/// Moments of the whole reference triangle about the origin:
/// `a! b! / (a + b + 2)!`.
#[must_use]
pub fn full_moments() -> Poly {
    let mut m = [[0.0; D]; D];
    for a in 0..D {
        for b in 0..D - a {
            m[a][b] = factorial(a) * factorial(b) / factorial(a + b + 2);
        }
    }
    m
}

fn linear(c: f64, x: f64, y: f64) -> Poly {
    let mut p = [[0.0; D]; D];
    p[0][0] = c;
    p[1][0] = x;
    p[0][1] = y;
    p
}

fn scale(p: &Poly, s: f64) -> Poly {
    p.map(|row| row.map(|v| v * s))
}

fn sub(p: &Poly, q: &Poly) -> Poly {
    let mut r = *p;
    for a in 0..D {
        for b in 0..D {
            r[a][b] -= q[a][b];
        }
    }
    r
}

/// The six P2 basis functions on the reference triangle.
#[must_use]
pub fn basis() -> &'static [Poly; 6] {
    static BASIS: OnceLock<[Poly; 6]> = OnceLock::new();
    BASIS.get_or_init(|| {
        let one = linear(1.0, 0.0, 0.0);
        let l = [
            linear(1.0, -1.0, -1.0),
            linear(0.0, 1.0, 0.0),
            linear(0.0, 0.0, 1.0),
        ];
        let vertex = |li: &Poly| mul(li, &sub(&scale(li, 2.0), &one));
        let edge = |a: &Poly, b: &Poly| scale(&mul(a, b), 4.0);
        [
            vertex(&l[0]),
            vertex(&l[1]),
            vertex(&l[2]),
            edge(&l[0], &l[1]),
            edge(&l[1], &l[2]),
            edge(&l[2], &l[0]),
        ]
    })
}

/// The basis values at a reference point.
#[must_use]
pub fn basis_at(x: f64, y: f64) -> [f64; 6] {
    let b = basis();
    std::array::from_fn(|i| eval(&b[i], x, y))
}

/// Exact integrals of the P2 basis over one piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElementIntegrals {
    /// `∫ φ_i φ_j`.
    pub mass: [[f64; 6]; 6],
    /// `∫ ∂_ξ φ_i ∂_ξ φ_j`, `∫ ∂_ξ φ_i ∂_η φ_j`, `∫ ∂_η φ_i ∂_η φ_j`.
    pub stiff: [[[f64; 6]; 6]; 3],
    /// `∫ φ_i`.
    pub lin: [f64; 6],
}

/// Integrals over a piece given its moments `m` about `centre`.
#[must_use]
pub fn element_integrals(centre: [f64; 2], m: &Poly) -> ElementIntegrals {
    let phi: [Poly; 6] = basis().map(|p| shift(&p, centre));
    let gx: [Poly; 6] = phi.map(|p| dxi(&p));
    let gy: [Poly; 6] = phi.map(|p| deta(&p));
    let mut out = ElementIntegrals {
        mass: [[0.0; 6]; 6],
        stiff: [[[0.0; 6]; 6]; 3],
        lin: [0.0; 6],
    };
    for i in 0..6 {
        out.lin[i] = integrate(&phi[i], m);
        for j in 0..6 {
            if j >= i {
                let v = integrate(&mul(&phi[i], &phi[j]), m);
                out.mass[i][j] = v;
                out.mass[j][i] = v;
                let xx = integrate(&mul(&gx[i], &gx[j]), m);
                out.stiff[0][i][j] = xx;
                out.stiff[0][j][i] = xx;
                let yy = integrate(&mul(&gy[i], &gy[j]), m);
                out.stiff[2][i][j] = yy;
                out.stiff[2][j][i] = yy;
            }
            out.stiff[1][i][j] = integrate(&mul(&gx[i], &gy[j]), m);
        }
    }
    out
}

/// The whole reference triangle.
#[must_use]
pub fn full_element() -> &'static ElementIntegrals {
    static FULL: OnceLock<ElementIntegrals> = OnceLock::new();
    FULL.get_or_init(|| element_integrals([0.0, 0.0], &full_moments()))
}

/// Physical mass and stiffness of a piece: `|det J|` times the reference
/// integrals, the stiffness through `G = J⁻¹ J⁻ᵀ`.
#[must_use]
pub fn physical(
    ints: &ElementIntegrals,
    det: f64,
    jinv: &[[f64; 2]; 2],
) -> ([[f64; 6]; 6], [[f64; 6]; 6]) {
    let g = |r: usize, s: usize| jinv[r][0] * jinv[s][0] + jinv[r][1] * jinv[s][1];
    let (g00, g01, g11) = (g(0, 0), g(0, 1), g(1, 1));
    let a = det.abs();
    let mut k = [[0.0; 6]; 6];
    let mut m = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            k[i][j] = a
                * (g00 * ints.stiff[0][i][j]
                    + g01 * (ints.stiff[1][i][j] + ints.stiff[1][j][i])
                    + g11 * ints.stiff[2][i][j]);
            m[i][j] = a * ints.mass[i][j];
        }
    }
    (k, m)
}

/// Gauss–Legendre nodes and weights on `[0, 1]`.
#[must_use]
pub fn gauss01(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        // Newton on P_n from the Chebyshev guess.
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, z);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
            let step = p1 / dp;
            z -= step;
            if step.abs() < 1e-16 {
                break;
            }
        }
        x.push((1.0 - z) / 2.0);
        w.push(1.0 / ((1.0 - z * z) * dp * dp));
    }
    (x, w)
}

/// The rules the cut kernel uses: 3 points on segments, 12 per
/// sub-arc.
#[must_use]
pub fn gauss3() -> &'static (Vec<f64>, Vec<f64>) {
    static G: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    G.get_or_init(|| gauss01(3))
}

#[must_use]
pub fn gauss12() -> &'static (Vec<f64>, Vec<f64>) {
    static G: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    G.get_or_init(|| gauss01(12))
}

/// Adds the Green's-theorem contribution of quadrature points
/// `(ξ, η, w dη)` to moments about `c`:
/// `μ_ab += w (ξ − c_ξ)^(a+1) (η − c_η)^b / (a + 1)`.
pub fn add_green(m: &mut Poly, c: [f64; 2], xi: f64, eta: f64, w: f64) {
    let (x, y) = (xi - c[0], eta - c[1]);
    let mut xp = [0.0; D + 1];
    let mut yp = [0.0; D];
    xp[0] = 1.0;
    yp[0] = 1.0;
    for k in 1..=D {
        xp[k] = xp[k - 1] * x;
    }
    for k in 1..D {
        yp[k] = yp[k - 1] * y;
    }
    for a in 0..D {
        let f = w * xp[a + 1] / (a + 1) as f64;
        for b in 0..D - a {
            m[a][b] += f * yp[b];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basis_is_nodal_and_sums_to_one() {
        for (i, n) in REF_NODES.iter().enumerate() {
            let v = basis_at(n[0], n[1]);
            for (j, vj) in v.iter().enumerate() {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((vj - want).abs() < 1e-14);
            }
        }
        let s: f64 = basis_at(0.3, 0.2).iter().sum();
        assert!((s - 1.0).abs() < 1e-14);
    }

    #[test]
    fn full_element_matches_the_textbook_p2_mass() {
        let f = full_element();
        // Reference P2 mass on the unit right triangle (area 1/2):
        // vertex-vertex 6/360, vertex-own-edge 0, vertex-opposite -1/360 ...
        assert!((f.mass[0][0] - 1.0 / 60.0).abs() < 1e-15);
        assert!((f.mass[0][1] + 1.0 / 360.0).abs() < 1e-15);
        assert!((f.mass[3][3] - 4.0 / 45.0).abs() < 1e-15);
        assert!((f.mass[0][4] + 1.0 / 90.0).abs() < 1e-15);
        assert!(f.lin[0].abs() < 1e-15 && (f.lin[3] - 1.0 / 6.0).abs() < 1e-15);
        let rowsum: f64 = (0..6).map(|j| f.stiff[0][0][j]).sum();
        assert!(rowsum.abs() < 1e-14);
    }

    #[test]
    fn shift_reproduces_values() {
        let p = &basis()[4];
        let c = [0.37, -0.21];
        let q = shift(p, c);
        assert!((eval(&q, 0.1, 0.2) - eval(p, 0.47, -0.01)).abs() < 1e-14);
    }

    #[test]
    fn gauss_rules_integrate_polynomials() {
        let (x, w) = gauss01(12);
        let s: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(23)).sum();
        assert!((s - 1.0 / 24.0).abs() < 1e-15);
    }
}
