//! Far-field partial inductance by a Cartesian multipole expansion of
//! adaptive order.
//!
//! For parallel elements with uniform current and centroids `R` apart,
//! `M = mu0/(4 pi) l1 l2 <1/|R + u|>`, `u = y - x` the offset of a point of the
//! second element from its centroid minus that of a point of the first.
//! Taylor expansion in `u`:
//!
//! ```text
//! <1/|R+u|> = sum_{|alpha| <= P} T_alpha(R) E[u^alpha] + rem_P
//! ```
//!
//! with `T_alpha = d^alpha(1/r) / alpha!` from the recurrence
//!
//! ```text
//! |alpha| r^2 T_alpha = (1 - 2|alpha|) sum_i R_i T_(alpha - e_i) + (1 - |alpha|) sum_i T_(alpha - 2 e_i)
//! ```
//!
//! and `E[u^alpha]` from the element
//! moments (the elements are independent and symmetric about their
//! centroids, so only even multi-indices contribute).
//!
//! Error bound. The degree-`n` Taylor term of `1/|R+u|` is
//! `(-|u|)^n P_n(cos g) / R^(n+1)` with `|P_n| <= 1`; odd degrees average to
//! zero, and `|u| <= a` (sum of the bounding radii), so for even `P`
//! `|rem_P| <= sum_{n >= P+2, even} E[|u|^n] / R^(n+1)
//! <= E[|u|^(P+2)] / (R^(P+3) (1 - q^2))`, `q = a/R < 1`. Since
//! `<1/|R+u|> >= 1/(R + a)`, the relative error is at most
//! `E[|u|^(P+2)] / (R^(P+2) (1 - q))`, with `E[|u|^(2m)]` computed exactly
//! from the moments. The order is the smallest even `P <= MAX_ORDER` whose
//! bound meets the target.

use std::sync::OnceLock;

use super::geometry::{MOMENT_ORDERS, Moments};

/// Highest expansion order.
pub(crate) const MAX_ORDER: usize = 16;
/// Half-orders `0..=HALF` of `E[u^alpha]` (degree up to `MAX_ORDER + 2`).
const HALF: usize = MAX_ORDER / 2 + 1;
const H1: usize = HALF + 1;

/// `C(n, k)` for `n <= 2 HALF`.
fn binomials() -> &'static [[f64; 2 * H1]; 2 * H1] {
    static TABLE: OnceLock<[[f64; 2 * H1]; 2 * H1]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0.0; 2 * H1]; 2 * H1];
        for n in 0..2 * H1 {
            t[n][0] = 1.0;
            for k in 1..=n {
                t[n][k] = t[n - 1][k - 1] + if k < n { t[n - 1][k] } else { 0.0 };
            }
        }
        t
    })
}

/// `E[u^(2i, 2j, 2k)]` for `u = y - x`, built level by level.
struct OffsetMoments<'a> {
    a: &'a Moments,
    b: &'a Moments,
    /// Both elements are boxes: `per_axis[k][i] = E[u_k^(2i)]`.
    per_axis: Option<[[f64; H1]; 3]>,
    table: [[[f64; H1]; H1]; H1],
}

impl<'a> OffsetMoments<'a> {
    fn new(a: &'a Moments, b: &'a Moments) -> Self {
        let c = binomials();
        let per_axis = match (a.axis_moments(), b.axis_moments()) {
            (Some(ma), Some(mb)) => Some(std::array::from_fn(|k| {
                std::array::from_fn(|i| {
                    (0..=i)
                        .map(|j| c[2 * i][2 * j] * mb[k][2 * j] * ma[k][2 * i - 2 * j])
                        .sum()
                })
            })),
            _ => None,
        };
        Self {
            a,
            b,
            per_axis,
            table: [[[0.0; H1]; H1]; H1],
        }
    }

    /// Fill every entry of total half-degree `m`.
    fn fill_level(&mut self, m: usize) {
        for i in 0..=m {
            for j in 0..=m - i {
                let k = m - i - j;
                self.table[i][j][k] = match &self.per_axis {
                    Some(p) => p[0][i] * p[1][j] * p[2][k],
                    None => self.convolve(i, j, k),
                };
            }
        }
    }

    /// `E[(y - x)^alpha] = sum_beta C(alpha, beta) E[y^beta] E[x^(alpha - beta)]`
    /// over even `beta` (odd moments vanish, so signs drop out); half-indices.
    fn convolve(&self, i: usize, j: usize, k: usize) -> f64 {
        let c = binomials();
        let mut total = 0.0;
        for bi in 0..=i {
            for bj in 0..=j {
                let cij = c[2 * i][2 * bi] * c[2 * j][2 * bj];
                for bk in 0..=k {
                    let y = self.b.joint(2 * bi, 2 * bj, 2 * bk);
                    let x = self.a.joint(2 * (i - bi), 2 * (j - bj), 2 * (k - bk));
                    total += cij * c[2 * k][2 * bk] * y * x;
                }
            }
        }
        total
    }

    /// `E[|u|^(2m)] = sum_{|g| = m} m!/(g!) E[u^(2g)]` (level `m` filled).
    fn abs_power(&self, m: usize) -> f64 {
        let c = binomials();
        let mut total = 0.0;
        for i in 0..=m {
            for j in 0..=m - i {
                total += c[m][i] * c[m - i][j] * self.table[i][j][m - i - j];
            }
        }
        total
    }
}

/// Taylor coefficients `T_alpha(R)` for `|alpha| <= order`, indexed
/// `(a * side + b) * side + c` with `side = order + 1`.
fn taylor_coefficients(x: [f64; 3], order: usize) -> Vec<f64> {
    let side = order + 1;
    let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    let mut t = vec![0.0; side * side * side];
    t[0] = 1.0 / r2.sqrt();
    for n in 1..=order {
        for a in 0..=n {
            for b in 0..=n - a {
                let al = [a, b, n - a - b];
                t[(a * side + b) * side + al[2]] = taylor_step(&t, x, r2, al, side);
            }
        }
    }
    t
}

/// One step of the recurrence for multi-index `al` from lower degrees.
fn taylor_step(t: &[f64], x: [f64; 3], r2: f64, al: [usize; 3], side: usize) -> f64 {
    let idx = |l: [usize; 3]| (l[0] * side + l[1]) * side + l[2];
    let nf = (al[0] + al[1] + al[2]) as f64;
    let (mut first, mut second) = (0.0, 0.0);
    for i in 0..3 {
        let mut lower = al;
        if lower[i] >= 1 {
            lower[i] -= 1;
            first += x[i] * t[idx(lower)];
        }
        if lower[i] >= 1 {
            lower[i] -= 1;
            second += t[idx(lower)];
        }
    }
    ((1.0 - 2.0 * nf) * first + (1.0 - nf) * second) / (nf * r2)
}

/// A planned expansion: the order and its bound, before the (costlier)
/// Taylor coefficients are formed.
pub(crate) struct Expansion<'a> {
    moments: OffsetMoments<'a>,
    x: [f64; 3],
    order: usize,
    /// Relative error bound of the planned order.
    pub bound: f64,
}

/// Plan the lowest even order whose bound is at most `target`, or
/// `MAX_ORDER` when none is (`target = None`: always `MAX_ORDER`).
/// Requires `q < 1`; the caller compares the bound with its target.
pub(crate) fn plan<'a>(a: &'a Moments, b: &'a Moments, target: Option<f64>) -> Expansion<'a> {
    let x = [0, 1, 2].map(|k| b.centroid[k] - a.centroid[k]);
    let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
    let q = (a.radius + b.radius) / r;
    let mut moments = OffsetMoments::new(a, b);
    moments.fill_level(0);
    let (mut order, mut bound) = (MAX_ORDER, f64::INFINITY);
    for m in 1..=HALF {
        moments.fill_level(m);
        bound = moments.abs_power(m) / (r.powi(2 * m as i32) * (1.0 - q));
        if target.is_some_and(|t| bound <= t) || m == HALF {
            order = 2 * m - 2;
            break;
        }
    }
    Expansion {
        moments,
        x,
        order,
        bound,
    }
}

impl Expansion<'_> {
    /// `l1 l2 <1/r>` (unnormalised `M`) at the planned order.
    pub fn value(&self) -> f64 {
        let t = taylor_coefficients(self.x, self.order);
        let side = self.order + 1;
        let mut mean = 0.0;
        for m in 0..=self.order / 2 {
            for i in 0..=m {
                for j in 0..=m - i {
                    let k = m - i - j;
                    mean +=
                        t[((2 * i) * side + 2 * j) * side + 2 * k] * self.moments.table[i][j][k];
                }
            }
        }
        self.moments.a.length * self.moments.b.length * mean
    }
}

const _: () = assert!(MOMENT_ORDERS > MAX_ORDER + 2);
