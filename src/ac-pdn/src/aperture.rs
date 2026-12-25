//! What a round hole in a plane does to the cavities beside it.
//!
//! A cavity model that ends its field at a hole is right only for a hole much
//! wider than the plane spacing. The field of a narrower one bridges it. Here
//! the hole is copper with two numbers of its own:
//!
//! - `sheet`: extra inductance per square over `μ₀` (m). The normal flux
//!   `B cos φ` through the hole makes the scalar potentials of both sides
//!   meet, `∫ [coth k h₁ + coth k h₂] B̃(k) J₁(kρ) dk + t B(ρ) = H ρ`, with `H`
//!   the difference of the two sides' fields, `h₁`, `h₂` the spacings to the
//!   next planes (infinite: open air) and `t` the plane's thickness, through
//!   which the flux runs straight. The flux's dipole is matched to a disc of
//!   the hole's radius in the two cavities. For a small hole in open air this
//!   is Bethe's polarizability (Phys. Rev. 66, 1944), `4a / 3π`.
//! - `lost`: the share of the hole's area lost to the capacitance, from the
//!   potential in the hole, `∫ k² [coth k h₁ + coth k h₂] Ψ̃(k) J₀(kρ) dk = E`.
//!
//! A via's land inside the hole changes `sheet` by under 1 % (computed) and
//! is left out.

/// See the module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aperture {
    pub sheet: f64,
    pub lost: f64,
}

/// Rings of the coarser of the two solves.
const RINGS: usize = 16;

/// The aperture of a hole of radius `a` with the next planes `h` above and
/// below, in a plane of thickness `t` (m).
#[must_use]
pub fn aperture(a: f64, h: [f64; 2], t: f64) -> Aperture {
    let h = h.map(|x| x / a);
    let t = t / a;
    // a ring model's error is first order in the ring width
    let p = 2.0 * dipole(h, t, 2 * RINGS) - dipole(h, t, RINGS);
    let inverse = 1.0 / h[0] + 1.0 / h[1];
    // l / (1 + l (1/h₁ + 1/h₂) / 2) = p; a hole past the disc's limit is open
    let sheet = a * p / (1.0 - 0.5 * p * inverse).max(1e-3);
    let near = h[0].min(h[1]);
    Aperture {
        sheet,
        lost: (volts(h) / near).clamp(0.0, 1.0),
    }
}

/// Calls `f(k, dk, coth k h₁ + coth k h₂)` over wave numbers up to `end`:
/// even steps, then a tail in equal ratios.
fn waves(h: [f64; 2], end: f64, mut f: impl FnMut(f64, f64, f64)) {
    let kernel = |k: f64| -> f64 {
        h.iter()
            .map(|h| {
                if h.is_finite() {
                    1.0 / (k * h).tanh()
                } else {
                    1.0
                }
            })
            .sum()
    };
    let (fine, count) = (0.1, 400);
    for i in 0..count {
        let k = (f64::from(i) + 0.5) * fine;
        f(k, fine, kernel(k));
    }
    let mut k = fine * f64::from(count);
    while k < end {
        let dk = 0.01 * k;
        f(k + 0.5 * dk, dk, kernel(k + 0.5 * dk));
        k += dk;
    }
}

/// `∫ B ρ² dρ` for a unit field difference on a hole of radius 1, the flux
/// constant on each of `n` rings.
fn dipole(h: [f64; 2], t: f64, n: usize) -> f64 {
    const GAUSS: [f64; 2] = [0.211_324_865_405_187_1, 0.788_675_134_594_812_9];
    // rings crowd toward the edge, where the flux is singular
    let edge = |i: usize| (std::f64::consts::FRAC_PI_2 * i as f64 / n as f64).sin();
    let points: Vec<[(f64, f64); 2]> = (0..n)
        .map(|i| {
            let (r0, r1) = (edge(i), edge(i + 1));
            GAUSS.map(|g| (r0 + (r1 - r0) * g, 0.5 * (r1 - r0)))
        })
        .collect();
    let mut a = vec![0.0; n * n];
    // to waves far shorter than a ring
    waves(h, 40.0 * (n * n) as f64, |k, dk, c| {
        let b: Vec<f64> = points
            .iter()
            .map(|p| p.iter().map(|&(r, w)| libm::j1(k * r) * r * w).sum())
            .collect();
        for i in 0..n {
            for j in 0..=i {
                a[i * n + j] += c * dk * b[i] * b[j];
            }
        }
    });
    let sum = |i: usize, f: fn(f64) -> f64| points[i].iter().map(|&(r, w)| f(r) * w).sum::<f64>();
    for i in 0..n {
        a[i * n + i] += t * sum(i, |r| r);
    }
    let f: Vec<f64> = (0..n).map(|i| sum(i, |r| r * r)).collect();
    quadratic(a, &f)
}

/// `2 ∫ Ψ ρ dρ` for a unit field on a hole of radius 1, with
/// `Ψ = Σ cₘ (1 − ρ²)^(m − 1/2)`, whose transform is `(2m − 1)!! jₘ(k) / kᵐ`.
fn volts(h: [f64; 2]) -> f64 {
    const N: usize = 4;
    let mut a = vec![0.0; N * N];
    waves(h, 1e4, |k, dk, c| {
        let v: [f64; N] = std::array::from_fn(|i| bessel_ratio(i + 1, k));
        for i in 0..N {
            for j in 0..=i {
                a[i * N + j] += c * k * k * dk * v[i] * v[j];
            }
        }
    });
    let f: [f64; N] = std::array::from_fn(|i| 1.0 / (2 * i + 3) as f64);
    2.0 * quadratic(a, &f)
}

/// `(2m − 1)!! jₘ(k) / kᵐ`, `jₘ` the spherical Bessel function.
fn bessel_ratio(m: usize, k: f64) -> f64 {
    if k < 6.0 {
        // Σ (−k²/2)^i / (i! (2m+3)(2m+5)…) / (2m+1)
        let (mut term, mut sum) = (1.0, 1.0);
        for i in 1..40 {
            term *= -0.5 * k * k / (i as f64 * (2 * (m + i) + 1) as f64);
            sum += term;
        }
        return sum / (2 * m + 1) as f64;
    }
    let (mut below, mut j) = (k.sin() / k, k.sin() / (k * k) - k.cos() / k);
    let mut scale = 1.0 / k;
    for i in 1..m {
        (below, j) = (j, (2 * i + 1) as f64 / k * j - below);
        scale *= (2 * i + 1) as f64 / k;
    }
    scale * j
}

/// `fᵀ A⁻¹ f` for a positive definite `A` given by its lower triangle.
fn quadratic(mut a: Vec<f64>, f: &[f64]) -> f64 {
    let n = f.len();
    let mut y = f.to_vec();
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| a[i * n + k] * a[j * n + k]).sum();
            let v = a[i * n + j] - s;
            a[i * n + j] = if i == j {
                v.max(f64::MIN_POSITIVE).sqrt()
            } else {
                v / a[j * n + j]
            };
        }
        let s: f64 = (0..i).map(|k| a[i * n + k] * y[k]).sum();
        y[i] = (y[i] - s) / a[i * n + i];
    }
    y.iter().map(|v| v * v).sum()
}

#[cfg(test)]
mod tests {
    use super::aperture;
    use std::f64::consts::PI;

    const OPEN: f64 = f64::INFINITY;

    #[test]
    fn a_small_hole_has_the_closed_form_polarizabilities() {
        let x = aperture(1.0, [OPEN, 1e4], 0.0);
        assert!((x.sheet / (4.0 / (3.0 * PI)) - 1.0).abs() < 0.01, "{x:?}");
        // the electric one, 2a³/3 over the hole's area and the spacing
        let lost = 2.0 / (3.0 * PI) / 1e4;
        assert!((x.lost / lost - 1.0).abs() < 0.02, "{x:?} {lost}");
    }

    #[test]
    fn a_hole_opens_as_the_planes_close_in_and_shuts_as_the_plane_thickens() {
        let share = |h: f64| {
            let l = aperture(1.0, [OPEN, h], 0.0).sheet / h;
            l / (2.0 + l)
        };
        let (far, mid, near) = (share(5.0), share(0.5), share(0.05));
        assert!(
            far < 0.06 && mid > 0.3 && mid < 0.45 && near > 0.8,
            "{far} {mid} {near}"
        );
        let thin = aperture(0.5e-3, [OPEN, 0.1e-3], 0.0);
        let thick = aperture(0.5e-3, [OPEN, 0.1e-3], 0.1e-3);
        assert!(thick.sheet < 0.9 * thin.sheet, "{thick:?} {thin:?}");
        assert!(aperture(1.0, [OPEN, 0.02], 0.0).lost > 0.9);
    }
}
