//! The series element of a cavity section: per cavity a leg on its
//! voltage,
//! `l [(Z_s − Z_m)_up / w + (Z_s − Z_m)_lo / w + jω L′]` per half, with the
//! plate inductance `L_pp = μ₀ H / w` in parallel with a fringe path along
//! the free edges that run with the current (`l L_fr / P∥`), and per plane
//! a link carrying its mutual sheet impedance `Z_m`. A plane between two
//! cavities is then a T of a finite-thickness plate: each face carries
//! `Z_s − Z_m`, the plate as a whole `Z_m` (its net current).
//!
//! Without side nodes, the legs and links between two cells are reduced to
//! one element on the cavity voltages: `Δ = Z I` with
//! `Z = diag(leg) + Sᵀ diag(Z_m k) S` (`S` each plane's incidence on the
//! cavities: +1 its upper plane, −1 its lower), stamped as `Uᵀ Z⁻¹ U`.
//! With one cavity per plane this is `Z_s` per plane, the plain loop.

use crate::material::Stack;
use crate::policy::MU0;
use crate::structure::Half;
use sim_numerics::Complex64;

const EPS0: f64 = 8.854_187_812_8e-12;
const C0: f64 = 299_792_458.0;
/// `Z_m` below this fraction of `Z_s` is taken as zero.
const ZM_FLOOR: f64 = 1e-5;

/// [`metal`]'s per-thread memo: the frequency's bits and, per
/// (conductivity, thickness) bits, the impedances.
type Memo = (u64, Vec<([u64; 2], (Complex64, Complex64))>);

/// Plane `k` (0 upper, 1 lower) of `s`: its self and mutual surface
/// impedances per square at `w`.
#[must_use]
pub fn metal(s: &Stack, k: usize, w: f64) -> (Complex64, Complex64) {
    let thickness = s.thickness[k];
    if thickness == Some(crate::board::distant::PERFECT_WALL) {
        let zero = Complex64::new(0.0, 0.0);
        return (zero, zero);
    }
    // the copper's impedance depends on its conductivity, thickness and
    // `w` only: kept per thread for the frequency at hand
    thread_local! {
        static MEMO: std::cell::RefCell<Memo> = const { std::cell::RefCell::new((0, Vec::new())) };
    }
    let key = [s.sigma.to_bits(), thickness.map_or(u64::MAX, f64::to_bits)];
    if let Some(v) = MEMO.with_borrow(|(at, m)| {
        (*at == w.to_bits())
            .then(|| m.iter().find(|e| e.0 == key).map(|e| e.1))
            .flatten()
    }) {
        return v;
    }
    let v = plane_metal(s.sigma, thickness, w);
    MEMO.with_borrow_mut(|(at, m)| {
        if *at != w.to_bits() {
            *at = w.to_bits();
            m.clear();
        }
        m.push((key, v));
    });
    v
}

/// [`metal`] of a plane of conductivity `sigma` and thickness `t`.
fn plane_metal(sigma: f64, t: Option<f64>, w: f64) -> (Complex64, Complex64) {
    let zero = Complex64::new(0.0, 0.0);
    let rho = 1.0 / sigma;
    let thick = || {
        let delta = (2.0 * rho / (w * MU0)).sqrt();
        (Complex64::new(rho / delta, rho / delta), zero)
    };
    let (zs, zm) = t
        .and_then(|t| crate::material::copper::plane_surface_impedance(rho, t, w).ok())
        .map_or_else(thick, |z| (z.z_self, z.z_tr));
    if zm.norm() < ZM_FLOOR * zs.norm() {
        (zs, zero)
    } else {
        (zs, zm)
    }
}

/// Wheeler's thick-strip microstrip capacitance per length (width `w`,
/// thickness `t`, height `h`, relative permittivity `er`).
fn cmstrip(w: f64, t: f64, h: f64, er: f64) -> f64 {
    let t = t.max(1e-12);
    let b = ((1.0 / (std::f64::consts::PI * (w / t + 1.1))).powi(2) + (t / h).powi(2)).sqrt();
    let w1 = w + t / std::f64::consts::PI * (4.0 * std::f64::consts::E / b).ln();
    let x = 8.0 * h / w1;
    4.0 * std::f64::consts::PI * er * EPS0
        / (1.0 + x / 2.0 * (x + (x * x + std::f64::consts::PI.powi(2)).sqrt())).ln()
}

/// The fringe inductance per length of an edge (`Lfringe(d, t, H)`): one
/// over `c²` times the fringe capacitance per edge in air,
/// `½ (Cmstrip(d, t, H, 1) − ε₀ d / H)`; infinite where that is not
/// positive.
fn l_fringe(d: f64, t: f64, h: f64) -> f64 {
    let c = 0.5 * (cmstrip(d, t, h, 1.0) - EPS0 * d / h);
    if c > 0.0 {
        1.0 / (C0 * C0 * c)
    } else {
        f64::INFINITY
    }
}

/// The plates' mean thickness of `s` (m; zero where unknown).
fn mean_thickness(s: &Stack) -> f64 {
    0.5 * (s.thickness[0].unwrap_or(0.0) + s.thickness[1].unwrap_or(0.0))
}

/// A leg's inductance (H): over its halves `(l / f) L′`, `L′` the plate
/// inductance per length in parallel, when `fringe`, with the edge path
/// `l L_fr / P∥` (`d` the dielectric depth next to the planes).
#[must_use]
pub fn leg_inductance(s: &Stack, halves: &[Half; 2], d: f64, fringe: bool) -> f64 {
    let l_fr = l_fringe(d, mean_thickness(s), s.h);
    halves
        .iter()
        .map(|h| {
            let pp = MU0 * s.h / h.w;
            let lp = if fringe && h.p > 0.0 && l_fr.is_finite() {
                1.0 / (1.0 / pp + h.p / (h.l * l_fr))
            } else {
                pp
            };
            h.l / h.f * lp
        })
        .sum()
}

/// One cavity of a group: its stack, `K = Σ l / (w f)`, its leg's
/// inductance (H) and its layers.
pub struct Leg<'a> {
    pub stack: &'a Stack,
    pub k: f64,
    pub l: f64,
    pub layers: [usize; 2],
}

/// Plane `layer`'s incidence on a cavity between `layers`: `+1` its upper
/// plane, `−1` its lower, else 0.
fn incidence(layers: [usize; 2], layer: usize) -> f64 {
    if layers[0] == layer {
        1.0
    } else if layers[1] == layer {
        -1.0
    } else {
        0.0
    }
}

/// The group's impedance matrix on its cavity voltages at `w`: legs on the
/// diagonal, each link `(layer, k)` coupling the cavities on its plane.
#[must_use]
pub fn group_z(legs: &[Leg], links: &[(usize, f64)], w: f64) -> Vec<Vec<Complex64>> {
    let n = legs.len();
    let mut z = vec![vec![Complex64::new(0.0, 0.0); n]; n];
    let mut zm_of: Vec<Option<Complex64>> = vec![None; links.len()];
    for (c, g) in legs.iter().enumerate() {
        let (su, mu) = metal(g.stack, 0, w);
        let (sl, ml) = metal(g.stack, 1, w);
        let face = su - mu + sl - ml;
        z[c][c] = face * g.k + Complex64::new(0.0, w * g.l);
        for (x, &(layer, _)) in links.iter().enumerate() {
            if zm_of[x].is_none() && g.layers.contains(&layer) {
                zm_of[x] = Some(if g.layers[0] == layer { mu } else { ml });
            }
        }
    }
    for (x, &(layer, k)) in links.iter().enumerate() {
        let zm = zm_of[x].unwrap_or_default() * k;
        for (c, gc) in legs.iter().enumerate() {
            for (d, gd) in legs.iter().enumerate() {
                z[c][d] += zm * incidence(gc.layers, layer) * incidence(gd.layers, layer);
            }
        }
    }
    z
}

/// The inverse of a small complex matrix (Gauss–Jordan, partial pivoting);
/// `None` when singular.
#[must_use]
pub fn invert(mut a: Vec<Vec<Complex64>>) -> Option<Vec<Vec<Complex64>>> {
    let n = a.len();
    let mut inv: Vec<Vec<Complex64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| Complex64::new(f64::from(u8::from(i == j)), 0.0))
                .collect()
        })
        .collect();
    for c in 0..n {
        let p = (c..n).max_by(|&x, &y| a[x][c].norm().total_cmp(&a[y][c].norm()))?;
        if a[p][c].norm() == 0.0 {
            return None;
        }
        a.swap(c, p);
        inv.swap(c, p);
        let d = a[c][c];
        for j in 0..n {
            a[c][j] /= d;
            inv[c][j] /= d;
        }
        for r in (0..n).filter(|&r| r != c) {
            let m = a[r][c];
            if m.norm() == 0.0 {
                continue;
            }
            for j in 0..n {
                let (ac, ic) = (a[c][j], inv[c][j]);
                a[r][j] -= m * ac;
                inv[r][j] -= m * ic;
            }
        }
    }
    Some(inv)
}

/// The dielectric depth next to a stack's planes: the thicker of its first
/// and last sub-layers (its height with none).
pub(crate) fn depth(s: &Stack) -> f64 {
    match (s.layers.first(), s.layers.last()) {
        (Some(a), Some(b)) => a.h.max(b.h),
        _ => s.h,
    }
}

/// The fringing field at a free edge as extra plate width (m): an edge
/// capacitance `C_fringe = (ε/π) max(ln(e π d / H), 0)` per unit length
/// over the plate term `ε / H`, so `(H/π) max(ln(eπd/H), 0)`, `H` the
/// cavity's height and `d` its [`fringe_depth`].
pub(crate) fn fringe_width(s: &Stack) -> f64 {
    s.h / std::f64::consts::PI
        * (std::f64::consts::E * std::f64::consts::PI * fringe_depth(s) / s.h)
            .ln()
            .max(0.0)
}

/// The fringe's depth `d` (m) per cavity type: under a distant plane above (a perfect top wall), the bottom
/// wall's metal thickness, so no fringe at the usual copper (and none
/// between the two distant planes); otherwise the thicker dielectric
/// sub-layer touching either wall ([`depth`]).
pub(crate) fn fringe_depth(s: &Stack) -> f64 {
    match s.thickness {
        [Some(top), bottom] if top == crate::board::distant::PERFECT_WALL => bottom.unwrap_or(0.0),
        _ => depth(s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheeler_strip_in_air_is_near_the_known_value() {
        // w = h, thin: Z0 about 126 Ω in air, so C = 1 / (c Z0) ≈ 26.5 pF/m
        let c = cmstrip(1e-3, 1e-6, 1e-3, 1.0);
        assert!((c / 26.5e-12 - 1.0).abs() < 0.05, "{c}");
    }

    #[test]
    fn the_inverse_undoes_the_matrix() {
        let m = |re: f64, im: f64| Complex64::new(re, im);
        let a = vec![
            vec![m(2.0, 1.0), m(0.5, 0.0)],
            vec![m(0.5, 0.0), m(1.0, -1.0)],
        ];
        let inv = invert(a.clone()).unwrap();
        for (i, row) in a.iter().enumerate() {
            for j in 0..2 {
                let p: Complex64 = row.iter().zip(&inv).map(|(x, r)| x * r[j]).sum();
                let want = f64::from(u8::from(i == j));
                assert!((p - m(want, 0.0)).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn one_cavity_per_plane_keeps_the_plain_loop() {
        // a lone cavity with links of the same geometry: (Zs − Zm) + Zm = Zs
        let mut s = Stack::plain();
        s.thickness = [Some(35e-6); 2];
        let w = std::f64::consts::TAU * 1e6;
        let leg = Leg {
            stack: &s,
            k: 2.0,
            l: 0.0,
            layers: [0, 1],
        };
        let z = group_z(&[leg], &[(0, 2.0), (1, 2.0)], w);
        let want = (metal(&s, 0, w).0 + metal(&s, 1, w).0) * 2.0;
        assert!((z[0][0] - want).norm() < 1e-12 * want.norm());
    }
}
