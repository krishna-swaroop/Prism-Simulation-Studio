//! Rational macromodels of measured one-port impedances (VRM tier 3).
//!
//! **Fitting** — vector fitting [Gustavsen & Semlyen 1999] with one pole set
//! shared by every response (multi-response fitting), so the responses of
//! several operating points differ only in their residues:
//!
//! `Z(s) = d + s e + Σ_n c_n φ_n(s)`, real parameters `c`, with a real pole
//! `a`'s basis `1/(s − a)` and a pair `a ± jb`'s two functions
//! `1/(s − p) + 1/(s − p̄)` and `j/(s − p) − j/(s − p̄)` (residue
//! `c₁ + j c₂` on `p`), so pairs stay conjugate in real arithmetic. Each
//! iteration solves `Σ c φ + d + s e − Z Σ c̃ φ = Z` for all responses at
//! once (rows weighted by `1/|Z|`: a relative fit, impedances span decades)
//! and moves the poles to the eigenvalues of `A − b c̃ᵀ` (real form: a pair's
//! block `[[a, b], [−b, a]]`, `b = [2, 0]`); unstable poles are reflected.
//! The residues then follow per response by linear least squares.
//!
//! **Passivity** — a one-port is passive when `Re Z(jω) ≥ 0` for every `ω`
//! (and `e ≥ 0`). `Re Z` is checked on a dense grid two decades past the
//! data on both sides, its negative minima refined; violations are removed
//! by the least change of `c` and `d`, weighted as the fit, that sets `Re Z`
//! to a small margin at each violation, repeated until none remain
//! (residue perturbation [Grivet-Talocia & Gustavsen 2016, ch. 10]).
//!
//! **Interpolation** — with shared poles `Z` is linear in `(c, d, e)`, so
//! interpolating those linearly in load current is interpolating the fitted
//! impedances linearly; a convex combination of passive fits with the same
//! poles is passive.

use crate::Complex64;
use faer::Mat;
use faer::linalg::solvers::SolveLstsq;
use std::f64::consts::TAU;

/// A pole: real `a`, or the pair `a ± jb` (`b > 0`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub enum Pole {
    Real(f64),
    Pair(f64, f64),
}

impl Pole {
    fn width(self) -> usize {
        match self {
            Self::Real(_) => 1,
            Self::Pair(..) => 2,
        }
    }
}

/// The basis functions at `s`, one per real parameter.
fn basis(poles: &[Pole], s: Complex64) -> Vec<Complex64> {
    let mut out = Vec::new();
    for &p in poles {
        match p {
            Pole::Real(a) => out.push(1.0 / (s - a)),
            Pole::Pair(a, b) => {
                let q = 1.0 / (s - Complex64::new(a, b));
                let qc = 1.0 / (s - Complex64::new(a, -b));
                out.push(q + qc);
                out.push(Complex64::new(0.0, 1.0) * (q - qc));
            }
        }
    }
    out
}

/// One response's model.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Rational {
    pub poles: Vec<Pole>,
    pub c: Vec<f64>,
    pub d: f64,
    pub e: f64,
}

impl Rational {
    #[must_use]
    pub fn eval(&self, s: Complex64) -> Complex64 {
        let phi = basis(&self.poles, s);
        phi.iter()
            .zip(&self.c)
            .map(|(p, c)| p * c)
            .sum::<Complex64>()
            + self.d
            + s * self.e
    }

    /// `Z(jω)`.
    #[must_use]
    pub fn at(&self, w: f64) -> Complex64 {
        self.eval(Complex64::new(0.0, w))
    }
}

/// Samples of one response: `(f Hz, Z)`.
pub type Samples = Vec<(f64, Complex64)>;

fn weight_floored(z: Complex64, floor: f64) -> f64 {
    1.0 / z.norm().max(floor.max(1e-30))
}

fn weight(z: Complex64) -> f64 {
    weight_floored(z, 1e-30)
}

/// Starting poles: pairs `−β/100 ± jβ`, `β` log-spaced over the band; one
/// real pole at the bottom when `n` is odd.
fn start(f_lo: f64, f_hi: f64, n: usize) -> Vec<Pole> {
    let pairs = n / 2;
    let mut out: Vec<Pole> = (0..pairs)
        .map(|k| {
            let t = if pairs > 1 {
                k as f64 / (pairs - 1) as f64
            } else {
                0.5
            };
            let b = TAU * f_lo * (f_hi / f_lo).powf(t);
            Pole::Pair(-b / 100.0, b)
        })
        .collect();
    if n % 2 == 1 {
        out.push(Pole::Real(-TAU * f_lo));
    }
    out
}

/// The relocation's weighted least squares `Σ c φ + d + s e − Z Σ c̃ φ = Z`
/// over every response (module docs): matrix and right-hand side. Columns:
/// each response's `c`, `d`, `e`, then the shared `c̃`.
fn relocation_system(poles: &[Pole], data: &[Samples], floors: &[f64]) -> (Mat<f64>, Mat<f64>) {
    let n: usize = poles.iter().map(|p| p.width()).sum();
    let m = data.len();
    let cols = m * (n + 2) + n;
    let rows: usize = data.iter().map(|d| 2 * d.len()).sum();
    let mut a = Mat::<f64>::zeros(rows, cols);
    let mut b = Mat::<f64>::zeros(rows, 1);
    let mut row = 0;
    for (r, resp) in data.iter().enumerate() {
        let floor = floors.get(r).copied().unwrap_or(1e-30);
        for &(f, z) in resp {
            let s = Complex64::new(0.0, TAU * f);
            let phi = basis(poles, s);
            let w = weight_floored(z, floor);
            let mut put = |col: usize, v: Complex64| {
                a[(row, col)] = v.re * w;
                a[(row + 1, col)] = v.im * w;
            };
            for (k, p) in phi.iter().enumerate() {
                put(r * (n + 2) + k, *p);
                put(m * (n + 2) + k, -z * p);
            }
            put(r * (n + 2) + n, Complex64::new(1.0, 0.0));
            put(r * (n + 2) + n + 1, s);
            b[(row, 0)] = z.re * w;
            b[(row + 1, 0)] = z.im * w;
            row += 2;
        }
    }
    (a, b)
}

/// The real matrix `A − b c̃ᵀ` whose eigenvalues are the relocated poles.
fn relocation_matrix(poles: &[Pole], ct: &[f64]) -> Mat<f64> {
    let n = ct.len();
    let mut h = Mat::<f64>::zeros(n, n);
    let mut bv = vec![0.0; n];
    let mut i = 0;
    for &p in poles {
        match p {
            Pole::Real(a) => {
                h[(i, i)] = a;
                bv[i] = 1.0;
            }
            Pole::Pair(a, bb) => {
                h[(i, i)] = a;
                h[(i, i + 1)] = bb;
                h[(i + 1, i)] = -bb;
                h[(i + 1, i + 1)] = a;
                bv[i] = 2.0;
            }
        }
        i += p.width();
    }
    for r in 0..n {
        for c in 0..n {
            h[(r, c)] -= bv[r] * ct[c];
        }
    }
    h
}

/// One pole relocation over every response.
fn relocate(poles: &[Pole], data: &[Samples], floors: &[f64]) -> Result<Vec<Pole>, String> {
    let n: usize = poles.iter().map(|p| p.width()).sum();
    let (a, b) = relocation_system(poles, data, floors);
    let x = crate::dense::lstsq_scaled(a, &b);
    let eig = relocation_matrix(poles, &x[data.len() * (n + 2)..])
        .eigenvalues()
        .map_err(|e| format!("pole relocation: {e:?}"))?;
    let mut out = Vec::new();
    for l in eig {
        let (re, im) = (l.re, l.im);
        // unstable poles are reflected into the left half plane
        let re = -re.abs().max(1e-9 * im.abs().max(1.0));
        if im.abs() <= 1e-9 * re.abs() {
            out.push(Pole::Real(re));
        } else if im > 0.0 {
            out.push(Pole::Pair(re, im));
        }
    }
    Ok(out)
}

/// The residues, `d` and `e` of one response on `poles`.
fn residues(poles: &[Pole], resp: &Samples, floor: f64) -> Rational {
    let n: usize = poles.iter().map(|p| p.width()).sum();
    let mut a = Mat::<f64>::zeros(2 * resp.len(), n + 2);
    let mut b = Mat::<f64>::zeros(2 * resp.len(), 1);
    for (k, &(f, z)) in resp.iter().enumerate() {
        let s = Complex64::new(0.0, TAU * f);
        let w = weight_floored(z, floor);
        let mut put = |col: usize, v: Complex64| {
            a[(2 * k, col)] = v.re * w;
            a[(2 * k + 1, col)] = v.im * w;
        };
        for (j, p) in basis(poles, s).iter().enumerate() {
            put(j, *p);
        }
        put(n, Complex64::new(1.0, 0.0));
        put(n + 1, s);
        b[(2 * k, 0)] = z.re * w;
        b[(2 * k + 1, 0)] = z.im * w;
    }
    let x = crate::dense::lstsq_scaled(a, &b);
    Rational {
        poles: poles.to_vec(),
        c: x[..n].to_vec(),
        d: x[n],
        e: x[n + 1],
    }
}

/// The residues, `d` and `e` of one response on given `poles`, with
/// `Z(0) = dc` imposed exactly when a value is given.
///
/// The equality removes `d`: `d = dc − Σ c_n φ_n(0)`, which leaves the
/// weighted least squares `Σ c_n (φ_n(s) − φ_n(0)) + s e = Z(s) − dc`.
///
/// # Errors
/// No samples, no poles, or a DC value that is not finite.
pub fn residues_with_dc(
    poles: &[Pole],
    resp: &Samples,
    dc: Option<f64>,
) -> Result<Rational, String> {
    residues_with_dc_floored(poles, resp, dc, 1e-30)
}

/// Like [`residues_with_dc`], clamping each sample's weighting denominator to
/// at least `floor` so deep transmission zeros do not dominate the least
/// squares.
///
/// # Errors
/// No samples, no poles, or a DC value that is not finite.
pub fn residues_with_dc_floored(
    poles: &[Pole],
    resp: &Samples,
    dc: Option<f64>,
    floor: f64,
) -> Result<Rational, String> {
    if resp.is_empty() || poles.is_empty() {
        return Err("residues need samples and poles".into());
    }
    let Some(dc) = dc else {
        return Ok(residues(poles, resp, floor));
    };
    if !dc.is_finite() {
        return Err(format!("the DC value {dc} is not finite"));
    }
    // φ_n(0) is real for real poles and for conjugate pairs
    let phi0: Vec<f64> = basis(poles, Complex64::new(0.0, 0.0))
        .iter()
        .map(|p| p.re)
        .collect();
    let n = phi0.len();
    let mut a = Mat::<f64>::zeros(2 * resp.len(), n + 1);
    let mut b = Mat::<f64>::zeros(2 * resp.len(), 1);
    for (k, &(f, z)) in resp.iter().enumerate() {
        let s = Complex64::new(0.0, TAU * f);
        let w = weight_floored(z, floor);
        for (j, (p, p0)) in basis(poles, s).iter().zip(&phi0).enumerate() {
            a[(2 * k, j)] = (p.re - p0) * w;
            a[(2 * k + 1, j)] = p.im * w;
        }
        a[(2 * k + 1, n)] = s.im * w;
        b[(2 * k, 0)] = (z.re - dc) * w;
        b[(2 * k + 1, 0)] = z.im * w;
    }
    let x = crate::dense::lstsq_scaled(a, &b);
    let c = x[..n].to_vec();
    let d = dc - phi0.iter().zip(&c).map(|(p, c)| p * c).sum::<f64>();
    Ok(Rational {
        poles: poles.to_vec(),
        c,
        d,
        e: x[n],
    })
}

/// RMS relative error of `r` on `resp`.
#[must_use]
pub fn rms(r: &Rational, resp: &Samples) -> f64 {
    rms_floored(r, resp, 1e-30)
}

/// RMS weighted error of `r` on `resp`, clamping the relative denominator to
/// at least `floor`.
#[must_use]
pub fn rms_floored(r: &Rational, resp: &Samples, floor: f64) -> f64 {
    let s: f64 = resp
        .iter()
        .map(|&(f, z)| ((r.at(TAU * f) - z).norm() * weight_floored(z, floor)).powi(2))
        .sum();
    (s / resp.len().max(1) as f64).sqrt()
}

/// The fit of every response on one pole set.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Fit {
    pub models: Vec<Rational>,
    /// Per response, RMS relative error.
    pub rms: Vec<f64>,
    pub poles: usize,
}

/// Fits every response with `n` poles (real parameters) in `iters`
/// relocations.
///
/// # Errors
/// No samples, or a failed eigenvalue solve.
pub fn fit_common(data: &[Samples], n: usize, iters: usize) -> Result<Fit, String> {
    fit_common_floored(data, &[], n, iters)
}

/// Like [`fit_common`], using `floors[i]` as the minimum weighting
/// denominator for response `i` (defaulting to `1e-30`).
///
/// # Errors
/// No samples, or a failed eigenvalue solve.
pub fn fit_common_floored(
    data: &[Samples],
    floors: &[f64],
    n: usize,
    iters: usize,
) -> Result<Fit, String> {
    let fs: Vec<f64> = data.iter().flatten().map(|s| s.0).collect();
    let (lo, hi) = fs
        .iter()
        .fold((f64::INFINITY, 0.0f64), |(l, h), &f| (l.min(f), h.max(f)));
    if fs.is_empty() || lo <= 0.0 {
        return Err("fit needs samples at positive frequencies".into());
    }
    let mut poles = start(lo, hi, n.max(1));
    for _ in 0..iters {
        poles = relocate(&poles, data, floors)?;
    }
    let models: Vec<Rational> = data
        .iter()
        .enumerate()
        .map(|(i, d)| residues(&poles, d, floors.get(i).copied().unwrap_or(1e-30)))
        .collect();
    let rms = models
        .iter()
        .zip(data)
        .enumerate()
        .map(|(i, (m, d))| rms_floored(m, d, floors.get(i).copied().unwrap_or(1e-30)))
        .collect();
    Ok(Fit {
        models,
        rms,
        poles: poles.len(),
    })
}

/// [`fit_common`] with 2, 4, … up to `max_n` parameters until every
/// response's RMS relative error is under `tol` (the best fit otherwise).
///
/// # Errors
/// As [`fit_common`].
pub fn fit_auto(data: &[Samples], tol: f64, max_n: usize) -> Result<Fit, String> {
    let mut best: Option<Fit> = None;
    for n in (2..=max_n.max(2)).step_by(2) {
        let f = fit_common(data, n, 10)?;
        let worst = f.rms.iter().copied().fold(0.0, f64::max);
        let better = best
            .as_ref()
            .is_none_or(|b| worst < b.rms.iter().copied().fold(0.0, f64::max));
        if better {
            best = Some(f);
        }
        if worst < tol {
            break;
        }
    }
    best.ok_or_else(|| "no fit".into())
}

/// Where `Re Z(jω) < 0`: the refined negative minima `(ω, Re Z)` over
/// `[w_lo, w_hi]`, and `d` when it is negative (`ω → ∞`).
#[must_use]
pub fn violations(r: &Rational, (w_lo, w_hi): (f64, f64)) -> Vec<(f64, f64)> {
    let n = 2000;
    let g: Vec<f64> = (0..=n)
        .map(|k| w_lo * (w_hi / w_lo).powf(k as f64 / n as f64))
        .collect();
    let re = |w: f64| r.at(w).re;
    let v: Vec<f64> = g.iter().map(|&w| re(w)).collect();
    let mut out = Vec::new();
    for k in 0..=n {
        let left = if k > 0 { v[k - 1] } else { f64::INFINITY };
        let right = if k < n { v[k + 1] } else { f64::INFINITY };
        if v[k] < 0.0 && v[k] <= left && v[k] <= right {
            // golden section in ln ω between the neighbours
            let (mut a, mut b) = (g[k.saturating_sub(1)].ln(), g[(k + 1).min(n)].ln());
            let phi = 0.618_033_988_75;
            for _ in 0..60 {
                let (x1, x2) = (b - phi * (b - a), a + phi * (b - a));
                if re(x1.exp()) < re(x2.exp()) {
                    b = x2;
                } else {
                    a = x1;
                }
            }
            let w = (0.5 * (a + b)).exp();
            out.push((w, re(w).min(v[k])));
        }
    }
    if r.d < 0.0 {
        out.push((f64::INFINITY, r.d));
    }
    out
}

/// Passivity before and after enforcement.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Enforced {
    pub violations_before: usize,
    pub worst_before_ohm: f64,
    pub violations_after: usize,
    pub iterations: usize,
    pub rms_before: f64,
    pub rms_after: f64,
    /// `e` was negative and set to 0.
    pub e_clamped: bool,
}

/// Rows of the weighted change `ΔZ` on the data, unknowns `(Δc, Δd)`.
fn change_rows(poles: &[Pole], resp: &Samples, n: usize) -> Mat<f64> {
    let mut p = Mat::<f64>::zeros(2 * resp.len(), n + 1);
    for (k, &(f, z)) in resp.iter().enumerate() {
        let w = weight(z);
        let phi = basis(poles, Complex64::new(0.0, TAU * f));
        for (j, ph) in phi.iter().enumerate() {
            p[(2 * k, j)] = ph.re * w;
            p[(2 * k + 1, j)] = ph.im * w;
        }
        p[(2 * k, n)] = w;
    }
    p
}

/// Gradient of `Re Z(jω)` in `(c, d)`; at `ω = ∞` only `d` counts.
fn real_part_gradient(poles: &[Pole], w: f64, n: usize) -> Vec<f64> {
    let mut g = if w.is_finite() {
        basis(poles, Complex64::new(0.0, w))
            .iter()
            .map(|x| x.re)
            .collect()
    } else {
        vec![0.0; n]
    };
    g.push(1.0);
    g
}

/// The least weighted change `(Δc, Δd)` of `r` that sets `Re Z` to `margin`
/// at each of the violations `v`, first `n + 1` rows of the result (the
/// multipliers follow): `[PᵀP Gᵀ; G 0] [x; λ] = [0; h]`.
fn passive_change(r: &Rational, resp: &Samples, v: &[(f64, f64)], margin: f64) -> Mat<f64> {
    let n = r.c.len();
    let m = v.len();
    let p = change_rows(&r.poles, resp, n);
    let mut kkt = Mat::<f64>::zeros(n + 1 + m, n + 1 + m);
    for i in 0..=n {
        for j in 0..=n {
            kkt[(i, j)] = (0..p.nrows()).map(|q| p[(q, i)] * p[(q, j)]).sum();
        }
    }
    let mut rhs = Mat::<f64>::zeros(n + 1 + m, 1);
    for (c, &(w, re)) in v.iter().enumerate() {
        for (j, &gj) in real_part_gradient(&r.poles, w, n).iter().enumerate() {
            kkt[(n + 1 + c, j)] = gj;
            kkt[(j, n + 1 + c)] = gj;
        }
        rhs[(n + 1 + c, 0)] = margin - re;
    }
    kkt.col_piv_qr().solve_lstsq(&rhs)
}

/// Makes `r` passive by the least weighted change of `c` and `d` (module
/// docs); `resp` weights the change as the fit did.
///
/// # Errors
/// A failed constrained solve.
pub fn enforce(r: &mut Rational, resp: &Samples, band: (f64, f64)) -> Result<Enforced, String> {
    let range = (band.0 / 100.0, band.1 * 100.0);
    let first = violations(r, range);
    let mut rep = Enforced {
        violations_before: first.len(),
        worst_before_ohm: first.iter().map(|v| v.1).fold(0.0, f64::min),
        rms_before: rms(r, resp),
        ..Enforced::default()
    };
    if r.e < 0.0 {
        r.e = 0.0;
        rep.e_clamped = true;
    }
    let n = r.c.len();
    let scale = resp
        .iter()
        .map(|s| s.1.norm())
        .fold(f64::INFINITY, f64::min)
        .max(1e-12);
    let margin = 1e-6 * scale;
    for it in 0..30 {
        let v = violations(r, range);
        rep.iterations = it;
        if v.is_empty() {
            break;
        }
        let x = passive_change(r, resp, &v, margin);
        for j in 0..n {
            r.c[j] += x[(j, 0)];
        }
        r.d += x[(n, 0)];
    }
    rep.violations_after = violations(r, range).len();
    rep.rms_after = rms(r, resp);
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|k| a * (b / a).powf(k as f64 / (n - 1) as f64))
            .collect()
    }

    fn sample(r: &Rational, f: &[f64]) -> Samples {
        f.iter().map(|&f| (f, r.at(TAU * f))).collect()
    }

    fn known() -> Rational {
        Rational {
            poles: vec![
                Pole::Real(-TAU * 1e4),
                Pole::Pair(-TAU * 1e5, TAU * 3e6),
                Pole::Pair(-TAU * 5e5, TAU * 4e7),
            ],
            c: vec![30.0, 2e3, -5e2, 4e4, 1e4],
            d: 2e-3,
            e: 0.5e-9,
        }
    }

    #[test]
    fn a_known_rational_function_round_trips() {
        let f = geomspace(1e3, 1e9, 200);
        let r = known();
        let data = vec![sample(&r, &f)];
        let fit = fit_common(&data, 5, 12).unwrap_or_else(|e| panic!("{e}"));
        assert!(fit.rms[0] < 1e-9, "{:?}", fit.rms);
        let mut want: Vec<f64> = r
            .poles
            .iter()
            .map(|p| match p {
                Pole::Real(a) | Pole::Pair(a, _) => *a,
            })
            .collect();
        let mut got: Vec<f64> = fit.models[0]
            .poles
            .iter()
            .map(|p| match p {
                Pole::Real(a) | Pole::Pair(a, _) => *a,
            })
            .collect();
        want.sort_by(f64::total_cmp);
        got.sort_by(f64::total_cmp);
        for (a, b) in want.iter().zip(&got) {
            assert!((a / b - 1.0).abs() < 1e-6, "{want:?} {got:?}");
        }
    }

    #[test]
    fn a_dc_value_is_met_exactly_and_leaves_exact_data_alone() {
        let f = geomspace(1e3, 1e9, 200);
        let r = known();
        let data = sample(&r, &f);
        let dc = r.eval(Complex64::new(0.0, 0.0)).re;
        let same = residues_with_dc(&r.poles, &data, Some(dc)).unwrap_or_else(|e| panic!("{e}"));
        assert!(rms(&same, &data) < 1e-9);
        // a DC value off by 1 % is still met, at the cost of the fit
        let off =
            residues_with_dc(&r.poles, &data, Some(1.01 * dc)).unwrap_or_else(|e| panic!("{e}"));
        let z0 = off.eval(Complex64::new(0.0, 0.0)).re;
        assert!((z0 / (1.01 * dc) - 1.0).abs() < 1e-12, "{z0}");
        assert!(residues_with_dc(&r.poles, &data, Some(f64::NAN)).is_err());
    }

    #[test]
    fn violations_are_removed_with_a_small_change() {
        let f = geomspace(1e3, 1e9, 200);
        let mut r = known();
        // a negative real part in band
        r.d = -0.5 * r.at(TAU * 1e8).re.abs().max(1e-3);
        let resp = sample(&r, &f);
        assert!(!violations(&r, (TAU * 10.0, TAU * 1e11)).is_empty());
        let rep = enforce(&mut r, &resp, (TAU * 1e3, TAU * 1e9)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(rep.violations_after, 0, "{rep:?}");
        assert!(rep.violations_before > 0);
        assert!(rep.rms_after < 1.0, "{rep:?}");
    }
}
