//! An extraction on a finer frequency grid, without solving the board again.
//!
//! A bare board's impedance is smooth from point to point; it is the parts
//! that make narrow peaks, and a part's impedance is known at every
//! frequency. So the points between the solved ones are interpolated in the
//! bare matrix, and the parts fitted there.
//!
//! `f Z` is interpolated over `ln f` by the polynomial through the six
//! nearest points. Every entry takes the same weights, so what the entries
//! share (a floating board's kilohms at low frequency) stays shared, and
//! fitting the parts still takes it out. Where the polynomial through the
//! four nearest points says something else, between the points around a
//! plane resonance, nothing is added.

use crate::impedance::extraction::Extraction;
use sim_numerics::Complex64;

/// The two polynomials agree within this part of `sqrt(|Zii| · |Zjj|)`, the
/// larger of the two solved points'. The
/// one through six points is nearer to the board by far more.
const AGREE: f64 = 1e-3;

/// Weights, by point of `at`, of the polynomial through them at `x`.
fn weights(at: &[f64], x: f64) -> Vec<f64> {
    let others = |i: usize| at.iter().enumerate().filter(move |o| o.0 != i);
    (0..at.len())
        .map(|i| others(i).map(|(_, a)| (x - a) / (at[i] - a)).product())
        .collect()
}

impl Extraction {
    /// The matrix at `f` from the `count` solved points nearest to the
    /// interval above point `k`.
    fn between(&self, k: usize, count: usize, f: f64) -> Vec<Complex64> {
        let last = self.freqs.len() - count;
        let on = (k + 1).saturating_sub(count / 2).min(last);
        let on = on..on + count;
        let logs: Vec<f64> = self.freqs[on.clone()].iter().map(|f| f.ln()).collect();
        let mut out = vec![Complex64::new(0.0, 0.0); self.ports() * self.ports()];
        for (w, i) in weights(&logs, f.ln()).into_iter().zip(on) {
            let w = w * self.freqs[i] / f;
            out.iter_mut()
                .zip(&self.z[i])
                .for_each(|(o, z)| *o += z * w);
        }
        out
    }

    /// Whether the board is smooth between points `k` and `k + 1`.
    fn smooth(&self, k: usize) -> bool {
        let p = self.ports();
        let f = (self.freqs[k] * self.freqs[k + 1]).sqrt();
        let (z, rough) = (self.between(k, 6, f), self.between(k, 4, f));
        // at a dip a port's own impedance says nothing of the terms in it:
        // the points beside it do
        let of = |k: usize, i: usize| self.z[k][i * (p + 1)].norm();
        let own = |i: usize| of(k, i).max(of(k + 1, i));
        let mut pairs = z.iter().zip(&rough).enumerate();
        pairs.all(|(at, (a, b))| (a - b).norm() <= AGREE * (own(at / p) * own(at % p)).sqrt())
    }

    /// This extraction with points no further apart than the part `step` of
    /// their frequency, wherever the board is smooth between the solved ones.
    #[must_use]
    pub fn finer(&self, step: f64) -> Self {
        self.finer_with_gaps(step).0
    }

    /// Like [`Self::finer`], and also returns merged `[f_lo, f_hi]` frequency
    /// intervals where `step` asked for intermediate points that were not added
    /// because the bare board was not smooth (or had fewer than six points).
    #[must_use]
    pub fn finer_with_gaps(&self, step: f64) -> (Self, Vec<[f64; 2]>) {
        let mut gaps: Vec<[f64; 2]> = Vec::new();
        let mut push_gap = |lo: f64, hi: f64| {
            if let Some(last) = gaps.last_mut()
                && last[1] == lo
            {
                last[1] = hi;
            } else {
                gaps.push([lo, hi]);
            }
        };
        if self.freqs.len() < 6 {
            for w in self.freqs.windows(2) {
                if ((w[1] / w[0]).ln() / step).ceil() > 1.0 {
                    push_gap(w[0], w[1]);
                }
            }
            return (self.clone(), gaps);
        }
        let mut out = Self {
            names: self.names.clone(),
            freqs: Vec::new(),
            z: Vec::new(),
        };
        for (k, (&f, z)) in self.freqs.iter().zip(&self.z).enumerate() {
            out.freqs.push(f);
            out.z.push(z.clone());
            let Some(&next) = self.freqs.get(k + 1) else {
                continue;
            };
            let parts = ((next / f).ln() / step).ceil();
            if parts <= 1.0 {
                continue;
            }
            if !self.smooth(k) {
                push_gap(f, next);
                continue;
            }
            for part in 1..parts as usize {
                let at = f * (next / f).powf(part as f64 / parts);
                out.freqs.push(at);
                out.z.push(self.between(k, 6, at));
            }
        }
        (out, gaps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// Two ports on a floating board of 1 nF: each its own resistance and
    /// inductance, and `mode` a resonance between them.
    fn board(f: f64, mode: Option<f64>) -> Vec<Complex64> {
        let c = |re, im| Complex64::new(re, im);
        let shared = 1.0 / c(0.0, TAU * f * 1e-9);
        let own = c(1e-3 * (1.0 + (f / 1e6).sqrt()), TAU * f * 3e-10);
        let peak = mode.map_or(c(0.0, 0.0), |at| 1.0 / c(0.02, 5.0 * (f / at - at / f)));
        vec![
            shared + own + peak,
            shared - peak,
            shared - peak,
            shared + own * 2.0 + peak,
        ]
    }

    fn sweep(points: usize, mode: Option<f64>) -> Extraction {
        let f = |k: usize| 1e3 * 1e6f64.powf(k as f64 / (points - 1) as f64);
        let freqs: Vec<f64> = (0..points).map(f).collect();
        Extraction {
            names: vec!["U1".into(), "C1".into()],
            z: freqs.iter().map(|&f| board(f, mode)).collect(),
            freqs,
        }
    }

    /// The first port with a capacitor of `0.1 µF` on the second.
    fn fitted(z: &[Complex64], f: f64) -> Complex64 {
        let part = Complex64::new(5e-3, TAU * f * 5e-10 - 1.0 / (TAU * f * 1e-7));
        z[0] - z[1] * z[2] / (z[3] + part)
    }

    #[test]
    fn a_fitted_peak_between_two_points_is_found() {
        let x = sweep(100, None);
        let (fine, gaps) = x.finer_with_gaps(0.01);
        assert!(gaps.is_empty(), "{gaps:?}");
        assert!(fine.freqs.windows(2).all(|w| w[1] / w[0] < 1.0101));
        for (&f, z) in fine.freqs.iter().zip(&fine.z) {
            let (a, b) = (fitted(z, f), fitted(&board(f, None), f));
            assert!(
                (a - b).norm() < 1e-4 * b.norm(),
                "{f:e} Hz: {a} against {b}"
            );
        }
        let solved: Vec<usize> = (0..fine.freqs.len())
            .filter(|&k| x.freqs.contains(&fine.freqs[k]))
            .collect();
        assert_eq!(solved.len(), x.freqs.len());
        assert!(solved.iter().zip(&x.z).all(|(&k, z)| fine.z[k] == *z));
    }

    #[test]
    fn nothing_is_added_beside_a_plane_resonance() {
        let at = 3e7;
        let (fine, gaps) = sweep(100, Some(at)).finer_with_gaps(0.01);
        let beside = fine.freqs.iter().filter(|&&f| (f / at).ln().abs() < 0.1);
        assert!(beside.count() <= 3);
        assert!(fine.freqs.len() > 500);
        assert!(
            gaps.iter().any(|&[lo, hi]| lo <= at && hi >= at),
            "expected unrefined gap around {at:e}, got {gaps:?}"
        );
    }
}
