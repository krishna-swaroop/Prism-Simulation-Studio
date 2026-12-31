//! Where a sweep needs more points: a plane's resonance is narrower than
//! the step of a sweep over six decades, so its peak falls between two
//! points and is reported too low, or not at all.
//!
//! Around a resonance an impedance is a low-order rational function of
//! frequency, so the solved points beside it tell where it is and how high.
//! In each interval two rational interpolants through [`WINDOW`] points, one
//! window a point further than the other, are compared: where they disagree
//! the curve is not known yet, and where they agree a point is still wanted
//! at a peak, or where the curve leaves the straight line drawn between its
//! points. The caller solves the wanted frequencies and asks again.

use faer::Mat;
use sim_numerics::Complex64;

/// Solved points of an interpolant: a quotient of two cubics.
const WINDOW: usize = 7;
/// Places looked at in each interval.
const PLACES: usize = 9;
/// The interpolants agree within this part of the impedance.
const AGREE: f64 = 0.01;
/// The curve is within this of the line drawn between its points, dB.
const DRAWN_DB: f64 = 0.5;
/// A peak is a point when none beside it is higher by this, dB.
const PEAK_DB: f64 = 0.05;
/// Points whose divided differences are this near to a lower rank are those
/// of a simpler function.
const SIMPLER: f64 = 1e-9;
/// Intervals narrower than this part of their frequency are left.
const NARROWEST: f64 = 1e-4;
/// Rounds of added points at most: two to four settle a board's sweep.
pub(crate) const ROUNDS: usize = 12;
/// Transfer-impedance coupling floor relative to `sqrt(|Z_ii| |Z_jj|)`
/// (−120 dB): transfer entries below this are floating-point noise between
/// decoupled ports and must not trigger subdivision.
pub(crate) const TRANSFER_FLOOR: f64 = 1e-6;
/// Maximum total frequencies solved in an adaptive sweep before stopping and
/// reporting the unsettled intervals.
pub(crate) const MAX_RESOLVED_POINTS: usize = 2_000;

/// One entry of the impedance matrix over the solved points.
pub(crate) struct Curve {
    pub z: Vec<Complex64>,
    /// Per-frequency noise floor below which transfer entries are ignored.
    pub floor: Vec<f64>,
    /// A port's own impedance: its peaks and dips are both resolved. Of a
    /// transfer impedance only what stands above the drawn line is.
    pub own: bool,
}

/// The frequencies to solve next with their urgency score (`> 1.0`), rising
/// in frequency, at most one per interval of `freqs`; none when every curve
/// is resolved. Only intervals with a `fresh` point near them are looked at.
pub(crate) fn wanted(
    (freqs, fresh): (&[f64], &[bool]),
    curves: &[Curve],
    threads: usize,
) -> Vec<(f64, f64)> {
    let n = freqs.len();
    if n <= WINDOW {
        return Vec::new();
    }
    let open: Vec<usize> = (0..n - 1)
        .filter(|&k| {
            let near = k.saturating_sub(WINDOW)..(k + WINDOW).min(n);
            fresh[near].contains(&true) && freqs[k + 1] > freqs[k] * (1.0 + NARROWEST)
        })
        .collect();
    crate::pool::par_map_items(&open, threads, &|&k| {
        let place = Interval::new(freqs, k);
        curves
            .iter()
            .filter_map(|c| place.need(freqs, c))
            .max_by(|a, b| a.0.total_cmp(&b.0))
    })
    .into_iter()
    .flatten()
    .collect()
}

/// The interval above point `k`, the places looked at in it and the first
/// points of its two windows.
struct Interval {
    k: usize,
    at: Vec<f64>,
    windows: [usize; 2],
}

impl Interval {
    fn new(freqs: &[f64], k: usize) -> Self {
        let last = freqs.len() - WINDOW;
        let first = k.saturating_sub(WINDOW / 2).min(last);
        let second = if first < last { first + 1 } else { last - 1 };
        let step = freqs[k + 1] / freqs[k];
        Self {
            k,
            at: (1..=PLACES)
                .map(|i| freqs[k] * step.powf(part(i)))
                .collect(),
            windows: [first, second],
        }
    }

    /// How much `c` needs a point here (above 1: it does), and where.
    fn need(&self, freqs: &[f64], c: &Curve) -> Option<(f64, f64)> {
        let ends = [c.z[self.k].norm(), c.z[self.k + 1].norm()];
        let floor = c.floor[self.k].max(c.floor[self.k + 1]);
        if !c.own && ends[0].max(ends[1]) <= floor {
            return None;
        }
        let through = |first: usize| {
            let on = first..first + WINDOW;
            interpolant(&freqs[on.clone()], &c.z[on], &self.at)
        };
        let [near, other] = self.windows.map(through);
        let unsure = self.highest(near.iter().zip(&other).map(|(p, q)| {
            let diff = (p - q).norm();
            if diff == 0.0 {
                return 0.0;
            }
            let size = p.norm().max(q.norm()).max(ends[0].min(ends[1])).max(floor);
            let e = diff / size;
            if e.is_finite() { e / AGREE } else { f64::MAX }
        }));
        if unsure.0 > 1.0 {
            return Some(unsure);
        }
        self.shape_need(&near, ends, floor, c.own)
    }

    /// How much `near` bends off the straight line or peaks above `ends`.
    fn shape_need(
        &self,
        near: &[Complex64],
        ends: [f64; 2],
        floor: f64,
        own: bool,
    ) -> Option<(f64, f64)> {
        let db = |a: f64, b: f64| 20.0 * (a / b).log10();
        let bent = near.iter().zip(1..).map(|(p, i)| {
            if !own && p.norm() <= floor {
                return 0.0;
            }
            let line = ends[0] * (ends[1] / ends[0]).powf(part(i));
            let off = db(p.norm(), line) / DRAWN_DB;
            if own { off.abs() } else { off }
        });
        let above = near.iter().map(|p| {
            let over = db(p.norm(), ends[0].max(ends[1])) / PEAK_DB;
            if own { over } else { 0.0 }
        });
        let (bent, above) = (self.highest(bent), self.highest(above));
        let worst = if above.0 > bent.0 { above } else { bent };
        (worst.0 > 1.0).then_some(worst)
    }

    /// The highest of the values at the places, and its frequency.
    fn highest(&self, values: impl Iterator<Item = f64>) -> (f64, f64) {
        let of = values.zip(self.at.iter().copied());
        of.fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
    }
}

/// How far place `i` is through its interval, in `log f`.
fn part(i: usize) -> f64 {
    i as f64 / (PLACES + 1) as f64
}

/// The rational function through the points `(f, z)` (an odd number of
/// them) at the frequencies `at`: barycentric on every other point, the
/// weights such that it passes the points between as well (the null vector
/// of their divided differences). Points of a simpler function leave the
/// weights open, and with them a pole anywhere: the outer two are then
/// left out.
fn interpolant(f: &[f64], z: &[Complex64], at: &[f64]) -> Vec<Complex64> {
    let (n, between) = (f.len(), f.len() / 2);
    let split = |i: usize, j: usize| (z[2 * i + 1] - z[2 * j]) / (f[2 * i + 1] - f[2 * j]);
    let mut slopes = Mat::<Complex64>::from_fn(between, n - between, split);
    let size = slopes.norm_max();
    if size == 0.0 {
        return vec![z[0]; at.len()];
    }
    for j in 0..(n - between) {
        for i in 0..between {
            slopes[(i, j)] /= size;
        }
    }
    let Ok(svd) = slopes.svd() else {
        return vec![Complex64::new(f64::NAN, 0.0); at.len()];
    };
    if n > 3 && svd.S()[between - 1].norm() < SIMPLER * svd.S()[0].norm() {
        return interpolant(&f[1..n - 1], &z[1..n - 1], at);
    }
    let value = |x: f64| {
        let mut sums = (Complex64::default(), Complex64::default());
        for (j, (&own, &z)) in f.iter().zip(z).step_by(2).enumerate() {
            let c = svd.V()[(j, between)] / (x - own);
            sums = (sums.0 + c * z, sums.1 + c);
        }
        sums.0 / sums.1
    };
    at.iter().map(|&x| value(x)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane's capacitance and inductance with modes `(f0, Q, R)`.
    fn plane(f: f64, modes: &[(f64, f64, f64)]) -> Complex64 {
        let w = std::f64::consts::TAU * f;
        let base = Complex64::new(1e-3, w * 0.2e-9 - 1.0 / (w * 1e-9));
        modes.iter().fold(base, |z, &(f0, q, r)| {
            z + r / Complex64::new(1.0, q * (f / f0 - f0 / f))
        })
    }

    fn sweep(points: usize) -> Vec<f64> {
        let step = 2e6f64.powf(1.0 / (points - 1) as f64);
        (0..points).map(|k| 1e3 * step.powi(k as i32)).collect()
    }

    /// `f` resolved on `freqs`: the points and the curve there.
    fn resolved(f: &dyn Fn(f64) -> Complex64, own: bool) -> (Vec<f64>, Vec<f64>) {
        let mut freqs = sweep(210);
        let mut fresh = vec![true; freqs.len()];
        for round in 0.. {
            let z: Vec<Complex64> = freqs.iter().map(|&x| f(x)).collect();
            let floor = vec![0.0; z.len()];
            let more: Vec<f64> = wanted((&freqs, &fresh), &[Curve { z, floor, own }], 1)
                .into_iter()
                .map(|(_, f)| f)
                .collect();
            if more.is_empty() {
                break;
            }
            assert!(round < ROUNDS, "{more:?}");
            freqs.extend(&more);
            freqs.sort_by(f64::total_cmp);
            fresh = freqs.iter().map(|x| more.contains(x)).collect();
        }
        let z = freqs.iter().map(|&x| f(x).norm()).collect();
        (freqs, z)
    }

    #[test]
    fn peaks_between_the_points_are_found_at_their_height() {
        let modes = [
            (6.1e8, 60.0, 40.0),
            (1.05e9, 25.0, 3.0),
            (1.62e9, 90.0, 80.0),
        ];
        let f = |x: f64| plane(x, &modes);
        let (freqs, z) = resolved(&f, true);
        assert!(freqs.len() < 260, "{}", freqs.len());
        for (f0, q, _) in modes {
            let near = |x: f64| (x / f0 - 1.0).abs() < 1.0 / q;
            let truth = (0..4000)
                .map(|i| f0 * (1.0 + (f64::from(i) / 2000.0 - 1.0) / q))
                .map(|x| f(x).norm())
                .fold(0.0, f64::max);
            let of = freqs.iter().zip(&z).filter(|(x, _)| near(**x));
            let found = of.map(|(_, z)| *z).fold(0.0, f64::max);
            assert!((found / truth - 1.0).abs() < 0.01, "{f0:e} {found} {truth}");
        }
    }

    #[test]
    fn a_curve_without_resonances_keeps_its_points() {
        let plain = |x: f64| Complex64::new(1e-3, -1.0 / (std::f64::consts::TAU * x * 1e-9));
        assert_eq!(resolved(&plain, true).0.len(), 210);
        let flat = resolved(&|_| Complex64::new(2.0, 0.0), true);
        assert_eq!(flat.0.len(), 210);
        let zero = resolved(&|_| Complex64::new(0.0, 0.0), false);
        assert_eq!(zero.0.len(), 210);
    }

    #[test]
    fn a_dip_is_resolved_for_a_port_and_not_for_a_transfer() {
        let dip = |x: f64| {
            let w = std::f64::consts::TAU * x;
            Complex64::new(1e-3, w * 0.5e-9 - 1.0 / (w * 1e-6))
        };
        let (own, transfer) = (resolved(&dip, true), resolved(&dip, false));
        assert!(own.0.len() > transfer.0.len());
        assert!(transfer.0.len() < 215, "{}", transfer.0.len());
        let lowest = own.1.iter().copied().fold(f64::MAX, f64::min);
        assert!(lowest < 1.1e-3, "{lowest}");
    }

    #[test]
    fn a_short_sweep_is_left_as_it_is() {
        let z = vec![Complex64::new(1.0, 0.0); 3];
        let floor = vec![0.0; 3];
        let c = [Curve {
            z,
            floor,
            own: true,
        }];
        assert!(wanted((&[1e6, 2e6, 3e6], &[true; 3]), &c, 1).is_empty());
    }

    #[test]
    fn decoupled_transfer_noise_below_floor_does_not_subdivide() {
        let freqs = sweep(160);
        // Deterministic pseudo-random 1e-12 ohm numerical noise on a decoupled transfer entry
        let z: Vec<Complex64> = freqs
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let re = ((i * 2654435761 % 997) as f64 / 997.0 - 0.5) * 1e-11;
                let im = ((i * 1597334677 % 991) as f64 / 991.0 - 0.5) * 1e-11;
                Complex64::new(re, im)
            })
            .collect();
        let floor = vec![TRANSFER_FLOOR; freqs.len()];
        let fresh = vec![true; freqs.len()];
        let c = [Curve {
            z,
            floor,
            own: false,
        }];
        assert!(
            wanted((&freqs, &fresh), &c, 1).is_empty(),
            "numerical noise below TRANSFER_FLOOR must not trigger subdivision"
        );
    }
}
