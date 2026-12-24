//! Parts attached over the whole sweep, and what each part does
//!.

use crate::impedance::attach::{Attached, Seat, attach};
use crate::impedance::extraction::Extraction;
use crate::impedance::target::{Target, worst};
use sim_numerics::Complex64;

/// A loaded site: where its part sits and the part's impedance at each
/// frequency of the extraction.
#[derive(Clone, Debug)]
pub struct Site {
    pub at: Seat,
    pub z: Vec<Complex64>,
}

/// The parts attached at every frequency, observing `observed`.
#[derive(Clone, Debug)]
pub struct Evaluation {
    pub freqs: Vec<f64>,
    pub observed: Vec<usize>,
    pub points: Vec<Attached>,
}

/// Attaches `sites` to `x` at every frequency.
///
/// # Errors
/// A site whose impedances do not cover the sweep, or a singular point.
pub fn evaluate(x: &Extraction, observed: &[usize], sites: &[Site]) -> Result<Evaluation, String> {
    if sites.iter().any(|s| s.z.len() != x.freqs.len()) {
        return Err("evaluate: a part's impedance does not cover the sweep".into());
    }
    let seats: Vec<Seat> = sites.iter().map(|s| s.at).collect();
    let points = (0..x.freqs.len())
        .map(|k| {
            let zt: Vec<Complex64> = sites.iter().map(|s| s.z[k]).collect();
            attach(&x.z[k], x.ports(), observed, &seats, &zt)
                .map_err(|e| format!("{e} at {} Hz", x.freqs[k]))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Evaluation {
        freqs: x.freqs.clone(),
        observed: observed.to_vec(),
        points,
    })
}

impl Evaluation {
    /// `(f, Z)` at observed port `a` against observed port `b` (`a == b`:
    /// the self impedance).
    #[must_use]
    pub fn curve(&self, a: usize, b: usize) -> Vec<(f64, Complex64)> {
        let k = self.observed.len();
        self.freqs
            .iter()
            .zip(&self.points)
            .map(|(&f, p)| (f, p.z[a * k + b]))
            .collect()
    }

    /// The same with site `j`'s part removed.
    #[must_use]
    pub fn curve_without(&self, j: usize, a: usize, b: usize) -> Vec<(f64, Complex64)> {
        let k = self.observed.len();
        self.freqs
            .iter()
            .zip(&self.points)
            .map(|(&f, p)| (f, p.without(j)[a * k + b]))
            .collect()
    }

    /// Each site's share of observed port `a`'s drive current at point `i`:
    /// `|I_part| / 1 A`.
    #[must_use]
    pub fn shares(&self, i: usize, a: usize) -> Vec<f64> {
        self.points[i]
            .part_currents(a)
            .iter()
            .map(|c| c.norm())
            .collect()
    }

    /// Per site, the worst margin at observed port `a` with that part
    /// removed (`None` where no point is judged).
    #[must_use]
    pub fn if_removed(&self, a: usize, target: &Target, band: [f64; 2]) -> Vec<Option<(f64, f64)>> {
        let sites = self.points.first().map_or(0, |p| p.l);
        (0..sites)
            .map(|j| {
                let c = mags(&self.curve_without(j, a, a));
                worst(target, &c, band)
            })
            .collect()
    }
}

/// `(f, |Z|)` of a curve.
#[must_use]
pub fn mags(curve: &[(f64, Complex64)]) -> Vec<(f64, f64)> {
    curve.iter().map(|&(f, z)| (f, z.norm())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    /// Two ports: a plane capacitance `C` common to both, a series `R + jωL`
    /// between them.
    fn board(freqs: &[f64]) -> Extraction {
        let z = freqs
            .iter()
            .map(|&f| {
                let w = std::f64::consts::TAU * f;
                let zc = 1.0 / c(0.0, w * 10e-9);
                let zs = c(2e-3, w * 0.5e-9);
                vec![zc, zc, zc, zc + zs]
            })
            .collect();
        Extraction {
            names: vec!["U1".into(), "C1".into()],
            freqs: freqs.to_vec(),
            z,
        }
    }

    #[test]
    fn removing_the_only_part_gives_the_bare_board() {
        let freqs: Vec<f64> = (0..30).map(|k| 1e4 * 10f64.powf(k as f64 / 6.0)).collect();
        let x = board(&freqs);
        let part = |f: f64| {
            let w = std::f64::consts::TAU * f;
            c(5e-3, w * 0.4e-9 - 1.0 / (w * 1e-6))
        };
        let site = Site {
            at: 1.into(),
            z: freqs.iter().map(|&f| part(f)).collect(),
        };
        let e = evaluate(&x, &[0], &[site]).unwrap();
        let bare = evaluate(&x, &[0], &[]).unwrap();
        for (a, b) in e.curve_without(0, 0, 0).iter().zip(bare.curve(0, 0)) {
            assert!((a.1 - b.1).norm() <= 1e-9 * b.1.norm());
        }
        // all of the drive current goes into the part well above the plane's
        // own corner, none at the lowest point
        let hi = e.shares(e.freqs.len() / 2, 0)[0];
        assert!(hi > 0.9, "{hi}");
        let t = Target::Flat {
            z_ohm: 0.05 / 1.0,
            f_max_hz: 1e8,
        };
        let r = e.if_removed(0, &t, [1e4, 1e8]);
        assert!(r[0].is_some_and(|(m, _)| m < 0.0));
        assert!(
            evaluate(
                &x,
                &[0],
                &[Site {
                    at: 1.into(),
                    z: vec![]
                }]
            )
            .is_err()
        );
    }
}
