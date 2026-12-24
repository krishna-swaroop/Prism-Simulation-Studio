//! A load's impedance target and the margin against it
//!.

use serde::{Deserialize, Serialize};

/// The most a load's impedance may be, over frequency.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Target {
    /// `z_ohm` from DC to `f_max_hz`; nothing above.
    Flat { z_ohm: f64, f_max_hz: f64 },
    /// Points `[f Hz, Z Ω]`, straight lines between them in log-log;
    /// nothing outside the first and last point.
    Mask { points: Vec<[f64; 2]> },
}

impl Target {
    /// The limit at `f` (Ω), `None` where the target says nothing.
    #[must_use]
    pub fn at(&self, f: f64) -> Option<f64> {
        match self {
            Self::Flat { z_ohm, f_max_hz } => (f <= *f_max_hz).then_some(*z_ohm),
            Self::Mask { points } => {
                let k = points.iter().position(|p| p[0] >= f)?;
                if points[k][0] == f || k == 0 {
                    return (points[k][0] == f).then_some(points[k][1]);
                }
                let (a, b) = (points[k - 1], points[k]);
                let t = (f / a[0]).ln() / (b[0] / a[0]).ln();
                Some((a[1].ln() + t * (b[1] / a[1]).ln()).exp())
            }
        }
    }

    /// Checks the target's values.
    ///
    /// # Errors
    /// A value not positive and finite, or mask points not rising in `f`.
    pub fn check(&self) -> Result<(), String> {
        let ok = |x: f64| x.is_finite() && x > 0.0;
        match self {
            Self::Flat { z_ohm, f_max_hz } if ok(*z_ohm) && ok(*f_max_hz) => Ok(()),
            Self::Mask { points }
                if !points.is_empty()
                    && points.iter().all(|p| ok(p[0]) && ok(p[1]))
                    && points.windows(2).all(|w| w[0][0] < w[1][0]) =>
            {
                Ok(())
            }
            _ => Err("target: values must be positive, mask points rising in f".into()),
        }
    }
}

/// Margin in dB of `z` (Ω) under `limit`: positive when under.
#[must_use]
pub fn margin_db(limit: f64, z: f64) -> f64 {
    20.0 * (limit / z).log10()
}

/// The worst margin over `(f, |Z|)` points within `[f_lo, f_hi]` where
/// the target speaks: `(margin dB, f)`, `None` when no point is judged.
#[must_use]
pub fn worst(target: &Target, curve: &[(f64, f64)], band: [f64; 2]) -> Option<(f64, f64)> {
    curve
        .iter()
        .filter(|(f, _)| *f >= band[0] && *f <= band[1])
        .filter_map(|&(f, z)| target.at(f).map(|lim| (margin_db(lim, z), f)))
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_and_mask_limits() {
        let t = Target::Flat {
            z_ohm: 0.03 / 3.0,
            f_max_hz: 100e6,
        };
        assert!((t.at(1e6).unwrap() - 0.01).abs() < 1e-15);
        assert_eq!(t.at(200e6), None);
        let m = Target::Mask {
            points: vec![[1e3, 1e-3], [1e5, 1e-1]],
        };
        assert!((m.at(1e4).unwrap() - 1e-2).abs() < 1e-15);
        assert_eq!(m.at(1e3), Some(1e-3));
        assert_eq!(m.at(1e2), None);
        assert_eq!(m.at(1e6), None);
        assert!(m.check().is_ok() && t.check().is_ok());
        assert!(
            Target::Mask {
                points: vec![[1e5, 1.0], [1e3, 1.0]]
            }
            .check()
            .is_err()
        );
    }

    #[test]
    fn worst_margin_in_band() {
        let t = Target::Flat {
            z_ohm: 0.01 / 1.0,
            f_max_hz: 1e9,
        };
        let curve = [(1e5, 0.005), (1e6, 0.02), (1e7, 0.008), (2e9, 1.0)];
        let (m, f) = worst(&t, &curve, [1e4, 1e10]).unwrap();
        assert_eq!(f, 1e6);
        assert!((m - margin_db(0.01, 0.02)).abs() < 1e-12 && m < 0.0);
        assert_eq!(worst(&t, &curve, [3e9, 4e9]), None);
    }
}
