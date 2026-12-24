//! Capacitance derating from tables: `C/C0`
//! against DC bias (V) and against temperature (°C), per part number, from
//! vendor or user data only. A part with no table is not derated; there are
//! no built-in curves.

use serde::{Deserialize, Serialize};

/// `C/C0` against one variable: points `[x, ratio]`, linear between points
/// and held at the ends.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Curve {
    pub points: Vec<[f64; 2]>,
}

impl Curve {
    /// The curve with its points in order.
    ///
    /// # Errors
    /// No points, a non-finite value, a ratio not above zero, or two points
    /// at the same `x`.
    pub fn new(mut points: Vec<[f64; 2]>) -> Result<Self, String> {
        if points.is_empty() {
            return Err("derating curve without points".into());
        }
        if points
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || p[1] <= 0.0)
        {
            return Err("derating curve: values must be finite and ratios above zero".into());
        }
        points.sort_by(|a, b| a[0].total_cmp(&b[0]));
        if points.windows(2).any(|w| w[0][0] == w[1][0]) {
            return Err("derating curve: two points at the same value".into());
        }
        Ok(Self { points })
    }

    /// The ratio at `x`.
    #[must_use]
    pub fn at(&self, x: f64) -> f64 {
        let p = &self.points;
        let n = p.len();
        if x <= p[0][0] {
            return p[0][1];
        }
        if x >= p[n - 1][0] {
            return p[n - 1][1];
        }
        let k = p.partition_point(|q| q[0] <= x).clamp(1, n - 1);
        let t = (x - p[k - 1][0]) / (p[k][0] - p[k - 1][0]);
        p[k - 1][1] * (1.0 - t) + p[k][1] * t
    }
}

/// A capacitor's derating tables.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Derating {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dc_bias: Option<Curve>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<Curve>,
}

impl Derating {
    /// The tables of the contract's `CapacitorDerating`.
    ///
    /// # Errors
    /// A table that [`Curve::new`] refuses.
    pub fn from_contract(d: &sim_contracts::CapacitorDerating) -> Result<Self, String> {
        let curve = |pts: Vec<[f64; 2]>| Curve::new(pts);
        Ok(Self {
            dc_bias: d
                .dc_bias
                .as_ref()
                .map(|p| curve(p.iter().map(|x| [x.v, x.c_ratio]).collect()))
                .transpose()?,
            temperature: d
                .temperature
                .as_ref()
                .map(|p| curve(p.iter().map(|x| [x.t_c, x.c_ratio]).collect()))
                .transpose()?,
        })
    }

    /// `C/C0` at `bias_v` and `temp_c`; 1 for a table that is absent.
    #[must_use]
    pub fn factor(&self, bias_v: f64, temp_c: f64) -> f64 {
        self.dc_bias.as_ref().map_or(1.0, |c| c.at(bias_v.abs()))
            * self.temperature.as_ref().map_or(1.0, |c| c.at(temp_c))
    }

    /// Whether any table is given.
    #[must_use]
    pub fn any(&self) -> bool {
        self.dc_bias.is_some() || self.temperature.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_on_points_linear_between_held_outside() {
        let c = Curve::new(vec![[3.3, 0.55], [0.0, 1.0], [1.8, 0.8]]).unwrap();
        assert_eq!(c.at(0.0), 1.0);
        assert_eq!(c.at(1.8), 0.8);
        assert_eq!(c.at(3.3), 0.55);
        assert!((c.at(0.9) - 0.9).abs() < 1e-15);
        assert_eq!(c.at(-1.0), 1.0);
        assert_eq!(c.at(10.0), 0.55);
    }

    #[test]
    fn both_tables_multiply_and_absent_ones_are_one() {
        let d = Derating {
            dc_bias: Some(Curve::new(vec![[0.0, 1.0], [2.0, 0.5]]).unwrap()),
            temperature: Some(Curve::new(vec![[25.0, 1.0], [85.0, 0.9]]).unwrap()),
        };
        assert!((d.factor(1.0, 85.0) - 0.75 * 0.9).abs() < 1e-15);
        assert!((d.factor(-1.0, 25.0) - 0.75).abs() < 1e-15);
        assert_eq!(Derating::default().factor(5.0, 125.0), 1.0);
        assert!(!Derating::default().any());
    }

    #[test]
    fn bad_curves_are_refused() {
        assert!(Curve::new(vec![]).is_err());
        assert!(Curve::new(vec![[0.0, 0.0]]).is_err());
        assert!(Curve::new(vec![[1.0, 1.0], [1.0, 0.9]]).is_err());
        assert!(Curve::new(vec![[f64::NAN, 1.0]]).is_err());
    }
}
