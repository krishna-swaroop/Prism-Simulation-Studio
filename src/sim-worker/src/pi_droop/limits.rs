//! How far a load's voltage moves in one case, against its rail's limits.

use pdn::transient::response::Response;
use sim_contracts::{DroopExtreme, Rail};

/// One rail's limits as magnitudes about its nominal voltage.
pub(super) struct Limits {
    pub nominal: f64,
    pub sign: f64,
    pub ripple: Option<f64>,
    pub low: Option<f64>,
    pub high: Option<f64>,
}

impl Limits {
    pub fn new(rail: &Rail) -> Self {
        let [a, b] = rail.band_v();
        let negative = rail.voltage_v < 0.0;
        let (low, high) = if negative { (b, a) } else { (a, b) };
        Self {
            nominal: rail.voltage_v.abs(),
            sign: if negative { -1.0 } else { 1.0 },
            ripple: rail.ripple_v(),
            low: low.map(f64::abs),
            high: high.map(f64::abs),
        }
    }

    /// The voltage `drop` below nominal, with the rail's sign.
    pub fn volts(&self, drop: f64) -> f64 {
        self.sign * (self.nominal - drop)
    }

    /// `swing` against the ripple limit and the rail's band.
    pub fn extreme(&self, swing: &Swing) -> DroopExtreme {
        let (dip, rise) = (swing.dip.max(0.0), swing.rise.max(0.0));
        let ends = [self.volts(dip), self.volts(-rise)];
        let margin = [
            self.ripple.map(|r| r - dip.max(rise)),
            self.low.map(|l| self.nominal - dip - l),
            self.high.map(|h| h - self.nominal - rise),
        ];
        DroopExtreme {
            min_v: ends[0].min(ends[1]),
            max_v: ends[0].max(ends[1]),
            droop_v: dip,
            overshoot_v: rise,
            t_min_s: swing.t_dip,
            t_max_s: swing.t_rise,
            margin_v: margin.into_iter().flatten().reduce(f64::min),
            converter_limited_s: swing.limited_s,
        }
    }
}

/// The largest dip and rise about the voltage before the loads step.
#[derive(Default)]
pub(super) struct Swing {
    pub dip: f64,
    pub rise: f64,
    pub t_dip: Option<f64>,
    pub t_rise: Option<f64>,
    /// How long a converter was at its limits, on a rail with one.
    pub limited_s: Option<f64>,
}

impl Swing {
    /// Of `r`, about the drop at `idle`.
    pub fn of(r: &Response, idle: f64, limited_s: Option<f64>) -> Self {
        Self {
            dip: r.max_drop - idle,
            rise: idle - r.min_drop,
            t_dip: Some(r.max_drop_time),
            t_rise: Some(r.min_drop_time),
            limited_s,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: Limits = Limits {
        nominal: 1.0,
        sign: 1.0,
        ripple: Some(0.05),
        low: Some(0.97),
        high: Some(1.02),
    };

    /// The tightest of the ripple limit and both ends of the band.
    #[test]
    fn the_nearest_limit_gives_the_margin() {
        let margin = |dip, rise| {
            let e = LIMITS.extreme(&Swing {
                dip,
                rise,
                ..Swing::default()
            });
            assert!(
                (e.min_v - (1.0 - dip)).abs() < 1e-12 && (e.max_v - (1.0 + rise)).abs() < 1e-12
            );
            e.margin_v.unwrap()
        };
        assert!((margin(0.01, 0.03) + 0.01).abs() < 1e-12);
        assert!((margin(0.02, 0.0) - 0.01).abs() < 1e-12);
    }
}
