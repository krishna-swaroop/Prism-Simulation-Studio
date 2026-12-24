//! Copper: the two-sided surface impedance of a plane of finite thickness.
//!
//! A conducting sheet of thickness `t` between two faces is described by a
//! 2×2 surface impedance matrix relating the tangential electric field on
//! each face to the surface currents on both faces:
//!
//! ```text
//! Z_self = gamma rho coth(gamma t)      Z_tr = gamma rho / sinh(gamma t)
//! gamma  = (1 + j) / delta              delta = sqrt(2 rho / (w mu0))
//! ```
//!
//! Both tend to the DC sheet resistance `rho / t` as `w -> 0`, so the AC
//! model is continuous with the DC engine. At high frequency
//! `Z_self -> (1 + j) rho / delta` and `Z_tr -> 0`.
//!
//! Evaluation uses three regimes, switched on `x = gamma t`:
//!
//! - `|x| < 1e-3` ([`SERIES_SWITCH`]): Taylor series of `x coth x` and
//!   `x / sinh x` to `x^6`; the truncation error is `O(|x|^8) < 1e-24`
//!   relative.
//! - `Re(x) > 30` ([`LIMIT_SWITCH`]): large-argument forms `coth x = 1`,
//!   `1 / sinh x = 2 e^{-x}`; the neglected terms are `O(e^{-60})` relative.
//! - otherwise: the exact functions written with `e^{-2x}` so they never
//!   overflow.

use sim_numerics::Complex64;

/// An input that is not a finite, positive quantity (a frequency may be 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unphysical;

fn positive(value: f64) -> Result<f64, Unphysical> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(Unphysical)
    }
}

/// Vacuum permeability `mu0`, H/m (CODATA 2018 recommended value).
pub const MU0_H_PER_M: f64 = 1.256_637_062_12e-6;

/// Below this `|gamma t|` the small-argument series is used.
pub const SERIES_SWITCH: f64 = 1e-3;
/// Above this `Re(gamma t)` the large-argument limit is used.
pub const LIMIT_SWITCH: f64 = 30.0;

/// Skin depth `delta = sqrt(2 rho / (w mu0))`, metres. `w` must be positive.
pub fn skin_depth_m(rho_ohm_m: f64, omega_rad_s: f64) -> Result<f64, Unphysical> {
    let rho = positive(rho_ohm_m)?;
    let w = positive(omega_rad_s)?;
    Ok((2.0 * rho / (w * MU0_H_PER_M)).sqrt())
}

/// `gamma = (1 + j) / delta`, per metre; zero at `w = 0`.
pub fn gamma_per_m(rho_ohm_m: f64, omega_rad_s: f64) -> Result<Complex64, Unphysical> {
    positive(rho_ohm_m)?;
    if omega_rad_s == 0.0 {
        return Ok(Complex64::new(0.0, 0.0));
    }
    let delta = skin_depth_m(rho_ohm_m, omega_rad_s)?;
    Ok(Complex64::new(1.0, 1.0) / delta)
}

/// Which evaluation was used for a [`SurfaceImpedance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Regime {
    /// Small-argument series, `|gamma t| < SERIES_SWITCH`.
    Series,
    /// Exact hyperbolic functions.
    Exact,
    /// Large-argument limit, `Re(gamma t) > LIMIT_SWITCH`.
    Limit,
}

/// Two-sided surface impedance of a plane, ohms per square.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceImpedance {
    /// Self term: field on a face per unit surface current on that face.
    pub z_self: Complex64,
    /// Transfer term: field on a face per unit surface current on the other.
    pub z_tr: Complex64,
    /// The evaluation regime.
    pub regime: Regime,
}

/// Surface impedance of a smooth plane of resistivity `rho` and thickness
/// `t` at angular frequency `w >= 0`.
pub fn plane_surface_impedance(
    rho_ohm_m: f64,
    thickness_m: f64,
    omega_rad_s: f64,
) -> Result<SurfaceImpedance, Unphysical> {
    let rho = positive(rho_ohm_m)?;
    let t = positive(thickness_m)?;
    let gamma = gamma_per_m(rho, omega_rad_s)?;
    let x = gamma * t;
    if x.norm() < SERIES_SWITCH {
        return Ok(series(rho, t, x));
    }
    if x.re > LIMIT_SWITCH {
        return Ok(limit(rho, gamma, x));
    }
    let e2 = (-2.0 * x).exp();
    let one = Complex64::new(1.0, 0.0);
    let denom = one - e2;
    Ok(SurfaceImpedance {
        z_self: gamma * rho * (one + e2) / denom,
        z_tr: gamma * rho * 2.0 * (-x).exp() / denom,
        regime: Regime::Exact,
    })
}

/// Series of `x coth x` and `x / sinh x` scaled by `rho / t`.
fn series(rho: f64, t: f64, x: Complex64) -> SurfaceImpedance {
    let r = rho / t;
    let x2 = x * x;
    let x4 = x2 * x2;
    let x6 = x4 * x2;
    let one = Complex64::new(1.0, 0.0);
    SurfaceImpedance {
        z_self: (one + x2 / 3.0 - x4 / 45.0 + x6 * (2.0 / 945.0)) * r,
        z_tr: (one - x2 / 6.0 + x4 * (7.0 / 360.0) - x6 * (31.0 / 15120.0)) * r,
        regime: Regime::Series,
    }
}

/// Large-argument forms: `coth x = 1`, `1 / sinh x = 2 e^{-x}`.
fn limit(rho: f64, gamma: Complex64, x: Complex64) -> SurfaceImpedance {
    SurfaceImpedance {
        z_self: gamma * rho,
        z_tr: gamma * rho * 2.0 * (-x).exp(),
        regime: Regime::Limit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_inputs() {
        assert!(plane_surface_impedance(0.0, 35e-6, 1.0).is_err());
        assert!(plane_surface_impedance(1.7e-8, -1.0, 1.0).is_err());
        assert!(plane_surface_impedance(1.7e-8, 35e-6, -1.0).is_err());
        assert!(plane_surface_impedance(1.7e-8, 35e-6, f64::NAN).is_err());
    }

    #[test]
    fn dc_is_sheet_resistance() {
        let z = plane_surface_impedance(1.7e-8, 35e-6, 0.0).unwrap();
        assert_eq!(z.regime, Regime::Series);
        assert_eq!(z.z_self, Complex64::new(1.7e-8 / 35e-6, 0.0));
        assert_eq!(z.z_tr, z.z_self);
    }
}

#[cfg(test)]
#[path = "copper_tests.rs"]
mod more_tests;
