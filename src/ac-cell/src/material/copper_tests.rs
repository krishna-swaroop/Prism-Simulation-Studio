//! Surface impedance limits, regime and continuity.

use super::*;
use std::f64::consts::TAU;

const RHO: f64 = 1.0 / 5.8e7;
const T: f64 = 35e-6;

fn rel(a: Complex64, b: Complex64) -> f64 {
    (a - b).norm() / b.norm()
}

/// Angular frequency at which `t / delta = ratio`.
fn omega_for_t_over_delta(ratio: f64) -> f64 {
    let delta = T / ratio;
    2.0 * RHO / (MU0_H_PER_M * delta * delta)
}

#[test]
fn low_frequency_both_tend_to_sheet_resistance() {
    let dc = Complex64::new(RHO / T, 0.0);
    for f in [1e-3, 0.1, 1.0] {
        let z = plane_surface_impedance(RHO, T, TAU * f).unwrap();
        assert!(rel(z.z_self, dc) < 1e-6, "f = {f}: {:?}", z.z_self);
        assert!(rel(z.z_tr, dc) < 1e-6, "f = {f}: {:?}", z.z_tr);
    }
}

#[test]
fn high_frequency_self_tends_to_skin_impedance_and_transfer_vanishes() {
    for f in [1e10, 3e10, 1e11] {
        let w = TAU * f;
        let delta = skin_depth_m(RHO, w).unwrap();
        let z = plane_surface_impedance(RHO, T, w).unwrap();
        let skin = Complex64::new(1.0, 1.0) * (RHO / delta);
        assert!(rel(z.z_self, skin) < 1e-12, "f = {f}");
        assert!(z.z_tr.norm() / z.z_self.norm() < 1e-12, "f = {f}");
    }
    let z = plane_surface_impedance(RHO, T, TAU * 1e11).unwrap();
    assert_eq!(z.regime, Regime::Limit);
}

#[test]
fn exact_regime_matches_hyperbolic_definitions() {
    // t / delta = 1: x = 1 + j, evaluated directly with num-complex.
    let w = omega_for_t_over_delta(1.0);
    let z = plane_surface_impedance(RHO, T, w).unwrap();
    assert_eq!(z.regime, Regime::Exact);
    let gamma = Complex64::new(1.0, 1.0) / T;
    let x = gamma * T;
    let z_self = gamma * RHO * x.cosh() / x.sinh();
    let z_tr = gamma * RHO / x.sinh();
    assert!(rel(z.z_self, z_self) < 1e-14);
    assert!(rel(z.z_tr, z_tr) < 1e-14);
}

fn check_continuous(w_switch: f64, below: Regime, above: Regime) -> Result<(), super::Unphysical> {
    let lo = plane_surface_impedance(RHO, T, w_switch * (1.0 - 1e-14))?;
    let hi = plane_surface_impedance(RHO, T, w_switch * (1.0 + 1e-14))?;
    assert_eq!(lo.regime, below);
    assert_eq!(hi.regime, above);
    assert!(rel(lo.z_self, hi.z_self) < 1e-11, "{lo:?} vs {hi:?}");
    // Z_tr is ~e^{-30} of Z_self at the limit switch; compare on its own scale.
    assert!(rel(lo.z_tr, hi.z_tr) < 1e-11, "{lo:?} vs {hi:?}");
    Ok(())
}

#[test]
fn continuous_across_series_switch() {
    // |x| = sqrt(2) t / delta.
    let w = omega_for_t_over_delta(SERIES_SWITCH / 2f64.sqrt());
    check_continuous(w, Regime::Series, Regime::Exact).unwrap();
}

#[test]
fn continuous_across_limit_switch() {
    // Re(x) = t / delta.
    let w = omega_for_t_over_delta(LIMIT_SWITCH);
    check_continuous(w, Regime::Exact, Regime::Limit).unwrap();
}
