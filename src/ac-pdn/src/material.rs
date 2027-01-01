//! A gap's frequency weights from its material ([`pi_board::material`]).

use crate::policy::MU0;
use pi_board::material::Stack;
use pi_board::material::copper::plane_surface_impedance;
use sim_numerics::Complex64;

/// Surface impedance per square of a conductor of thickness `t`, seen from
/// the side that carries the current.
#[must_use]
pub fn wall_impedance(t: f64, sigma: f64, w: f64) -> Complex64 {
    plane_surface_impedance(1.0 / sigma, t, w).map_or_else(|_| thick(sigma, w), |z| z.z_self)
}

/// Field on one face of a conductor of thickness `t` per current on the other,
/// per square: the direct resistance at low frequency, nothing once the faces
/// are skin depths apart.
#[must_use]
pub fn through_impedance(t: f64, sigma: f64, w: f64) -> Complex64 {
    plane_surface_impedance(1.0 / sigma, t, w).map_or_else(|_| Complex64::new(0.0, 0.0), |z| z.z_tr)
}

/// `(1 + j) ρ / δ`: a conductor much thicker than the skin depth.
fn thick(sigma: f64, w: f64) -> Complex64 {
    let r = (w * MU0 / (2.0 * sigma)).sqrt();
    Complex64::new(r, r)
}

/// What a hole's flux costs more beside copper with loss: `1 / m²`, `m =
/// jωμ₀h / Z_ser` the share of the cavity's voltage that is flux and not the
/// copper's own. With `x = R / ωμ₀h` that is `(1 + x/j)²`; its last part,
/// `(x/j)²`, is taken as loss too, so that the hole blocks the plane at direct
/// current without storing energy.
#[must_use]
pub fn crowding(series: Complex64, field: f64) -> Complex64 {
    let x = series.re / field;
    Complex64::new(1.0, -(2.0 * x + x * x))
}

/// The two weights of a gap.
pub trait Series {
    /// Series impedance per square, `jωμ₀h` and both plates' own.
    fn series(&self, w: f64) -> Complex64;
    /// The own impedance of the upper (0) or lower (1) plate.
    fn plate(&self, side: usize, w: f64) -> Complex64;
    /// Shunt admittance per area, `jωε/h`.
    fn shunt(&self, w: f64) -> Complex64;
}

impl Series for Stack {
    fn series(&self, w: f64) -> Complex64 {
        Complex64::new(0.0, w * MU0 * self.h) + self.plate(0, w) + self.plate(1, w)
    }

    fn plate(&self, side: usize, w: f64) -> Complex64 {
        self.thickness[side].map_or_else(
            || thick(self.sigma, w),
            |t| wall_impedance(t, self.sigma, w),
        )
    }

    fn shunt(&self, w: f64) -> Complex64 {
        Complex64::new(0.0, w) * self.eps(w) / self.h
    }
}
