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

/// `(1 + j) ρ / δ`: a conductor much thicker than the skin depth.
fn thick(sigma: f64, w: f64) -> Complex64 {
    let r = (w * MU0 / (2.0 * sigma)).sqrt();
    Complex64::new(r, r)
}

/// The two weights of a gap.
pub trait Series {
    /// Series impedance per square, `jωμ₀h` and both plates' own.
    fn series(&self, w: f64) -> Complex64;
    /// Shunt admittance per area, `jωε/h`.
    fn shunt(&self, w: f64) -> Complex64;
}

impl Series for Stack {
    fn series(&self, w: f64) -> Complex64 {
        let plate = |t: Option<f64>| {
            t.map_or_else(
                || thick(self.sigma, w),
                |t| wall_impedance(t, self.sigma, w),
            )
        };
        Complex64::new(0.0, w * MU0 * self.h) + plate(self.thickness[0]) + plate(self.thickness[1])
    }

    fn shunt(&self, w: f64) -> Complex64 {
        Complex64::new(0.0, w) * self.eps(w) / self.h
    }
}
