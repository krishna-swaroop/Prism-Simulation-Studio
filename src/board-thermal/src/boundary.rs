//! Exposed-face boundaries: convection and grey-body radiation.
//!
//! A face's heat loss per area at surface temperature `T` is
//! `h_c (T - T_amb) + h_r (T - T_sur)`, with radiation linearised as
//! `h_r = eps sigma (T^2 + T_sur^2)(T + T_sur)` in kelvin, so
//! `h_r (T - T_sur) = eps sigma (T^4 - T_sur^4)` exactly at `T`.
//!
//! Convection is a fixed coefficient, or a flat-plate correlation in air
//! re-evaluated at the surface temperature (film properties at the mean of
//! surface and ambient):
//! - natural, vertical plate: Churchill–Chu over the full range;
//! - natural, horizontal plate, hot face up: `Nu = 0.54 Ra^1/4` up to
//!   `Ra = 1e7`, `0.15 Ra^1/3` above; hot face down: `Nu = 0.27 Ra^1/4`
//!   (characteristic length area / perimeter);
//! - forced, flat plate: laminar `Nu = 0.664 Re^1/2 Pr^1/3` up to
//!   `Re = 5e5`, mixed `(0.037 Re^4/5 - 871) Pr^1/3` above.
//!
//! Each correlation is the standard textbook form.

/// Stefan–Boltzmann constant, W/(m^2 K^4) (CODATA 2018, exact).
pub const SIGMA_W_PER_M2_K4: f64 = 5.670_374_419e-8;
/// 0 C in kelvin.
pub const KELVIN_OFFSET: f64 = 273.15;
/// Standard gravity, m/s^2.
pub const G_M_PER_S2: f64 = 9.806_65;

/// How a face convects.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Convection {
    /// Vacuum, or a face with no air.
    None,
    /// Fixed coefficient, W/(m^2 K).
    Fixed { h_w_per_m2_k: f64 },
    /// Natural convection; `length_m` is the plate's characteristic length.
    Natural {
        orientation: Orientation,
        length_m: f64,
    },
    /// Forced convection along a plate of `length_m` in the flow direction.
    Forced { speed_m_per_s: f64, length_m: f64 },
}

/// Which way a natural-convection face looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Orientation {
    Vertical,
    /// Horizontal, the face looking up.
    FacingUp,
    /// Horizontal, the face looking down.
    FacingDown,
}

/// One face's boundary.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FaceBoundary {
    pub convection: Convection,
    /// Grey-body emissivity, 0 turns radiation off.
    pub emissivity: f64,
}

impl FaceBoundary {
    /// No convection and no radiation: an adiabatic face.
    pub const ADIABATIC: Self = Self {
        convection: Convection::None,
        emissivity: 0.0,
    };

    /// Whether the face can lose heat at all.
    #[must_use]
    pub fn is_live(&self) -> bool {
        self.emissivity > 0.0
            || match self.convection {
                Convection::None => false,
                Convection::Fixed { h_w_per_m2_k } => h_w_per_m2_k > 0.0,
                Convection::Natural { .. } => true,
                Convection::Forced { speed_m_per_s, .. } => speed_m_per_s > 0.0,
            }
    }

    /// Convection and radiation coefficients at surface temperature
    /// `surface_c`, W/(m^2 K).
    #[must_use]
    pub fn coefficients(&self, surface_c: f64, ambient_c: f64, surroundings_c: f64) -> (f64, f64) {
        (
            convection_h(&self.convection, surface_c, ambient_c),
            radiation_h(self.emissivity, surface_c, surroundings_c),
        )
    }
}

/// Linearised radiation coefficient, W/(m^2 K).
#[must_use]
pub fn radiation_h(emissivity: f64, surface_c: f64, surroundings_c: f64) -> f64 {
    if emissivity <= 0.0 {
        return 0.0;
    }
    let t = surface_c + KELVIN_OFFSET;
    let s = surroundings_c + KELVIN_OFFSET;
    emissivity * SIGMA_W_PER_M2_K4 * (t * t + s * s) * (t + s)
}

/// Dry air at 1 atm, film temperature `t_c`: (conductivity W/(m K),
/// kinematic viscosity m^2/s, Prandtl number). Linear fits of the standard
/// table over 250..400 K, within 1% there.
#[must_use]
pub fn air(t_c: f64) -> (f64, f64, f64) {
    let t = (t_c + KELVIN_OFFSET).clamp(200.0, 600.0);
    let k = 0.02624 + 7.58e-5 * (t - 300.0);
    let nu = 15.89e-6 + 9.9e-8 * (t - 300.0);
    let pr = 0.707 - 1.2e-4 * (t - 300.0);
    (k, nu, pr)
}

/// Convection coefficient at `surface_c`, W/(m^2 K).
#[must_use]
pub fn convection_h(convection: &Convection, surface_c: f64, ambient_c: f64) -> f64 {
    match *convection {
        Convection::None => 0.0,
        Convection::Fixed { h_w_per_m2_k } => h_w_per_m2_k,
        Convection::Natural {
            orientation,
            length_m,
        } => natural_h(orientation, length_m, surface_c, ambient_c),
        Convection::Forced {
            speed_m_per_s,
            length_m,
        } => forced_h(speed_m_per_s, length_m, 0.5 * (surface_c + ambient_c)),
    }
}

fn natural_h(orientation: Orientation, length_m: f64, surface_c: f64, ambient_c: f64) -> f64 {
    let film = 0.5 * (surface_c + ambient_c);
    let (k, nu, pr) = air(film);
    let dt = (surface_c - ambient_c).abs();
    if dt <= 0.0 || length_m <= 0.0 {
        return 0.0;
    }
    let beta = 1.0 / (film + KELVIN_OFFSET);
    let alpha = nu / pr;
    let ra = G_M_PER_S2 * beta * dt * length_m.powi(3) / (nu * alpha);
    // A face colder than the air turns the plume over: facing up then
    // behaves as hot-facing-down and the other way round.
    let hot = surface_c >= ambient_c;
    let nusselt = match (orientation, hot) {
        (Orientation::Vertical, _) => {
            let den = (1.0 + (0.492 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0);
            (0.825 + 0.387 * ra.powf(1.0 / 6.0) / den).powi(2)
        }
        (Orientation::FacingUp, true) | (Orientation::FacingDown, false) => {
            if ra <= 1e7 {
                0.54 * ra.powf(0.25)
            } else {
                0.15 * ra.cbrt()
            }
        }
        (Orientation::FacingDown, true) | (Orientation::FacingUp, false) => 0.27 * ra.powf(0.25),
    };
    nusselt * k / length_m
}

fn forced_h(speed_m_per_s: f64, length_m: f64, film_c: f64) -> f64 {
    let (k, nu, pr) = air(film_c);
    if length_m <= 0.0 || speed_m_per_s <= 0.0 {
        return 0.0;
    }
    let re = speed_m_per_s * length_m / nu;
    let nusselt = if re <= 5e5 {
        0.664 * re.sqrt() * pr.cbrt()
    } else {
        (0.037 * re.powf(0.8) - 871.0) * pr.cbrt()
    };
    nusselt * k / length_m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radiation_linearisation_is_exact_at_the_surface_temperature() {
        let (eps, t, s) = (0.9, 85.0, 25.0);
        let h = radiation_h(eps, t, s);
        let exact =
            eps * SIGMA_W_PER_M2_K4 * ((t + KELVIN_OFFSET).powi(4) - (s + KELVIN_OFFSET).powi(4));
        assert!((h * (t - s) / exact - 1.0).abs() < 1e-12);
    }

    #[test]
    fn natural_convection_on_a_board_is_a_few_w_per_m2_k() {
        let h = natural_h(Orientation::FacingUp, 0.025, 60.0, 25.0);
        assert!((5.0..15.0).contains(&h), "{h}");
        let v = natural_h(Orientation::Vertical, 0.1, 60.0, 25.0);
        assert!((3.0..10.0).contains(&v), "{v}");
    }
}
