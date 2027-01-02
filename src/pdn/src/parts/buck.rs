//! The averaged model of a step-down switching converter: over a switching
//! period its switches are a voltage between 0 and the input, behind the
//! output inductor.
//!
//! The control loop sets the inductor's current from the output's error `e`,
//! a proportional and an integral part, and the current follows within the
//! period:
//!
//! ```text
//! i(s) = Y(s) e(s),  Y(s) = (Kp + Ki/s) / (1 + s T/2)
//! ```
//!
//! so while the switches can follow, the converter is an impedance `1/Y`,
//! zero at DC. They cannot always: the inductor's current rises no faster
//! than `(Vin − v)/L` and falls no faster than `v/L` ([`Buck::slopes`]).
//! `crate::transient::converter` holds a response to that.
//!
//! A datasheet states no gains, so the loop is laid out as its designer would
//! have: it crosses over at the bandwidth with the capacitors the rail has.
//! Not modelled: the ripple itself, light-load modes, phases switched off,
//! and a limit on the current.

use sim_numerics::Complex64;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// The loop crosses over at this part of the switching frequency when the
/// setup does not say where: the usual advice, above which the switching
/// itself takes the phase away.
const CROSSOVER: f64 = 0.1;
/// The integral part takes over at this part of the crossover.
const ZERO: f64 = 0.2;

/// What the converter is built from.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Stage {
    pub input_v: f64,
    pub output_v: f64,
    /// Of all phases in parallel.
    pub inductance_h: f64,
    pub switching_hz: f64,
}

/// A step-down converter with its loop closed.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Buck {
    pub stage: Stage,
    /// Where the loop was laid out to cross over.
    pub bandwidth_hz: f64,
    /// `Kp`, A/V.
    pub gain: f64,
    /// `Ki`, A/(V s).
    pub integral: f64,
}

/// How far a loop is from ringing on the board it is on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Margin {
    /// The highest frequency its gain is 1 at.
    pub crossover_hz: f64,
    /// The least phase left where its gain is 1; negative when it oscillates.
    pub phase_deg: f64,
}

impl Buck {
    /// The loop for a rail whose capacitors have the impedance `rail` (by
    /// frequency, Hz), crossing over at `bandwidth_hz` or a tenth of the
    /// switching frequency.
    ///
    /// # Errors
    /// A value that is not above 0, a converter that does not step down, a
    /// crossover at or above half the switching frequency, or a rail without
    /// impedance there.
    pub fn new(
        stage: Stage,
        bandwidth_hz: Option<f64>,
        rail: impl Fn(f64) -> Complex64,
    ) -> Result<Self, String> {
        let s = stage;
        let all = [s.input_v, s.output_v, s.inductance_h, s.switching_hz];
        if all.iter().any(|v| !(v.is_finite() && *v > 0.0)) || s.input_v <= s.output_v {
            return Err(
                "a step-down converter needs an input above its output, an inductance \
                        and a switching frequency"
                    .into(),
            );
        }
        let f = bandwidth_hz.unwrap_or(CROSSOVER * s.switching_hz);
        if !(f > 0.0 && f < 0.5 * s.switching_hz) {
            return Err(format!(
                "a loop cannot cross over at {f} Hz when it switches at {} Hz",
                s.switching_hz
            ));
        }
        let mut out = Self {
            stage,
            bandwidth_hz: f,
            gain: 1.0,
            integral: ZERO * TAU * f,
        };
        let size = (out.admittance(Complex64::new(0.0, TAU * f)) * rail(f)).norm();
        if !(size.is_finite() && size > 0.0) {
            return Err("nothing on the rail to lay the converter's loop out for".into());
        }
        out.gain /= size;
        out.integral /= size;
        Ok(out)
    }

    /// The same loop as one of `n` alike that share the rail.
    #[must_use]
    pub fn shared(mut self, n: usize) -> Self {
        let n = n.max(1) as f64;
        self.gain /= n;
        self.integral /= n;
        self
    }

    /// This converter with its output inductor scaled by `inductance` and its
    /// loop gain/bandwidth scaled by `bandwidth` (for tolerance corners).
    #[must_use]
    pub fn scaled(mut self, inductance: f64, bandwidth: f64) -> Self {
        self.stage.inductance_h *= inductance;
        self.bandwidth_hz *= bandwidth;
        self.gain *= bandwidth;
        self.integral *= bandwidth;
        self
    }

    /// The rate the inductor's current follows its command at, 1/s: half a
    /// switching period is the mean time to the next switching.
    #[must_use]
    pub fn follows(&self) -> f64 {
        2.0 * self.stage.switching_hz
    }

    /// `Y(s)`: the current delivered per volt of error.
    #[must_use]
    pub fn admittance(&self, s: Complex64) -> Complex64 {
        (self.gain + self.integral / s) / (1.0 + s / self.follows())
    }

    /// The impedance of the output at angular frequency `w`.
    #[must_use]
    pub fn impedance(&self, w: f64) -> Complex64 {
        1.0 / self.admittance(Complex64::new(0.0, w))
    }

    /// The steepest fall and rise of the inductor's current with `v` at the
    /// output, A/s: the switch off, and on, all the time.
    #[must_use]
    pub fn slopes(&self, v: f64) -> [f64; 2] {
        let s = &self.stage;
        [-v / s.inductance_h, (s.input_v - v) / s.inductance_h]
    }

    /// The loop's margin where `rail` is the impedance from its output to
    /// where it senses, without the converter (`f`, Z), rising. `None` when
    /// its gain never passes 1 in it.
    #[must_use]
    pub fn margin(&self, rail: &[(f64, Complex64)]) -> Option<Margin> {
        let gains: Vec<(f64, Complex64)> = rail
            .iter()
            .map(|&(f, z)| (f, self.admittance(Complex64::new(0.0, TAU * f)) * z))
            .collect();
        let mut out: Option<Margin> = None;
        for w in gains.windows(2) {
            let (a, b) = (w[0].1, w[1].1);
            if (a.norm() - 1.0) * (b.norm() - 1.0) > 0.0 || a.norm() == b.norm() {
                continue;
            }
            // between two points |g| goes as a power of f, the phase with it
            let part = a.norm().ln() / (a.norm() / b.norm()).ln();
            let phase = (a.arg() + part * (b / a).arg()).to_degrees();
            let left = (180.0 - phase.abs()).abs();
            out = Some(Margin {
                crossover_hz: w[0].0 * (w[1].0 / w[0].0).powf(part),
                phase_deg: out.map_or(left, |m| m.phase_deg.min(left)),
            });
        }
        let sign = if oscillates(&gains) { -1.0 } else { 1.0 };
        out.map(|m| Margin {
            phase_deg: sign * m.phase_deg,
            ..m
        })
    }
}

/// Whether `1 + g` goes round 0 along the sweep (Nyquist), as it does when
/// closing a loop of gain `g` makes it oscillate. At the lowest frequency the
/// integral part and the rail's capacitors leave `g` near −180°.
fn oscillates(gains: &[(f64, Complex64)]) -> bool {
    let closed = |g: &(f64, Complex64)| 1.0 + g.1;
    let start = gains.first().map_or(0.0, |g| closed(g).arg());
    let start = if start > FRAC_PI_2 {
        start - TAU
    } else {
        start
    };
    let turned = |w: &[(f64, Complex64)]| (closed(&w[1]) / closed(&w[0])).arg();
    let end = start + gains.windows(2).map(turned).sum::<f64>();
    end.abs() > PI
}

#[cfg(test)]
mod tests {
    use super::*;

    const STAGE: Stage = Stage {
        input_v: 5.0,
        output_v: 1.1,
        inductance_h: 1e-6,
        switching_hz: 1e6,
    };

    /// 47 µF with 3 mΩ.
    fn rail(f: f64) -> Complex64 {
        Complex64::new(3e-3, -1.0 / (TAU * f * 47e-6))
    }

    fn curve(z: impl Fn(f64) -> Complex64) -> Vec<(f64, Complex64)> {
        let f = (0..400).map(|k| 1e3 * 10f64.powf(f64::from(k) / 80.0));
        f.map(|f| (f, z(f))).collect()
    }

    #[test]
    fn the_loop_crosses_over_where_it_was_laid_out() {
        for asked in [None, Some(40e3)] {
            let b = Buck::new(STAGE, asked, rail).unwrap();
            let m = b.margin(&curve(rail)).unwrap();
            assert!((m.crossover_hz / asked.unwrap_or(1e5) - 1.0).abs() < 1e-3);
            // 90° of the capacitor, the integral's 11° and the switching's
            assert!(m.phase_deg > 55.0 && m.phase_deg < 80.0, "{m:?}");
        }
    }

    #[test]
    fn its_output_is_a_passive_impedance_without_a_drop_at_dc() {
        let b = Buck::new(STAGE, None, rail).unwrap();
        for (f, z) in curve(|f| b.impedance(TAU * f)) {
            assert!(z.re > 0.0, "{f}");
        }
        assert!(b.impedance(1.0).norm() < 1e-5);
        // two that share the rail are the one
        let half = b.shared(2);
        let both = 1.0 / (2.0 * half.admittance(Complex64::new(0.0, 1e5)));
        assert!((both - b.impedance(1e5)).norm() < 1e-12);
    }

    #[test]
    fn a_resonance_beyond_the_crossover_takes_the_margin() {
        // a filter's bead and 10 µF between the output and where it senses
        let b = Buck::new(STAGE, None, rail).unwrap();
        let behind = |f: f64| {
            let w = TAU * f;
            let bead = Complex64::new(1e-3, w * 0.3e-6);
            let c = Complex64::new(1e-3, -1.0 / (w * 10e-6));
            rail(f) * c / (rail(f) + bead + c)
        };
        assert!(b.margin(&curve(behind)).unwrap().phase_deg < 0.0);
    }

    #[test]
    fn a_stage_that_cannot_be_is_refused() {
        let up = Stage {
            input_v: 1.0,
            ..STAGE
        };
        assert!(Buck::new(up, None, rail).is_err());
        assert!(Buck::new(STAGE, Some(6e5), rail).is_err());
        assert!(Buck::new(STAGE, None, |_| Complex64::new(0.0, 0.0)).is_err());
    }
}
