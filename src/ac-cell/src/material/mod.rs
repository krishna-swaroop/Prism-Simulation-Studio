//! The gap's material: its dielectric (constant or causal, per sub-layer)
//! and the metal of its two plates.

pub mod copper;

use sim_numerics::Complex64;

pub use crate::policy::EPS0;

/// How the gap's permittivity depends on frequency.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub enum Dielectric {
    /// `er (1 − j tand)` at every frequency: the closed-form oracles
    /// use it.
    Constant,
    /// Djordjević–Sarkar wideband causal model (IEEE Trans. EMC 43(4), 2001)
    /// fitted to `er`, `tand` at `f_ref_hz`: `eps(w) = eps_inf + s log10((w2 + jw)/(w1 + jw))`.
    Causal {
        eps_inf: f64,
        slope_per_decade: f64,
        m1: f64,
        m2: f64,
        f_ref_hz: f64,
    },
}

/// One dielectric gap between two planes.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Stack {
    pub h: f64,
    /// Relative permittivity and loss tangent at the reference frequency
    /// (at every frequency with [`Dielectric::Constant`]).
    pub er: f64,
    pub tand: f64,
    pub sigma: f64,
    /// The upper and lower plate's thickness (m); `None`: a thick plate.
    pub thickness: [Option<f64>; 2],
    pub dielectric: Dielectric,
    /// The sub-layers between the planes, each with its own model; with two
    /// or more, the permittivity is their series stack at every frequency,
    /// `Σhᵢ / Σ hᵢ/εᵢ(ω)`, and `er`, `tand`,
    /// `dielectric` are the composed values, kept for reports.
    pub layers: Vec<SubLayer>,
}

/// One sub-layer of a gap: thickness (m), datasheet `er`, `tand`, and its
/// own model.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct SubLayer {
    pub h: f64,
    pub er: f64,
    pub tand: f64,
    pub dielectric: Dielectric,
    /// A copper slot between the walls (a fill), not a
    /// dielectric sheet: it counts in the cavity's height and permittivity
    /// but not in the port paths' vertical weight.
    #[serde(default)]
    pub copper: bool,
}

/// `er (1 − j tand)`, or the causal model's permittivity at `w`.
fn eps_of(d: Dielectric, er: f64, tand: f64, w: f64) -> Complex64 {
    match d {
        Dielectric::Constant => er * Complex64::new(1.0, -tand),
        Dielectric::Causal {
            eps_inf,
            slope_per_decade,
            m1,
            m2,
            ..
        } => {
            let jw = Complex64::new(0.0, w);
            let ratio = (jw + 10f64.powf(m2)) / (jw + 10f64.powf(m1));
            Complex64::new(eps_inf, 0.0) + ratio.ln() * (slope_per_decade / std::f64::consts::LN_10)
        }
    }
}

/// The wideband Debye model's band (rad/s, as decades).
const DEBYE_M1: f64 = 4.0;
const DEBYE_M2: f64 = 14.0;

/// The wideband Debye (Djordjevic–Sarkar form) model fitted to `er`, `tand` at
/// `f_ref_hz`: `ε(ω) = ε∞ + (Δε/L) ln((ω₂+jω)/(ω₁+jω))` over `ω₁ = 1e4`,
/// `ω₂ = 1e14` rad/s, `L = ln(ω₂/ω₁)`, with `Δε` holding `tand` exactly at
/// the reference (`Δε = −er tand L / (atan(ωr/ω₂) − atan(ωr/ω₁))`) and `ε∞`
/// holding `er` there. As the causal form: `Δε/10` per decade.
fn debye_fit(er: f64, tand: f64, f_ref_hz: f64) -> Result<Dielectric, String> {
    let (w1, w2) = (10f64.powf(DEBYE_M1), 10f64.powf(DEBYE_M2));
    let l = (w2 / w1).ln();
    let wr = std::f64::consts::TAU * f_ref_hz;
    let span = (wr / w2).atan() - (wr / w1).atan();
    if !(er > 0.0 && tand >= 0.0 && span < 0.0) {
        return Err(format!("dielectric er {er} tand {tand} at {f_ref_hz} Hz"));
    }
    let de = -er * tand * l / span;
    let eps_inf = er - de / (2.0 * l) * ((wr * wr + w2 * w2) / (wr * wr + w1 * w1)).ln();
    Ok(Dielectric::Causal {
        eps_inf,
        slope_per_decade: de / (DEBYE_M2 - DEBYE_M1),
        m1: DEBYE_M1,
        m2: DEBYE_M2,
        f_ref_hz,
    })
}

impl Stack {
    /// 100 µm of er 4.3, tan δ 0.02 between thick copper plates.
    #[cfg(test)]
    pub fn plain() -> Self {
        Self {
            h: 100e-6,
            er: 4.3,
            tand: 0.02,
            sigma: crate::policy::COPPER_SIGMA,
            thickness: [None, None],
            dielectric: Dielectric::Constant,
            layers: Vec::new(),
        }
    }

    /// This stack with a wideband Debye dielectric
    /// fitted to its `er`, `tand` at `f_ref_hz` (each sub-layer too).
    ///
    /// # Errors
    /// A non-physical `er` or `tand`.
    pub fn debye(mut self, f_ref_hz: f64) -> Result<Self, String> {
        self.dielectric = debye_fit(self.er, self.tand, f_ref_hz)?;
        for l in &mut self.layers {
            l.dielectric = debye_fit(l.er, l.tand, f_ref_hz)?;
        }
        Ok(self)
    }

    /// Complex relative permittivity of the dielectric alone: the
    /// sub-layers' series stack when there are two or more.
    #[must_use]
    pub fn eps_r(&self, w: f64) -> Complex64 {
        if self.layers.len() >= 2 {
            let h: f64 = self.layers.iter().map(|l| l.h).sum();
            let inv: Complex64 = self
                .layers
                .iter()
                .map(|l| l.h / eps_of(l.dielectric, l.er, l.tand, w))
                .sum();
            return h / inv;
        }
        eps_of(self.dielectric, self.er, self.tand, w)
    }

    /// Complex permittivity (F/m).
    #[must_use]
    pub fn eps(&self, w: f64) -> Complex64 {
        EPS0 * self.eps_r(w)
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_debye_fit_holds_er_and_tand_at_the_reference() {
        let s = Stack::plain().debye(1e9).unwrap_or_else(|e| panic!("{e}"));
        let e = s.eps_r(std::f64::consts::TAU * 1e9);
        assert!((e.re - 4.3).abs() < 1e-9, "{e}");
        assert!((-e.im / e.re - 0.02).abs() < 1e-9, "{e}");
    }

    use super::{Dielectric, Stack};
    use std::f64::consts::{LN_10, PI, TAU};

    #[test]
    fn causal_dielectric_holds_the_datasheet_point_and_is_causal() {
        let flat = Stack::plain();
        let s = flat.clone().debye(1e9).unwrap_or_else(|e| panic!("{e}"));
        let Dielectric::Causal {
            slope_per_decade, ..
        } = s.dielectric
        else {
            panic!("not causal");
        };
        // the datasheet point at f_ref
        let e = s.eps_r(TAU * 1e9);
        assert!((e.re / flat.er - 1.0).abs() < 1e-3, "{e}");
        assert!((-e.im / e.re / flat.tand - 1.0).abs() < 1e-2, "{e}");
        // mid-band: loss flat, eps' falling by s per decade, and the two tied
        // by eps'' = s pi / (2 ln 10) (the causality pair of the model)
        let loss = slope_per_decade * PI / (2.0 * LN_10);
        for f in [1e6, 1e7, 1e9] {
            let (a, b) = (s.eps_r(TAU * f), s.eps_r(TAU * f * 10.0));
            assert!(
                (a.re - b.re - slope_per_decade).abs() < 1e-2 * slope_per_decade,
                "{f}"
            );
            assert!((-a.im / loss - 1.0).abs() < 1e-2, "{f}: {a}");
        }
        // the constant model is unchanged
        let c = flat.eps_r(TAU * 1e6);
        assert!((c.re - flat.er).abs() < 1e-12 && (c.im + flat.er * flat.tand).abs() < 1e-12);
    }

    #[test]
    fn layered_gap_is_the_series_stack_and_the_composed_one_agrees_at_the_fit() {
        // A: high Dk, low loss; B: the reverse
        let (ha, hb) = (60e-6, 40e-6);
        let mut st = Stack::plain();
        st.h = ha + hb;
        let (er, tand) = crate::board::sheets::compose(&[(ha, 4.6, 0.004), (hb, 3.2, 0.03)])
            .unwrap_or((0.0, 0.0));
        st.er = er;
        st.tand = tand;
        st.layers =
            crate::board::sheets::sub_layers(&[(ha / 1e-9, 4.6, 0.004), (hb / 1e-9, 3.2, 0.03)]);
        let layered = st.clone().debye(1e9).unwrap_or_else(|e| panic!("{e}"));
        let mut flat = st.clone();
        flat.layers.clear();
        let composed = flat.debye(1e9).unwrap_or_else(|e| panic!("{e}"));
        let a = Stack {
            layers: Vec::new(),
            er: 4.6,
            tand: 0.004,
            ..Stack::plain()
        }
        .debye(1e9)
        .unwrap_or_else(|e| panic!("{e}"));
        let b = Stack {
            layers: Vec::new(),
            er: 3.2,
            tand: 0.03,
            ..Stack::plain()
        }
        .debye(1e9)
        .unwrap_or_else(|e| panic!("{e}"));
        let mut worst_edge: f64 = 0.0;
        for f in [1e6, 1e8, 1e9, 1e10] {
            let w = TAU * f;
            // the layered model is the analytic series stack at every frequency
            let series = (ha + hb) / (ha / a.eps_r(w) + hb / b.eps_r(w));
            assert!(
                (layered.eps_r(w) - series).norm() < 1e-12 * series.norm(),
                "{f}"
            );
            let d = (layered.eps_r(w) - composed.eps_r(w)).norm() / series.norm();
            if (f - 1e9).abs() < 1.0 {
                assert!(d < 2e-3, "at the fit: {d}");
            } else {
                worst_edge = worst_edge.max(d);
            }
        }
        // away from the fit the two models part
        assert!(worst_edge > 2e-3, "{worst_edge}");
    }
}
