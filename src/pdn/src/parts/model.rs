//! One part's model of any kind: its impedance under the run's conditions,
//! and its content id.

use crate::parts::buck::Buck;
use crate::parts::derate::{Curve, Derating};
use crate::parts::spice::Netlist;
use crate::parts::table::{Mount, Table};
use crate::parts::vrm::{self, Vrm};
use sha2::{Digest, Sha256};
use sim_contracts::{AcDeviceModel, RlcAcModel, SeriesAcModel};
use sim_numerics::Complex64;
use std::f64::consts::{FRAC_PI_2, TAU};

/// A model's files by the name the setup gives them.
pub type Files<'a> = dyn Fn(&str) -> Result<Vec<u8>, String> + 'a;

/// Where a part is evaluated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Conditions {
    /// DC voltage across the part (the rail's nominal voltage), V.
    pub bias_v: f64,
    /// Board temperature, °C.
    pub temp_c: f64,
    /// Whether derating tables are applied.
    pub derate: bool,
}

/// The angular frequency a capacitor's value is stated at: 1 kHz, where
/// ceramic capacitors are measured.
const CAPACITANCE_AT_W: f64 = TAU * 1e3;

/// A capacitor (or a short when `c_f` is 0): `ESR + jωESL + 1/(jωC(ω))`.
///
/// A dielectric that loses the same part `df` of its energy at every
/// frequency has a capacitance that falls as `(jω)^(−2 atan(df)/π)`, about
/// 3.7 % a decade for a class 2 ceramic at 2.5 %. A loss without that fall
/// would answer before it is driven, and no network could follow it in time.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Rlc {
    pub c_f: f64,
    pub esr_ohm: f64,
    pub esl_h: f64,
    /// Dissipation factor ([`assumed_df`] when the setup gives none).
    pub df: f64,
    /// The dissipation factor is the class's assumed value.
    pub df_assumed: bool,
}

impl Rlc {
    fn impedance(&self, w: f64, k: f64) -> Complex64 {
        let series = Complex64::new(self.esr_ohm, w * self.esl_h);
        if self.c_f <= 0.0 {
            return series;
        }
        let part = self.df.atan() / FRAC_PI_2;
        let falling = Complex64::new(0.0, w / CAPACITANCE_AT_W).powf(-part);
        let y = Complex64::new(0.0, w * self.c_f * k) * falling / self.df.atan().cos();
        series + 1.0 / y
    }
}

/// A model of any kind.
#[derive(Debug)]
pub enum Model {
    Rlc(Rlc),
    Table(Table),
    Spice(Netlist),
    Vrm(Vrm),
    Buck(Buck),
}

/// A part's model, its derating tables and its content id.
#[derive(Debug)]
pub struct Part {
    /// SHA-256 of the model's description and the bytes of its files.
    pub id: String,
    pub model: Model,
    pub derating: Derating,
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Reads a file as text, keeping its hash for the part's id.
fn text(files: &Files<'_>, name: &str, hashes: &mut Vec<String>) -> Result<String, String> {
    let bytes = files(name)?;
    hashes.push(format!("{name}:{}", hex(&Sha256::digest(&bytes))));
    String::from_utf8(bytes).map_err(|_| format!("{name}: not text"))
}

/// The dissipation factor the contract assumes for a dielectric class when
/// the model gives none: the class's usual datasheet maximum (C0G/NP0
/// 0.1 %, class 2 or unstated 2.5 %, `none` ideal).
#[must_use]
pub fn assumed_df(dielectric: Option<&str>) -> f64 {
    match dielectric.map(str::to_ascii_lowercase).as_deref() {
        Some("c0g" | "np0") => 0.001,
        Some("none") => 0.0,
        _ => 0.025,
    }
}

fn rlc(m: &RlcAcModel) -> Result<Rlc, String> {
    let r = Rlc {
        c_f: m.capacitance_f,
        esr_ohm: m.esr_ohm,
        esl_h: m.esl_h,
        df: m
            .dissipation_factor
            .unwrap_or_else(|| assumed_df(m.dielectric.as_deref())),
        df_assumed: m.dissipation_factor.is_none(),
    };
    if [r.c_f, r.esr_ohm, r.esl_h, r.df]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err("rlc: values must be finite and not negative".into());
    }
    Ok(r)
}

/// The least resistance of a series part, Ω: a net tie's is not nothing.
const LINK_R_FLOOR: f64 = 1e-8;

fn series(m: &SeriesAcModel) -> Result<Rlc, String> {
    let (r, l) = (m.resistance_ohm, m.inductance_h);
    if !(r.is_finite() && l.is_finite() && r >= 0.0 && l >= 0.0) {
        return Err("series: values must be finite and not negative".into());
    }
    Ok(Rlc {
        c_f: 0.0,
        esr_ohm: r.max(LINK_R_FLOOR),
        esl_h: l,
        df: 0.0,
        df_assumed: false,
    })
}

/// The derating tables, checked as [`Curve::new`] checks them.
fn checked(d: Derating) -> Result<Derating, String> {
    let check = |c: Option<Curve>| c.map(|c| Curve::new(c.points)).transpose();
    Ok(Derating {
        dc_bias: check(d.dc_bias)?,
        temperature: check(d.temperature)?,
    })
}

fn id_of(
    described: &impl serde::Serialize,
    mount: Mount,
    d: &Derating,
    hashes: &[String],
) -> String {
    let doc =
        serde_json::json!({"model": described, "mount": mount, "derating": d, "files": hashes});
    hex(&Sha256::digest(doc.to_string().as_bytes()))
}

impl Part {
    /// The part for `m` and its derating tables; files come through
    /// `files`. A two-port Touchstone file is read as its `mount` says
    /// (series-through when absent).
    ///
    /// # Errors
    /// A bad value, an unreadable file or a refused model.
    pub fn build(m: &AcDeviceModel, derating: Derating, files: &Files<'_>) -> Result<Self, String> {
        let derating = checked(derating)?;
        let mut hashes = Vec::new();
        let mut mount = Mount::SeriesThrough;
        let model = match m {
            AcDeviceModel::Rlc(r) => Model::Rlc(rlc(r)?),
            AcDeviceModel::Series(s) => Model::Rlc(series(s)?),
            AcDeviceModel::Touchstone(t) => {
                mount = match t.mount.as_deref() {
                    None | Some("series-through") => Mount::SeriesThrough,
                    Some("shunt-through") => Mount::ShuntThrough,
                    Some(other) => return Err(format!("{}: mount {other}", t.file)),
                };
                let s = text(files, &t.file, &mut hashes)?;
                Model::Table(Table::parse(&t.file, &s, None, mount)?)
            }
            AcDeviceModel::Spice(s) => {
                let body = text(files, &s.file, &mut hashes)?;
                Model::Spice(Netlist::parse(&body, &s.file, s.subcircuit.as_deref())?)
            }
            AcDeviceModel::Vrm(v) => Model::Vrm(vrm::network(v)?),
            AcDeviceModel::VrmMeasured(v) => {
                for p in &v.points {
                    text(files, &p.file, &mut hashes)?;
                }
                Model::Vrm(vrm::measured(v, files)?)
            }
            AcDeviceModel::VrmAvp(v) => Model::Vrm(vrm::avp(v)?),
        };
        Ok(Self {
            id: id_of(m, mount, &derating, &hashes),
            model,
            derating,
        })
    }

    /// A step-down converter at its output.
    #[must_use]
    pub fn buck(b: Buck) -> Self {
        let derating = Derating::default();
        Self {
            id: id_of(&b, Mount::SeriesThrough, &derating, &[]),
            model: Model::Buck(b),
            derating,
        }
    }

    /// Impedance at angular frequency `w` under `c`.
    #[must_use]
    pub fn impedance(&self, w: f64, c: &Conditions) -> Complex64 {
        match &self.model {
            Model::Rlc(r) => {
                let k = if c.derate {
                    self.derating.factor(c.bias_v, c.temp_c)
                } else {
                    1.0
                };
                r.impedance(w, k)
            }
            Model::Table(t) => t.impedance(w),
            Model::Spice(n) => n.impedance(w),
            Model::Vrm(v) => v.impedance(w),
            Model::Buck(b) => b.impedance(w),
        }
    }

    /// Whether derating changes this part at all.
    #[must_use]
    pub fn derates(&self) -> bool {
        match &self.model {
            Model::Rlc(r) => r.c_f > 0.0 && self.derating.any(),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests;
