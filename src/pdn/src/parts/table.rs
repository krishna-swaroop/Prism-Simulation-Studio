//! A part's impedance from Touchstone samples.
//!
//! - A one-port gives `Z11`.
//! - A two-port is read as the part was measured:
//!   - **shunt-through** (part from the line to ground): every entry of `Z` is
//!     the part's impedance, so `Z21` is used;
//!   - **series-through** (part in the line): `Z = 2 Z0 (1 − S21) / S21`.
//!
//! Values are interpolated linearly in real and imaginary part against
//! `ln f` and held at the ends of the file's band; the band is reported.

use sim_numerics::Complex64;
use sim_numerics::network::ParameterKind;

/// How a two-port file was measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Mount {
    ShuntThrough,
    SeriesThrough,
}

/// Impedance samples of a part.
#[derive(Clone, Debug)]
pub struct Table {
    f: Vec<f64>,
    z: Vec<Complex64>,
}

/// Ports named by a Touchstone extension (`.s2p` → 2).
fn ports_hint(name: &str) -> Option<usize> {
    let ext = name.rsplit('.').next()?.to_ascii_lowercase();
    ext.strip_prefix('s')?.strip_suffix('p')?.parse().ok()
}

impl Table {
    /// Reads `text` (the file `source`); `reference` (ohms) replaces the
    /// file's reference impedance for S and Y data.
    ///
    /// # Errors
    /// Unreadable data, or more than two ports.
    pub fn parse(
        source: &str,
        text: &str,
        reference: Option<f64>,
        mount: Mount,
    ) -> Result<Self, String> {
        let err = |e: &dyn std::fmt::Display| format!("{source}: {e}");
        let mut data =
            sim_numerics::touchstone::parse(text, ports_hint(source)).map_err(|e| err(&e))?;
        if let Some(r) = reference {
            data.reference_ohm = vec![r; data.reference_ohm.len()];
        }
        let ports = data.ports();
        let z: Vec<Complex64> = match (ports, mount) {
            (1, _) | (2, Mount::ShuntThrough) => {
                let zd = data.to_kind(ParameterKind::Z).map_err(|e| err(&e))?;
                let (i, j) = if ports == 1 { (0, 0) } else { (1, 0) };
                zd.matrices.iter().map(|m| m.get(i, j)).collect()
            }
            (2, Mount::SeriesThrough) => {
                let sd = data.to_kind(ParameterKind::S).map_err(|e| err(&e))?;
                let z0 = sd.reference_ohm.first().copied().unwrap_or(50.0);
                sd.matrices
                    .iter()
                    .map(|m| {
                        let s21 = m.get(1, 0);
                        (1.0 - s21) / s21 * (2.0 * z0)
                    })
                    .collect()
            }
            (n, _) => return Err(format!("{source}: {n} ports; a part is a one- or two-port")),
        };
        let f = data.frequencies_hz.clone();
        if f.is_empty() {
            return Err(format!("{source}: no samples"));
        }
        Ok(Self { f, z })
    }

    /// The samples `(f Hz, Z)`.
    #[must_use]
    pub fn samples(&self) -> Vec<(f64, Complex64)> {
        self.f.iter().copied().zip(self.z.iter().copied()).collect()
    }

    /// Impedance at angular frequency `w`.
    #[must_use]
    pub fn impedance(&self, w: f64) -> Complex64 {
        let f = w / std::f64::consts::TAU;
        let n = self.f.len();
        if f <= self.f[0] {
            return self.z[0];
        }
        if f >= self.f[n - 1] {
            return self.z[n - 1];
        }
        let k = self.f.partition_point(|&x| x <= f).clamp(1, n - 1);
        let (a, b) = (self.f[k - 1].ln(), self.f[k].ln());
        let t = (f.ln() - a) / (b - a);
        self.z[k - 1] * (1.0 - t) + self.z[k] * t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAU: f64 = std::f64::consts::TAU;

    #[test]
    fn one_port_is_interpolated_on_log_f_and_held_at_the_ends() {
        let t = Table::parse(
            "c.s1p",
            "# Hz Z RI R 1\n1e6 0.01 -1.0\n1e8 0.02 -0.01\n",
            None,
            Mount::ShuntThrough,
        )
        .unwrap();
        let mid = t.impedance(TAU * 1e7);
        assert!(
            (mid - Complex64::new(0.015, -0.505)).norm() < 1e-12,
            "{mid}"
        );
        assert_eq!(t.impedance(TAU * 1e3), Complex64::new(0.01, -1.0));
        assert_eq!(t.impedance(TAU * 1e10), Complex64::new(0.02, -0.01));
    }

    /// S of a part `zp` measured in a 50 Ω fixture, either way.
    fn s2p(zp: &[(f64, Complex64)], series: bool) -> String {
        let mut text = String::from("# Hz S RI R 50\n");
        for &(f, z) in zp {
            let (s11, s21) = if series {
                (z / (z + 100.0), Complex64::new(100.0, 0.0) / (z + 100.0))
            } else {
                (Complex64::new(-25.0, 0.0) / (z + 25.0), z / (z + 25.0))
            };
            text.push_str(&format!(
                "{f:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e}\n",
                s11.re, s11.im, s21.re, s21.im, s21.re, s21.im, s11.re, s11.im
            ));
        }
        text
    }

    #[test]
    fn two_ports_round_trip_shunt_and_series() {
        let part = |f: f64| {
            let w = TAU * f;
            Complex64::new(5e-3, w * 0.4e-9 - 1.0 / (w * 100e-9))
        };
        let zp: Vec<(f64, Complex64)> = [1e5, 1e6, 1e7, 1e8, 1e9]
            .iter()
            .map(|&f| (f, part(f)))
            .collect();
        for (series, mount) in [(false, Mount::ShuntThrough), (true, Mount::SeriesThrough)] {
            let t = Table::parse("p.s2p", &s2p(&zp, series), None, mount).unwrap();
            for &(f, z) in &zp {
                let got = t.impedance(TAU * f);
                assert!(
                    (got - z).norm() < 1e-9 * z.norm(),
                    "{mount:?} {f} {got} {z}"
                );
            }
        }
    }

    #[test]
    fn more_than_two_ports_is_refused() {
        let text = format!("# Hz Z RI R 50\n1e6{}\n", " 1 0".repeat(9));
        assert!(Table::parse("x.s3p", &text, None, Mount::ShuntThrough).is_err());
    }
}
