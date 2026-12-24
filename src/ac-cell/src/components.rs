//! Parts on the analysed nets: each part is an element across a port at
//! its own pads, so its mounting is the board model's own pads, vias and
//! cavities; there is no mounting element.
//!
//! - A capacitor or other RLC part (`components`, `{part, c, r, l}`):
//!   `C` in series with `R + jωL`, `R` no less than 10 nΩ; with `c` 0 or
//!   absent it is `R + jωL` alone (a 0 Ω link: 10 nΩ); with `r` and `l`
//!   both 0 it is `C` alone. Across its two pins whatever their nets: a
//!   decap rail to reference, a series part rail to rail. No frequency-dependent ESR, no derating,
//!   no defaults: a part needs its values.
//! - Any other part (`tables`) by its impedance over frequency.
//!
//! An element of impedance `Z_e` across a port is a branch of admittance
//! `1 / (Z_e + Z_s)` in the nodal matrix, `Z_s` the port's own series
//! impedance. Only the ports without a part are solved.

use crate::api::{Rlc, TablePart};
use sim_numerics::Complex64;

/// The resistance floor for RL and RLC parts (Ω).
const R_FLOOR: f64 = 1e-8;

/// What a part is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// `C` (0: none), `R`, `L`.
    Rlc { c: f64, r: f64, l: f64 },
    /// An impedance table ([`Table`]), by its index in the setup's
    /// `tables`.
    Table(usize),
}

/// A part's impedance sampled over frequency (a host's model: vendor
/// files, derating): exact at its samples, linear in `log f` between them
/// and held at its ends.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table {
    pub f: Vec<f64>,
    pub z: Vec<Complex64>,
}

impl Table {
    /// The samples of `t`.
    ///
    /// # Errors
    /// Samples that do not pair up, are not finite, or do not rise.
    fn of(t: &TablePart) -> Result<Self, String> {
        let ok = !t.f.is_empty()
            && t.f.len() == t.z.len()
            && t.f.windows(2).all(|w| w[1] > w[0])
            && t.f.iter().all(|x| x.is_finite() && *x > 0.0)
            && t.z.iter().flatten().all(|x| x.is_finite());
        if !ok {
            return Err(format!("tables: {}: samples unreadable", t.part));
        }
        Ok(Self {
            f: t.f.clone(),
            z: t.z.iter().map(|z| Complex64::new(z[0], z[1])).collect(),
        })
    }

    /// The impedance at `f` (Hz).
    #[must_use]
    pub fn at(&self, f: f64) -> Complex64 {
        let n = self.f.len();
        if n == 0 {
            return Complex64::new(0.0, 0.0);
        }
        let k = self.f.partition_point(|&x| x < f);
        if k == 0 {
            return self.z[0];
        }
        if k == n {
            return self.z[n - 1];
        }
        if (self.f[k] - f).abs() <= 1e-12 * f.abs() {
            return self.z[k];
        }
        let t = (f / self.f[k - 1]).ln() / (self.f[k] / self.f[k - 1]).ln();
        self.z[k - 1] + (self.z[k] - self.z[k - 1]) * t
    }
}

impl Kind {
    /// The element's impedance at angular frequency `w` (`tables`: the
    /// setup's tables).
    fn z(self, w: f64, tables: &[Table]) -> Complex64 {
        let j = Complex64::new(0.0, 1.0);
        match self {
            Self::Table(i) => tables.get(i).map_or(Complex64::new(0.0, 0.0), |t| {
                t.at(w / std::f64::consts::TAU)
            }),
            Self::Rlc { c, r, l } => {
                let cap = 1.0 / (j * w * c);
                if c != 0.0 && r == 0.0 && l == 0.0 {
                    return cap;
                }
                let rl = r.max(R_FLOOR) + j * w * l;
                if c == 0.0 { rl } else { rl + cap }
            }
        }
    }
}

/// A part set of the setup: its rails, and the parts fitted on them.
#[derive(Clone, Copy)]
pub struct Fitted<'a> {
    pub rails: &'a [String],
    pub components: &'a [Rlc],
    pub tables: &'a [TablePart],
}

impl Fitted<'_> {
    /// The parts by name (`components`, then `tables`), in order.
    ///
    /// # Errors
    /// A part listed twice.
    pub fn listed(&self) -> Result<Vec<(String, Kind)>, String> {
        let rlc = |p: &Rlc| {
            let (c, r, l) = (p.c, p.r, p.l);
            (p.part.clone(), Kind::Rlc { c, r, l })
        };
        // a part on several of the rails has a port on each: its table says
        // which one it is for
        let named = |(i, t): (usize, &TablePart)| {
            let name = match &t.rail {
                Some(rail) if self.rails.len() > 1 => format!("{}@{rail}", t.part),
                _ => t.part.clone(),
            };
            (name, Kind::Table(i))
        };
        let components = self.components.iter().map(rlc);
        let out: Vec<(String, Kind)> = components
            .chain(self.tables.iter().enumerate().map(named))
            .collect();
        for (k, (p, _)) in out.iter().enumerate() {
            if out[..k].iter().any(|(q, _)| q == p) {
                return Err(format!("components: {p} listed twice"));
            }
        }
        Ok(out)
    }

    /// The impedance tables, in order.
    ///
    /// # Errors
    /// A table whose samples do not pair up, are not finite, or do not rise.
    pub fn sampled(&self) -> Result<Vec<Table>, String> {
        self.tables.iter().map(Table::of).collect()
    }
}

/// An RLC model needs a part with exactly two pins (a two-terminal
/// element cannot stand for a 3-pin decap). Also
/// catches a listed part the board does not have. `count`: a part's pins
/// ([`crate::board::pins::Footprints::pin_count`]).
///
/// # Errors
/// A listed part missing from the board, or an RLC part with other than
/// two pins.
pub fn check_counts(
    parts: &[(String, Kind)],
    count: &dyn Fn(&str) -> Option<usize>,
) -> Result<(), String> {
    for (part, kind) in parts {
        if matches!(kind, Kind::Table(_)) {
            continue;
        }
        let n = count(part).ok_or_else(|| format!("components: {part} is not on the board"))?;
        if matches!(kind, Kind::Rlc { .. }) && n != 2 {
            return Err(format!(
                "components: {part} has {n} pins; an RLC model needs 2"
            ));
        }
    }
    Ok(())
}

/// Whether the port `name` (`A` or `A@rail`) is `part`'s (`A`, or `A@rail`
/// for its port on that rail alone).
fn holds(name: &str, part: &str) -> bool {
    name == part || name.split_once('@').is_some_and(|(p, _)| p == part)
}

/// The parts on the ports, and the ports they leave.
#[derive(Debug, Default)]
pub struct Loads {
    /// Port index and element.
    on: Vec<(usize, Kind)>,
    /// The ports without a part, by index.
    open: Vec<usize>,
    /// Listed parts with no port on the analysed nets, left out.
    pub dropped: Vec<String>,
    /// The setup's impedance tables ([`Kind::Table`]).
    tables: Vec<Table>,
}

impl Loads {
    /// The loads of `parts` on `ports` (their names). A part with no port of
    /// its own (a pin on a net not analysed) is left out and listed in
    /// [`Loads::dropped`].
    #[must_use]
    pub fn new(parts: &[(String, Kind)], tables: Vec<Table>, ports: &[String]) -> Self {
        let mut on: Vec<(usize, Kind)> = Vec::new();
        let mut dropped = Vec::new();
        for (part, kind) in parts {
            match ports.iter().position(|p| holds(p, part)) {
                Some(p) => on.push((p, *kind)),
                None => dropped.push(part.clone()),
            }
        }
        let open = (0..ports.len())
            .filter(|i| !on.iter().any(|x| x.0 == *i))
            .collect();
        Self {
            on,
            open,
            dropped,
            tables,
        }
    }

    /// The ports the parts are on.
    #[must_use]
    pub fn loaded(&self) -> Vec<usize> {
        let mut c: Vec<usize> = self.on.iter().map(|x| x.0).collect();
        c.sort_unstable();
        c
    }

    /// The ports without a part: the ones solved and reported.
    #[must_use]
    pub fn open(&self) -> &[usize] {
        &self.open
    }

    /// Each part's port and its impedance at `w`.
    #[must_use]
    pub fn impedances(&self, w: f64) -> Vec<(usize, Complex64)> {
        let z = |&(p, kind): &(usize, Kind)| (p, kind.z(w, &self.tables));
        self.on.iter().map(z).collect()
    }

    /// These parts as a variant of `main`, solved on its circuit with its
    /// open ports; a part of `main` missing here is open.
    ///
    /// # Errors
    /// A part here that is not one of `main`'s.
    pub fn variant_of(mut self, main: &Self) -> Result<Self, String> {
        if self.on.iter().any(|x| !main.on.iter().any(|m| m.0 == x.0)) {
            return Err("a part that is not one of the setup's".into());
        }
        self.open.clone_from(&main.open);
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    #[test]
    fn a_table_can_name_its_rail() {
        let tables = [TablePart {
            part: "U4".into(),
            rail: Some("B".into()),
            f: vec![1e6],
            z: vec![[1.0, 0.0]],
        }];
        let on = |rails: &[&str]| {
            let rails: Vec<String> = rails.iter().map(|r| (*r).to_owned()).collect();
            let fitted = Fitted {
                rails: &rails,
                components: &[],
                tables: &tables,
            };
            fitted.listed().unwrap_or_default()
        };
        let parts = on(&["A", "B"]);
        let l = Loads::new(&parts, Vec::new(), &["U4@A".into(), "U4@B".into()]);
        // the port on B holds the part; the one on A stays a port
        assert_eq!((l.loaded(), l.open()), (vec![1], &[0][..]));
        // on one rail the names carry none
        assert_eq!(on(&["B"])[0].0, "U4");
    }

    #[test]
    fn a_table_is_exact_at_its_samples_and_log_linear_between() {
        let t = Table {
            f: vec![1e3, 1e5],
            z: vec![c(1.0, -2.0), c(3.0, 2.0)],
        };
        assert_eq!(t.at(1e3), c(1.0, -2.0));
        assert_eq!(t.at(1e5), c(3.0, 2.0));
        assert!((t.at(1e4) - c(2.0, 0.0)).norm() < 1e-12);
        assert_eq!(t.at(10.0), c(1.0, -2.0));
        assert_eq!(t.at(1e9), c(3.0, 2.0));
        let tables = [t];
        assert_eq!(
            Kind::Table(0).z(std::f64::consts::TAU * 1e5, &tables),
            c(3.0, 2.0)
        );
    }

    #[test]
    fn an_rlc_part_is_c_in_series_with_r_and_l() {
        let k = Kind::Rlc {
            c: 1e-7,
            r: 0.02,
            l: 5e-10,
        };
        let w = 1e8;
        let z = k.z(w, &[]);
        assert!((z - c(0.02, w * 5e-10 - 1.0 / (w * 1e-7))).norm() < 1e-12);
        // a zero resistor is the floor, a zero C no capacitor
        assert_eq!(
            Kind::Rlc {
                c: 0.0,
                r: 0.0,
                l: 0.0
            }
            .z(w, &[]),
            c(R_FLOOR, 0.0)
        );
        // no R and no L: the capacitor alone, no floor
        assert_eq!(
            Kind::Rlc {
                c: 1e-7,
                r: 0.0,
                l: 0.0
            }
            .z(w, &[]),
            c(0.0, -1.0 / (w * 1e-7))
        );
    }

    #[test]
    fn a_part_without_a_port_is_dropped_and_a_variant_keeps_to_the_setups_parts() {
        let rlc = |part: &str| {
            let (c, r, l) = (1e-7, 0.0, 0.0);
            (part.to_string(), Kind::Rlc { c, r, l })
        };
        let ports = ["U1", "C1", "C2"].map(String::from);
        let of = |parts: &[(String, Kind)]| Loads::new(parts, Vec::new(), &ports);
        let main = of(&[rlc("C1"), rlc("C9")]);
        assert_eq!(main.dropped, ["C9"]);
        assert_eq!((main.loaded(), main.open()), (vec![1], &[0, 2][..]));
        // the bare board on the main circuit: the same ports open
        assert_eq!(of(&[]).variant_of(&main).unwrap().open(), [0, 2]);
        assert!(of(&[rlc("C2")]).variant_of(&main).is_err());
    }

    #[test]
    fn an_rlc_part_needs_two_pins() {
        let rlc = Kind::Rlc {
            c: 1e-7,
            r: 0.01,
            l: 1e-10,
        };
        let check = |part: &str| {
            check_counts(&[(part.to_string(), rlc)], &|p| match p {
                "C1" => Some(2),
                "C4" => Some(3),
                _ => None,
            })
        };
        assert!(check("C1").is_ok());
        assert!(check("C4").unwrap_err().contains("3 pins"));
        assert!(check("C9").unwrap_err().contains("not on the board"));
    }
}
