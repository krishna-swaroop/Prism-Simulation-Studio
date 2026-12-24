//! A part's impedance from a SPICE subcircuit of R, L and C elements.
//!
//! The subcircuit `.subckt NAME A B` is read (the named one, else the first);
//! the impedance between `A` and `B` is a nodal solve at each frequency with
//! `B` as reference. An element other than R, L or C, or a value that is not
//! a positive number, is an error, not ignored.

use sim_numerics::Complex64;

#[derive(Clone, Copy, Debug)]
enum Kind {
    R,
    L,
    C,
}

/// Node index of terminal B (the reference).
const B: usize = usize::MAX;

/// A two-terminal R/L/C subcircuit.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Netlist {
    pub source: String,
    pub name: String,
    #[serde(skip)]
    nodes: usize,
    /// `(kind, a, b, value)`; node 0 is terminal A, [`B`] terminal B.
    #[serde(skip)]
    elems: Vec<(Kind, usize, usize, f64)>,
}

/// Where a SPICE number's mantissa ends: sign, digits and point, then an
/// exponent (`e`, optional sign, digits) when one follows.
fn mantissa_end(t: &[u8]) -> usize {
    let digits = |mut i: usize| {
        while i < t.len() && (t[i].is_ascii_digit() || t[i] == b'.') {
            i += 1;
        }
        i
    };
    let mut i = digits(usize::from(matches!(t.first(), Some(b'+' | b'-'))));
    if t.get(i) == Some(&b'e') {
        let j = i + 1 + usize::from(matches!(t.get(i + 1), Some(b'+' | b'-')));
        if t.get(j).is_some_and(u8::is_ascii_digit) {
            i = digits(j);
        }
    }
    i
}

/// The scale suffixes; `meg` stands before `m`, its first letter.
const SCALES: [(&str, f64); 9] = [
    ("meg", 1e6),
    ("f", 1e-15),
    ("p", 1e-12),
    ("n", 1e-9),
    ("u", 1e-6),
    ("m", 1e-3),
    ("k", 1e3),
    ("g", 1e9),
    ("t", 1e12),
];

/// The factor of a SPICE number's lower-case `suffix` (1 when empty, letters
/// after the scale are a unit); `None` when it starts with no known scale.
fn suffix_scale(suffix: &str) -> Option<f64> {
    if suffix.is_empty() {
        return Some(1.0);
    }
    SCALES
        .iter()
        .find(|(name, _)| suffix.starts_with(name))
        .map(|&(_, scale)| scale)
}

/// A SPICE number (`1.5`, `1.71e-5`) with an optional scale suffix
/// (`f p n u m k meg g t`); letters after the suffix are a unit.
fn number(s: &str) -> Option<f64> {
    let t = s.to_ascii_lowercase();
    let (num, suf) = t.split_at(mantissa_end(t.as_bytes()));
    let scale = suffix_scale(suf)?;
    num.parse::<f64>().ok().map(|v| v * scale)
}

/// The subcircuit being read.
struct Reading<'a> {
    source: &'a str,
    /// Its name, once its `.subckt` line is read.
    name: Option<String>,
    terminals: (String, String),
    inner: Vec<String>,
    elems: Vec<(Kind, usize, usize, f64)>,
}

impl Reading<'_> {
    /// A `.subckt` line: starts the subcircuit if it is the wanted one (any
    /// when `want` is `None`).
    fn header(&mut self, no: usize, w: &[&str], want: Option<&str>) -> Result<(), String> {
        let [_, n, a, b, ..] = w[..] else {
            return Err(format!("{}:{}: .subckt NAME A B", self.source, no + 1));
        };
        if want.is_none_or(|want| want.eq_ignore_ascii_case(n)) {
            self.name = Some(n.to_owned());
            self.terminals = (a.to_owned(), b.to_owned());
        }
        Ok(())
    }

    fn node(&mut self, n: &str) -> usize {
        if n == self.terminals.1 {
            B
        } else if n == self.terminals.0 {
            0
        } else if let Some(k) = self.inner.iter().position(|x| x == n) {
            k + 1
        } else {
            self.inner.push(n.to_owned());
            self.inner.len()
        }
    }

    fn element(&mut self, no: usize, w: &[&str]) -> Result<(), String> {
        let at = || format!("{}:{}", self.source, no + 1);
        let kind = match w[0].chars().next().map(|c| c.to_ascii_lowercase()) {
            Some('r') => Kind::R,
            Some('l') => Kind::L,
            Some('c') => Kind::C,
            _ => return Err(format!("{}: only R, L and C elements are read", at())),
        };
        let [_, a, b, v, ..] = w[..] else {
            return Err(format!("{}: element NODE NODE VALUE", at()));
        };
        let value = number(v)
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| format!("{}: value {v}", at()))?;
        let (a, b) = (self.node(a), self.node(b));
        self.elems.push((kind, a, b, value));
        Ok(())
    }
}

impl Netlist {
    /// Reads the subcircuit `name` (the first when `None`) of `text`.
    ///
    /// # Errors
    /// No such `.subckt` with two terminals, an element other than R/L/C, or
    /// a value that is not a positive number.
    pub fn parse(text: &str, source: &str, name: Option<&str>) -> Result<Self, String> {
        let mut r = Reading {
            source,
            name: None,
            terminals: (String::new(), String::new()),
            inner: Vec::new(),
            elems: Vec::new(),
        };
        for (no, raw) in text.lines().enumerate() {
            let line = raw.split(['*', ';']).next().unwrap_or("").trim();
            let w: Vec<&str> = line.split_whitespace().collect();
            let Some(first) = w.first().map(|s| s.to_ascii_lowercase()) else {
                continue;
            };
            if r.name.is_none() {
                if first == ".subckt" {
                    r.header(no, &w, name)?;
                }
            } else if first == ".ends" {
                break;
            } else if !first.starts_with('.') {
                r.element(no, &w)?;
            }
        }
        let name = r.name.ok_or_else(|| match name {
            Some(n) => format!("{source}: no .subckt {n}"),
            None => format!("{source}: no .subckt"),
        })?;
        if r.elems.is_empty() {
            return Err(format!("{source}: .subckt {name} has no elements"));
        }
        Ok(Self {
            source: source.to_owned(),
            name,
            nodes: r.inner.len() + 1,
            elems: r.elems,
        })
    }

    /// Impedance between the terminals at angular frequency `w`; infinite
    /// when A is not connected to B.
    #[must_use]
    pub fn impedance(&self, w: f64) -> Complex64 {
        let n = self.nodes;
        let mut y = vec![Complex64::new(0.0, 0.0); n * n];
        for &(k, a, b, v) in &self.elems {
            let g = match k {
                Kind::R => Complex64::new(1.0 / v, 0.0),
                Kind::L => Complex64::new(0.0, -1.0 / (w * v)),
                Kind::C => Complex64::new(0.0, w * v),
            };
            for (i, j, s) in [(a, a, 1.0), (b, b, 1.0), (a, b, -1.0), (b, a, -1.0)] {
                if i != B && j != B {
                    y[i * n + j] += g * s;
                }
            }
        }
        let mut rhs = vec![Complex64::new(0.0, 0.0); n];
        rhs[0] = Complex64::new(1.0, 0.0);
        sim_numerics::dense::solve(y, rhs, n, 1)
            .map_or(Complex64::new(f64::INFINITY, 0.0), |v| v[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_take_exponents_and_suffixes() {
        for (text, value) in [
            ("1.71e-5", 1.71e-5),
            ("5.00e+7", 5e7),
            ("10.0e-11", 1e-10),
            ("37.1", 37.1),
            ("1u", 1e-6),
            ("4.7uF", 4.7e-6),
            ("1meg", 1e6),
            ("2e3k", 2e6),
        ] {
            let got = number(text).unwrap_or(f64::NAN);
            assert!((got / value - 1.0).abs() < 1e-12, "{text}: {got}");
        }
        assert!(number("abc").is_none());
        assert!(number("1x").is_none());
    }

    const TAU: f64 = std::f64::consts::TAU;

    #[test]
    fn series_rlc_matches_the_closed_form() {
        let text = "* a capacitor\n.subckt CAP 1 2\nR1 1 a 5m\nL1 a b 0.4n\nC1 b 2 100n\n.ends\n";
        let n = Netlist::parse(text, "cap.lib", None).unwrap();
        for f in [1e5, 1e7, 1e9] {
            let w = TAU * f;
            let exact = Complex64::new(5e-3, w * 0.4e-9 - 1.0 / (w * 100e-9));
            assert!((n.impedance(w) - exact).norm() < 1e-9 * exact.norm(), "{f}");
        }
    }

    #[test]
    fn a_named_subcircuit_is_chosen_and_a_parallel_branch_solved() {
        let text = ".subckt A 1 2\nR1 1 2 1\n.ends\n.subckt B p n\nR1 p n 2\nR2 p n 2\n.ends\n";
        let b = Netlist::parse(text, "two.lib", Some("b")).unwrap();
        assert!((b.impedance(1.0) - Complex64::new(1.0, 0.0)).norm() < 1e-12);
        assert!(Netlist::parse(text, "two.lib", Some("C")).is_err());
    }

    #[test]
    fn other_elements_and_bad_values_are_refused() {
        assert!(Netlist::parse(".subckt X 1 2\nQ1 1 2 3 npn\n.ends", "x", None).is_err());
        assert!(Netlist::parse(".subckt X 1 2\nR1 1 2 -5\n.ends", "x", None).is_err());
        assert!(Netlist::parse(".subckt X 1 2\n.ends", "x", None).is_err());
        assert_eq!(number("2meg"), Some(2e6));
        assert!(number("10u").is_some_and(|v| (v / 10e-6 - 1.0).abs() < 1e-15));
    }
}
