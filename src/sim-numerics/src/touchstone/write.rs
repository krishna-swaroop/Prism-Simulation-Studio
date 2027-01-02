//! Touchstone version 1 writer: real and imaginary parts, hertz, one
//! reference for all ports.
//!
//! Layout (IBIS Open Forum, Touchstone File Format Specification 2.1, which
//! calls an option line with one reference version 1.0): one- and two-port
//! points take one line, the two-port order being `N11 N21 N12 N22`;
//! from three ports on each matrix row starts a line and wraps after four
//! values. Z and Y are normalised to the reference `R`: the file holds `Z / R`
//! and `Y R`.

use super::{FrequencyUnit, MatrixFormat, NumberFormat, TwoPortOrder, entry_positions};
use crate::matrix::CMatrix;
use crate::network::ParameterKind;
use std::io::{Error, ErrorKind, Result, Write};

/// Most complex values on a line.
const VALUES_PER_LINE: usize = 4;

/// What a file says before its data.
#[derive(Clone, Copy, Debug)]
pub struct Header<'a> {
    /// What the matrices hold.
    pub kind: ParameterKind,
    /// Reference impedance of every port, ohms.
    pub reference_ohm: f64,
    /// The ports' names in matrix order, written as `! Port[k] = name`.
    pub names: &'a [String],
    /// Lines of comment.
    pub comments: &'a [String],
    /// Significant digits of every value.
    pub digits: usize,
}

/// Writes a file point by point, so that it never stands in memory whole.
#[derive(Debug)]
pub struct Writer<W: Write> {
    out: W,
    kind: ParameterKind,
    reference_ohm: f64,
    decimals: usize,
    ports: usize,
    positions: Vec<(usize, usize)>,
    last_hz: f64,
}

fn refused(what: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, what.into())
}

/// `text` as a comment can hold it: one line of ASCII.
fn ascii(text: &str) -> String {
    let plain = |c: char| {
        if c == ' ' || c.is_ascii_graphic() {
            c
        } else {
            '?'
        }
    };
    text.chars().map(plain).collect()
}

impl<W: Write> Writer<W> {
    /// Writes the comments and the option line.
    ///
    /// # Errors
    /// No ports, a reference that is not finite and positive, or a write
    /// that failed.
    pub fn new(mut out: W, h: &Header<'_>) -> Result<Self> {
        let ports = h.names.len();
        if ports == 0 {
            return Err(refused("a network needs at least one port"));
        }
        if !(h.reference_ohm.is_finite() && h.reference_ohm > 0.0) {
            return Err(refused("the reference must be finite and positive"));
        }
        for line in h.comments {
            writeln!(out, "! {}", ascii(line))?;
        }
        for (k, name) in h.names.iter().enumerate() {
            writeln!(out, "! Port[{}] = {}", k + 1, ascii(name))?;
        }
        writeln!(
            out,
            "# {} {} {} R {}",
            FrequencyUnit::Hz.token(),
            h.kind.letter(),
            NumberFormat::RealImaginary.token(),
            h.reference_ohm
        )?;
        Ok(Self {
            out,
            kind: h.kind,
            reference_ohm: h.reference_ohm,
            decimals: h.digits.saturating_sub(1),
            ports,
            positions: entry_positions(ports, MatrixFormat::Full, TwoPortOrder::Order21_12),
            last_hz: f64::NEG_INFINITY,
        })
    }

    /// Refuses a point the file cannot hold.
    fn accept(&self, f_hz: f64, m: &CMatrix) -> Result<()> {
        if m.n() != self.ports || m.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(refused(format!("bad matrix at {f_hz} Hz")));
        }
        if !(f_hz.is_finite() && f_hz >= 0.0 && f_hz > self.last_hz) {
            return Err(refused(format!("{f_hz} Hz does not rise")));
        }
        Ok(())
    }

    /// Writes the matrix `m` at `f_hz`: S as it is, Z in ohms, Y in siemens.
    ///
    /// # Errors
    /// A matrix of another size or with an entry that is not finite, a
    /// frequency that does not rise, or a write that failed.
    pub fn point(&mut self, f_hz: f64, m: &CMatrix) -> Result<()> {
        self.accept(f_hz, m)?;
        self.last_hz = f_hz;
        let scale = match self.kind {
            ParameterKind::S => 1.0,
            ParameterKind::Z => 1.0 / self.reference_ohm,
            ParameterKind::Y => self.reference_ohm,
        };
        let decimals = self.decimals;
        write!(self.out, "{f_hz:e}")?;
        for (k, &(i, j)) in self.positions.iter().enumerate() {
            let in_row = if self.ports > 2 { k % self.ports } else { k };
            if k > 0 && in_row % VALUES_PER_LINE == 0 {
                writeln!(self.out)?;
            }
            let v = m.get(i, j) * scale;
            write!(self.out, " {:.decimals$e} {:.decimals$e}", v.re, v.im)?;
        }
        writeln!(self.out)
    }

    /// Ends the file.
    ///
    /// # Errors
    /// A write that failed.
    pub fn finish(mut self) -> Result<()> {
        self.out.flush()
    }
}
