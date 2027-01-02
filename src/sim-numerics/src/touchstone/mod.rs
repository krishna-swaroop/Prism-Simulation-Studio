//! Reader for Touchstone 1.x and 2.0 network data files (IBIS Open Forum,
//! Touchstone File Format Specification, Version 2.0, ratified 2009), and a
//! writer of version 1, which other simulators read most widely.
//!
//! The reader supports: S, Y and Z data; RI, MA and DB number formats; Hz, kHz, MHz
//! and GHz; per-port reference impedance (`[Reference]`, 2.0 only); Full,
//! Lower and Upper matrix formats; both two-port orders. Rejected with a
//! named error: G and H parameters, mixed-mode data. Noise data is skipped.
//!
//! Rules that differ between versions:
//!
//! - Version 1.x Z and Y data are normalised to the option-line `R`;
//!   version 2.0 Z and Y data are not.
//! - Version 1.x two-port data is ordered `N11 N21 N12 N22`; version 2.0
//!   states the order with `[Two-Port Data Order]`.

mod read;
mod write;

pub use read::parse;
pub use write::{Header, Writer};

use crate::Complex64;
use crate::network::NetworkError;

/// How each complex value is given as a pair of numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NumberFormat {
    /// Real, imaginary.
    RealImaginary,
    /// Magnitude, angle in degrees.
    MagnitudeAngle,
    /// `20 log10 |x|`, angle in degrees.
    DecibelAngle,
}

impl NumberFormat {
    /// Option-line token.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::RealImaginary => "RI",
            Self::MagnitudeAngle => "MA",
            Self::DecibelAngle => "DB",
        }
    }

    /// Complex value from a pair.
    #[must_use]
    pub fn decode(self, a: f64, b: f64) -> Complex64 {
        match self {
            Self::RealImaginary => Complex64::new(a, b),
            Self::MagnitudeAngle => Complex64::from_polar(a, b.to_radians()),
            Self::DecibelAngle => Complex64::from_polar(10f64.powf(a / 20.0), b.to_radians()),
        }
    }
}

/// Frequency unit of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrequencyUnit {
    /// Hertz.
    Hz,
    /// Kilohertz.
    KHz,
    /// Megahertz.
    MHz,
    /// Gigahertz (the Touchstone default).
    GHz,
}

impl FrequencyUnit {
    /// Hertz per unit.
    #[must_use]
    pub fn hertz(self) -> f64 {
        match self {
            Self::Hz => 1.0,
            Self::KHz => 1e3,
            Self::MHz => 1e6,
            Self::GHz => 1e9,
        }
    }

    /// Option-line token.
    #[must_use]
    pub fn token(self) -> &'static str {
        match self {
            Self::Hz => "Hz",
            Self::KHz => "kHz",
            Self::MHz => "MHz",
            Self::GHz => "GHz",
        }
    }
}

/// Two-port column order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TwoPortOrder {
    /// `N11 N21 N12 N22` (version 1 convention, `21_12`).
    Order21_12,
    /// `N11 N12 N21 N22` (`12_21`).
    Order12_21,
}

/// Which part of the matrix the file holds (version 2.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MatrixFormat {
    /// Every entry.
    Full,
    /// Lower triangle with diagonal; the matrix is symmetric.
    Lower,
    /// Upper triangle with diagonal; the matrix is symmetric.
    Upper,
}

/// A Touchstone file that cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum TouchstoneError {
    /// Malformed content.
    #[error("line {line}: {message}")]
    Syntax {
        /// 1-based line number.
        line: usize,
        /// What is wrong.
        message: String,
    },
    /// A required keyword or the option line is absent.
    #[error("missing {0}")]
    Missing(&'static str),
    /// Valid Touchstone this module does not handle.
    #[error("line {line}: unsupported {what}")]
    Unsupported {
        /// 1-based line number.
        line: usize,
        /// What is unsupported.
        what: String,
    },
    /// A version 1 file whose port count is not known.
    #[error("version 1 files need the port count (from the .sNp extension)")]
    PortCountUnknown,
    /// Data ended inside a frequency point, or the count disagrees.
    #[error("expected {expected} frequency points, found {found}")]
    FrequencyCount {
        /// Declared or implied count.
        expected: usize,
        /// Count read.
        found: usize,
    },
    /// The data violates a network invariant.
    #[error(transparent)]
    Network(#[from] NetworkError),
}

/// Position of the `k`-th value pair of a frequency point in the matrix.
pub(crate) fn entry_positions(
    n: usize,
    matrix: MatrixFormat,
    order: TwoPortOrder,
) -> Vec<(usize, usize)> {
    if n == 2 && matrix == MatrixFormat::Full && order == TwoPortOrder::Order21_12 {
        return vec![(0, 0), (1, 0), (0, 1), (1, 1)];
    }
    let mut out = Vec::with_capacity(n * n);
    for i in 0..n {
        let cols = match matrix {
            MatrixFormat::Full => 0..n,
            MatrixFormat::Lower => 0..i + 1,
            MatrixFormat::Upper => i..n,
        };
        out.extend(cols.map(|j| (i, j)));
    }
    out
}
