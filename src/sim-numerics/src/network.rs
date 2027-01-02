//! Multiport network data and Z ↔ Y ↔ S conversions with per-port real
//! reference impedance.
//!
//! With `R = diag(z0_i)` and `G = diag(1 / sqrt(z0_i))` every conversion is
//! done on the normalised matrices
//!
//! ```text
//! z = G Z G,   y = G^-1 Y G^-1,   S = (z - I)(z + I)^-1 = (I - y)(I + y)^-1
//! ```
//!
//! which equals Kurokawa's power-wave `S = G (Z - R)(Z + R)^-1 G^-1` for
//! real references. The scaling equilibrates ports with very different
//! references. Because `z - I` and `(z + I)^-1` commute, each conversion is
//! one LU solve, never an explicit inverse:
//!
//! | from → to | solve |
//! |---|---|
//! | z → S | `(z + I) S = z - I` |
//! | y → S | `(I + y) S = I - y` |
//! | S → z | `(I - S) z = I + S` |
//! | S → y | `(I + S) y = I - S` |
//! | z → y | `z y = I` |
//! | y → z | `y z = I` |
//!
//! For a passive network `Re z` is positive semi-definite, so every
//! eigenvalue of `z + I` has real part at least 1 and Z → S and Y → S are
//! always well conditioned; only conversions *to* Z or Y can meet a singular
//! matrix (an ideal short or open), which is reported, not hidden.

use crate::matrix::{CMatrix, Singular};
use faer::Mat;

/// Kind of network parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParameterKind {
    /// Scattering parameters, normalised to the per-port references.
    S,
    /// Admittance parameters, siemens.
    Y,
    /// Impedance parameters, ohms.
    Z,
}

impl ParameterKind {
    /// The letter used in Touchstone option lines.
    #[must_use]
    pub fn letter(self) -> &'static str {
        match self {
            Self::S => "S",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }
}

/// A network data set that is not well formed, or a conversion that failed.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum NetworkError {
    /// No ports.
    #[error("a network needs at least one port")]
    NoPorts,
    /// A reference impedance is not finite and positive.
    #[error("reference impedance of port {port} must be finite and positive, got {value}")]
    BadReference {
        /// Port index, 1-based.
        port: usize,
        /// Offending value.
        value: f64,
    },
    /// A matrix does not match the port count.
    #[error("matrix {index} is {found}x{found}, expected {expected}x{expected}")]
    Dimension {
        /// Matrix index.
        index: usize,
        /// Expected dimension.
        expected: usize,
        /// Found dimension.
        found: usize,
    },
    /// Frequencies and matrices differ in count.
    #[error("{frequencies} frequencies but {matrices} matrices")]
    CountMismatch {
        /// Number of frequencies.
        frequencies: usize,
        /// Number of matrices.
        matrices: usize,
    },
    /// Frequencies are not finite, non-negative and strictly increasing.
    #[error("frequency {index} ({value} Hz) is not finite, non-negative and increasing")]
    BadFrequency {
        /// Frequency index.
        index: usize,
        /// Offending value.
        value: f64,
    },
    /// A matrix entry is not finite.
    #[error("matrix {index} has a non-finite entry")]
    NonFinite {
        /// Matrix index.
        index: usize,
    },
    /// A conversion met a singular matrix.
    #[error("converting {from:?} to {to:?} at frequency index {index}: {source}")]
    Singular {
        /// Source kind.
        from: ParameterKind,
        /// Target kind.
        to: ParameterKind,
        /// Frequency index.
        index: usize,
        /// The singular solve.
        source: Singular,
    },
}

/// Frequency-sampled multiport data with per-port real reference impedance.
#[derive(Clone, Debug, PartialEq)]
pub struct NetworkData {
    /// What the matrices hold.
    pub kind: ParameterKind,
    /// Reference impedance of each port, ohms; its length is the port count.
    pub reference_ohm: Vec<f64>,
    /// Frequencies, Hz, strictly increasing.
    pub frequencies_hz: Vec<f64>,
    /// One `n × n` matrix per frequency.
    pub matrices: Vec<CMatrix>,
}

impl NetworkData {
    /// Builds and validates a data set.
    pub fn new(
        kind: ParameterKind,
        reference_ohm: Vec<f64>,
        frequencies_hz: Vec<f64>,
        matrices: Vec<CMatrix>,
    ) -> Result<Self, NetworkError> {
        let data = Self {
            kind,
            reference_ohm,
            frequencies_hz,
            matrices,
        };
        data.validate()?;
        Ok(data)
    }

    /// Number of ports.
    #[must_use]
    pub fn ports(&self) -> usize {
        self.reference_ohm.len()
    }

    /// Checks the invariants listed on [`NetworkError`].
    pub fn validate(&self) -> Result<(), NetworkError> {
        validate_reference(&self.reference_ohm)?;
        if self.frequencies_hz.len() != self.matrices.len() {
            return Err(NetworkError::CountMismatch {
                frequencies: self.frequencies_hz.len(),
                matrices: self.matrices.len(),
            });
        }
        validate_frequencies(&self.frequencies_hz)?;
        let n = self.ports();
        for (index, m) in self.matrices.iter().enumerate() {
            if m.n() != n {
                return Err(NetworkError::Dimension {
                    index,
                    expected: n,
                    found: m.n(),
                });
            }
            if m.as_slice().iter().any(|v| !v.is_finite()) {
                return Err(NetworkError::NonFinite { index });
            }
        }
        Ok(())
    }

    /// The same network expressed as `kind`, with the same references.
    pub fn to_kind(&self, kind: ParameterKind) -> Result<Self, NetworkError> {
        let matrices = self
            .matrices
            .iter()
            .enumerate()
            .map(|(index, m)| {
                convert(m, self.kind, kind, &self.reference_ohm).map_err(|source| {
                    NetworkError::Singular {
                        from: self.kind,
                        to: kind,
                        index,
                        source,
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            kind,
            reference_ohm: self.reference_ohm.clone(),
            frequencies_hz: self.frequencies_hz.clone(),
            matrices,
        })
    }
}

fn validate_reference(reference: &[f64]) -> Result<(), NetworkError> {
    if reference.is_empty() {
        return Err(NetworkError::NoPorts);
    }
    for (i, &value) in reference.iter().enumerate() {
        if !(value.is_finite() && value > 0.0) {
            return Err(NetworkError::BadReference { port: i + 1, value });
        }
    }
    Ok(())
}

fn validate_frequencies(frequencies: &[f64]) -> Result<(), NetworkError> {
    let mut last = f64::NEG_INFINITY;
    for (index, &value) in frequencies.iter().enumerate() {
        if !(value.is_finite() && value >= 0.0 && value > last) {
            return Err(NetworkError::BadFrequency { index, value });
        }
        last = value;
    }
    Ok(())
}

/// Converts one matrix between kinds. `reference_ohm` must have one
/// positive entry per port (checked by [`NetworkData::validate`]).
pub fn convert(
    m: &CMatrix,
    from: ParameterKind,
    to: ParameterKind,
    reference_ohm: &[f64],
) -> Result<CMatrix, Singular> {
    use ParameterKind::{S, Y, Z};
    let g: Vec<f64> = reference_ohm.iter().map(|r| 1.0 / r.sqrt()).collect();
    let sqrt_r: Vec<f64> = reference_ohm.iter().map(|r| r.sqrt()).collect();
    let n = m.n();
    let normalised = match from {
        S => m.clone(),
        Z => m.scale_symmetric(&g),
        Y => m.scale_symmetric(&sqrt_r),
    };
    let target = match (from, to) {
        (S, S) | (Z, Z) | (Y, Y) => normalised,
        (Z, S) => normalised
            .add_identity(1.0)
            .solve(&normalised.add_identity(-1.0))?,
        (Y, S) => normalised
            .add_identity(1.0)
            .solve(&normalised.identity_minus(1.0))?,
        (S, Z) => normalised
            .identity_minus(1.0)
            .solve(&normalised.add_identity(1.0))?,
        (S, Y) => normalised
            .add_identity(1.0)
            .solve(&normalised.identity_minus(1.0))?,
        (Z, Y) | (Y, Z) => normalised.solve(&CMatrix::identity(n))?,
    };
    Ok(match to {
        S => target,
        Z => target.scale_symmetric(&sqrt_r),
        Y => target.scale_symmetric(&g),
    })
}

/// The largest singular value of the scattering matrix `s`: above 1 the
/// network gives out more power than it takes in for some excitation, so it
/// is not passive. `None` when the decomposition does not converge.
#[must_use]
pub fn largest_gain(s: &CMatrix) -> Option<f64> {
    let m = Mat::from_fn(s.n(), s.n(), |i, j| s.get(i, j));
    m.singular_values().ok()?.first().copied()
}

/// The largest `|m_ij - m_ji|`: 0 for a reciprocal network.
#[must_use]
pub fn asymmetry(m: &CMatrix) -> f64 {
    let n = m.n();
    let pairs = (0..n).flat_map(|i| (0..i).map(move |j| (i, j)));
    pairs
        .map(|(i, j)| (m.get(i, j) - m.get(j, i)).norm())
        .fold(0.0, f64::max)
}
