//! Partial-inductance kernels (sim-adr-0021).
//!
//! [`evaluate`] returns the mutual partial inductance of two elements (the
//! self term when both are the same element) with the method used and a
//! relative error bound. Currents are taken along the positive axis of each
//! element; the caller applies branch orientation signs.
//!
//! # Evaluation policy
//!
//! | Pair | Method | Error |
//! |---|---|---|
//! | perpendicular currents | zero | exact |
//! | far: `q = (a1 + a2) / R <= Q_FAR` and the expansion's bound `<= FAR_TARGET` | Cartesian multipole, lowest even order up to 16 meeting the target (module `multipole`) | rigorous: `E[|u|^(P+2)] / (R^(P+2) (1 - q))` |
//! | switch zone: `q <= Q_FAR`, bound above target | both routes; the one with the smaller bound | that bound |
//! | bar, sheet, filament (any mix) | closed-form corner sums (module `primitives`) | rounding estimate `16 eps sum|terms| / |M|` |
//! | coaxial barrels (or a vertical filament on a barrel axis) | exact ring means plus graded quadrature (module `barrel`) | `COAXIAL_BOUND`, verified against fixtures |
//! | disjoint barrels, or a barrel and a vertical filament | transverse series, exact along the axis (module `barrel`) | truncation tail bound plus rounding estimate |
//!
//! `a1`, `a2` are the elements' bounding radii about their centroids and `R`
//! the centroid distance.
//!
//! # Touching, overlapping and coincident elements
//!
//! - Boxes (bars, sheets, filaments) that touch, overlap or coincide have a
//!   finite partial inductance and get it from the closed form, except two
//!   filaments on one line whose spans overlap (the integral diverges):
//!   [`KernelError::Singular`]. A filament's self term is that case.
//!   Collinear filaments meeting end to end are finite.
//! - Barrels sharing an axis may overlap in any way (self terms, stacked
//!   segments, overlapping spans); thin tubes and solid wires included.
//! - Barrels whose cross-sections overlap off-axis (drilled holes that
//!   intersect): [`KernelError::Unsupported`]; the engine merges such holes.
//!   Touching barrels (`D = r_a + r_b`) are finite, but the transverse series
//!   converges only algebraically there; the bound reported says how far.
//! - A vertical bar or sheet (not a filament) near a barrel:
//!   [`KernelError::Unsupported`]. The mesh has no
//!   vertical conductors other than barrels.

mod barrel;
mod geometry;
mod multipole;
mod primitives;
mod quadrature;

pub use geometry::{Axis, Bar, Barrel, Element};

use geometry::Cylinder;

/// Vacuum permeability, `4 pi 1e-7` H/m (the value the oracles use; differs
/// from CODATA 2018 by 5.5e-10 relative).
pub const MU0: f64 = 4e-7 * std::f64::consts::PI;

/// Largest `q = (a1 + a2) / R` at which the far-field expansion is tried.
pub const Q_FAR: f64 = 0.5;

/// Relative error the far-field expansion must guarantee to be used.
///
/// Why this value: the closed-form corner sums lose digits to cancellation
/// roughly as `(R/s)^6`; measured on 1 mm cube pairs against 60-digit
/// arithmetic, `8e-13` at `R/s = 5`, `2e-11` at 8, `1e-10` at 12, `2e-9` at 20,
/// `1e-6` at 50. The expansion's rigorous bound falls below `1e-12` at about
/// `R/s = 5` for cubes (order 16), so the switch sits where both sides are
/// near `1e-12`; `tests/near_far.rs` measures the jump across it for every
/// element type.
pub const FAR_TARGET: f64 = 1e-12;

/// Kernel failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum KernelError {
    /// The element itself is malformed.
    #[error("invalid element: {0}")]
    InvalidElement(&'static str),
    /// The partial inductance is infinite for this pair.
    #[error("partial inductance is infinite: {0}")]
    Singular(&'static str),
    /// The pair is outside what the kernels evaluate.
    #[error("pair not supported: {0}")]
    Unsupported(&'static str),
}

/// How a value was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Method {
    /// Perpendicular currents: zero.
    Perpendicular,
    /// Closed-form corner sum.
    ClosedForm,
    /// Fourth-order multipole expansion.
    FarField,
    /// Coaxial barrels: exact ring means and graded quadrature.
    Coaxial,
    /// Disjoint barrels: transverse ring-mean series.
    RingSeries,
}

/// A kernel value with its provenance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evaluation {
    /// Partial inductance in henry.
    pub value: f64,
    /// Method used.
    pub method: Method,
    /// Relative error bound (or estimate, see the policy table).
    pub error_bound: f64,
}

/// Mutual partial inductance of `a` and `b` (self inductance when equal).
///
/// The pair is put in a fixed order first, so `evaluate(a, b)` and
/// `evaluate(b, a)` are identical bit for bit.
///
/// # Errors
/// [`KernelError::Singular`] for collinear filaments with overlapping spans;
/// [`KernelError::Unsupported`] for barrels overlapping off-axis and for
/// non-filament vertical boxes near a barrel.
pub fn evaluate(a: &Element, b: &Element) -> Result<Evaluation, KernelError> {
    route(a, b, Route::Policy)
}

/// The near-field route (closed form, coaxial or series) at any distance.
/// For diagnostics and for testing the near/far switch; [`evaluate`] is the
/// production entry.
///
/// # Errors
/// As [`evaluate`].
pub fn evaluate_exact(a: &Element, b: &Element) -> Result<Evaluation, KernelError> {
    route(a, b, Route::Exact)
}

/// The far-field expansion at any distance with `q < 1` (its bound grows as
/// `q^6`). For diagnostics and for testing the near/far switch.
///
/// # Errors
/// [`KernelError::Unsupported`] when the bounding spheres overlap (`q >= 1`).
pub fn evaluate_far_field(a: &Element, b: &Element) -> Result<Evaluation, KernelError> {
    route(a, b, Route::Far)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    Policy,
    Exact,
    Far,
}

fn route(a: &Element, b: &Element, route: Route) -> Result<Evaluation, KernelError> {
    let (a, b) = if a.order_key() <= b.order_key() {
        (a, b)
    } else {
        (b, a)
    };
    if a.axis() != b.axis() {
        return Ok(Evaluation {
            value: 0.0,
            method: Method::Perpendicular,
            error_bound: 0.0,
        });
    }
    let (ma, mb) = (a.moments(), b.moments());
    let r = (0..3)
        .map(|k| (mb.centroid[k] - ma.centroid[k]).powi(2))
        .sum::<f64>()
        .sqrt();
    let scale = MU0 / (4.0 * std::f64::consts::PI);
    let reach = ma.radius + mb.radius;
    match route {
        Route::Exact => near(a, b, scale),
        Route::Far if reach < r => Ok(far_evaluation(&multipole::plan(&ma, &mb, None), scale)),
        Route::Far => Err(KernelError::Unsupported(
            "far-field expansion needs disjoint bounding spheres",
        )),
        Route::Policy if r > 0.0 && reach <= Q_FAR * r => {
            let far = multipole::plan(&ma, &mb, Some(FAR_TARGET));
            if far.bound <= FAR_TARGET {
                return Ok(far_evaluation(&far, scale));
            }
            // Switch zone: keep whichever value carries the smaller bound.
            let exact = near(a, b, scale)?;
            Ok(if far.bound < exact.error_bound {
                far_evaluation(&far, scale)
            } else {
                exact
            })
        }
        Route::Policy => near(a, b, scale),
    }
}

fn far_evaluation(far: &multipole::Expansion<'_>, scale: f64) -> Evaluation {
    Evaluation {
        value: scale * far.value(),
        method: Method::FarField,
        error_bound: far.bound,
    }
}

fn near(a: &Element, b: &Element, scale: f64) -> Result<Evaluation, KernelError> {
    let cylinders = match (a, b) {
        (Element::Bar(x), Element::Bar(y)) => {
            let s = primitives::box_pair(x, y)?;
            let bound = 16.0 * f64::EPSILON * s.magnitude / s.sum.abs();
            return Ok(Evaluation {
                value: scale * s.sum,
                method: Method::ClosedForm,
                error_bound: bound,
            });
        }
        (Element::Barrel(x), Element::Barrel(y)) => (x.cylinder(), y.cylinder()),
        (Element::Bar(x), Element::Barrel(y)) => (vertical_filament(x)?, y.cylinder()),
        (Element::Barrel(x), Element::Bar(y)) => (x.cylinder(), vertical_filament(y)?),
    };
    let n = barrel::cylinder_pair(&cylinders.0, &cylinders.1)?;
    let method = if n.coaxial {
        Method::Coaxial
    } else {
        Method::RingSeries
    };
    Ok(Evaluation {
        value: scale * n.value,
        method,
        error_bound: n.bound,
    })
}

fn vertical_filament(bar: &Bar) -> Result<Cylinder, KernelError> {
    if bar.is_filament() {
        Ok(Cylinder::from_filament(bar))
    } else {
        Err(KernelError::Unsupported(
            "vertical bar or sheet near a barrel",
        ))
    }
}
