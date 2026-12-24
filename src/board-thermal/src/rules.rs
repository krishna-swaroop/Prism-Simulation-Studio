//! The local conductance rules, as functions of the coverages the
//! mesh computes.

/// Conductivity seen across a face crossed by copper over a fraction `e`
/// of its length: `e k_cu + (1 - e) k_diel` (the parallel, Wiener upper
/// bound, applied per face).
#[must_use]
pub fn face_conductivity(e: f64, k_copper: f64, k_dielectric: f64) -> f64 {
    e * k_copper + (1.0 - e) * k_dielectric
}

/// In-plane conductance across a face of length `l` in a row of thickness
/// `t`, between cell centres at distances `d_i`, `d_j` from the face with
/// face conductivities `k_i`, `k_j`: `t L / (d_i / k_i + d_j / k_j)`, W/K.
#[must_use]
pub fn in_plane_conductance(t: f64, l: f64, (d_i, k_i): (f64, f64), (d_j, k_j): (f64, f64)) -> f64 {
    t * l / (d_i / k_i + d_j / k_j)
}

/// Through-plane conductivity of a conductor row whose cell is a fraction
/// `f` copper: `f k_cu + (1 - f) k_resin` (parallel columns).
#[must_use]
pub fn conductor_kz(f: f64, k_copper: f64, k_resin: f64) -> f64 {
    f * k_copper + (1.0 - f) * k_resin
}

/// Vertical conductance between two rows in one column of area `a`:
/// `A / (t_a / (2 k_a) + t_b / (2 k_b))`, W/K.
#[must_use]
pub fn vertical_conductance(a: f64, (t_a, k_a): (f64, f64), (t_b, k_b): (f64, f64)) -> f64 {
    a / (t_a / (2.0 * k_a) + t_b / (2.0 * k_b))
}

/// Conductance from a row's cell centre to its outer face (half the row),
/// `2 k A / t`, W/K: what a top or bottom boundary attaches to.
#[must_use]
pub fn half_row_conductance(a: f64, t: f64, k: f64) -> f64 {
    2.0 * k * a / t
}
