//! How many cells a mesh may have. A mesh-size limit only: it looks at
//! neither the solution nor an error estimate.

/// The cell budget of an accuracy level: 200,000 at level 1 (the default),
/// 2,000,000 at any other.
#[must_use]
pub fn cell_budget(accuracy_level: i32) -> u64 {
    if accuracy_level == 1 {
        200_000
    } else {
        2_000_000
    }
}
