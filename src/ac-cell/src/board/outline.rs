//! The board outline's bounding box: the window the cell engine's root
//! grid tiles.

use prism_geometry::model::{BindingSourceKind, MaterialOperation};

/// The box of every surface bound to the board profile, `[min x, min y,
/// max x, max y]` (nm); `None` without one.
#[must_use]
pub fn bounds(geometry: &prism_geometry::Geometry) -> Option<[f64; 4]> {
    let mut out: Option<[f64; 4]> = None;
    for position in 0..geometry.chunks().len() {
        let Ok(ops) = geometry.operations_at(position) else {
            continue;
        };
        for op in ops {
            let MaterialOperation::SurfaceOperation(s) = op else {
                continue;
            };
            let profile = geometry
                .binding_of(s.index)
                .iter()
                .any(|b| b.source_kind == BindingSourceKind::Profile);
            if !profile {
                continue;
            }
            let b = &s.bounds;
            let r = [
                *b.min_x_nm as f64,
                *b.min_y_nm as f64,
                *b.max_x_nm as f64,
                *b.max_y_nm as f64,
            ];
            out = Some(out.map_or(r, |o| {
                [
                    o[0].min(r[0]),
                    o[1].min(r[1]),
                    o[2].max(r[2]),
                    o[3].max(r[3]),
                ]
            }));
        }
    }
    out
}
