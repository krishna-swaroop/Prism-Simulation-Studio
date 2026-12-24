//! Every pair of the analysed conductors as a gap with the dielectric
//! between their facing surfaces.

use crate::board::Gap;
use crate::board::sheets::{UNSTATED, cavity_layers, compose, sub_layers};
use crate::material::{Dielectric, Stack};

/// Every gap's dielectric as a wideband Debye model
/// fitted to its `er` and `tand` at `f_ref_hz` ([`Stack::debye`]).
///
/// # Errors
/// A non-physical `er` or `tand`.
pub fn debye(gaps: &mut [Gap], f_ref_hz: f64) -> Result<(), String> {
    for g in gaps {
        g.stack = g.stack.clone().debye(f_ref_hz)?;
    }
    Ok(())
}

/// Every pair of `layers` (stack order) as a gap with the dielectric
/// between them: the gap's height is the dielectric slices' thickness, a
/// copper slice in between filled, where they have one.
pub(crate) fn gaps_of(
    geometry: &prism_geometry::Geometry<'_>,
    stack: &[board_model::model::ConductorSlice],
    layers: &[(String, String)],
) -> Result<Vec<Gap>, String> {
    let slab = |k: &str| stack.iter().find(|c| c.key == k);
    let mut gaps = Vec::new();
    for u in 0..layers.len() {
        // conductors of one slice (split planes) do not face each other
        for l in (u + 1..layers.len()).filter(|&l| layers[l].0 != layers[u].0) {
            let (a, b) = (slab(&layers[u].0), slab(&layers[l].0));
            let (Some(a), Some(b)) = (a, b) else {
                return Err("slice without depth".into());
            };
            let faces = (b.mid_depth_m - a.mid_depth_m).abs()
                - (a.thickness_m.unwrap_or(0.0) + b.thickness_m.unwrap_or(0.0)) / 2.0;
            let between = cavity_layers(geometry, &layers[u].0, &layers[l].0);
            let (er, tand) = compose(&between).unwrap_or(UNSTATED);
            let sheets: f64 = between.iter().map(|d| d.0).sum::<f64>() * 1e-9;
            let h = if sheets > 0.0 { sheets } else { faces };
            let subs = sub_layers(&between);
            gaps.push(Gap {
                upper: u,
                lower: l,
                stack: Stack {
                    h,
                    er,
                    tand,
                    sigma: crate::policy::COPPER_SIGMA,
                    thickness: [a.thickness_m, b.thickness_m],
                    dielectric: Dielectric::Constant,
                    layers: subs,
                },
            });
        }
    }
    Ok(gaps)
}
