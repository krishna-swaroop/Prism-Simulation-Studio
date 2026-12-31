//! Every pair of the analysed conductors as a gap with the dielectric
//! between their facing surfaces.

use crate::board::Gap;
use crate::board::sheets::{UNSTATED, cavity_layers, compose, sub_layers};
use crate::material::{Dielectric, Stack};
use std::collections::HashMap;

type DebyeKey = (u64, u64, Vec<(bool, u64, u64, u64)>);

/// Every gap's dielectric as a wideband Debye model
/// fitted to its `er` and `tand` at `f_ref_hz` ([`Stack::debye`]).
///
/// # Errors
/// A non-physical `er` or `tand`.
pub fn debye(gaps: &mut [Gap], f_ref_hz: f64) -> Result<(), String> {
    let mut cache: HashMap<DebyeKey, Stack> = HashMap::new();
    for g in gaps {
        let key: DebyeKey = (
            g.stack.er.to_bits(),
            g.stack.tand.to_bits(),
            g.stack
                .layers
                .iter()
                .map(|l| (l.copper, l.h.to_bits(), l.er.to_bits(), l.tand.to_bits()))
                .collect(),
        );
        if let Some(fitted) = cache.get(&key) {
            g.stack.dielectric = fitted.dielectric;
            for (dst, src) in g.stack.layers.iter_mut().zip(&fitted.layers) {
                dst.dielectric = src.dielectric;
            }
        } else {
            let fitted = g.stack.clone().debye(f_ref_hz)?;
            cache.insert(key, fitted.clone());
            g.stack = fitted;
        }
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
    let slab: HashMap<&str, &board_model::model::ConductorSlice> =
        stack.iter().map(|c| (c.key.as_str(), c)).collect();
    let mut pair_cache: HashMap<(&str, &str), _> = HashMap::new();
    let mut gaps = Vec::new();
    for u in 0..layers.len() {
        // conductors of one slice (split planes) do not face each other
        for l in (u + 1..layers.len()).filter(|&l| layers[l].0 != layers[u].0) {
            let (su, sl) = (layers[u].0.as_str(), layers[l].0.as_str());
            let (Some(&a), Some(&b)) = (slab.get(su), slab.get(sl)) else {
                return Err("slice without depth".into());
            };
            let (h, er, tand, subs) = pair_cache.entry((su, sl)).or_insert_with(|| {
                let faces = (b.mid_depth_m - a.mid_depth_m).abs()
                    - (a.thickness_m.unwrap_or(0.0) + b.thickness_m.unwrap_or(0.0)) / 2.0;
                let between = cavity_layers(geometry, su, sl);
                let (er, tand) = compose(&between).unwrap_or(UNSTATED);
                let sheets: f64 = between.iter().map(|d| d.0).sum::<f64>() * 1e-9;
                let h = if sheets > 0.0 { sheets } else { faces };
                (h, er, tand, sub_layers(&between))
            });
            gaps.push(Gap {
                upper: u,
                lower: l,
                stack: Stack {
                    h: *h,
                    er: *er,
                    tand: *tand,
                    sigma: crate::policy::COPPER_SIGMA,
                    thickness: [a.thickness_m, b.thickness_m],
                    dielectric: Dielectric::Constant,
                    layers: subs.clone(),
                },
            });
        }
    }
    Ok(gaps)
}
