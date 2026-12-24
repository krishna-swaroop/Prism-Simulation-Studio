//! Synthetic distant reference planes above and below the board: past each
//! outer metal surface a
//! dielectric of the separation (εr 1.0, tan δ 0.1 at 1 GHz), then a
//! perfect conductor ([`PERFECT_WALL`]), each its own net. The stacks here are
//! the gaps from every analysed layer out to those planes, and between the
//! two planes through the whole board.

use crate::board::sheets::{cavity_layers, compose, sub_layers};
use crate::board::source::Board;
use crate::material::{Dielectric, Stack};
use board_model::model::ConductorSlice;
use prism_geometry::Geometry;

/// The separation of a distant reference plane from the outer metal
/// surface (m): a stand-in for open space.
const SEPARATION_M: f64 = 1.8e-3;
/// A wall thickness marking a perfect conductor (`Z_self = Z_m = 0`): the
/// distant planes' metal.
pub const PERFECT_WALL: f64 = 0.0;

/// The distant dielectric's relative permittivity, loss tangent (a
/// stand-in for radiation damping) and their frequency.
const ER: f64 = 1.0;
const TAND: f64 = 0.1;
pub const F_REF_HZ: f64 = 1e9;

/// Per analysed layer, the stacks to the plane above and below; and the
/// stack between the two planes where no analysed copper lies between.
pub struct DistantStacks {
    pub per_layer: Vec<[Stack; 2]>,
    pub through: Stack,
}

/// The summed thickness of dielectric sheets `(h nm, er, tand)` (m).
fn height(subs: &[(f64, f64, f64)]) -> f64 {
    subs.iter().map(|d| d.0).sum::<f64>() * 1e-9
}

/// A copper slot between a cavity's walls, as a fill of its thickness.
fn copper_slot(c: &ConductorSlice) -> Option<(f64, f64, f64)> {
    let (er, tand) = crate::board::sheets::COPPER_FILL;
    c.thickness_m.map(|t| (t * 1e9, er, tand))
}
/// A stack of the sheets `subs`: its height is theirs.
fn stack_of(subs: &[(f64, f64, f64)], thickness: [Option<f64>; 2]) -> Stack {
    let (er, tand) = compose(subs).unwrap_or((ER, TAND));
    Stack {
        h: height(subs),
        er,
        tand,
        sigma: prism_geometry::gaps::DEFAULT_COPPER_CONDUCTIVITY_S_PER_M,
        thickness,
        dielectric: Dielectric::Constant,
        layers: sub_layers(subs),
    }
}

/// The mid depths (m) of `layers` in the conductor `stack`.
///
/// # Errors
/// A slice that is not a conductor of the stack.
pub fn depths_in(
    stack: &[ConductorSlice],
    layers: &[(String, String)],
) -> Result<Vec<f64>, String> {
    layers
        .iter()
        .map(|(slice, _)| {
            stack
                .iter()
                .find(|s| &s.key == slice)
                .map(|s| s.mid_depth_m)
                .ok_or_else(|| format!("slice {slice} is not a conductor"))
        })
        .collect()
}

/// The dielectric past the outer metal.
const SHEET: (f64, f64, f64) = (SEPARATION_M * 1e9, ER, TAND);

/// The stacks of one board.
struct Distance<'g>(&'g Geometry<'g>);

impl Distance<'_> {
    /// The stack from layer `c` out past `outer`, the board's top (`up`)
    /// or bottom conductor.
    fn side(&self, c: &ConductorSlice, outer: &ConductorSlice, up: bool) -> Stack {
        let mut subs = vec![SHEET];
        if outer.key != c.key {
            // the outer copper slot lies between the plane and the layer too
            subs.extend(copper_slot(outer));
            subs.extend(cavity_layers(self.0, &outer.key, &c.key));
        }
        let metal = c.thickness_m;
        let walls = if up {
            [Some(PERFECT_WALL), metal]
        } else {
            [metal, Some(PERFECT_WALL)]
        };
        stack_of(&subs, walls)
    }

    /// The stack between the two distant planes, through the whole board.
    fn through(&self, top: &ConductorSlice, bottom: &ConductorSlice) -> Stack {
        let mut subs = vec![SHEET];
        subs.extend(copper_slot(top));
        subs.extend(cavity_layers(self.0, &top.key, &bottom.key));
        subs.extend(copper_slot(bottom));
        subs.push(SHEET);
        stack_of(&subs, [Some(PERFECT_WALL); 2])
    }
}

/// The distant stacks of `layers` (`(slice, net)`, any order) on `board`,
/// with planes [`SEPARATION_M`] beyond the outer metal. A stack's height is
/// the separation, the board's dielectric between and the copper slots it
/// crosses.
///
/// # Errors
/// A slice that is not a conductor of the stack.
pub fn stacks(board: &Board<'_>, layers: &[(String, String)]) -> Result<DistantStacks, String> {
    let (Some(top), Some(bottom)) = (board.stack.first(), board.stack.last()) else {
        return Err("no conductors".into());
    };
    let d = Distance(&board.geometry);
    let per_layer = layers
        .iter()
        .map(|(slice, _)| {
            let c = board
                .stack
                .iter()
                .find(|s| &s.key == slice)
                .ok_or_else(|| format!("slice {slice} is not a conductor"))?;
            Ok([d.side(c, top, true), d.side(c, bottom, false)])
        })
        .collect::<Result<_, String>>()?;
    Ok(DistantStacks {
        per_layer,
        through: d.through(top, bottom),
    })
}
