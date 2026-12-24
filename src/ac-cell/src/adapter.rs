//! The port adapters of the section network ([`crate::network`]): one per
//! cavity section (a cavity in a cell) that a via barrel crosses, between
//! `r1`, the largest port radius of the cavity's two nets in the cell
//! (`port_radius`; none there: no adapter), and `r2`, half the smaller
//! side of the cavity's copper overlap in that cell: the field between the
//! barrel's radius and the section, `Z_sq (ln(r2/r1)/2π − 1/8)` less the
//! eighth of a square the section already carries. It is inserted only
//! where the bracket clears its floor; ports carry none of their own.

use crate::cells::Cell;
use crate::copper::Layer;
use crate::solve::Post;

/// A barrel section for the adapters' `r1`: its centre (m), radius (m),
/// net and the two layers it joins (pad layers of its padstack).
pub type Barrel = ([f64; 2], f64, String, [usize; 2]);

/// The adapter's `r1` (m) in `cell` for the cavity of walls `a` and `b`,
/// the largest port radius of the two walls' nets there: a
/// via's or through pin's barrel radius (`barrels`, whose `net` is a
/// wall's), a single-layer pad's own radius ([`crate::copper::Pad::r`]; a pad
/// over a barrel counts as that barrel); `0` with neither.
pub(crate) fn port_radius(
    layers: &[Layer],
    barrels: &[Barrel],
    cell: &Cell,
    [a, b]: [usize; 2],
) -> f64 {
    let r = &cell.rect;
    let inside = |[x, y]: [f64; 2]| x >= r.min_x && x < r.max_x && y > r.min_y && y <= r.max_y;
    let walls: Vec<&Layer> = [a, b].iter().filter_map(|&l| layers.get(l)).collect();
    // a barrel counts on a wall only where its padstack has a pad: a layer
    // one of its sections joins
    let barrel = barrels
        .iter()
        .filter(|(c, _, net, on)| {
            inside([c[0] * 1e9, c[1] * 1e9])
                && [a, b]
                    .iter()
                    .any(|&w| layers.get(w).is_some_and(|l| l.net == *net) && on.contains(&w))
        })
        .map(|b| b.1)
        .fold(0.0, f64::max);
    let over_barrel = |c: [f64; 2]| {
        barrels
            .iter()
            .any(|(p, _, _, _)| (p[0] * 1e9 - c[0]).hypot(p[1] * 1e9 - c[1]) < 1e3)
    };
    let pad = walls
        .iter()
        .flat_map(|l| l.pads.iter())
        .filter(|p| inside(p.centre) && !over_barrel(p.centre))
        .map(|p| 1e-9 * p.r)
        .fold(0.0, f64::max);
    barrel.max(pad)
}

/// The barrels of `posts` (each with its upper layer's net and its two
/// layers).
#[must_use]
pub fn barrels_of(layers: &[Layer], posts: &[Post]) -> Vec<Barrel> {
    posts
        .iter()
        .filter_map(|p| {
            layers
                .get(p.layers[0])
                .map(|l| (p.centre, p.r, l.net.clone(), p.layers))
        })
        .collect()
}
