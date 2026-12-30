//! The circuit's frequency-independent structure: the cavities in each
//! cell, the neighbour pairs, and the section network built on them
//! ([`crate::network`]).
//!
//! Two layers of different slices form a cavity in a cell where both have
//! copper and no layer of a slice between them covers it. Each cavity
//! section has a shunt across it (capacitance of its overlap area) and,
//! toward each side, an arm on the cavity voltage (the current running
//! along one plane and back along the other) of `Z = Z_sq l / w`, `l` the
//! half-cell's length, `w = A_eff / l` its effective width with
//! `A_eff = min(A, g_top l², g_bot l²)` (`A` the cavity's area in the
//! half-cell, `g` the layers' half-cell conductances), held to at least
//! [`MIN_WIDTH`] of the transverse side.
//!
//! A cavity is emitted by one cell: the leaf, or the coarse ancestor at
//! the finer of its upper slice's coarsening level below and its lower
//! slice's above.

use crate::cells::{Cell, Cells};
use crate::copper::Layer;
use board_model::poly::PolyError;
use std::collections::HashMap;

/// Effective width is held to at least this fraction of the cell's
/// transverse side.
pub const MIN_WIDTH: f64 = 0.1;
/// Below this effective area per unit length (`A_eff < l · ZERO_AREA`, m),
/// a half-cell carries nothing.
pub const ZERO_AREA: f64 = 1e-10;
/// Square nanometres to square metres.
const NM2: f64 = 1e-18;

/// A cavity of one cell: its two layers (upper first), its area (m²), its
/// area in each half-cell (`+x, +y, −x, −y`), its free edge (m): the
/// overlap's outline and holes less what lies on the cell's box, where the
/// fringing field is (the shunt's edge term), and in each
/// half-cell the free edge's projection on the current's axis (m, the
/// series element's fringe path).
#[derive(Clone, Debug)]
pub struct Cavity {
    pub upper: usize,
    pub lower: usize,
    pub area: f64,
    pub half: [f64; 4],
    pub edge: f64,
    pub par: [f64; 4],
    /// Half the smaller side of the overlap's bounding box (m): the
    /// adapter's `r2`, from the overlap less the layers between.
    pub r2: f64,
}

/// One cell's half of a series branch: the half-cell's length `l`, the
/// cavity's effective width `w` there, the free edge along the current
/// `p` (m), and the share `f` of the side the two cells have in common.
#[derive(Clone, Copy, Debug)]
pub struct Half {
    pub l: f64,
    pub w: f64,
    pub p: f64,
    pub f: f64,
}

/// A plane's own path from a cell's side to the edge it shares with a
/// neighbour (a join): its nodes, layer and `K` (the half-cell's `l / w`).
#[derive(Clone, Debug)]
pub struct Lateral {
    pub nodes: [u32; 2],
    pub layer: usize,
    pub k: f64,
}

/// A shunt branch across a cavity in one cell: nodes, layers, area (m²)
/// and free edge (m).
#[derive(Clone, Debug)]
pub struct Shunt {
    pub nodes: [u32; 2],
    pub layers: [usize; 2],
    pub area: f64,
    pub edge: f64,
    /// The section's own top node behind its adapter, in place of
    /// `nodes[0]` in the circuit ([`crate::network`]).
    pub p5: Option<u32>,
}

/// The structure: node of each (leaf, layer), per leaf the cavities it
/// emits, and the branches.
pub struct Structure {
    pub node: HashMap<(usize, usize), u32>,
    pub nodes: usize,
    /// Per leaf, every cavity of its own overlap (the section network's
    /// port paths, `crate::pathgraph`; empty outside it).
    pub own: Vec<Vec<Cavity>>,
    pub shunts: Vec<Shunt>,
    /// Fixed admittances (S) on node combinations: the pad ports' group
    /// connections ([`crate::padport`]).
    pub fixed: Vec<(Vec<(u32, f64)>, f64)>,
    /// The same group connections as two step chains each (the contact's
    /// toward the references, then the other's), for the prepared
    /// circuit, whose passes keep steps.
    pub tie_steps: Vec<TieSteps>,
    /// The section network ([`crate::network`]).
    pub sn: crate::network::SectionNet,
}

/// A group connection's two step chains (node pairs) and conductance.
pub type TieSteps = ([Vec<[u32; 2]>; 2], f64);

impl Structure {
    /// The centre nodes of the step across `pair` at `leaf`: the pair's
    /// emitter's in the section network.
    #[must_use]
    pub fn step(&self, leaf: usize, pair: [usize; 2]) -> Option<[u32; 2]> {
        let p = (pair[0].min(pair[1]), pair[0].max(pair[1]));
        let [u, d] = crate::network::step(&self.sn, leaf, p)?;
        Some(if pair[0] <= pair[1] { [u, d] } else { [d, u] })
    }
}

/// Cell `c`'s half-cell toward `side`: its length and transverse side (m).
pub(crate) fn half_box(c: &Cell, side: usize) -> (f64, f64) {
    let (h, axis) = c.half(side);
    let (w, hgt) = ((h.max_x - h.min_x) * 1e-9, (h.max_y - h.min_y) * 1e-9);
    if axis == crate::bem::Axis::X {
        (w, hgt)
    } else {
        (hgt, w)
    }
}

/// Cell `c`'s half of a series branch toward `side` for cavity `cav` (its
/// share `f` left at 1), or `None` where it carries nothing.
pub fn half_of(c: &Cell, side: usize, cav: &Cavity) -> Option<Half> {
    let (l, t) = half_box(c, side);
    let g = |layer: usize| c.g.get(layer).map_or(0.0, |g| g[side]);
    let a_eff = cav.half[side]
        .min(g(cav.upper) * l * l)
        .min(g(cav.lower) * l * l);
    if a_eff < l * ZERO_AREA {
        return None;
    }
    Some(Half {
        l,
        w: (a_eff / l).max(MIN_WIDTH * t),
        p: cav.par[side],
        f: 1.0,
    })
}

/// `l / w` of layer `layer`'s own path through cell `c`'s half-cell toward
/// `side` (`w = max(g l, MIN_WIDTH t)`), or `None` where it has none.
///
/// The join runs over the form's own length `L` (its extent along the
/// normal) with width `max(P / L, 0.1 H)`, `P = G L²` (a half-cell that
/// does not conduct across defaults to `G = A / L²` over that same `L`).
pub(crate) fn plane_factor(c: &Cell, side: usize, layer: usize) -> Option<f64> {
    let (l, t) = half_box(c, side);
    let g = c.g.get(layer).map_or(0.0, |g| g[side]);
    let m = c.len.get(layer).map_or(0.0, |x| x[side]) * 1e-9;
    let m = if m > 0.0 && m < l { m } else { l };
    let p = g * m * m;
    (g > 0.0).then(|| m / (p / m).max(MIN_WIDTH * t))
}

/// Neighbour pairs across `+x` and `+y` sides: `(a, side of a, b, length
/// they share, nm)`.
pub(crate) fn neighbours(cells: &Cells) -> Vec<(usize, usize, usize, f64)> {
    let (boxes, edges, unit) = fine_boxes(cells);
    let mut out = Vec::new();
    for (a, b) in boxes.iter().enumerate() {
        for side in [0usize, 1] {
            for (n, s) in across(&edges, b, side) {
                let u = if side == 0 { unit[1] } else { unit[0] };
                out.push((a, side, n, s as f64 * u));
            }
        }
    }
    out
}

/// Per side axis (`0`: boxes by their low x, `1`: by their low y), each
/// low edge's boxes as `(low, high, leaf)` along the edge, ascending.
type Edges = [HashMap<i64, Vec<(i64, i64, usize)>>; 2];

/// Each leaf's box in units of the finest cell, the boxes by their low
/// edges, and the finest cell's sides (nm).
fn fine_boxes(cells: &Cells) -> (Vec<[i64; 4]>, Edges, [f64; 2]) {
    let leaves = &cells.leaves;
    let finest = leaves.iter().map(|c| c.level).max().unwrap_or(1);
    let unit = |c: &Cell, horizontal: bool| {
        let d = if horizontal {
            c.rect.max_x - c.rect.min_x
        } else {
            c.rect.max_y - c.rect.min_y
        };
        d / f64::from(1u32 << (finest - c.level))
    };
    let low = |f: &dyn Fn(&Cell) -> f64| leaves.iter().map(f).fold(f64::INFINITY, f64::min);
    let (ux, uy) = (low(&|c| unit(c, true)), low(&|c| unit(c, false)));
    let (ox, oy) = (low(&|c| c.rect.min_x), low(&|c| c.rect.min_y));
    let at = |v: f64, o: f64, u: f64| ((v - o) / u).round() as i64;
    let boxes: Vec<[i64; 4]> = leaves
        .iter()
        .map(|c| {
            [
                at(c.rect.min_x, ox, ux),
                at(c.rect.min_y, oy, uy),
                at(c.rect.max_x, ox, ux),
                at(c.rect.max_y, oy, uy),
            ]
        })
        .collect();
    let mut edges: Edges = [HashMap::new(), HashMap::new()];
    for (k, b) in boxes.iter().enumerate() {
        edges[0].entry(b[0]).or_default().push((b[1], b[3], k));
        edges[1].entry(b[1]).or_default().push((b[0], b[2], k));
    }
    for e in &mut edges {
        for v in e.values_mut() {
            v.sort_unstable();
        }
    }
    (boxes, edges, [ux, uy])
}

/// The leaves across box `b`'s `+x` (`side` 0) or `+y` side, with the
/// length they share, ascending.
fn across(edges: &Edges, b: &[i64; 4], side: usize) -> Vec<(usize, i64)> {
    let (lo, hi, fixed) = if side == 0 {
        (b[1], b[3], b[2])
    } else {
        (b[0], b[2], b[3])
    };
    let Some(row) = edges[side].get(&fixed) else {
        return Vec::new();
    };
    // leaves tile the plane, so boxes on one edge line do not overlap: the
    // first that can reach `lo` is the last starting at or before it
    let first = row.partition_point(|e| e.0 <= lo).saturating_sub(1);
    let mut ns: Vec<(usize, i64)> = row[first..]
        .iter()
        .take_while(|e| e.0 < hi)
        .filter_map(|e| {
            let s = e.1.min(hi) - e.0.max(lo);
            (s > 0).then_some((e.2, s))
        })
        .collect();
    ns.sort_unstable();
    ns
}

/// A cavity's layers.
pub(crate) type Pair = (usize, usize);

/// Where each cavity is emitted: the cells that emit cavities (the leaves,
/// then the coarse cells), the cavities each emits, and per leaf its
/// coarse ancestors.
pub(crate) struct Emitters<'a> {
    pub(crate) cells: Vec<&'a Cell>,
    pub(crate) cavities: Vec<Vec<Cavity>>,
    pub(crate) chain: Vec<Vec<usize>>,
    /// Per leaf, every cavity of its own overlap, emitted there or not.
    pub(crate) own: Vec<Vec<Cavity>>,
}

/// The level at which cavity `(i, j)` (slices) is emitted, seen from a
/// cell under the coarse cells `chain`: the finer of slice `i`'s
/// coarsening level below and slice `j`'s above, a direction not coarsened
/// counting as `fine` (the leaf's level; for a coarse cell no level at
/// all, since a split cell emits only what is coarsened both ways).
fn emission(cells: &Cells, chain: &[usize], fine: u8, (i, j): (usize, usize)) -> u8 {
    let lvl = |slice: usize, below: bool| {
        chain
            .iter()
            .map(|&c| &cells.coarse[c])
            .filter(|c| (if below { c.below } else { c.above }) >> slice & 1 == 1)
            .map(|c| c.cell.level)
            .fold(fine, u8::min)
    };
    lvl(i, true).max(lvl(j, false))
}

/// The coarse cells holding each leaf, and each coarse cell's own chain
/// (itself and the coarse cells holding it), in O(C * depth) via laminar stack.
fn chains(cells: &Cells) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut leaf = vec![Vec::new(); cells.leaves.len()];
    let mut own: Vec<Vec<usize>> = Vec::with_capacity(cells.coarse.len());
    let mut stack: Vec<usize> = Vec::new();
    for (c, x) in cells.coarse.iter().enumerate() {
        for l in &mut leaf[x.leaves[0]..x.leaves[1]] {
            l.push(c);
        }
        while let Some(&top) = stack.last() {
            if cells.coarse[top].leaves[1] <= x.leaves[0] {
                stack.pop();
            } else {
                break;
            }
        }
        stack.push(c);
        own.push(stack.clone());
    }
    (leaf, own)
}

/// Builds a `Cavity` from a whole-cell record and optional half-cell maps.
fn cavity_from(
    key: (usize, usize),
    rec: &crate::cavity::Record,
    halves: Option<&[std::collections::BTreeMap<(usize, usize), crate::cavity::Record>; 4]>,
) -> Cavity {
    let (mut half, mut par) = ([0.0; 4], [0.0; 4]);
    if let Some(hs) = halves {
        for (s, map) in hs.iter().enumerate() {
            if let Some(h) = map.get(&key) {
                half[s] = h.area * NM2;
                par[s] = if s % 2 == 0 { h.ex } else { h.ey } * 1e-9;
            }
        }
    }
    Cavity {
        upper: key.0,
        lower: key.1,
        area: rec.area * NM2,
        half,
        edge: rec.p * 1e-9,
        par,
        r2: rec
            .bbox
            .map_or(0.0, |r| 0.5e-9 * (r.max_x - r.min_x).min(r.max_y - r.min_y)),
    }
}

/// Computes per-upper-layer max emitted slice and whether any cavity is emitted.
fn emitted_bounds(
    cells: &Cells,
    c: &Cell,
    ch: &[usize],
    fine: u8,
    keys: &[(usize, usize)],
    rank: &[usize],
) -> (Vec<usize>, bool) {
    let mut max_slice = vec![0usize; c.copper.len()];
    let mut any_emitted = false;
    for &(u, d) in keys {
        if emission(cells, ch, fine, (rank[u], rank[d])) == c.level {
            any_emitted = true;
            max_slice[u] = max_slice[u].max(rank[d]);
        }
    }
    (max_slice, any_emitted)
}

/// Computes `(emitted, own)` cavities for one cell `c`, running the four
/// half-cell cavity walks only when at least one cavity is emitted here.
fn cell_cavities(
    cells: &Cells,
    c: &Cell,
    ch: &[usize],
    (fine, keep_own): (u8, bool),
    rank: &[usize],
) -> Result<(Vec<Cavity>, Vec<Cavity>), PolyError> {
    let mut whole = crate::cavity::whole(c, rank, cells.min_area)?;
    if let Some(p) = &c.parent_keys {
        whole.retain(|k, _| p.contains(k));
    }
    if whole.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut keys: Vec<(usize, usize)> = whole.keys().copied().collect();
    keys.sort_by_key(|&(i, j)| (rank[i], i, rank[j], j));
    let (max_slice, any_emitted) = emitted_bounds(cells, c, ch, fine, &keys, rank);
    let halves = any_emitted
        .then(|| {
            Ok::<_, PolyError>([
                crate::cavity::half_for(c, 0, rank, cells.min_area, &max_slice)?,
                crate::cavity::half_for(c, 1, rank, cells.min_area, &max_slice)?,
                crate::cavity::half_for(c, 2, rank, cells.min_area, &max_slice)?,
                crate::cavity::half_for(c, 3, rank, cells.min_area, &max_slice)?,
            ])
        })
        .transpose()?;
    let mut emitted = Vec::new();
    let mut every = if keep_own {
        Vec::with_capacity(keys.len())
    } else {
        Vec::new()
    };
    for key in keys {
        let is_emitted = emission(cells, ch, fine, (rank[key.0], rank[key.1])) == c.level;
        if !is_emitted && !keep_own {
            continue;
        }
        let cav = cavity_from(
            key,
            &whole[&key],
            is_emitted.then_some(()).and(halves.as_ref()),
        );
        if is_emitted {
            if keep_own {
                every.push(cav.clone());
            }
            emitted.push(cav);
        } else {
            every.push(cav);
        }
    }
    Ok((emitted, every))
}

/// Every cell's cavities, each kept by the one cell that emits it:
/// filters `emission == c.level` on `whole` first so non-emitted cavities
/// skip all 4 half-cell cavity walks.
fn emitters<'a>(
    cells: &'a Cells,
    rank: &[usize],
    threads: usize,
) -> Result<Emitters<'a>, PolyError> {
    let (chain, own) = chains(cells);
    let n = cells.leaves.len();
    let all: Vec<&Cell> = cells
        .leaves
        .iter()
        .chain(cells.coarse.iter().map(|c| &c.cell))
        .collect();
    let idx: Vec<usize> = (0..all.len()).collect();
    let cavities = crate::pool::par_map_items(&idx, threads, &|&e| {
        let (ch, fine) = if e < n {
            (&chain[e], all[e].level)
        } else {
            (&own[e - n], u8::MAX)
        };
        cell_cavities(cells, all[e], ch, (fine, e < n), rank)
    })
    .into_iter()
    .collect::<Result<Vec<_>, PolyError>>()?;
    let (cavities, mut own): (Vec<_>, Vec<_>) = cavities.into_iter().unzip();
    own.truncate(n);
    Ok(Emitters {
        cells: all,
        cavities,
        chain,
        own,
    })
}

/// Whether leaf `k` touches the box of coarse cell `c`.
/// The structure of `cells` over `layers`, in the order the layers are
/// given (top first); layers of one slice are side by side.
///
/// # Errors
/// A polygon boolean fails.
pub fn build(
    cells: &Cells,
    layers: &[Layer],
    barrels: &[crate::adapter::Barrel],
    threads: usize,
) -> Result<Structure, PolyError> {
    let mut slices: Vec<&str> = Vec::new();
    for l in layers {
        if !slices.contains(&l.slice.as_str()) {
            slices.push(&l.slice);
        }
    }
    let rank: Vec<usize> = layers
        .iter()
        .map(|l| slices.iter().position(|s| *s == l.slice).unwrap_or(0))
        .collect();
    let em = emitters(cells, &rank, threads)?;
    let built = crate::network::build(&crate::network::Input {
        cells,
        em: &em,
        rank: &rank,
        layers,
        barrels,
    })?;
    Ok(Structure {
        node: built.node,
        nodes: built.nodes,
        own: em.own,
        shunts: built.shunts,
        fixed: Vec::new(),
        tie_steps: Vec::new(),
        sn: built.net,
    })
}

#[cfg(test)]
mod tests;
