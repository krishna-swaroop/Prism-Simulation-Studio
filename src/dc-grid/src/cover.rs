//! A contact (pad land or via wall) cut on the background grid, and the
//! share of each fragment it covers: the contact side of the mesh's pad and
//! via association.

use crate::cutcell::{self, Block, Fragment, NM_PER_M};
use crate::grid::{self, Descriptor};
use crate::mesh::{BaseIndex, rect_m};
use board_model::model::Contact;
use board_model::poly::{self, PolyError, Rect, Region};
use std::collections::HashMap;

/// Area a fragment shares with a region, square nanometres. A full cell is
/// a rectangle, whose overlap is the region clipped ring by ring (exact for
/// area); only a cut fragment needs the general intersection.
fn overlap_nm2(fragment: &Fragment, grid: &Descriptor, region: &Region) -> f64 {
    if fragment.outline.is_none() {
        let [lo, hi] = fragment.corners(grid);
        let rect = Rect {
            min_x: lo[0] * NM_PER_M,
            min_y: lo[1] * NM_PER_M,
            max_x: hi[0] * NM_PER_M,
            max_y: hi[1] * NM_PER_M,
        };
        return poly::clipped_area(region, &rect).min(fragment.area_m2 * NM_PER_M * NM_PER_M);
    }
    poly::intersect(&vec![fragment.outline_nm(grid)], region)
        .map(|r| r.iter().map(poly::polygon_area).sum())
        .unwrap_or(0.0)
}

/// A contact's share of one background cell.
enum Piece {
    /// The contact covers the whole cell.
    Full,
    /// The contact clipped to the cell.
    Part(Region),
}

/// Every cell of `block` gets the piece: full, or the region when partial.
fn fill_block(cells: &mut HashMap<(i64, i64), Piece>, block: &Block, part: Option<&Region>) {
    for iy in block.iy0..block.iy0 + block.ny {
        for ix in block.ix0..block.ix0 + block.nx {
            let piece = part.map_or(Piece::Full, |r| Piece::Part(r.clone()));
            cells.insert((ix, iy), piece);
        }
    }
}

/// A contact cut on the background grid: its piece in every cell it covers.
/// Cutting by bisection keeps each boolean small, so a large pad with many
/// vertices costs about its outline, not its bounding box times its outline.
pub(crate) struct Cover {
    cells: HashMap<(i64, i64), Piece>,
    /// Which contact this is, for [`Overlaps`].
    key: u64,
    /// The contact as a convex outline less at most one convex hole (every
    /// pad, and a via's wall ring), counter-clockwise; `None` otherwise.
    convex: Option<(poly::Ring, Option<poly::Ring>)>,
    /// The contact's bounds, nanometres: a fragment whose cell lies outside
    /// them shares no area with it, so its overlap is not computed.
    bounds: Rect,
}

/// `region` as one convex outline with at most one convex hole.
fn convex_parts(region: &Region) -> Option<(poly::Ring, Option<poly::Ring>)> {
    let [polygon] = region.as_slice() else {
        return None;
    };
    match polygon.as_slice() {
        [outer] => Some((poly::convex_ccw(outer)?, None)),
        [outer, hole] => Some((poly::convex_ccw(outer)?, Some(poly::convex_ccw(hole)?))),
        _ => None,
    }
}

/// What associating contacts reads.
pub(crate) struct Sites<'a> {
    pub(crate) fragments: &'a [Fragment],
    pub(crate) grid: &'a Descriptor,
    pub(crate) base: &'a BaseIndex,
}

/// A contact's overlap with a cut fragment: by contact, plane, level, cell
/// and the fragment's centroid (bit for bit, so only an identical fragment
/// of an identical cut matches).
pub(crate) type OverlapKey = (u64, u32, u8, i64, i64, u64, u64);

/// Cut fragments' contact overlaps (nm^2), which a cell refinement leaves
/// alone keeps from one adaptive pass to the next.
#[derive(Debug, Default)]
pub struct Overlaps(pub(crate) HashMap<OverlapKey, f64>);

impl Cover {
    pub(crate) fn new(contact: &Contact, grid: &Descriptor, key: u64) -> Result<Self, PolyError> {
        let [x0, y0, x1, y1] = rect_m(&contact.bounds);
        let window = grid::align(grid, [x0, y0], [x1, y1]);
        let block = Block {
            ix0: window.ix0,
            iy0: window.iy0,
            nx: window.nx,
            ny: window.ny,
        };
        let mut cells = HashMap::new();
        let mut stack = vec![(
            poly::clip_rect(&contact.region, &cutcell::block_rect(grid, &block))?,
            block,
        )];
        while let Some((region, block)) = stack.pop() {
            if region.is_empty() {
                continue;
            }
            let rect = cutcell::block_rect(grid, &block);
            let full = cutcell::is_full(&region, &rect);
            if full || (block.nx == 1 && block.ny == 1) {
                fill_block(&mut cells, &block, (!full).then_some(&region));
                continue;
            }
            for half in cutcell::halves(&block) {
                let clipped = poly::clip_rect(&region, &cutcell::block_rect(grid, &half))?;
                stack.push((clipped, half));
            }
        }
        Ok(Self {
            cells,
            key,
            bounds: contact.bounds,
            convex: convex_parts(&contact.region),
        })
    }

    /// Fragments of `plane_id` the contact overlaps with positive area,
    /// each with the share of its area the contact covers.
    pub(crate) fn touching(
        &self,
        plane_id: u32,
        sites: &Sites<'_>,
        memo: &mut Overlaps,
    ) -> Vec<(u32, f64)> {
        let mut out = Vec::new();
        for (&(ix, iy), piece) in &self.cells {
            let Some(ids) = sites.base.get(&(plane_id, ix, iy)) else {
                continue;
            };
            // Overlap area, not a vertex-and-edge test: a piece clipped to one
            // cell can be a sliver with no vertex strictly inside the cell.
            for &id in ids {
                let share = match piece {
                    Piece::Full => 1.0,
                    Piece::Part(region) => {
                        self.share(&sites.fragments[id as usize], sites.grid, region, memo)
                    }
                };
                if share > 0.0 {
                    out.push((id, share.min(1.0)));
                }
            }
        }
        out.sort_unstable_by_key(|t| t.0);
        out
    }

    /// The share of `f`'s area the contact's piece `region` of its cell
    /// covers.
    fn share(&self, f: &Fragment, grid: &Descriptor, region: &Region, memo: &mut Overlaps) -> f64 {
        if !self.may_overlap(f, grid) {
            return 0.0;
        }
        let area = if f.outline.is_some() {
            let key = (
                self.key,
                f.plane,
                f.level,
                f.cell[0],
                f.cell[1],
                f.centroid_m[0].to_bits(),
                f.centroid_m[1].to_bits(),
            );
            *memo
                .0
                .entry(key)
                .or_insert_with(|| match (&self.convex, &f.outline) {
                    // A cut fragment lies inside its cell, so its overlap with
                    // the contact's piece of that cell is its overlap with the
                    // whole contact.
                    (Some((outer, hole)), Some(outline)) => {
                        poly::area_in_convex(outline, outer)
                            - hole
                                .as_ref()
                                .map_or(0.0, |h| poly::area_in_convex(outline, h))
                    }
                    _ => overlap_nm2(f, grid, region),
                })
        } else {
            overlap_nm2(f, grid, region)
        };
        area / (f.area_m2 * NM_PER_M * NM_PER_M)
    }

    /// Whether `fragment`'s cell meets the contact's bounds (1 nm of slack
    /// for the metre-to-nanometre round trip).
    fn may_overlap(&self, fragment: &Fragment, grid: &Descriptor) -> bool {
        let [lo, hi] = fragment.corners(grid);
        let b = &self.bounds;
        lo[0] * NM_PER_M < b.max_x + 1.0
            && hi[0] * NM_PER_M > b.min_x - 1.0
            && lo[1] * NM_PER_M < b.max_y + 1.0
            && hi[1] * NM_PER_M > b.min_y - 1.0
    }

    /// Fragments at least half covered, or the most covered one.
    pub(crate) fn majority(
        &self,
        plane_id: u32,
        sites: &Sites<'_>,
        memo: &mut Overlaps,
    ) -> Vec<(u32, f64)> {
        let shares = self.touching(plane_id, sites, memo);
        let kept: Vec<(u32, f64)> = shares.iter().copied().filter(|(_, f)| *f >= 0.5).collect();
        if !kept.is_empty() {
            return kept;
        }
        shares
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
            .map(|t| vec![*t])
            .unwrap_or_default()
    }
}
