//! Places a return via could be added near the loop: beside the return pads
//! of its switches and capacitors, on return copper on both layers it
//! joins, clear of everything else.

use super::NM;
use super::board::{self, Board, Frame, Pad};
use board_model::model::{Barrel, BoardModel, ContactKind};
use board_model::poly::{self, Pt, Rect, Region};
use peec_loop::hotloop::HotLoop;
use peec_loop::region::Site;
use peec_loop::stage::Devices;
use prism_geometry::Geometry;
use std::collections::BTreeSet;

/// A place for a via.
pub struct ViaSite {
    pub site: Site,
    /// It passes a pour of the hot net, which would be cut back around it;
    /// the solve leaves that pour whole.
    pub cuts_hot: bool,
}

/// Most places offered to the solve.
const MOST: usize = 16;
/// Vias are looked for this far around the switches and the nearest
/// capacitor (nm).
const SEARCH_NM: f64 = 2.5e6;
/// Copper left around the hole wall (nm).
const ANNULUS_NM: f64 = 0.1e6;
/// Finished radius where the board has no return via to copy (nm).
const RADIUS_NM: f64 = 0.1e6;
/// Clearance where the net classes give none, and the least web between
/// holes (nm).
const CLEARANCE_NM: f64 = 0.15e6;
const WEB_NM: f64 = 0.25e6;

fn around(at: Pt, half: f64) -> Rect {
    Rect {
        min_x: at[0] - half,
        min_y: at[1] - half,
        max_x: at[0] + half,
        max_y: at[1] + half,
    }
}

fn centre(b: &Barrel) -> Option<Pt> {
    let r = b.wall.as_ref()?.bounds;
    Some([(r.min_x + r.max_x) / 2.0, (r.min_y + r.max_y) / 2.0])
}

/// The most common finished radius of the return vias near `area` (nm).
fn radius(model: &BoardModel, ret: &str, area: &Rect) -> f64 {
    let near = |b: &&Barrel| {
        b.net_key == ret && centre(b).is_some_and(|c| around(c, 0.0).intersects(area))
    };
    let mut radii: Vec<f64> = model
        .barrels
        .iter()
        .filter(near)
        .map(|b| b.radius_m)
        .collect();
    radii.sort_by(f64::total_cmp);
    radii.get(radii.len() / 2).map_or(RADIUS_NM, |r| r * NM)
}

/// The rules a place is checked against.
struct Check<'a> {
    own: &'a BoardModel,
    /// Copper of the other nets near the loop.
    others: BoardModel,
    ret: &'a str,
    hot: &'a str,
    radius_nm: f64,
    clearance_nm: f64,
}

fn touches(region: &Region, r: &Rect) -> bool {
    poly::clipped_area(region, r) > 0.0
}

impl Check<'_> {
    fn land(&self) -> f64 {
        self.radius_nm + ANNULUS_NM
    }

    /// Whether return copper of `slice` holds the whole land at `at`.
    fn holds(&self, slice: &str, at: Pt) -> bool {
        let land = around(at, self.land());
        let on = |p: &&board_model::model::Plane| p.slice_key == slice && p.net_key == self.ret;
        let planes = self.own.planes.iter().filter(on);
        let area: f64 = planes.map(|p| poly::clipped_area(&p.copper, &land)).sum();
        area > 0.98 * land.area()
    }

    /// The slice nearest to `from` in depth whose return copper holds `at`.
    fn next(&self, from: &str, at: Pt) -> Option<String> {
        let depth = self.own.conductor(from)?.mid_depth_m;
        let mut each: Vec<_> = self
            .own
            .conductors
            .iter()
            .filter(|c| c.key != from)
            .collect();
        let far = |d: f64| (d - depth).abs();
        each.sort_by(|a, b| far(a.mid_depth_m).total_cmp(&far(b.mid_depth_m)));
        let found = each.into_iter().find(|c| self.holds(&c.key, at))?;
        Some(found.key.clone())
    }

    /// Whether a drill at `at` is clear of holes, pads and other nets'
    /// copper on every layer. Other nets' pours give way.
    fn clear(&self, at: Pt) -> bool {
        let barrels = self.own.barrels.iter().chain(&self.others.barrels);
        let holes = barrels.filter_map(|b| Some((centre(b)?, b.radius_m * NM)));
        let mut close =
            holes.filter(|(c, r)| (c[0] - at[0]).hypot(c[1] - at[1]) < r + self.radius_nm + WEB_NM);
        if close.next().is_some() {
            return false;
        }
        let keep = around(at, self.land() + self.clearance_nm);
        let mut foreign = self
            .own
            .planes
            .iter()
            .filter(|p| p.net_key != self.ret)
            .chain(&self.others.planes)
            .flat_map(|p| &p.operations)
            .filter(|o| !o.zone_fill && o.bounds.intersects(&keep));
        if foreign.any(|o| touches(&o.region, &keep)) {
            return false;
        }
        let land = around(at, self.land());
        let returns = self.own.planes.iter().filter(|p| p.net_key == self.ret);
        let mut pads = returns
            .flat_map(|p| &p.contacts)
            .filter(|c| matches!(c.kind, ContactKind::Pad(_)));
        !pads.any(|c| c.bounds.intersects(&land) && touches(&c.region, &land))
    }

    fn cuts_hot(&self, at: Pt) -> bool {
        let keep = around(at, self.land() + self.clearance_nm);
        let hot = self.own.planes.iter().filter(|p| p.net_key == self.hot);
        hot.filter(|p| p.bounds.intersects(&keep))
            .any(|p| touches(&p.copper, &keep))
    }
}

/// Places in a ring `off` outside `pad`, `pitch` apart.
fn ring(pad: &Rect, off: f64, pitch: f64) -> Vec<Pt> {
    let along = |lo: f64, hi: f64| {
        let steps = ((hi - lo) / pitch).floor().max(1.0);
        let n = steps.min(40.0) as u32;
        (0..=n).map(move |i| lo + (hi - lo) * f64::from(i) / f64::from(n))
    };
    let r = pad.grown(off);
    let mut out = Vec::new();
    for x in along(r.min_x, r.max_x) {
        out.extend([[x, r.min_y], [x, r.max_y]]);
    }
    for y in along(r.min_y, r.max_y) {
        out.extend([[r.min_x, y], [r.max_x, y]]);
    }
    let middle = [(r.min_x + r.max_x) / 2.0, (r.min_y + r.max_y) / 2.0];
    out.extend([[middle[0], r.min_y], [middle[0], r.max_y]]);
    out.extend([[r.min_x, middle[1]], [r.max_x, middle[1]]]);
    out
}

/// The nets with copper near `area`, but not `own`.
fn neighbours(geometry: &Geometry<'_>, area: &Rect, own: &BoardModel) -> BTreeSet<String> {
    let near = |c: &&prism_geometry::model::ChunkEntry| {
        let b = prism_geometry::units::bounds_m(&c.bounds);
        let r = Rect {
            min_x: b.min_x_m * NM,
            min_y: b.min_y_m * NM,
            max_x: b.max_x_m * NM,
            max_y: b.max_y_m * NM,
        };
        r.intersects(area)
    };
    let known: BTreeSet<&str> = own.planes.iter().map(|p| p.net_key.as_str()).collect();
    let nets = geometry.chunks().iter().filter(near);
    nets.flat_map(|c| &c.net_keys)
        .filter(|n| !n.is_empty() && !known.contains(n.as_str()))
        .cloned()
        .collect()
}

/// The places the board leaves free for a return via near the loop.
pub fn sites(
    geometry: &Geometry<'_>,
    board: &Board,
    hot: &HotLoop,
    (devices, frame): (&Devices, &Frame),
) -> Vec<ViaSite> {
    let near = around_loop(frame);
    // without the neighbours' copper no place can be called clear
    let Ok(others) = board::lowered(geometry, &neighbours(geometry, &near, &board.model)) else {
        return Vec::new();
    };
    let classes = geometry.net_classes().iter();
    let widest = classes
        .filter_map(|c| c.clearance_nm.as_ref())
        .map(|c| prism_geometry::units::nm_to_m(c.clone()) * NM)
        .reduce(f64::max);
    let clearance_nm = widest.unwrap_or(CLEARANCE_NM);
    free_places(board, hot, (devices, frame), (others, clearance_nm))
}

/// Where vias are looked for.
fn around_loop(frame: &Frame) -> Rect {
    frame.core.grown(SEARCH_NM)
}

/// Up to [`MOST`] places, taken in turn from each return pad, the switches'
/// and the nearest capacitors' first. `others` is the copper of the nets
/// `board` does not hold.
pub fn free_places(
    board: &Board,
    hot: &HotLoop,
    (devices, frame): (&Devices, &Frame),
    (others, clearance_nm): (BoardModel, f64),
) -> Vec<ViaSite> {
    let near = around_loop(frame);
    let check = Check {
        own: &board.model,
        others,
        ret: &hot.return_net,
        hot: &hot.hot_net,
        radius_nm: radius(&board.model, &hot.return_net, &frame.area),
        clearance_nm,
    };
    let pitch = 2.0 * check.land() + ANNULUS_NM;
    let pads: Vec<&Pad> = devices
        .high
        .iter()
        .chain(&devices.low)
        .chain(&devices.capacitors)
        .flat_map(|d| &d.lower)
        .flat_map(|p| board.pad(p))
        .filter(|p| near.intersects(&p.area))
        .collect();
    let mut rings: Vec<(&Pad, std::vec::IntoIter<Pt>)> = pads
        .into_iter()
        .map(|p| {
            (
                p,
                ring(&p.area, check.land() + ANNULUS_NM / 2.0, pitch).into_iter(),
            )
        })
        .collect();
    let mut out: Vec<ViaSite> = Vec::new();
    while out.len() < MOST && !rings.is_empty() {
        rings.retain_mut(|(pad, places)| {
            let spaced = |at: &Pt| {
                let gap = |s: &ViaSite| (s.site.at[0] - at[0]).hypot(s.site.at[1] - at[1]);
                out.iter().all(|s| gap(s) >= pitch)
            };
            let found = places.find_map(|at| {
                if !spaced(&at) || !check.holds(&pad.slice, at) || !check.clear(at) {
                    return None;
                }
                Some((at, check.next(&pad.slice, at)?))
            });
            let Some((at, below)) = found else {
                return false;
            };
            out.push(ViaSite {
                site: Site {
                    at,
                    net: hot.return_net.clone(),
                    slices: [pad.slice.clone(), below],
                    radius_m: check.radius_nm / NM,
                    plating_m: None,
                },
                cuts_hot: check.cuts_hot(at),
            });
            true
        });
    }
    out.truncate(MOST);
    out
}
