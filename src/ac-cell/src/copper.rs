//! Each conductor's copper as polygons (board-frame nanometres), and its
//! component pads, from the board's constructive conductors.

use crate::board::curve::Curve;
use crate::board::curve::tess_loop;
use crate::board::shape::{Conductor, Role, Shape, Solid};
use board_model::poly::{self, PolyError, Region};

/// One conductor: its slice and net, its copper, its pads.
pub struct Layer {
    pub slice: String,
    pub net: String,
    pub copper: Region,
    pub pads: Vec<Pad>,
}

/// A component pad: its centre and radius (`pad_radius`), nanometres.
#[derive(Clone, Copy, Debug)]
pub struct Pad {
    pub centre: [f64; 2],
    pub r: f64,
}

/// Centre of `shape`'s bounding box in whole nanometres (zero tessellation).
fn pad_centre(shape: &Shape) -> [f64; 2] {
    let b = shape.bbox;
    [
        ((b[0][0] + b[1][0]) * 0.5e9).round(),
        ((b[0][1] + b[1][1]) * 0.5e9).round(),
    ]
}

/// Integer nanometre key for exact centre matching.
#[inline]
fn centre_key(c: [f64; 2]) -> [i64; 2] {
    [c[0].round() as i64, c[1].round() as i64]
}

/// `shape` as a [`Pad`], its centre to the nanometre: a centre on a cell
/// line is owned by one side, not by rounding noise.
fn pad_of(shape: &Shape) -> Pad {
    Pad {
        centre: pad_centre(shape),
        r: pad_radius(shape),
    }
}

/// A pad record's shape class for the drill clamp: round, rectangle
/// (sides `[w, h]` nm), or polygon (every other shape).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PadForm {
    Round,
    Rect([f64; 2]),
    Polygon,
}

/// `shape`'s [`PadForm`]: one circle is round; one loop of four
/// axis-parallel lines is a rectangle; anything else a polygon (arcs other
/// than one centred circle, more vertices, holes).
fn form_of(shape: &Shape) -> PadForm {
    if is_circle(shape) {
        return PadForm::Round;
    }
    let axis = |c: &Curve| match *c {
        Curve::Line { a, b } => (a[0] - b[0]).abs() <= 1e-12 || (a[1] - b[1]).abs() <= 1e-12,
        Curve::Arc { .. } => false,
    };
    match shape.loops.as_slice() {
        [ring] if ring.len() == 4 && ring.iter().all(axis) => {
            let b = shape.bbox;
            PadForm::Rect([(b[1][0] - b[0][0]) * 1e9, (b[1][1] - b[0][1]) * 1e9])
        }
        _ => PadForm::Polygon,
    }
}

/// `pad` clamped to a finished drill of `d` nm: a round pad's
/// diameter and a rectangle's each side raised to `d` where smaller
/// (strict compare, only raises); a polygon pad unchanged. The radius
/// follows the clamped size (round `w/2`, rectangle the equal-area
/// `√(wh/π)`).
fn clamped(pad: Pad, form: PadForm, d: f64) -> Pad {
    match form {
        PadForm::Round if d > 2.0 * pad.r => Pad { r: 0.5 * d, ..pad },
        PadForm::Rect([w, h]) if d > w || d > h => {
            let (w, h) = (w.max(d), h.max(d));
            Pad {
                r: (w * h / std::f64::consts::PI).sqrt(),
                ..pad
            }
        }
        _ => pad,
    }
}

/// A drill and a pad record are one padstack slot within this (nm): a pad
/// record's centre is its box centre, which lies a few nanometres from the
/// drill centre (up to a few nm at through-hole pins).
const DRILL_AT_NM: f64 = 10.0;

fn drill_cell(c: [f64; 2]) -> [i64; 2] {
    [(c[0] / 20.0).floor() as i64, (c[1] / 20.0).floor() as i64]
}

fn nearest_pad_idx(
    pads: &[(Pad, PadForm)],
    grid: &std::collections::HashMap<[i64; 2], Vec<usize>>,
    centre: [f64; 2],
) -> Option<usize> {
    let [gx, gy] = drill_cell(centre);
    let mut best: Option<(usize, f64)> = None;
    for dx in -1..=1 {
        for dy in -1..=1 {
            for &idx in grid.get(&[gx + dx, gy + dy]).into_iter().flatten() {
                let p = &pads[idx].0;
                let dist = (p.centre[0] - centre[0]).hypot(p.centre[1] - centre[1]);
                if dist <= DRILL_AT_NM
                    && best.is_none_or(|(bi, bd)| {
                        dist.total_cmp(&bd).then_with(|| idx.cmp(&bi)).is_lt()
                    })
                {
                    best = Some((idx, dist));
                }
            }
        }
    }
    best.map(|(idx, _)| idx)
}

/// The per-slot drill clamp on one layer's pad records: the pad record of
/// each drilled padstack slot (`drills`, this layer's) is clamped to the
/// finished drill ([`clamped`]); a slot with no record of its own gets a
/// default pad, a round of the finished drill, so a through-hole leg's pad
/// radius is its barrel's on every layer. Only the records change, not the
/// copper.
fn clamp_to_drills(pads: &mut Vec<(Pad, PadForm)>, drills: &[&crate::board::pins::Drill]) {
    if drills.is_empty() {
        return;
    }
    let mut grid: std::collections::HashMap<[i64; 2], Vec<usize>> =
        std::collections::HashMap::with_capacity(pads.len());
    for (idx, (p, _)) in pads.iter().enumerate() {
        grid.entry(drill_cell(p.centre)).or_default().push(idx);
    }
    for d in drills {
        if let Some(idx) = nearest_pad_idx(pads, &grid, d.centre) {
            pads[idx].0 = clamped(pads[idx].0, pads[idx].1, d.finished_nm);
        } else {
            let pad = Pad {
                centre: [d.centre[0].round(), d.centre[1].round()],
                r: 0.5 * d.finished_nm,
            };
            let idx = pads.len();
            pads.push((pad, PadForm::Round));
            grid.entry(drill_cell(pad.centre)).or_default().push(idx);
        }
    }
}

/// A pad's radius (nm): that of the circle of its area.
fn pad_radius(shape: &Shape) -> f64 {
    let area = |l: &Vec<Curve>| board_model::poly::ring_area(&ring(l)).abs();
    let mut loops = shape.loops.iter().map(area);
    let outer = loops.next().unwrap_or(0.0);
    ((outer - loops.sum::<f64>()) / std::f64::consts::PI).sqrt()
}

/// Whether `shape` is one circle (a round pad).
fn is_circle(shape: &Shape) -> bool {
    matches!(shape.loops.as_slice(), [ring] if matches!(ring.first(), Some(Curve::Arc { r, .. })
        if ring.iter().all(|c| matches!(*c, Curve::Arc { r: q, .. } if (q - r).abs() <= 1e-12))))
}

/// Sagitta (nm) of our copper's arc chords: finer than the booleans'
/// whole-nanometre grid, so arcs stay arcs through them.
const ARC_SAG_NM: f64 = 0.5;

/// Most points [`ring`] puts on one arc.
pub const RING_MAX_POINTS: usize = 1 << 16;

/// The largest sweep (rad) between [`ring`]'s points on an arc of radius
/// `r` at sagitta `s` (nm).
#[must_use]
pub fn ring_step(r: f64, s: f64) -> f64 {
    if r > s {
        2.0 * (1.0 - s / r).acos()
    } else {
        0.5
    }
}

/// Exact vertex count that [`ring`] produces for `curves` (no trig, no alloc).
fn ring_len(curves: &[Curve]) -> usize {
    let s = ARC_SAG_NM;
    let mut n = 0usize;
    for c in curves {
        match *c {
            Curve::Line { .. } => n += 1,
            Curve::Arc { r, sweep, .. } => {
                let step = ring_step(r * 1e9, s);
                let segs = ((sweep.abs() / step).ceil() as usize).clamp(1, RING_MAX_POINTS);
                n += segs;
            }
        }
    }
    n
}

/// One loop of a copper shape in nanometres: each arc as points every
/// `δ ≤ 2·acos(1 − s/R)` of sweep (`s` `ARC_SAG_NM`) at the radius that
/// keeps the sector's area (`R·√(δ/sin δ)`), its ends exact.
pub fn ring(curves: &[Curve]) -> Vec<[f64; 2]> {
    let s = ARC_SAG_NM;
    let mut out = Vec::with_capacity(ring_len(curves));
    for c in curves {
        match *c {
            Curve::Line { a, .. } => out.push([a[0] * 1e9, a[1] * 1e9]),
            Curve::Arc {
                c: o,
                r,
                t0,
                sweep,
                a,
                ..
            } => {
                out.push([a[0] * 1e9, a[1] * 1e9]);
                let rn = r * 1e9;
                let step = ring_step(rn, s);
                let n = ((sweep.abs() / step).ceil() as usize).clamp(1, RING_MAX_POINTS);
                let d = sweep / n as f64;
                let rho = if d.abs() > 1e-12 {
                    rn * (d.abs() / d.abs().sin()).sqrt()
                } else {
                    rn
                };
                for k in 1..n {
                    let t = t0 + d * k as f64;
                    out.push([o[0] * 1e9 + rho * t.cos(), o[1] * 1e9 + rho * t.sin()]);
                }
            }
        }
    }
    out
}

/// The pads' solid class group (`crate::board::copper`).
const PAD_GROUP: u32 = 0;

/// `shape` scaled by `k` about pad `p`'s centre: a land drawn at its stub
/// slot's radius, its curves kept (the same arcs, smaller).
fn scaled(shape: &Shape, p: Pad, k: f64) -> Shape {
    let o = [p.centre[0] * 1e-9, p.centre[1] * 1e-9];
    let at = |q: [f64; 2]| [o[0] + k * (q[0] - o[0]), o[1] + k * (q[1] - o[1])];
    let loops = shape
        .loops
        .iter()
        .map(|l| {
            l.iter()
                .map(|c| match *c {
                    Curve::Line { a, b } => Curve::Line { a: at(a), b: at(b) },
                    Curve::Arc {
                        c, r, t0, sweep, ..
                    } => Curve::arc(at(c), k * r, t0, sweep),
                })
                .collect()
        })
        .collect();
    Shape::new(loops)
}

/// The solid `s` as its stub slot's pad, where one of `stubs` stands for
/// it: a stub slot's land, or a pin pad the shared land stands for.
fn stub_shape(s: &Solid, stubs: &std::collections::HashMap<[i64; 2], Pad>) -> Option<Shape> {
    if stubs.is_empty() || s.role != Role::Add || !(s.group == LAND_GROUP || s.group == PAD_GROUP) {
        return None;
    }
    let centre = pad_centre(&s.shape);
    let target = stubs.get(&centre_key(centre))?;
    let p = Pad {
        centre,
        r: pad_radius(&s.shape),
    };
    Some(scaled(&s.shape, p, target.r / p.r))
}

/// The copper `s` draws, as polygons (nm).
fn solid_region(
    s: &Solid,
    stubs: &std::collections::HashMap<[i64; 2], Pad>,
) -> Result<Region, PolyError> {
    let slot = stub_shape(s, stubs);
    let rings: Vec<Vec<[f64; 2]>> = slot
        .as_ref()
        .unwrap_or(&s.shape)
        .loops
        .iter()
        .map(|l| ring(l))
        .collect();
    poly::even_odd(&rings)
}

fn role_region(
    c: &Conductor,
    g: u32,
    role: Role,
    stub_map: &std::collections::HashMap<[i64; 2], Pad>,
) -> Result<Region, PolyError> {
    let mut out: Region = Vec::new();
    for s in c.solids.iter().filter(|s| s.group == g && s.role == role) {
        out.extend(solid_region(s, stub_map)?);
    }
    if out.is_empty() {
        Ok(out)
    } else {
        poly::union(&out)
    }
}

/// `c`'s copper: per class group its adds less its cuts, the
/// union of the groups, less every cutout (as `Conductor::contains`).
/// `stubs`: lands drawn as their stub slot's pad instead ([`stub_lands`]).
///
/// # Errors
/// A polygon boolean fails.
pub fn region_of(c: &Conductor, stubs: &[(Pad, Pad)]) -> Result<Region, PolyError> {
    let mut stub_map: std::collections::HashMap<[i64; 2], Pad> =
        std::collections::HashMap::with_capacity(stubs.len());
    for &(orig, repl) in stubs {
        stub_map.entry(centre_key(orig.centre)).or_insert(repl);
    }
    let groups = c.solids.iter().map(|s| s.group).max().map_or(0, |g| g + 1);
    let mut all: Region = Vec::new();
    let mut non_empty_groups = 0usize;
    for g in 0..groups {
        let adds = role_region(c, g, Role::Add, &stub_map)?;
        if adds.is_empty() {
            continue;
        }
        let cuts = role_region(c, g, Role::Cut, &stub_map)?;
        let part = if cuts.is_empty() {
            adds
        } else {
            poly::difference(&adds, &cuts)?
        };
        if !part.is_empty() {
            non_empty_groups += 1;
            all.extend(part);
        }
    }
    let united = if non_empty_groups <= 1 {
        all
    } else {
        poly::union(&all)?
    };
    let mut cutouts: Region = Vec::new();
    for s in c.solids.iter().filter(|s| s.role == Role::Cutout) {
        let rings: Vec<Vec<[f64; 2]>> = s.shape.loops.iter().map(|l| ring(l)).collect();
        cutouts.extend(poly::even_odd(&rings)?);
    }
    if cutouts.is_empty() {
        Ok(united)
    } else {
        poly::difference(&united, &poly::union(&cutouts)?)
    }
}

/// Bytes a conductor's region booleans hold at most per input vertex
/// (its solids' rings), including intermediate add/cut/cutout copies while
/// `Board` and `RailModel` remain resident during `layout`.
pub const REGION_BYTES_PER_VERTEX: u64 = 320;

/// [`region_of`]'s memory estimate for `c` (bytes), at
/// [`REGION_BYTES_PER_VERTEX`].
fn region_bytes(c: &Conductor) -> u64 {
    let vertices: usize = c
        .solids
        .iter()
        .flat_map(|s| s.shape.loops.iter())
        .map(|l| ring_len(l))
        .sum();
    vertices as u64 * REGION_BYTES_PER_VERTEX
}

/// The via lands' solid class group.
const LAND_GROUP: u32 = 1;

/// `c`'s component pads (its pad class group).
fn component_pads(c: &Conductor) -> impl Iterator<Item = Pad> + '_ {
    c.solids
        .iter()
        .filter(|s| s.group == PAD_GROUP && s.role == Role::Add)
        .map(|s| pad_of(&s.shape))
}

/// `c`'s pad records before merging: the import's pin pads (`own`, else
/// the pad-class solids), then the via lands (each flagged whether it is a
/// component pad).
fn records(c: &Conductor, own: Option<&[(Pad, PadForm)]>) -> Vec<((Pad, PadForm), bool)> {
    let solids = c
        .solids
        .iter()
        .filter(|s| {
            ((own.is_none() && s.group == PAD_GROUP) || s.group == LAND_GROUP)
                && s.role == Role::Add
        })
        .map(|s| ((pad_of(&s.shape), form_of(&s.shape)), s.group == PAD_GROUP));
    own.into_iter()
        .flatten()
        .map(|p| (*p, true))
        .chain(solids)
        .collect()
}

/// Returns `Some(max_finished_nm)` if at least one through drill sits within
/// `DRILL_AT_NM` of `centre`.
fn through_drill_diameter(
    drill_grid: &std::collections::HashMap<[i64; 2], Vec<&crate::board::pins::Drill>>,
    centre: [f64; 2],
) -> Option<f64> {
    let [gx, gy] = drill_cell(centre);
    let (mut has_through, mut max_d) = (false, 0.0f64);
    for dx in -1..=1 {
        for dy in -1..=1 {
            for &d in drill_grid.get(&[gx + dx, gy + dy]).into_iter().flatten() {
                if (centre[0] - d.centre[0]).hypot(centre[1] - d.centre[1]) <= DRILL_AT_NM {
                    has_through |= d.through;
                    max_d = max_d.max(d.finished_nm);
                }
            }
        }
    }
    has_through.then_some(max_d)
}

fn comp_pads_by_centre(
    all: &[((Pad, PadForm), bool)],
) -> std::collections::HashMap<[i64; 2], Vec<(Pad, PadForm)>> {
    let mut map: std::collections::HashMap<[i64; 2], Vec<(Pad, PadForm)>> =
        std::collections::HashMap::new();
    for &(pf, comp) in all {
        if comp {
            map.entry(centre_key(pf.0.centre)).or_default().push(pf);
        }
    }
    map
}

/// The via lands among `all` that are stub slots ([`stub_slot`]) of a
/// through via's merged pin stack, each with its slot pad: the padstack's
/// 1e-5 m pad raised to the finished drill, a round at the merged
/// padstack's (the pin's) centre, not the drill record's few-nm-off one.
/// A pin pad of this layer identical to the land is no entry of its own
/// (the shared land stands for it) and takes the slot too; a land
/// under a pin pad that differs stays (that pin's own entry).
fn stubs_of(
    all: &[((Pad, PadForm), bool)],
    below: &[Pad],
    drills: &[&crate::board::pins::Drill],
) -> Vec<(Pad, Pad)> {
    if below.is_empty() || drills.is_empty() {
        return Vec::new();
    }
    let below_set: std::collections::HashSet<[i64; 2]> =
        below.iter().map(|q| centre_key(q.centre)).collect();
    let comp_by_centre = comp_pads_by_centre(all);
    let mut drill_grid: std::collections::HashMap<[i64; 2], Vec<&crate::board::pins::Drill>> =
        std::collections::HashMap::with_capacity(drills.len());
    for &d in drills {
        drill_grid.entry(drill_cell(d.centre)).or_default().push(d);
    }
    let mut out = Vec::new();
    for &(pf, comp) in all {
        let key = centre_key(pf.0.centre);
        let differs_here = comp_by_centre
            .get(&key)
            .is_some_and(|v| v.iter().any(|&q| !same_pad(q, pf)));
        if comp || !below_set.contains(&key) || differs_here {
            continue;
        }
        if let Some(max_d) = through_drill_diameter(&drill_grid, pf.0.centre) {
            out.push((
                pf.0,
                Pad {
                    centre: pf.0.centre,
                    r: 0.5 * max_d,
                },
            ));
        }
    }
    out
}

/// Whether two pad records are the same pad: same shape class, sizes and
/// centre, to the nanometre our conversions keep.
fn same_pad(a: (Pad, PadForm), b: (Pad, PadForm)) -> bool {
    let near = |x: f64, y: f64| (x - y).abs() < 1.0;
    a.0.centre == b.0.centre
        && near(a.0.r, b.0.r)
        && match (a.1, b.1) {
            (PadForm::Rect(x), PadForm::Rect(y)) => near(x[0], y[0]) && near(x[1], y[1]),
            (x, y) => x == y,
        }
}

/// `c`'s pins on its layer (rank `rank` in the stack), each with whether it
/// differs from the via land at its centre: a pin identical to the land is
/// no padstack entry of its own.
fn pin_entries_from(
    c: &Conductor,
    own: Option<&[(Pad, PadForm)]>,
    recs: &[((Pad, PadForm), bool)],
    rank: usize,
) -> Vec<(usize, Pad, bool)> {
    let here: Vec<Pad> = match own {
        Some(o) => o.iter().map(|p| p.0).collect(),
        None => component_pads(c).collect(),
    };
    let mut pins_at: std::collections::HashMap<[i64; 2], Vec<(Pad, PadForm)>> =
        std::collections::HashMap::new();
    let mut lands_at: std::collections::HashMap<[i64; 2], Vec<(Pad, PadForm)>> =
        std::collections::HashMap::new();
    for &(pf, comp) in recs {
        if comp {
            pins_at.entry(centre_key(pf.0.centre)).or_default().push(pf);
        } else {
            lands_at
                .entry(centre_key(pf.0.centre))
                .or_default()
                .push(pf);
        }
    }
    here.iter()
        .map(|&p| {
            let key = centre_key(p.centre);
            let same = pins_at.get(&key).is_some_and(|ps| {
                lands_at
                    .get(&key)
                    .is_some_and(|ls| ps.iter().any(|&a| ls.iter().any(|&b| same_pad(a, b))))
            });
            (rank, p, !same)
        })
        .collect()
}

/// `c`'s layer pads from precomputed `all` records and `stubs`.
fn pads_from_records(
    all: &[((Pad, PadForm), bool)],
    stubs: &[(Pad, Pad)],
    drills: &[&crate::board::pins::Drill],
) -> Vec<Pad> {
    let mut stub_map: std::collections::HashMap<[i64; 2], Pad> =
        std::collections::HashMap::with_capacity(stubs.len());
    for &(orig, repl) in stubs {
        stub_map.entry(centre_key(orig.centre)).or_insert(repl);
    }
    let mut out: Vec<((Pad, PadForm), bool, bool)> = Vec::with_capacity(all.len());
    let mut pos: std::collections::HashMap<[i64; 2], usize> =
        std::collections::HashMap::with_capacity(all.len());
    for &((p, form), component) in all {
        let ((p, form), component) = match stub_map.get(&centre_key(p.centre)) {
            Some(&repl) => ((repl, PadForm::Round), false),
            None => ((p, form), component),
        };
        let key = centre_key(p.centre);
        if let Some(&idx) = pos.get(&key) {
            let q = &mut out[idx];
            if q.1 == component {
                if p.r < q.0.0.r {
                    q.0.1 = form;
                }
                q.0.0.r = q.0.0.r.min(p.r);
            } else if component {
                *q = ((p, form), true, true);
            } else {
                q.2 = true;
            }
        } else {
            pos.insert(key, out.len());
            out.push(((p, form), component, !component));
        }
    }
    let mut kept: Vec<(Pad, PadForm)> = out.into_iter().map(|q| q.0).collect();
    clamp_to_drills(&mut kept, drills);
    kept.into_iter().map(|q| q.0).collect()
}

/// A pin's pad as one record from every shape that draws it: the centre
/// of their joint box (the pin point) and the radius of
/// the shape (`pad_radius`) or, drawn in several pieces, of their
/// union's area `√(A/π)`.
///
/// # Errors
/// A polygon boolean fails.
pub fn pin_pad(shapes: &[Shape]) -> Result<Option<Pad>, PolyError> {
    match shapes {
        [] => Ok(None),
        [one] => Ok(Some(pad_of(one))),
        _ => {
            let mut lo = [f64::INFINITY; 2];
            let mut hi = [f64::NEG_INFINITY; 2];
            let mut all: Region = Vec::new();
            for s in shapes {
                for k in 0..2 {
                    lo[k] = lo[k].min(s.bbox[0][k]);
                    hi[k] = hi[k].max(s.bbox[1][k]);
                }
                let rings: Vec<Vec<[f64; 2]>> = s.loops.iter().map(|l| tess_loop(l)).collect();
                all.extend(poly::even_odd(&rings)?);
            }
            let area: f64 = poly::union(&all)?
                .iter()
                .map(|p| board_model::poly::polygon_area(p).abs())
                .sum();
            Ok(Some(Pad {
                centre: [
                    ((lo[0] + hi[0]) * 0.5e9).round(),
                    ((lo[1] + hi[1]) * 0.5e9).round(),
                ],
                r: (area / std::f64::consts::PI).sqrt(),
            }))
        }
    }
}

/// A pin's pad's [`PadForm`]: its shape's when drawn by one shape; a pad
/// drawn by several is a polygon.
fn pin_form(shapes: &[Shape]) -> PadForm {
    match shapes {
        [one] => form_of(one),
        _ => PadForm::Polygon,
    }
}

/// Per (slice, net), its pin pads.
type Own = std::collections::HashMap<(String, String), Vec<(Pad, PadForm)>>;

/// Per (slice, net) of `pins`, its pin pads ([`pin_pad`]).
fn own_pads(pins: &[crate::board::pins::PinPad]) -> Result<Own, PolyError> {
    let mut own: Own = Default::default();
    for p in pins {
        if let Some(pad) = pin_pad(&p.shapes)? {
            own.entry((p.slice.clone(), p.net.clone()))
                .or_default()
                .push((pad, pin_form(&p.shapes)));
        }
    }
    Ok(own)
}

/// Per (slice, net), its drilled padstack slots.
type Slots<'a> = std::collections::HashMap<(String, String), Vec<&'a crate::board::pins::Drill>>;

/// Per (slice, net) of `drills`, its drilled padstack slots.
fn drill_slots(drills: &[crate::board::pins::Drill]) -> Slots<'_> {
    let mut slots: Slots<'_> = Default::default();
    for d in drills {
        slots
            .entry((d.slice.clone(), d.net.clone()))
            .or_default()
            .push(d);
    }
    slots
}

/// Every conductor of `layers` (slice, net) and `conductors` as a [`Layer`];
/// `pins`, when given, every pin's pad (the import's records,
/// `crate::board::pins`); empty: each pad-class solid is a pad.
/// `drills`: every drilled padstack slot (`crate::board::pins::drills`),
/// for the drill clamp (`clamp_to_drills`). The conductors' booleans
/// run on up to `threads` threads, as many at once as `budget` (bytes)
/// holds at [`REGION_BYTES_PER_VERTEX`].
///
/// # Errors
/// A polygon boolean fails.
pub fn layers(
    names: &[(String, String)],
    conductors: &[Conductor],
    pins: &[crate::board::pins::PinPad],
    drills: &[crate::board::pins::Drill],
    (threads, budget): (usize, u64),
) -> Result<Vec<Layer>, PolyError> {
    let own = own_pads(pins)?;
    let slots = drill_slots(drills);
    let none: Vec<&crate::board::pins::Drill> = Vec::new();
    let drills_of = |s: &str, n: &str| slots.get(&(s.to_string(), n.to_string())).unwrap_or(&none);
    fn of<'a>(own: &'a Own, any: bool, s: &str, n: &str) -> Option<&'a [(Pad, PadForm)]> {
        any.then(|| {
            own.get(&(s.to_string(), n.to_string()))
                .map_or(&[][..], Vec::as_slice)
        })
    }
    let any = !pins.is_empty();
    let own_of = |s: &str, n: &str| of(&own, any, s, n);
    // per net, its pins with their layer's rank in the stack (`names`
    // is in stack order, top first); build `records` once per layer
    let rank_of = |s: &str| names.iter().position(|x| x.0 == s).unwrap_or(0);
    let all_recs: Vec<Vec<((Pad, PadForm), bool)>> = names
        .iter()
        .zip(conductors)
        .map(|((s, n), c)| records(c, own_of(s, n)))
        .collect();
    let mut ranked: std::collections::HashMap<&str, Vec<(usize, Pad, bool)>> = Default::default();
    for (((s, n), c), recs) in names.iter().zip(conductors).zip(&all_recs) {
        let entries = pin_entries_from(c, own_of(s, n), recs, rank_of(s));
        ranked.entry(n.as_str()).or_default().extend(entries);
    }
    let mut unique_diff: std::collections::HashMap<&str, Vec<(usize, Pad)>> = Default::default();
    for (&n, v) in &ranked {
        let mut counts: std::collections::HashMap<[i64; 2], u32> = Default::default();
        for &(_, p, diff) in v {
            if diff {
                *counts.entry(centre_key(p.centre)).or_default() += 1;
            }
        }
        unique_diff.insert(
            n,
            v.iter()
                .filter(|&&(.., p, diff)| diff && counts.get(&centre_key(p.centre)) == Some(&1))
                .map(|&(r, p, _)| (r, p))
                .collect(),
        );
    }
    let below_of = |s: &str, n: &str| -> Vec<Pad> {
        let r = rank_of(s);
        unique_diff.get(n).map_or_else(Vec::new, |v| {
            v.iter().filter(|q| q.0 > r).map(|q| q.1).collect()
        })
    };
    let stubs: Vec<Vec<(Pad, Pad)>> = names
        .iter()
        .zip(&all_recs)
        .map(|((s, n), recs)| stubs_of(recs, &below_of(s, n), drills_of(s, n)))
        .collect();
    let jobs: Vec<(&Conductor, &[(Pad, Pad)])> = conductors
        .iter()
        .zip(stubs.iter().map(Vec::as_slice))
        .collect();
    // each conductor's copper on its own thread (the booleans of one do
    // not depend on another's), as many at once as the budget holds
    let bytes: Vec<u64> = conductors.iter().map(region_bytes).collect();
    let regions = crate::pool::par_map_within(&jobs, &bytes, (threads, budget), &|&(c, st)| {
        region_of(c, st)
    });
    names
        .iter()
        .zip(all_recs.iter().zip(&stubs))
        .zip(regions)
        .map(|(((slice, net), (recs, st)), copper)| {
            let copper = copper?;
            Ok(Layer {
                slice: slice.clone(),
                net: net.clone(),
                copper,
                pads: pads_from_records(recs, st, drills_of(slice, net)),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(w: f64, h: f64) -> Shape {
        let p = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]];
        let ring = (0..4)
            .map(|k| Curve::Line {
                a: p[k],
                b: p[(k + 1) % 4],
            })
            .collect();
        Shape::new(vec![ring])
    }

    fn pad(r: f64) -> Pad {
        Pad {
            centre: [0.0, 0.0],
            r,
        }
    }

    #[test]
    fn forms_by_shape() {
        let circle = Shape::new(vec![vec![
            Curve::arc([0.0, 0.0], 1e-3, 0.0, std::f64::consts::PI),
            Curve::arc([0.0, 0.0], 1e-3, std::f64::consts::PI, std::f64::consts::PI),
        ]]);
        assert_eq!(form_of(&circle), PadForm::Round);
        let PadForm::Rect([w, h]) = form_of(&rect(2e-3, 1e-3)) else {
            panic!("not a rectangle");
        };
        assert!((w - 2e6).abs() < 1e-3 && (h - 1e6).abs() < 1e-3);
    }

    #[test]
    fn the_drill_clamp_only_raises_non_polygon_pads() {
        // round: diameter raised to the drill
        let p = clamped(pad(900.0), PadForm::Round, 1850.0);
        assert!((p.r - 925.0).abs() < 1e-9);
        // round larger than the drill: unchanged
        let p = clamped(pad(1500.0), PadForm::Round, 1850.0);
        assert!((p.r - 1500.0).abs() < 1e-9);
        // rectangle 3000 x 1000: h raised to 1850
        let r0 = (3000.0f64 * 1000.0 / std::f64::consts::PI).sqrt();
        let p = clamped(pad(r0), PadForm::Rect([3000.0, 1000.0]), 1850.0);
        let want = (3000.0f64 * 1850.0 / std::f64::consts::PI).sqrt();
        assert!((p.r - want).abs() < 1e-9);
        // polygon: unchanged
        let p = clamped(pad(100.0), PadForm::Polygon, 1850.0);
        assert!((p.r - 100.0).abs() < 1e-9);
    }
}
