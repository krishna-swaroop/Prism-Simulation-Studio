//! Planar polygon operations, in board-frame nanometres held as `f64`.
//!
//! Two libraries, both safe Rust, over integer coordinates of one unit per
//! nanometre, so two operations that cut the same grid line snap it to the
//! same integer. iOverlay does the booleans: Clipper2's hole ownership is
//! quadratic in a pour's clearance holes, and took ten times as long on a
//! 12-layer board. Clipper2 (the `clipper2-rust` port) does the offsets and
//! strokes, and the booleans that must keep a slit thinner than a nanometre
//! open ([`clip_rect_open`], [`union_open`]). Each polygon comes back with
//! exactly its own holes. This is the only module that talks to the polygon
//! libraries.

use clipper2_rust::{
    ClipType, EndType, FillRule, JoinType, Path64, Paths64, Point64, PolyTree64,
    boolean_op_tree_64, inflate_paths_64, poly_tree_to_faces64,
};

/// A point in board-frame nanometres (X right, Y down).
pub type Pt = [f64; 2];
/// A closed ring; the closing edge back to the first point is implied.
pub type Ring = Vec<Pt>;
/// Outer ring first, then holes.
pub type Polygon = Vec<Ring>;
/// A set of polygons, interiors disjoint after any boolean.
pub type Region = Vec<Polygon>;

/// Miter limit for mitred stroke joins, in stroke half-widths (Clipper2's default).
const MITER_LIMIT: f64 = 2.0;

/// The polygon library rejected the input.
#[derive(Debug, thiserror::Error)]
#[error("polygon operation failed")]
pub struct PolyError;

/// An axis-aligned box in nanometres.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Rect {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl Rect {
    #[must_use]
    pub fn ring(&self) -> Ring {
        vec![
            [self.min_x, self.min_y],
            [self.max_x, self.min_y],
            [self.max_x, self.max_y],
            [self.min_x, self.max_y],
        ]
    }

    #[must_use]
    pub fn area(&self) -> f64 {
        (self.max_x - self.min_x) * (self.max_y - self.min_y)
    }

    #[must_use]
    pub fn intersects(&self, other: &Rect) -> bool {
        self.min_x <= other.max_x
            && other.min_x <= self.max_x
            && self.min_y <= other.max_y
            && other.min_y <= self.max_y
    }

    /// The box grown by `d` on every side.
    #[must_use]
    pub fn grown(&self, d: f64) -> Rect {
        Rect {
            min_x: self.min_x - d,
            min_y: self.min_y - d,
            max_x: self.max_x + d,
            max_y: self.max_y + d,
        }
    }

    #[must_use]
    pub fn union(&self, other: &Rect) -> Rect {
        Rect {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
        }
    }
}

fn path64(ring: &[Pt]) -> Path64 {
    ring.iter()
        .map(|p| Point64::new(p[0].round() as i64, p[1].round() as i64))
        .collect()
}

fn paths64(region: &Region) -> Paths64 {
    region.iter().flatten().map(|ring| path64(ring)).collect()
}

fn ring_of(path: &Path64) -> Ring {
    path.iter().map(|p| [p.x as f64, p.y as f64]).collect()
}

/// Polygons with their immediate holes; islands inside holes are their own polygons.
fn faces(tree: &PolyTree64) -> Region {
    poly_tree_to_faces64(tree)
        .iter()
        .map(|face| {
            std::iter::once(&face.outer)
                .chain(&face.holes)
                .map(ring_of)
                .collect()
        })
        .collect()
}

fn boolean(clip_type: ClipType, subject: &Region, clip: &Region) -> Region {
    boolean_of(clip_type, subject, &[clip])
}

/// [`boolean`] with the clip given as the rings of `clip`'s regions in
/// order: the same input as their concatenation, without building it.
fn boolean_of(clip_type: ClipType, subject: &Region, clip: &[&Region]) -> Region {
    overlay::boolean(clip_type, subject, clip)
}

/// The booleans on iOverlay, in whole nanometres as with Clipper2 (`i32`,
/// so boards up to about 2 m).
mod overlay {
    use super::{ClipType, Polygon, Pt, Rect, Region, Ring};
    use i_overlay::core::fill_rule::FillRule;
    use i_overlay::core::overlay::{Overlay, ShapeType};
    use i_overlay::core::overlay_rule::OverlayRule;
    use i_overlay::i_float::int::point::IntPoint;

    /// Input points above which a boolean's overlay buffers are not kept
    /// for the thread's next boolean (about 150 bytes each).
    const KEEP_POINTS: usize = 1 << 18;

    #[inline]
    fn to_int(p: &Pt) -> IntPoint<i32> {
        let at = |v: f64| v.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        IntPoint::new(at(p[0]), at(p[1]))
    }

    thread_local! {
        static OVERLAY: std::cell::RefCell<Overlay<i32>> = std::cell::RefCell::new(Overlay::new(0));
    }

    fn finish(o: &mut Overlay<i32>, rule: OverlayRule, fill: FillRule, points: usize) -> Region {
        let shapes = o.overlay(rule, fill);
        if points > KEEP_POINTS {
            *o = Overlay::new(0);
        }
        shapes
            .into_iter()
            .map(|shape| {
                shape
                    .into_iter()
                    .map(|ring| {
                        ring.into_iter()
                            .map(|p| [f64::from(p.x), f64::from(p.y)])
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    fn add_regions(o: &mut Overlay<i32>, parts: &[&Region], kind: ShapeType) -> usize {
        let mut pts = 0usize;
        for r in parts {
            for poly in *r {
                for ring in poly {
                    pts += ring.len();
                    o.add_path_iter(ring.iter().map(to_int), kind);
                }
            }
        }
        pts
    }

    pub(super) fn boolean(clip_type: ClipType, subject: &Region, clip: &[&Region]) -> Region {
        let rule = match clip_type {
            ClipType::Union => OverlayRule::Union,
            ClipType::Difference => OverlayRule::Difference,
            _ => OverlayRule::Intersect,
        };
        OVERLAY.with_borrow_mut(|o| {
            o.clear();
            let pts = add_regions(o, &[subject], ShapeType::Subject)
                + add_regions(o, clip, ShapeType::Clip);
            finish(o, rule, FillRule::NonZero, pts)
        })
    }

    pub(super) fn union_refs(regions: &[&Region]) -> Region {
        OVERLAY.with_borrow_mut(|o| {
            o.clear();
            let pts = add_regions(o, regions, ShapeType::Subject);
            finish(o, OverlayRule::Union, FillRule::NonZero, pts)
        })
    }

    pub(super) fn difference_polys(subject: &Region, clip: &[&Polygon]) -> Region {
        OVERLAY.with_borrow_mut(|o| {
            o.clear();
            let mut pts = add_regions(o, &[subject], ShapeType::Subject);
            for poly in clip {
                for ring in *poly {
                    pts += ring.len();
                    o.add_path_iter(ring.iter().map(to_int), ShapeType::Clip);
                }
            }
            finish(o, OverlayRule::Difference, FillRule::NonZero, pts)
        })
    }

    pub(super) fn clip_rect(subject: &Region, rect: &Rect) -> Region {
        let ring = rect.ring();
        OVERLAY.with_borrow_mut(|o| {
            o.clear();
            let pts = add_regions(o, &[subject], ShapeType::Subject) + 4;
            o.add_path_iter(ring.iter().map(to_int), ShapeType::Clip);
            finish(o, OverlayRule::Intersect, FillRule::NonZero, pts)
        })
    }

    pub(super) fn even_odd(rings: &[Ring]) -> Region {
        OVERLAY.with_borrow_mut(|o| {
            o.clear();
            let mut pts = 0usize;
            for ring in rings {
                pts += ring.len();
                o.add_path_iter(ring.iter().map(to_int), ShapeType::Subject);
            }
            finish(o, OverlayRule::Union, FillRule::EvenOdd, pts)
        })
    }
}

/// Clipper2's union of paths it made itself (offsets and strokes).
fn clipper_union(paths: &Paths64) -> Region {
    let mut tree = PolyTree64::new();
    boolean_op_tree_64(
        ClipType::Union,
        FillRule::NonZero,
        paths,
        &Paths64::new(),
        &mut tree,
    );
    faces(&tree)
}

/// The region of `rings` under crossing parity (even-odd): a point is inside
/// when an odd number of the rings surround it, whatever their orientation.
/// For outlines given as loops with holes that carry no orientation.
pub fn even_odd(rings: &[Ring]) -> Result<Region, PolyError> {
    if rings.is_empty() {
        return Ok(Vec::new());
    }
    Ok(overlay::even_odd(rings))
}

/// The union of every polygon in `region` (resolves overlaps).
pub fn union(region: &Region) -> Result<Region, PolyError> {
    if region.is_empty() {
        return Ok(Vec::new());
    }
    Ok(boolean(ClipType::Union, region, &Vec::new()))
}

/// The union of every polygon across `regions` without cloning them first.
pub fn union_refs(regions: &[&Region]) -> Result<Region, PolyError> {
    if regions.iter().all(|r| r.is_empty()) {
        return Ok(Vec::new());
    }
    Ok(overlay::union_refs(regions))
}

/// `subject` minus `clip`.
pub fn difference(subject: &Region, clip: &Region) -> Result<Region, PolyError> {
    if subject.is_empty() {
        return Ok(Vec::new());
    }
    Ok(boolean(ClipType::Difference, subject, clip))
}

/// `subject` minus every region of `clips`: the same as [`difference`]
/// with their polygons concatenated in order, without the copy.
pub fn difference_all(subject: &Region, clips: &[&Region]) -> Result<Region, PolyError> {
    if subject.is_empty() {
        return Ok(Vec::new());
    }
    Ok(boolean_of(ClipType::Difference, subject, clips))
}

/// `subject` minus borrowed polygons `clips`.
pub fn difference_polys(subject: &Region, clips: &[&Polygon]) -> Result<Region, PolyError> {
    if subject.is_empty() {
        return Ok(Vec::new());
    }
    Ok(overlay::difference_polys(subject, clips))
}

/// `subject` intersected with `clip`.
pub fn intersect(subject: &Region, clip: &Region) -> Result<Region, PolyError> {
    if subject.is_empty() || clip.is_empty() {
        return Ok(Vec::new());
    }
    Ok(boolean(ClipType::Intersection, subject, clip))
}

/// `subject` clipped to an axis-aligned box.
pub fn clip_rect(subject: &Region, rect: &Rect) -> Result<Region, PolyError> {
    if subject.is_empty() {
        return Ok(Vec::new());
    }
    Ok(overlay::clip_rect(subject, rect))
}

/// Converts a single borrowed polygon into Clipper2 `Paths64`.
fn poly_paths64(poly: &Polygon) -> Paths64 {
    poly.iter()
        .map(|ring| {
            ring.iter()
                .map(|&[x, y]| Point64::new(x.round() as i64, y.round() as i64))
                .collect()
        })
        .collect()
}

/// [`clip_rect_open`] on a single borrowed polygon without cloning it into a `Region`.
#[must_use]
pub fn clip_polygon_open(subject: &Polygon, rect: &Rect) -> Region {
    if subject.is_empty() {
        return Vec::new();
    }
    let clip_ring = rect.ring();
    let clip: Paths64 = vec![
        clip_ring
            .iter()
            .map(|&[x, y]| Point64::new(x.round() as i64, y.round() as i64))
            .collect(),
    ];
    let mut tree = PolyTree64::new();
    boolean_op_tree_64(
        ClipType::Intersection,
        FillRule::NonZero,
        &poly_paths64(subject),
        &clip,
        &mut tree,
    );
    faces(&tree)
}

/// [`clip_rect`] on Clipper2, which keeps a slit of under a nanometre open
/// (two pours whose edges meet at a vertex and part at a slant); iOverlay
/// closes such a slit along its length and joins the pours.
#[must_use]
pub fn clip_rect_open(subject: &Region, rect: &Rect) -> Region {
    if subject.is_empty() {
        return Vec::new();
    }
    let clip_ring = rect.ring();
    let clip: Paths64 = vec![
        clip_ring
            .iter()
            .map(|&[x, y]| Point64::new(x.round() as i64, y.round() as i64))
            .collect(),
    ];
    let mut tree = PolyTree64::new();
    boolean_op_tree_64(
        ClipType::Intersection,
        FillRule::NonZero,
        &paths64(subject),
        &clip,
        &mut tree,
    );
    faces(&tree)
}

/// [`union`] on Clipper2, keeping the slits [`clip_rect_open`] keeps.
#[must_use]
pub fn union_open(region: &Region) -> Region {
    if region.is_empty() {
        return Vec::new();
    }
    clipper_union(&paths64(region))
}

/// [`union_open`] over borrowed polygons without cloning them into a `Region`.
#[must_use]
pub fn union_open_refs(polys: &[&Polygon]) -> Region {
    if polys.is_empty() {
        return Vec::new();
    }
    let paths: Paths64 = polys
        .iter()
        .flat_map(|p| p.iter())
        .map(|ring| {
            ring.iter()
                .map(|&[x, y]| Point64::new(x.round() as i64, y.round() as i64))
                .collect()
        })
        .collect();
    clipper_union(&paths)
}

fn ring_bbox(ring: &[Pt]) -> Rect {
    let (mut x0, mut y0) = (f64::INFINITY, f64::INFINITY);
    let (mut x1, mut y1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &[x, y] in ring {
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
    }
    Rect {
        min_x: x0,
        min_y: y0,
        max_x: x1,
        max_y: y1,
    }
}

fn ring_clipped_area(ring: &[Pt], rect: &Rect, buf_a: &mut Vec<Pt>, buf_b: &mut Vec<Pt>) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let rb = ring_bbox(ring);
    if !rb.intersects(rect) {
        return 0.0;
    }
    let inside = rb.min_x >= rect.min_x
        && rb.max_x <= rect.max_x
        && rb.min_y >= rect.min_y
        && rb.max_y <= rect.max_y;
    if inside {
        return signed_area(ring);
    }
    buf_a.clear();
    buf_a.extend_from_slice(ring);
    for edge in 0..4 {
        clip_half_plane_into(buf_a, rect, edge, buf_b);
        std::mem::swap(buf_a, buf_b);
        if buf_a.is_empty() {
            return 0.0;
        }
    }
    signed_area(buf_a)
}

/// Area of `region` inside `rect`, square nanometres: each ring clipped to
/// the rectangle (Sutherland-Hodgman) and its signed area summed. Clipping a
/// ring to a convex window keeps its signed area inside the window exactly,
/// so holes subtract as they should; the clipped rings are not valid
/// polygons in general (cut-apart pieces stay joined along the window's
/// edge), which is why this returns only the area.
#[must_use]
pub fn clipped_area(region: &Region, rect: &Rect) -> f64 {
    let mut total = 0.0;
    let mut buf_a: Vec<Pt> = Vec::new();
    let mut buf_b: Vec<Pt> = Vec::new();
    for ring in region.iter().flatten() {
        total += ring_clipped_area(ring, rect, &mut buf_a, &mut buf_b);
    }
    total.abs().min(rect.area())
}

fn signed_area(ring: &[Pt]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for w in ring.windows(2) {
        sum += w[0][0] * w[1][1] - w[1][0] * w[0][1];
    }
    let (a, b) = (ring[n - 1], ring[0]);
    sum += a[0] * b[1] - b[0] * a[1];
    sum * 0.5
}

/// `ring` clipped to one side of `rect` into `out`: 0 left, 1 right, 2 bottom, 3 top.
fn clip_half_plane_into(ring: &[Pt], rect: &Rect, edge: usize, out: &mut Vec<Pt>) {
    out.clear();
    let n = ring.len();
    if n == 0 {
        return;
    }
    let (axis, at, above) = match edge {
        0 => (0, rect.min_x, true),
        1 => (0, rect.max_x, false),
        2 => (1, rect.min_y, true),
        _ => (1, rect.max_y, false),
    };
    let inside = |p: Pt| if above { p[axis] >= at } else { p[axis] <= at };
    let cross = |a: Pt, b: Pt| {
        let t = (at - a[axis]) / (b[axis] - a[axis]);
        let mut p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
        p[axis] = at;
        p
    };
    let mut prev = ring[n - 1];
    let mut prev_in = inside(prev);
    for &b in ring {
        let b_in = inside(b);
        match (prev_in, b_in) {
            (true, true) => out.push(b),
            (true, false) => out.push(cross(prev, b)),
            (false, true) => out.extend([cross(prev, b), b]),
            (false, false) => {}
        }
        prev = b;
        prev_in = b_in;
    }
}

/// `ring` as a counter-clockwise convex ring, or `None` when it is not
/// convex. Collinear vertices are allowed; a ring with no area is not convex.
#[must_use]
pub fn convex_ccw(ring: &[Pt]) -> Option<Ring> {
    let n = ring.len();
    if n < 3 {
        return None;
    }
    let area = signed_area(ring);
    if area == 0.0 || !area.is_finite() {
        return None;
    }
    let sign = area.signum();
    // A turn counts as against the orientation only beyond rounding: the
    // shapes come from integer nanometres and chord-polygonised arcs.
    let scale = ring
        .iter()
        .fold(0.0f64, |m, p| m.max(p[0].abs()).max(p[1].abs()))
        .max(1.0);
    let tolerance = 1e-9 * scale * scale;
    for i in 0..n {
        let (a, b, c) = (ring[i], ring[(i + 1) % n], ring[(i + 2) % n]);
        let turn = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        if turn * sign < -tolerance {
            return None;
        }
    }
    let mut out = ring.to_vec();
    if sign < 0.0 {
        out.reverse();
    }
    Some(out)
}

/// Area of `polygon` (outer ring, then holes) inside the counter-clockwise
/// convex ring `clip`, square nanometres. Clipping a ring to a convex region
/// keeps its signed area inside the region exactly, as [`clipped_area`] does
/// for a rectangle; a hole subtracts its own part.
#[must_use]
pub fn area_in_convex(polygon: &Polygon, clip: &[Pt]) -> f64 {
    let inside_of = |ring: &[Pt]| {
        let mut points: Vec<Pt> = ring.to_vec();
        for i in 0..clip.len() {
            if points.is_empty() {
                break;
            }
            points = clip_to_edge(&points, clip[i], clip[(i + 1) % clip.len()]);
        }
        signed_area(&points).abs()
    };
    let mut rings = polygon.iter();
    let outer = rings.next().map_or(0.0, |ring| inside_of(ring));
    (outer - rings.map(|ring| inside_of(ring)).sum::<f64>()).max(0.0)
}

/// `ring` clipped to the half-plane left of the directed edge `a -> b`.
fn clip_to_edge(ring: &[Pt], a: Pt, b: Pt) -> Vec<Pt> {
    let side = |p: Pt| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let mut out = Vec::with_capacity(ring.len() + 2);
    for i in 0..ring.len() {
        let (p, q) = (ring[i], ring[(i + 1) % ring.len()]);
        let (sp, sq) = (side(p), side(q));
        let cross = || {
            let t = sp / (sp - sq);
            [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]
        };
        match (sp >= 0.0, sq >= 0.0) {
            (true, true) => out.push(q),
            (true, false) => out.push(cross()),
            (false, true) => {
                out.push(cross());
                out.push(q);
            }
            (false, false) => {}
        }
    }
    out
}

/// `region` grown outward by `delta` nanometres with round corners.
pub fn grow(region: &Region, delta: f64, tolerance: f64) -> Result<Region, PolyError> {
    if region.is_empty() || delta <= 0.0 {
        return union(region);
    }
    let grown = inflate_paths_64(
        &paths64(region),
        delta,
        JoinType::Round,
        EndType::Polygon,
        MITER_LIMIT,
        tolerance.max(0.25),
    );
    // Offsetting stays on Clipper2: only the booleans are compared.
    Ok(clipper_union(&grown))
}

/// `region` offset by a signed `delta` nanometres with round corners: the
/// Minkowski sum with a disk when positive, the erosion when negative.
/// Unlike [`grow`], a negative `delta` shrinks.
pub fn offset(region: &Region, delta: f64, tolerance: f64) -> Result<Region, PolyError> {
    if region.is_empty() || delta == 0.0 {
        return union(region);
    }
    let outline = inflate_paths_64(
        &paths64(&union(region)?),
        delta,
        JoinType::Round,
        EndType::Polygon,
        MITER_LIMIT,
        tolerance.max(0.25),
    );
    Ok(clipper_union(&outline))
}

/// End cap of a stroked path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cap {
    Round,
    Flat,
}

/// Join between stroked segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Join {
    Round,
    Miter,
}

/// Angle step (radians) whose chord deviates at most `tolerance` from a
/// circle of `radius`; both in nanometres.
#[must_use]
pub fn arc_step(radius: f64, tolerance: f64) -> f64 {
    if radius <= tolerance || tolerance <= 0.0 {
        return std::f64::consts::FRAC_PI_4;
    }
    (2.0 * (1.0 - tolerance / radius).acos()).clamp(1e-3, std::f64::consts::FRAC_PI_4)
}

/// An open polyline stroked to `width` nanometres. Round caps and joins
/// deviate from the true arcs by at most `tolerance` nanometres.
pub fn stroke(
    path: &[Pt],
    width: f64,
    cap: Cap,
    join: Join,
    tolerance: f64,
) -> Result<Region, PolyError> {
    if path.len() < 2 || width <= 0.0 {
        return Ok(Vec::new());
    }
    let end = match cap {
        Cap::Round => EndType::Round,
        Cap::Flat => EndType::Butt,
    };
    let join = match join {
        Join::Round => JoinType::Round,
        Join::Miter => JoinType::Miter,
    };
    let outline = inflate_paths_64(
        &vec![path64(path)],
        width / 2.0,
        join,
        end,
        MITER_LIMIT,
        tolerance.max(0.25),
    );
    Ok(clipper_union(&outline))
}

/// Signed area of a ring (positive when counter-clockwise in a Y-up frame).
#[must_use]
pub fn ring_area(ring: &[Pt]) -> f64 {
    let mut twice = 0.0;
    for (index, a) in ring.iter().enumerate() {
        let b = ring[(index + 1) % ring.len()];
        twice += a[0] * b[1] - b[0] * a[1];
    }
    twice / 2.0
}

/// Area of a polygon: outer minus holes, independent of ring orientation.
#[must_use]
pub fn polygon_area(polygon: &Polygon) -> f64 {
    let mut rings = polygon.iter();
    let outer = rings.next().map_or(0.0, |ring| ring_area(ring).abs());
    outer - rings.map(|ring| ring_area(ring).abs()).sum::<f64>()
}

/// Area centroid of a polygon, holes subtracted. `None` for zero area.
#[must_use]
pub fn polygon_centroid(polygon: &Polygon) -> Option<Pt> {
    let mut area = 0.0;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for (position, ring) in polygon.iter().enumerate() {
        let (a, x, y) = ring_moments(ring);
        // The outer ring adds, holes subtract, whatever their orientation.
        let role = if position == 0 { 1.0 } else { -1.0 };
        let factor = role * a.signum();
        area += factor * a;
        cx += factor * x;
        cy += factor * y;
    }
    (area > 0.0).then(|| [cx / area, cy / area])
}

/// Signed area and first moments of a ring.
fn ring_moments(ring: &[Pt]) -> (f64, f64, f64) {
    let mut twice = 0.0;
    let mut x = 0.0;
    let mut y = 0.0;
    // Shift to the first vertex for numerical accuracy far from the origin.
    let origin = ring.first().copied().unwrap_or([0.0, 0.0]);
    for (index, a) in ring.iter().enumerate() {
        let b = ring[(index + 1) % ring.len()];
        let (ax, ay) = (a[0] - origin[0], a[1] - origin[1]);
        let (bx, by) = (b[0] - origin[0], b[1] - origin[1]);
        let cross = ax * by - bx * ay;
        twice += cross;
        x += (ax + bx) * cross;
        y += (ay + by) * cross;
    }
    let area = twice / 2.0;
    // Moments about the true origin: m = m_local + area * origin.
    (area, x / 6.0 + area * origin[0], y / 6.0 + area * origin[1])
}

/// Bounding box of a polygon's outer ring.
#[must_use]
pub fn polygon_bounds(polygon: &Polygon) -> Option<Rect> {
    bounds_of(polygon.first()?.iter())
}

/// Bounding box of a region.
#[must_use]
pub fn region_bounds(region: &Region) -> Option<Rect> {
    bounds_of(region.iter().filter_map(|p| p.first()).flatten())
}

fn bounds_of<'a>(points: impl Iterator<Item = &'a Pt>) -> Option<Rect> {
    let mut rect: Option<Rect> = None;
    for p in points {
        let point = Rect {
            min_x: p[0],
            min_y: p[1],
            max_x: p[0],
            max_y: p[1],
        };
        rect = Some(rect.map_or(point, |r| r.union(&point)));
    }
    rect
}

/// Whether `point` lies inside `polygon` (even-odd over all rings).
#[must_use]
pub fn contains(polygon: &Polygon, point: Pt) -> bool {
    polygon
        .iter()
        .filter(|ring| ring_crosses(ring, point))
        .count()
        % 2
        == 1
}

/// Whether a ray from `point` towards +X crosses `ring` an odd number of times.
fn ring_crosses(ring: &[Pt], point: Pt) -> bool {
    let mut inside = false;
    for (index, a) in ring.iter().enumerate() {
        let b = ring[(index + 1) % ring.len()];
        if (a[1] > point[1]) != (b[1] > point[1]) {
            let x = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if point[0] < x {
                inside = !inside;
            }
        }
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::{Polygon, Pt, area_in_convex, convex_ccw, intersect, polygon_area};

    fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Pt> {
        vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    fn disk(cx: f64, cy: f64, r: f64, n: usize) -> Vec<Pt> {
        (0..n)
            .map(|i| {
                let a = std::f64::consts::TAU * i as f64 / n as f64;
                // Integer nanometres, as the board's geometry is.
                [(cx + r * a.cos()).round(), (cy + r * a.sin()).round()]
            })
            .collect()
    }

    #[test]
    fn convex_overlap_matches_the_general_intersection() {
        // A cut fragment with a hole (an L with a drill clearance), against a
        // pad, a via land and a clockwise copy of the land.
        let outline = vec![
            [0.0, 0.0],
            [6000.0, 0.0],
            [6000.0, 2500.0],
            [2500.0, 2500.0],
            [2500.0, 6000.0],
            [0.0, 6000.0],
        ];
        let mut hole = disk(1200.0, 1200.0, 400.0, 24);
        hole.reverse();
        let fragment: Polygon = vec![outline, hole];
        let mut clockwise = disk(1500.0, 1500.0, 1300.0, 48);
        clockwise.reverse();
        for clip in [
            square(1000.0, -500.0, 4000.0, 2000.0),
            disk(1500.0, 1500.0, 1300.0, 48),
            clockwise,
        ] {
            let convex = convex_ccw(&clip).expect("convex");
            let exact: f64 = intersect(&vec![fragment.clone()], &vec![vec![clip.clone()]])
                .expect("boolean")
                .iter()
                .map(polygon_area)
                .sum();
            let fast = area_in_convex(&fragment, &convex);
            assert!(
                (fast - exact).abs() <= 1e-6 * exact.max(1.0) + 1.0,
                "fast {fast} exact {exact}"
            );
        }
    }

    #[test]
    fn a_concave_ring_is_not_convex() {
        let l = vec![
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [0.0, 2.0],
        ];
        assert!(convex_ccw(&l).is_none());
        assert!(convex_ccw(&square(0.0, 0.0, 1.0, 1.0)).is_some());
        assert!(convex_ccw(&[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]).is_none());
    }
}
