//! Quadtree cells, one tree for every layer (so the layers share their
//! partition lines and overlapping cells of two layers coincide).
//!
//! Root cells of [`ROOT_CELL`] cover the copper's bounding box. A cell
//! splits into four when, on any layer, one of the criteria holds below
//! its level cap:
//! - connectivity, one level up: a layer's copper
//!   is in several pieces inside the cell and not one piece inside its
//!   parent (a root: in several pieces);
//! - pad isolation: [`ISOLATE_PADS`] or more pad centres of one net;
//! - pad offset: a pad centre far from the cell centre against the pad's
//!   size, while its net fills little of the cell;
//! - fill and port size, off by default.
//!
//! Each cell's copper is its parent's clipped to it, so a boolean only
//! sees nearby copper; the roots come from bisecting the board window the
//! same way.
//!
//! Coarsening (layer-directional): in a split
//! cell, a run of slices from one that is solid (one layer's copper in one
//! piece covering the cell, or an outer slice) and not split by its own
//! criteria, down to the last such slice before one split by its own, is
//! recorded as a [`Coarse`] cell when two of its slices hold copper; the
//! cavities between the run's slices are then emitted there, not at the
//! leaves.

use crate::copper::{Layer, Pad};
use crate::policy::{
    ISOLATE_CAP, ISOLATE_PADS, MAX_LEVEL, OFFSET_CAP, OFFSET_FILL_BELOW, PAD_OFFSET, ROOT_CELL,
};
use board_model::poly::{self, PolyError, Polygon, Rect, Region};

mod conduct;
mod form;
mod runs;

pub(crate) use conduct::axis_int_rect;
pub use conduct::conductances;
pub use form::{Form, form_of, int_box};
use runs::{cavity_through, covered_here, node_keys, runs, slice_state};

/// A leaf cell: its box (nm), level, per layer its copper (nm) and its
/// half-cell conductances (`+x, +y, −x, −y`, sheet units; zero where the
/// copper does not reach from the centre line to that side).
pub struct Cell {
    pub rect: Rect,
    /// The box in metres with `y` up (ours negated), `x0, y0, x1, y1`: the
    /// doubles the grid was cut in ([`Cell::owns`]).
    pub m: [f64; 4],
    pub level: u8,
    pub copper: Vec<Region>,
    pub g: Vec<[f64; 4]>,
    /// Per layer and side, the copper's length along the current in that
    /// half-cell (nm): the half-cell's length where it reaches from the
    /// centre line to the side, else its form's extent there (whose join
    /// then has `A / L` width).
    pub len: Vec<[f64; 4]>,
    /// Per layer and side, the copper's area in that half-cell (nm²).
    pub area: Vec<[f64; 4]>,
    /// Per layer, the whole cell's form record ([`Form`]; `None` where the
    /// layer's metal here does not pass the record's area gate).
    pub forms: Vec<Option<Form>>,
    /// The overlap keys of the parent's whole-cell map (itself filtered by
    /// its parent's): a record of this cell is kept only if its key is
    /// there. `None` for a root.
    pub parent_keys: Option<Keys>,
}

/// A node's overlap keys (upper layer, lower layer).
pub type Keys = std::sync::Arc<std::collections::HashSet<(usize, usize)>>;

impl Cell {
    /// A cell of `copper` whose conductances are not yet computed.
    fn bare((rect, m): (Rect, [f64; 4]), level: u8, copper: Vec<Region>, floor: f64) -> Self {
        let b = int_box(&rect);
        let forms = copper
            .iter()
            .map(|r| form_of(r, &b, rect.area(), floor))
            .collect();
        Self {
            rect,
            m,
            level,
            copper,
            g: Vec::new(),
            len: Vec::new(),
            area: Vec::new(),
            forms,
            parent_keys: None,
        }
    }

    /// Whether the cell owns the point `p` (m, our frame), as pads, vias and
    /// contacts are placed: the point to whole nanometres times `1e-9`,
    /// compared in doubles with the `y`-up box, `x0 ≤ x < x1` and
    /// `y0 ≤ y < y1`, so a point on a line belongs to exactly one cell.
    #[must_use]
    pub fn owns(&self, p: [f64; 2]) -> bool {
        keeps(self.m, [(p[0] * 1e9).round(), (p[1] * 1e9).round()])
    }

    /// The half-cell toward `side` (`0..4`: `+x, +y, −x, −y`) and its axis;
    /// its low contact line is the cell's centre line for `+` sides.
    #[must_use]
    pub fn half(&self, side: usize) -> (Rect, crate::bem::Axis) {
        let r = self.rect;
        let (cx, cy) = ((r.min_x + r.max_x) / 2.0, (r.min_y + r.max_y) / 2.0);
        match side {
            0 => (Rect { min_x: cx, ..r }, crate::bem::Axis::X),
            1 => (Rect { min_y: cy, ..r }, crate::bem::Axis::Y),
            2 => (Rect { max_x: cx, ..r }, crate::bem::Axis::X),
            _ => (Rect { max_y: cy, ..r }, crate::bem::Axis::Y),
        }
    }

    /// A full half-cell's conductance toward `side`: its width over its
    /// length.
    #[must_use]
    pub fn full_g(&self, side: usize) -> f64 {
        let (h, axis) = self.half(side);
        let (w, l) = (h.max_x - h.min_x, h.max_y - h.min_y);
        if axis == crate::bem::Axis::X {
            l / w
        } else {
            w / l
        }
    }
}

/// A split cell whose solid planes on a run of slices were split only to
/// follow other layers: the cavities between those slices are emitted
/// here rather than at its leaves (layer-directional coarsening). Bit `s` of `below` (`above`): slice
/// `s`'s cavities toward the next slice down (up) are coarsened here;
/// `leaves`: the index range of its leaves.
pub struct Coarse {
    pub cell: Cell,
    pub below: u64,
    pub above: u64,
    pub leaves: [usize; 2],
    /// Its index in [`Cells::nodes`].
    pub node: usize,
}

/// A layer's pieces in the cell at `rect`, `level`, cut from its parent's
/// `copper`, cleaned and gated.
fn cut_pieces(
    copper: &[Piece],
    rect: &Rect,
    level: u8,
    floor: f64,
) -> Result<Vec<Piece>, PolyError> {
    // the parent's pieces joined, then cut by this box ([`merged`])
    let c = if level == 1 {
        clip(copper, rect)?
    } else {
        let b = int_box(rect);
        let touching: Vec<&Piece> = copper
            .iter()
            .filter(|p| p.1.is_some_and(|q| q.intersects(&b)))
            .collect();
        if touching.len() < 2 {
            clip_refs(&touching, &b)
        } else {
            let polys: Vec<&Polygon> = touching.iter().map(|p| &p.0).collect();
            let u = poly::union_open_refs(&polys);
            if u.len() == touching.len() {
                clip_refs(&touching, &b)
            } else {
                let merged: Vec<Piece> = u.into_iter().map(make_piece).collect();
                clip_box(&merged, &b)
            }
        }
    };
    Ok(gated(cleaned(c), floor))
}

/// Each layer's copper and pads in the cell at `rect`, `level` (clipped
/// from `upper`), and whether its own criteria split it.
fn layer_pieces(
    upper: &Within,
    refinable: &[bool],
    (rect, m, level): (&Rect, [f64; 4], u8),
    sl: Slices,
) -> Result<(Within, Vec<bool>), PolyError> {
    let mut here: Within = Vec::with_capacity(upper.len());
    let mut own = vec![false; upper.len()];
    let cell_area = rect.area();
    for (layer, (copper, pads)) in upper.iter().enumerate() {
        let c = cut_pieces(copper, rect, level, sl.min_area)?;
        // connectivity, one level up: a layer in several pieces here splits
        // the cell unless it is one piece in the parent (a root always).
        // The pieces are the record's contours: every non-hole contour of
        // the net's metal here, spikes and tiny ones too
        let split = c.len() > 1 && (level == 1 || copper.len() != 1);
        let pads: Vec<Pad> = pads
            .iter()
            .copied()
            .filter(|p| keeps(m, p.centre))
            .collect();
        // a net's pads count whether or not its metal is in the cell (its
        // fill is then 0)
        let any = !c.is_empty() || !pads.is_empty();
        if any && refinable[layer] {
            let fill = piece_area(&c) / cell_area;
            own[layer] = criteria(level, (rect, fill), split, &pads);
        }
        here.push((c, pads));
    }
    Ok((here, own))
}

/// The shield test's cavity part on the slices of `pass` that pass the
/// rest (the outer slices pass without it): a slice a cavity runs through
/// fails.
fn shield_cavity(keys: &Keys, sl: Slices, pass: &mut [bool]) {
    for (s, p) in pass
        .iter_mut()
        .enumerate()
        .take(sl.count.saturating_sub(1))
        .skip(1)
    {
        if *p && cavity_through(keys, s, sl) {
            *p = false;
        }
    }
}

/// The coarsening walk's writes: on every strict descendant, each
/// slice of a run takes the smaller of its level and this one's.
fn walk_writes(nodes: &mut [Node], sl: Slices, level: u8, (below, above): (u64, u64)) {
    if below | above == 0 {
        return;
    }
    let lim = sl.count.min(64);
    for n in nodes {
        let mut b = below;
        while b != 0 {
            let s = b.trailing_zeros() as usize;
            b &= b - 1;
            if s < lim {
                n.cb[s] = n.cb[s].min(level);
            }
        }
        let mut a = above;
        while a != 0 {
            let s = a.trailing_zeros() as usize;
            a &= a - 1;
            if s < lim {
                n.ca[s] = n.ca[s].min(level);
            }
        }
    }
}

/// One node of the tree: every slice holds the same node set (the slices'
/// trees are synchronised), so one record carries every slice's flags.
#[derive(Clone)]
pub struct Node {
    pub level: u8,
    /// `(i, j)`, `y` up: root `(i, j)` at level 1, children
    /// `(2i + di, 2j + dj)`.
    pub ij: [i64; 2],
    /// Per slice: the coarsening levels above (cA) and below (cB), each
    /// starting at the node's level and lowered by the ancestors' walks
    /// (each a min).
    pub ca: Vec<u8>,
    pub cb: Vec<u8>,
    /// Per layer: the whole cell's form record.
    pub forms: Vec<Option<Form>>,
}

/// The leaves and the coarse cells (in tree order, a parent before its
/// descendants).
pub struct Cells {
    pub leaves: Vec<Cell>,
    /// The smallest area a piece of metal or a cavity keeps (nm²): `1e-12`
    /// of the board box's area in m².
    pub min_area: f64,
    pub coarse: Vec<Coarse>,
    /// Every node, pre-order (a parent before its subtree).
    pub nodes: Vec<Node>,
    /// Each layer's slice index.
    pub rank: Vec<usize>,
}

/// What a subtree adds.
#[derive(Default)]
struct Out {
    leaves: Vec<Cell>,
    coarse: Vec<Coarse>,
    nodes: Vec<Node>,
}

impl Out {
    fn append(&mut self, o: Self) {
        let at = self.leaves.len();
        let nat = self.nodes.len();
        self.coarse.extend(o.coarse.into_iter().map(|mut c| {
            c.leaves = [c.leaves[0] + at, c.leaves[1] + at];
            c.node += nat;
            c
        }));
        self.leaves.extend(o.leaves);
        self.nodes.extend(o.nodes);
    }
}

/// Each layer's slice position and the number of slices.
#[derive(Clone, Copy)]
struct Slices<'a> {
    rank: &'a [usize],
    count: usize,
    min_area: f64,
}
/// A copper piece and its precomputed bounding box (zero-clone bbox checks).
type Piece = (Polygon, Option<Rect>);

/// Per layer: its copper pieces in a window, and its pads there.
type Within = Vec<(Vec<Piece>, Vec<Pad>)>;

pub(crate) fn bbox(r: &Region) -> Option<Rect> {
    let mut it = r.iter().flatten().flatten();
    let first = it.next()?;
    let mut b = Rect {
        min_x: first[0],
        min_y: first[1],
        max_x: first[0],
        max_y: first[1],
    };
    for p in it {
        b.min_x = b.min_x.min(p[0]);
        b.min_y = b.min_y.min(p[1]);
        b.max_x = b.max_x.max(p[0]);
        b.max_y = b.max_y.max(p[1]);
    }
    Some(b)
}

fn poly_box(p: &Polygon) -> Option<Rect> {
    let mut it = p.iter().flatten();
    let first = it.next()?;
    let mut b = Rect {
        min_x: first[0],
        min_y: first[1],
        max_x: first[0],
        max_y: first[1],
    };
    for pt in it {
        b.min_x = b.min_x.min(pt[0]);
        b.min_y = b.min_y.min(pt[1]);
        b.max_x = b.max_x.max(pt[0]);
        b.max_y = b.max_y.max(pt[1]);
    }
    Some(b)
}

fn make_piece(p: Polygon) -> Piece {
    let b = poly_box(&p);
    (p, b)
}

/// Whether the cell box `m` (`y` up, m: `x0, y0, x1, y1`) keeps the pad
/// centre `p` (our whole nanometres) for its criteria: the centre as
/// `nm · 1e-9`,
/// compared in doubles, `x0 ≤ x < x1` and `y0 ≤ y < y1`, so a centre on a
/// cell line belongs to the high cell.
fn keeps(m: [f64; 4], p: [f64; 2]) -> bool {
    let (x, y) = (p[0] * 1e-9, -p[1] * 1e-9);
    m[0] <= x && x < m[2] && m[1] <= y && y < m[3]
}

/// Clips one polygon `p` to integer box `rect` using an axis-aligned rectangle
/// fast path when `p` is a clean integer rectangle, else Clipper2.
fn clip_one_poly(p: &Polygon, rect: &Rect, out: &mut Vec<Piece>) {
    if p.len() == 1
        && p[0].len() == 4
        && let Some(pr) = axis_int_rect(std::slice::from_ref(p))
    {
        let ix0 = pr.min_x.max(rect.min_x);
        let iy0 = pr.min_y.max(rect.min_y);
        let ix1 = pr.max_x.min(rect.max_x);
        let iy1 = pr.max_y.min(rect.max_y);
        if ix0 < ix1 && iy0 < iy1 {
            let r = Rect {
                min_x: ix0,
                min_y: iy0,
                max_x: ix1,
                max_y: iy1,
            };
            out.push((
                vec![vec![[ix0, iy0], [ix1, iy0], [ix1, iy1], [ix0, iy1]]],
                Some(r),
            ));
        }
        return;
    }
    out.extend(poly::clip_polygon_open(p, rect).into_iter().map(make_piece));
}

fn clip_box(upper: &[Piece], rect: &Rect) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::new();
    for (p, b) in upper {
        if !b.is_some_and(|b| b.intersects(rect)) {
            continue;
        }
        clip_one_poly(p, rect, &mut out);
    }
    out
}

fn clip_refs(upper: &[&Piece], rect: &Rect) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::new();
    for (p, _) in upper {
        clip_one_poly(p, rect, &mut out);
    }
    out
}

/// `upper` clipped to `rect`, each piece on its own.
/// Two pieces a slit apart stay apart, however thin the slit
/// ([`poly::clip_polygon_open`]).
fn clip(upper: &[Piece], rect: &Rect) -> Result<Vec<Piece>, PolyError> {
    Ok(clip_box(upper, &int_box(rect)))
}

/// The floor on kept areas (nm²): `1e-12` of the board extents' area (the
/// board outline's box, or the copper's box when there is no outline).
#[must_use]
pub fn min_area(b: &Rect) -> f64 {
    b.area() * 1e-12
}

/// `c` cleaned as every crossing is ([`crate::tidy`]). Every piece
/// stays, spikes and tiny ones included: a net's metal in a cell is kept
/// or dropped as a whole ([`gated`]), and all its contours count.
fn cleaned(c: Vec<Piece>) -> Vec<Piece> {
    c.into_iter()
        .filter_map(|(p, _)| crate::tidy::clean(p).map(make_piece))
        .collect()
}

/// A net's metal in a cell kept or dropped as one: dropped when its whole
/// area is below `floor` (strict).
fn gated(c: Vec<Piece>, floor: f64) -> Vec<Piece> {
    if piece_area(&c) < floor {
        Vec::new()
    } else {
        c
    }
}

fn piece_area(r: &[Piece]) -> f64 {
    r.iter().map(|p| poly::polygon_area(&p.0)).sum()
}

/// Whether any criterion splits a cell at `level` for one layer: its box and the
/// layer's copper fraction there, whether a piece of its parent fell apart
/// inside it, and the layer's pads in it.
fn criteria(level: u8, (rect, fill): (&Rect, f64), split: bool, pads: &[Pad]) -> bool {
    let centre = [
        (rect.min_x + rect.max_x) / 2.0,
        (rect.min_y + rect.max_y) / 2.0,
    ];
    let far = |p: &Pad| {
        let d = (p.centre[0] - centre[0]).hypot(p.centre[1] - centre[1]);
        d > PAD_OFFSET * 2.0 * p.r
    };
    let connectivity = split && level <= MAX_LEVEL;
    let isolation = pads.len() >= ISOLATE_PADS && level <= ISOLATE_CAP;
    let offset = level <= OFFSET_CAP && fill < OFFSET_FILL_BELOW && pads.iter().any(far);
    connectivity || isolation || offset
}

/// The root grid, in metres with `y` up (our `y` negated): `nx × ny`
/// roots over
/// `[x0, x1] × [y0, y1]`; root `i`'s low edge `i·dx + x0` with
/// `dx = (x1 − x0) / nx`, its high edge `x1` for the last root; the same
/// in `y`. Children split at `x0 + 0.5·(x1 − x0)`. Every box is computed
/// in these doubles and only then scaled to our nanometres, so neighbours
/// share their edges exactly and truncate them alike.
#[derive(Clone, Copy)]
struct Grid {
    x: [f64; 2],
    y: [f64; 2],
    n: [usize; 2],
}

impl Grid {
    fn of(b: &Rect, nx: usize, ny: usize) -> Self {
        Self {
            x: [b.min_x * 1e-9, b.max_x * 1e-9],
            y: [-(b.max_y * 1e-9), -(b.min_y * 1e-9)],
            n: [nx, ny],
        }
    }

    /// Edge `k` (`0..=n`) along axis `a` (m, `y` up).
    fn edge(&self, a: usize, k: usize) -> f64 {
        let (lo, hi, n) = if a == 0 {
            (self.x[0], self.x[1], self.n[0])
        } else {
            (self.y[0], self.y[1], self.n[1])
        };
        if k == n {
            hi
        } else {
            k as f64 * ((hi - lo) / n as f64) + lo
        }
    }

    /// Our rectangle (nm) of root columns `a..b` and our rows `c..d` (our
    /// row `r` is the `y`-up row `ny − 1 − r`).
    fn rect(&self, a: usize, b: usize, c: usize, d: usize) -> Rect {
        let ny = self.n[1];
        Rect {
            min_x: self.edge(0, a) * 1e9,
            min_y: -(self.edge(1, ny - c) * 1e9),
            max_x: self.edge(0, b) * 1e9,
            max_y: -(self.edge(1, ny - d) * 1e9),
        }
    }

    /// The `y`-up box (m: `x0, y0, x1, y1`) of root columns `a..b` and
    /// our rows `c..d`, the same edges as [`Self::rect`].
    fn mbox(&self, a: usize, b: usize, c: usize, d: usize) -> [f64; 4] {
        let ny = self.n[1];
        [
            self.edge(0, a),
            self.edge(1, ny - d),
            self.edge(0, b),
            self.edge(1, ny - c),
        ]
    }

    /// Root `(ix, iy)` (our row): its `y`-up box and index.
    fn root(&self, ix: usize, iy: usize) -> Geo {
        let j = self.n[1] - 1 - iy;
        let m = [
            self.edge(0, ix),
            self.edge(1, j),
            self.edge(0, ix + 1),
            self.edge(1, j + 1),
        ];
        Geo {
            m,
            level: 1,
            ij: [ix as i64, j as i64],
        }
    }
}

/// A node's place: its `y`-up box (m: `x0, y0, x1, y1`), level and
/// index.
#[derive(Clone, Copy)]
struct Geo {
    m: [f64; 4],
    level: u8,
    ij: [i64; 2],
}

impl Geo {
    /// Our rectangle (nm).
    fn rect(&self) -> Rect {
        Rect {
            min_x: self.m[0] * 1e9,
            min_y: -(self.m[3] * 1e9),
            max_x: self.m[2] * 1e9,
            max_y: -(self.m[1] * 1e9),
        }
    }

    /// Child `(di, dj)` (`y` up: `di` 1 = high `x`, `dj` 1 = high `y`),
    /// split at `x0 + 0.5·(x1 − x0)`.
    fn child(&self, di: usize, dj: usize) -> Self {
        let [x0, y0, x1, y1] = self.m;
        let xm = x0 + 0.5 * (x1 - x0);
        let ym = y0 + 0.5 * (y1 - y0);
        let (a, b) = if di == 0 { (x0, xm) } else { (xm, x1) };
        let (c, d) = if dj == 0 { (y0, ym) } else { (ym, y1) };
        Self {
            m: [a, c, b, d],
            level: self.level + 1,
            ij: [2 * self.ij[0] + di as i64, 2 * self.ij[1] + dj as i64],
        }
    }
}

/// One cell: its copper from `upper`, then split or kept. Only the layers
/// `refinable` here test their criteria (a root, or a child of a cell
/// split by its slice's own criteria; a cell made only to follow other
/// layers tests nothing). Returns per slice whether
/// the subtree is fully covered by one net ([`covered_here`] here and in
/// every cell below).
///
/// Splitting wherever any slice's criteria fire gives every slice the
/// union of the slices' criterion trees (the trees synchronised); the
/// nodes it adds are not refinable.
fn node(
    geo: Geo,
    upper: &Within,
    refinable: &[bool],
    sl: Slices,
    parent_keys: Option<&Keys>,
    out: &mut Out,
) -> Result<Vec<bool>, PolyError> {
    let (rect, level) = (geo.rect(), geo.level);
    let (here, own) = layer_pieces(upper, refinable, (&rect, geo.m, level), sl)?;
    let split = own.contains(&true);
    let me = out.nodes.len();
    if !split {
        let copper: Vec<Region> = here
            .into_iter()
            .map(|(v, _)| v.into_iter().map(|(p, _)| p).collect())
            .collect();
        let mut cell = Cell::bare((rect, geo.m), level, copper, sl.min_area);
        cell.parent_keys = parent_keys.cloned();
        let covered = covered_here(sl, &cell.forms);
        out.nodes.push(Node {
            level,
            ij: geo.ij,
            ca: vec![level; sl.count],
            cb: vec![level; sl.count],
            forms: cell.forms.clone(),
        });
        out.leaves.push(cell);
        return Ok(covered);
    }
    let copper: Vec<Region> = here
        .iter()
        .map(|(v, _)| v.iter().map(|(p, _)| p.clone()).collect())
        .collect();
    let mut cell = Cell::bare((rect, geo.m), level, copper, sl.min_area);
    cell.parent_keys = parent_keys.cloned();
    out.nodes.push(Node {
        level,
        ij: geo.ij,
        ca: vec![level; sl.count],
        cb: vec![level; sl.count],
        forms: cell.forms.clone(),
    });
    let mut covered = covered_here(sl, &cell.forms);
    let (at, first) = (out.coarse.len(), out.leaves.len());
    let mut o0 = vec![false; sl.count];
    for (l, &x) in own.iter().enumerate() {
        o0[sl.rank[l]] |= x;
    }
    let next: Vec<bool> = (0..upper.len()).map(|l| o0[sl.rank[l]]).collect();
    let keys = node_keys(&cell, sl, cell.parent_keys.as_ref())?;
    for di in 0..2 {
        for dj in [1, 0] {
            let below = node(geo.child(di, dj), &here, &next, sl, Some(&keys), out)?;
            for (c, b) in covered.iter_mut().zip(below) {
                *c &= b;
            }
        }
    }
    let [o, mut pass, forms] = slice_state(sl, &own, (&here, &cell.forms), &covered);
    shield_cavity(&keys, sl, &mut pass);
    let (below, above) = runs(&o, &pass, &forms);
    walk_writes(&mut out.nodes[me + 1..], sl, level, (below, above));
    if below | above != 0 {
        out.coarse.insert(
            at,
            Coarse {
                cell,
                below,
                above,
                leaves: [first, out.leaves.len()],
                node: me,
            },
        );
    }
    Ok(covered)
}

/// Roots `ix0..ix1 × iy0..iy1` (our rows) of `grid`, by bisecting the
/// window (each half clipped from its parent window), down to single
/// roots. Every root is a node, empty or not.
fn block(
    grid: &Grid,
    (ix0, ix1, iy0, iy1): (usize, usize, usize, usize),
    upper: &Within,
    sl: Slices,
    out: &mut Out,
) -> Result<(), PolyError> {
    if ix1 - ix0 == 1 && iy1 - iy0 == 1 {
        let all = vec![true; upper.len()];
        return node(grid.root(ix0, iy0), upper, &all, sl, None, out).map(|_| ());
    }
    let halves = if ix1 - ix0 >= iy1 - iy0 {
        let m = (ix0 + ix1) / 2;
        [(ix0, m, iy0, iy1), (m, ix1, iy0, iy1)]
    } else {
        let m = (iy0 + iy1) / 2;
        [(ix0, ix1, iy0, m), (ix0, ix1, m, iy1)]
    };
    for h in halves {
        let r = grid.rect(h.0, h.1, h.2, h.3);
        let m = grid.mbox(h.0, h.1, h.2, h.3);
        let mut w: Within = Vec::with_capacity(upper.len());
        for (copper, pads) in upper {
            let c = clip(copper, &r)?;
            w.push((
                c,
                pads.iter()
                    .copied()
                    .filter(|p| keeps(m, p.centre))
                    .collect(),
            ));
        }
        block(grid, h, &w, sl, out)?;
    }
    Ok(())
}

/// How many roots span `n` root sides: the nearest whole number over the
/// board box, and enough to cover the copper's box without a window.
fn root_count(n: f64, window: bool) -> usize {
    let n = if window { n.round() } else { n.ceil() };
    (n as usize).max(1)
}

/// The cells of `layers`, root rows bisected in parallel on `threads`. The
/// root grid tiles `window` (the board outline's box, nm), else the
/// copper's box: the nearest whole number of roots of [`ROOT_CELL`] per
/// axis, sized to tile it exactly, copper outside a window left out.
///
/// # Errors
/// A polygon boolean fails.
pub fn build(layers: &[Layer], threads: usize, window: Option<Rect>) -> Result<Cells, PolyError> {
    let copper = layers
        .iter()
        .filter_map(|l| bbox(&l.copper))
        .reduce(|a, b| a.union(&b))
        .ok_or(PolyError)?;
    // the outline's box alone
    let b = window.unwrap_or(copper);
    // without a window the root grid fits the copper's box: as many roots
    // as cells of ROOT_CELL need to cover it, sized to tile it exactly
    let target = ROOT_CELL * 1e9;
    let count = |extent: f64| root_count(extent / target, window.is_some());
    let nx = count(b.max_x - b.min_x);
    let ny = count(b.max_y - b.min_y);
    let grid = Grid::of(&b, nx, ny);
    let mut names: Vec<&str> = Vec::new();
    for l in layers {
        if !names.contains(&l.slice.as_str()) {
            names.push(&l.slice);
        }
    }
    let rank: Vec<usize> = layers
        .iter()
        .map(|l| names.iter().position(|s| *s == l.slice).unwrap_or(0))
        .collect();
    // the floor is from the board extents
    let min_area = min_area(&window.unwrap_or(copper));
    let sl = Slices {
        rank: &rank,
        count: names.len(),
        min_area,
    };
    let layer_boxes: Vec<Vec<Option<Rect>>> = layers
        .iter()
        .map(|l| l.copper.iter().map(poly_box).collect())
        .collect();
    // bands of root rows, each clipped directly from `layers` without cloning the whole board
    let band = ny.div_ceil(threads.max(1) * 4).max(1);
    let bands: Vec<(usize, usize)> = (0..ny)
        .step_by(band)
        .map(|y| (y, (y + band).min(ny)))
        .collect();
    let parts = crate::pool::par_map_items(&bands, threads, &|&(y0, y1)| {
        let r = int_box(&grid.rect(0, nx, y0, y1));
        let m = grid.mbox(0, nx, y0, y1);
        let mut w: Within = Vec::with_capacity(layers.len());
        for (l, boxes) in layers.iter().zip(&layer_boxes) {
            let mut clipped = Vec::new();
            for (p, b) in l.copper.iter().zip(boxes) {
                if b.is_some_and(|b| b.intersects(&r)) {
                    clip_one_poly(p, &r, &mut clipped);
                }
            }
            w.push((
                clipped,
                l.pads
                    .iter()
                    .copied()
                    .filter(|p| keeps(m, p.centre))
                    .collect(),
            ));
        }
        let mut out = Out::default();
        block(&grid, (0, nx, y0, y1), &w, sl, &mut out)?;
        Ok(out)
    });
    let mut all = Out::default();
    for p in parts {
        all.append(p?);
    }
    let coarse = owners(std::mem::take(&mut all.coarse), &all.nodes, sl.count);
    Ok(Cells {
        leaves: all.leaves,
        coarse,
        min_area,
        nodes: all.nodes,
        rank,
    })
}

/// `coarse` without its nested runs: a run nested in a coarser run of the
/// same slices changes nothing (every write is a min), so its bits are
/// dropped, and a coarse cell left with none with them; each coarse cell
/// left is an owner.
fn owners(coarse: Vec<Coarse>, nodes: &[Node], count: usize) -> Vec<Coarse> {
    let mut out = Vec::with_capacity(coarse.len());
    for mut c in coarse {
        let n = &nodes[c.node];
        for s in 0..count.min(64) {
            if n.cb[s] < n.level {
                c.below &= !(1u64 << s);
            }
            if n.ca[s] < n.level {
                c.above &= !(1u64 << s);
            }
        }
        if c.below | c.above != 0 {
            out.push(c);
        }
    }
    out
}

impl Cells {
    /// Drops polygon, conductance, coarse-cell and tree-node payloads that
    /// are no longer needed once ports are built, retaining only each leaf's
    /// box and level for `Circuit` construction and `locate` / `Finder`.
    pub(crate) fn trim_for_circuit(&mut self) {
        for c in &mut self.leaves {
            c.copper = Vec::new();
            c.g = Vec::new();
            c.len = Vec::new();
            c.area = Vec::new();
            c.forms = Vec::new();
            c.parent_keys = None;
        }
        self.coarse = Vec::new();
        self.nodes = Vec::new();
    }
}

#[cfg(test)]
mod tests;
