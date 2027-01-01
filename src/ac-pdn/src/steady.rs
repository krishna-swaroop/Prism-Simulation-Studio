//! The copper of two nets as a circuit of small currents, for frequencies at
//! which current goes through the foils and not on their faces.
//!
//! The mesh is the direct current engine's ([`peec_loop::dcmesh`]): its
//! branches, each a flat piece of foil or a barrel's wall. A part is a current
//! across the gap between its pads, in the plane of their copper and with no loss
//! of its own, as the fields ([`crate::sheet`]) have it: it crosses the bare gap
//! between the two nets only. The pads, and a pour that runs on under the part,
//! are copper like any other. [`crate::slow`] solves the circuit.

use board_model::model::{BoardModel, ContactKind};
use board_model::poly::{Rect, polygon_bounds};
use dc_grid::circuit::Plating;
use dc_grid::cutcell::{cell_rect, children};
use dc_grid::grid::{Descriptor, align};
use dc_grid::mesh::{
    Mesh, MeshOptions, PadAssociation, PadContact, ViaContact, build_refined, shared_grid,
};
use dc_grid::refine::Refinement;
use peec_loop::dcmesh;
use peec_loop::kernel::{Axis, Bar, Element};
use peec_loop::multiport::Skin;
use peec_loop::region::{NM, Window, cropped};
use pi_board::material::Stack;
use sim_numerics::Complex64;
use std::collections::{BTreeMap, BTreeSet};

use crate::material::Series;
use crate::policy::{COPPER_SIGMA, COPPER_THICKNESS, PLATING_M};

mod barrels;
#[cfg(test)]
mod known;

/// Smallest cell, at the parts' pads (m), and halvings from the largest.
const FINEST: f64 = 0.1e-3;
const LEVELS: u8 = 4;
/// A cell may be as wide as this share of its way to the nearest pad.
const GROWS: f64 = 0.3;
/// The same for a cell at a barrel, which current goes round.
const ROUND: f64 = 0.1;
/// Sheets each foil is taken as, so that its current can keep to one face.
const SHEETS: usize = 2;
/// Lowering tolerance (nm).
const TOLERANCE: f64 = 1e3;

/// A piece of current from node `a` to node `b`.
#[derive(Clone, Debug)]
pub struct Link {
    pub a: usize,
    pub b: usize,
    pub r: f64,
    pub element: Option<Element>,
    /// How current crowds to the face of its foil or plating; none for a
    /// part's own.
    pub skin: Option<Inner>,
}

/// The field inside a foil or a barrel's plating.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inner {
    pub skin: Skin,
    /// The flux inside that its element counts already, in `μ₀t` per ampere
    /// a metre: half for a sheet at mid-height, a third for a tube of even
    /// current.
    pub counted: f64,
}

impl Inner {
    /// Series impedance over the resistance at `w` (rad/s), less what the
    /// element has. The field of a current on one face is `τ coth τ`; at low
    /// frequency what is left, a sixth less than at mid-height, is right
    /// whatever field there is on either face.
    #[must_use]
    pub fn factor(&self, w: f64) -> Complex64 {
        self.skin.factor(w) - Complex64::new(0.0, w * self.skin.tau() * self.counted)
    }
}

/// The copper of two nets and the parts between them.
#[derive(Clone, Debug)]
pub struct Circuit {
    pub links: Vec<Link>,
    pub nodes: usize,
    /// Per part the node its current enters the first net at, and that at
    /// which it leaves the second.
    pub parts: Vec<[usize; 2]>,
    /// Copper at each node (m²): the current between the nets leaves each all
    /// over it.
    pub area: Vec<f64>,
    /// Copper of the two nets that face each other: the area (m²) and what
    /// lies between.
    pub facing: Vec<(Stack, f64)>,
    /// The thickest foil (m).
    pub thickest: f64,
}

/// Skin depths in the thickest copper up to which the circuit's sheets tell
/// how current keeps to its faces.
const DEPTHS: f64 = 2.0;

impl Circuit {
    /// The highest frequency (Hz) the circuit's foils are fine enough for.
    #[must_use]
    pub fn top(&self) -> f64 {
        holds_to(self.thickest)
    }

    /// The impedance at `w` (rad/s) between the two nets as the capacitor
    /// they are; none if they nowhere face.
    #[must_use]
    pub fn common(&self, w: f64) -> Option<Complex64> {
        let all = self.facing.iter().map(|(s, area)| s.shunt(w) * area);
        all.reduce(|a, b| a + b).map(|v| v.inv())
    }
}

/// The frequency (Hz) up to which the circuit tells foil this thick (m).
#[must_use]
pub fn holds_to(thickest: f64) -> f64 {
    let depth = thickest / DEPTHS;
    1.0 / (std::f64::consts::PI * crate::policy::MU0 * COPPER_SIGMA * depth * depth)
}

/// Where a pad is.
#[derive(Clone, Copy)]
struct Site {
    middle: [f64; 3],
    /// Half its width each way (m).
    half: [f64; 2],
    /// Of its foil (ohm per square).
    sheet: f64,
}

/// A pad.
struct Pad {
    /// Its copper, and what goes on from it towards the pads across from it.
    spread: Vec<Piece>,
    site: Site,
}

/// An unknown's copper.
#[derive(Clone, Copy)]
struct Piece {
    unknown: u32,
    at: [f64; 2],
    /// Its box, the lower corner and the upper.
    within: [[f64; 2]; 2],
}

/// The copper of `nets` with `parts` on it, that inside `area` (m) if there
/// is one. `None`: some part has no way to another.
///
/// # Errors
/// A bundle or mesh that fails, named.
pub fn circuit(
    bundle: &[u8],
    nets: (&str, &str),
    parts: &[String],
    area: Option<[[f64; 2]; 2]>,
) -> Result<Option<Circuit>, String> {
    let t0 = std::time::Instant::now();
    let bundle = prism_bundle::EngineBundle::open(bundle).map_err(text)?;
    let geometry = bundle.geometry().map_err(text)?;
    let both: BTreeSet<String> = [nets.0.to_string(), nets.1.to_string()].into();
    let (model, _) = board_model::planes::build(&geometry, &both, TOLERANCE).map_err(text)?;
    let mut model = match area {
        None => model,
        Some([lo, hi]) => {
            let window = Window {
                nets: vec![nets.0, nets.1],
                area: Rect {
                    min_x: lo[0] * NM,
                    min_y: lo[1] * NM,
                    max_x: hi[0] * NM,
                    max_y: hi[1] * NM,
                },
                core: Vec::new(),
                pad_slices: Vec::new(),
                sites: &[],
                budget: usize::MAX,
            };
            cropped(&model, &window).map_err(text)?.0
        }
    };
    // a stackup that leaves a foil's thickness out must not lose its skin
    for c in &mut model.conductors {
        c.thickness_m.get_or_insert(COPPER_THICKNESS);
    }
    tell(t0, "copper");
    let Some((mut out, mesh)) = assembled(&model, nets, parts)? else {
        return Ok(None);
    };
    if !out.whole()? {
        return Ok(None);
    }
    out.facing = facing(&geometry, &model, &mesh)?;
    let foils = model.conductors.iter().filter_map(|c| c.thickness_m);
    out.thickest = foils.fold(0.0, f64::max);
    Ok(Some(out))
}

/// The circuit of `model` with `parts` across `nets`, and its mesh. `None`: a
/// part has a net without a pad.
fn assembled(
    model: &BoardModel,
    nets: (&str, &str),
    parts: &[String],
) -> Result<Option<(Circuit, Mesh)>, String> {
    let t0 = std::time::Instant::now();
    let mine = |key: &str| -> Option<usize> {
        parts.iter().position(|p| {
            if p.contains('.') {
                p.split('+').any(|x| x == key)
            } else {
                key.split('.').next() == Some(p.as_str())
            }
        })
    };
    // the pads of each part, on the one net and on the other
    let mut boxes: Vec<(usize, usize, Rect)> = Vec::new();
    let mut found: Vec<[BTreeMap<String, Site>; 2]> =
        parts.iter().map(|_| Default::default()).collect();
    for plane in &model.planes {
        let z = -model
            .conductor(&plane.slice_key)
            .map_or(0.0, |c| c.mid_depth_m);
        let thick = model.conductor(&plane.slice_key);
        let thick = thick.and_then(|c| c.thickness_m);
        let sheet = 1.0 / (COPPER_SIGMA * thick.unwrap_or(COPPER_THICKNESS));
        for c in &plane.contacts {
            let ContactKind::Pad(key) = &c.kind else {
                continue;
            };
            let Some(n) = mine(key) else { continue };
            let b = c.bounds;
            let middle = [
                0.5 * (b.min_x + b.max_x) / NM,
                0.5 * (b.min_y + b.max_y) / NM,
                z,
            ];
            let half = [
                0.5 * (b.max_x - b.min_x) / NM,
                0.5 * (b.max_y - b.min_y) / NM,
            ];
            let side = usize::from(plane.net_key != nets.0);
            boxes.push((n, side, b));
            // of a drilled pad the first slice
            found[n][side].entry(key.clone()).or_insert(Site {
                middle,
                half,
                sheet,
            });
        }
    }
    let walls: Vec<Rect> = model
        .barrels
        .iter()
        .filter_map(|b| Some(b.wall.as_ref()?.bounds))
        .collect();
    let boxes: Vec<(Rect, f64)> = boxes
        .into_iter()
        .map(|(n, side, b)| (b, finest(found[n][side].len())))
        .collect();
    let mesh = cut(model, &boxes, &walls)?;
    tell(t0, "mesh");
    let sheet = |key: &str| {
        let t = model.conductor(key).and_then(|c| c.thickness_m);
        1.0 / (COPPER_SIGMA * t.unwrap_or(COPPER_THICKNESS))
    };
    let sheets: Vec<f64> = model.planes.iter().map(|p| sheet(&p.slice_key)).collect();
    let plating = Plating {
        default_thickness_m: PLATING_M,
        override_thickness_m: None,
        resistivity_ohm_m: 1.0 / COPPER_SIGMA,
    };
    let depths = model
        .conductors
        .iter()
        .map(|c| (c.key.clone(), c.mid_depth_m))
        .collect();
    let net = dcmesh::extract(model, &mesh, &sheets, &plating, &depths).map_err(text)?;
    let pieces = pieces(&mesh);
    let mut pads: Vec<[Vec<Pad>; 2]> = Vec::new();
    for sides in found {
        let one = |side: BTreeMap<String, Site>| -> Vec<Pad> {
            let all = side.into_iter().filter_map(|(key, site)| {
                let on = mesh.pad_spread.get(&key)?.iter();
                let spread = on.map(|&(u, _)| pieces[u as usize]);
                let spread: Vec<_> = spread.collect();
                (!spread.is_empty()).then_some(Pad { spread, site })
            });
            all.collect()
        };
        pads.push(sides.map(one));
    }
    onwards(&mesh, &pieces, &mut pads);
    if pads.iter().flatten().any(Vec::is_empty) {
        return Ok(None);
    }
    let out = joined((model, &mesh, &plating), &net, &pads)?;
    Ok(Some((out, mesh)))
}

/// Where each unknown's copper is.
fn pieces(mesh: &Mesh) -> Vec<Piece> {
    let none = Piece {
        unknown: 0,
        at: [0.0; 2],
        within: [[f64::INFINITY; 2], [f64::NEG_INFINITY; 2]],
    };
    let mut out = vec![none; mesh.unknowns as usize];
    let mut area = vec![0.0; out.len()];
    for (f, &u) in mesh.fragments.iter().zip(&mesh.unknown_of) {
        let to = &mut out[u as usize];
        to.unknown = u;
        area[u as usize] += f.area_m2;
        let own = f.outline.as_ref().and_then(polygon_bounds);
        let r = own.unwrap_or_else(|| cell_rect(&mesh.grid, f.level, f.cell));
        let (lo, hi) = ([r.min_x, r.min_y], [r.max_x, r.max_y]);
        for k in 0..2 {
            to.at[k] += f.area_m2 * f.point_m[k];
            to.within[0][k] = to.within[0][k].min(lo[k] / NM);
            to.within[1][k] = to.within[1][k].max(hi[k] / NM);
        }
    }
    for (p, a) in out.iter_mut().zip(area) {
        p.at = p.at.map(|x| x / a);
    }
    out
}

/// Adds to each pad the copper that goes on from it under the part.
fn onwards(mesh: &Mesh, pieces: &[Piece], parts: &mut [[Vec<Pad>; 2]]) {
    let mut of: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (f, &u) in mesh.unknown_of.iter().enumerate() {
        of.entry(u).or_default().push(f);
    }
    for pads in parts {
        for (i, j) in pairs(pads) {
            let Some(way) = Way::new(&pads[0][i].site, &pads[1][j].site) else {
                continue;
            };
            for (side, k) in [(0, i), (1, j)] {
                let pad = &mut pads[side][k];
                let mut met: BTreeSet<u32> = pad.spread.iter().map(|x| x.unknown).collect();
                let mut next: Vec<u32> = met.iter().copied().collect();
                while let Some(u) = next.pop() {
                    let near = of.get(&u).into_iter().flatten();
                    for n in near.flat_map(|&f| &mesh.neighbours[f]) {
                        let v = mesh.unknown_of[n.other as usize];
                        let piece = pieces[v as usize];
                        if way.has(piece.at) && met.insert(v) {
                            pad.spread.push(piece);
                            next.push(v);
                        }
                    }
                }
            }
        }
    }
}

/// The place between two pads that face each other.
struct Way {
    /// Axis from one to the other.
    along: usize,
    /// From one pad's edge to the other's, and across as wide as both.
    ends: [f64; 2],
    sides: [f64; 2],
}

impl Way {
    /// `None` for pads at a slant.
    fn new(p: &Site, q: &Site) -> Option<Self> {
        let edge = |s: &Site, k: usize, up: f64| s.middle[k] + up * s.half[k];
        let shared = |k: usize| {
            [
                edge(p, k, -1.0).max(edge(q, k, -1.0)),
                edge(p, k, 1.0).min(edge(q, k, 1.0)),
            ]
        };
        let (x, y) = (shared(0), shared(1));
        let along = usize::from(x[0] < x[1]);
        let (gap, sides) = if along == 0 { (x, y) } else { (y, x) };
        (sides[0] < sides[1] && gap[0] >= gap[1]).then_some(Self {
            along,
            ends: [gap[1], gap[0]],
            sides,
        })
    }

    fn beside(&self, x: [f64; 2]) -> bool {
        let y = x[1 - self.along];
        self.sides[0] < y && y < self.sides[1]
    }

    fn has(&self, x: [f64; 2]) -> bool {
        let y = x[self.along];
        self.beside(x) && self.ends[0] < y && y < self.ends[1]
    }
}

/// Copper of the two nets that sees the other's, no copper between.
fn facing(
    geometry: &prism_geometry::Geometry<'_>,
    model: &BoardModel,
    mesh: &Mesh,
) -> Result<Vec<(Stack, f64)>, String> {
    let places = barrels::Places::new(mesh);
    let on = |slice: &str| -> Vec<usize> {
        let of = |p: &usize| model.planes[*p].slice_key == slice;
        (0..model.planes.len()).filter(of).collect()
    };
    let slices: Vec<Vec<usize>> = model.conductors.iter().map(|c| on(&c.key)).collect();
    let mut areas: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for f in &mesh.fragments {
        let upper = f.plane as usize;
        let here = slices.iter().position(|s| s.contains(&upper));
        let at = f.centroid_m.map(|x| x * NM);
        let below = slices.iter().skip(here.unwrap_or(slices.len()) + 1);
        if let Some(k) = below.filter_map(|s| places.nearest(s, at)).next() {
            let lower = mesh.fragments[k].plane as usize;
            if model.planes[lower].net_key != model.planes[upper].net_key {
                *areas.entry((upper, lower)).or_default() += f.area_m2;
            }
        }
    }
    let layers: Vec<(String, String)> = model
        .planes
        .iter()
        .map(|p| (p.slice_key.clone(), p.net_key.clone()))
        .collect();
    let one = |((u, l), area): ((usize, usize), f64)| {
        let pair = [layers[u].clone(), layers[l].clone()];
        let gap = pi_board::layers::gaps_of(geometry, &model.conductors, &pair)?;
        let gap = gap.into_iter().next().ok_or("layers in one plane")?;
        Ok((gap.stack, area))
    };
    areas.into_iter().map(one).collect()
}

/// The smallest cell (m) at each of a part's `pads` pads on a net: of many
/// each has little of the current, and its own surroundings count for less.
fn finest(pads: usize) -> f64 {
    match pads {
        0..4 => FINEST,
        4..16 => 2.0 * FINEST,
        _ => 4.0 * FINEST,
    }
}

/// The mesh, fine at the parts' pads and wider away from them.
fn cut(model: &BoardModel, boxes: &[(Rect, f64)], walls: &[Rect]) -> Result<Mesh, String> {
    let base = FINEST * f64::from(1_u32 << LEVELS);
    let area: f64 = model.planes.iter().map(|p| p.bounds.area() / NM / NM).sum();
    let options = MeshOptions {
        budget: (area / (base * base)).ceil().max(1.0) as u64,
        accuracy_level: 8,
        pads: PadAssociation::Majority,
        vias: ViaContact::Apart,
        contact: PadContact::Distributed,
    };
    let (grid, _, _) = shared_grid(model, &options).map_err(text)?;
    let splits = |level: u8, cell: [i64; 2]| {
        let r = cell_rect(&grid, level, cell);
        let wide = r.max_x - r.min_x;
        if level >= LEVELS || wide <= FINEST * NM {
            return false;
        }
        let at_wall = walls.iter().any(|w| peec_loop::region::gap(w, &r) <= 0.0);
        let grows = if at_wall { ROUND } else { GROWS };
        boxes.iter().any(|(b, finest)| {
            let away = peec_loop::region::gap(b, &r).max(finest * NM);
            wide > finest * NM && wide > grows * away
        })
    };
    let mut refined = Refinement::default();
    for (p, plane) in model.planes.iter().enumerate() {
        let p = u32::try_from(p).unwrap_or(u32::MAX);
        let mut stack = background(&grid, &plane.bounds);
        while let Some((level, cell)) = stack.pop() {
            if splits(level, cell) {
                refined.split(p, level, cell);
                stack.extend(children(cell).map(|c| (level + 1, c)));
            }
        }
    }
    refined.balance(1);
    build_refined(model, &options, refined).map_err(text)
}

fn background(grid: &Descriptor, b: &Rect) -> Vec<(u8, [i64; 2])> {
    let w = align(
        grid,
        [b.min_x / NM, b.min_y / NM],
        [b.max_x / NM, b.max_y / NM],
    );
    let columns = w.ix0..w.ix0 + w.nx;
    columns
        .flat_map(|x| (w.iy0..w.iy0 + w.ny).map(move |y| (0, [x, y])))
        .collect()
}

fn find(up: &mut [usize], mut x: usize) -> usize {
    while up[x] != x {
        up[x] = up[up[x]];
        x = up[x];
    }
    x
}

/// The mesh's branches and the parts.
fn joined(
    (model, mesh, plating): (&BoardModel, &Mesh, &Plating),
    net: &dcmesh::Extracted,
    pads: &[[Vec<Pad>; 2]],
) -> Result<Circuit, String> {
    // a hanging face's correction is no current of its own: a negative
    // resistance in a loop would drive one
    let real = net.net.branches.iter().enumerate().filter(|b| b.1.r > 0.0);
    let mut out = Circuit {
        links: real
            .map(|(k, b)| Link {
                a: b.nodes[0],
                b: b.nodes[1],
                r: b.r,
                element: b.element,
                skin: net.skins[k].map(|skin| Inner {
                    skin,
                    counted: match net.origins[k] {
                        dcmesh::Origin::Barrel { .. } => 1.0 / 3.0,
                        _ => 0.5,
                    },
                }),
            })
            .collect(),
        nodes: net.net.nodes,
        parts: Vec::new(),
        area: vec![0.0; net.net.nodes],
        facing: Vec::new(),
        thickest: 0.0,
    };
    for (f, &u) in mesh.fragments.iter().zip(&mesh.unknown_of) {
        out.area[u as usize] += f.area_m2;
    }
    let origins = net.net.branches.iter().zip(&net.origins);
    for (k, (_, origin)) in origins.filter(|b| b.0.r > 0.0).enumerate() {
        if let dcmesh::Origin::Link { from, to, side } = origin {
            let at = |f: u32| mesh.fragments[f as usize].point_m;
            out.aside(k, (at(*from), at(*to)), usize::from(side.is_x()))?;
        }
    }
    out.barrels(model, mesh, plating)?;
    for sides in pads {
        out.part(sides)?;
    }
    out.area.resize(out.nodes, 0.0);
    out.layered(SHEETS)?;
    Ok(out)
}

/// Resistance of what has none of its own, over that of copper.
const NONE: f64 = 1e-3;
/// Resistance of the way from a piece of copper to a barrel (ohm): the mesh
/// has it.
const LEAD: f64 = 1e-6;

/// Ends no farther to one side of each other than this (m) are taken as
/// opposite.
const ASIDE: f64 = 1e-6;
/// Nor do those that lie less to one side than this share of their distance.
const BESIDE: f64 = 0.02;

impl Circuit {
    /// A sheet from `node` along axis `o`, from `from` to `to` (m) there,
    /// around `middle` on the other and `wide` across: the node at its end.
    fn across(
        &mut self,
        node: usize,
        (o, from, to): (usize, f64, f64),
        (middle, wide, z): (f64, f64, f64),
        r: f64,
    ) -> Result<usize, String> {
        if (to - from).abs() < ASIDE {
            return Ok(node);
        }
        let (mut min, mut max) = ([0.0, 0.0, z], [0.0, 0.0, z]);
        (min[o], max[o]) = (from.min(to), from.max(to));
        (min[1 - o], max[1 - o]) = (middle - 0.5 * wide, middle + 0.5 * wide);
        let end = self.nodes;
        self.nodes += 1;
        // along the positive axis
        let (a, b) = if to > from { (node, end) } else { (end, node) };
        self.links.push(Link {
            a,
            b,
            r,
            element: Some(
                Bar::new(min, max, [Axis::X, Axis::Y][o])
                    .map_err(text)?
                    .into(),
            ),
            skin: None,
        });
        Ok(end)
    }

    /// From the copper `node` stands for to a strip of a barrel's wall.
    fn leads(
        &mut self,
        node: usize,
        (from, to): ([f64; 2], [f64; 2]),
        (z, wide): (f64, f64),
    ) -> Result<usize, String> {
        let turn = self.across(node, (0, from[0], to[0]), (from[1], wide, z), LEAD)?;
        self.across(turn, (1, from[1], to[1]), (to[0], wide, z), LEAD)
    }

    /// Link `k` leads from one point to another that lies to one side too, on
    /// axis `o`: that way has its flux as well. Left out, a loop would not
    /// close, and read low by what is missing.
    fn aside(
        &mut self,
        k: usize,
        (from, to): ([f64; 2], [f64; 2]),
        o: usize,
    ) -> Result<(), String> {
        let Some(Element::Bar(bar)) = self.links[k].element else {
            return Ok(());
        };
        let c = 1 - o;
        if (to[o] - from[o]).abs() < BESIDE * bar.extent(c) {
            return Ok(());
        }
        let place = (
            0.5 * (from[c] + to[c]),
            bar.extent(c).max(ASIDE),
            bar.centre()[2],
        );
        let r = self.links[k].r * NONE;
        let (end, next) = (self.links[k].b, self.nodes);
        // from the link's own end on, turned round: the new node is the link's
        if self.across(end, (o, to[o], from[o]), place, r)? == next {
            self.links[k].b = next;
        }
        Ok(())
    }

    /// Each piece of foil as `n` sheets that share its ends.
    fn layered(&mut self, n: usize) -> Result<(), String> {
        if n < 2 {
            return Ok(());
        }
        let mut out = Vec::new();
        for l in self.links.drain(..) {
            let flat = |e: &Bar| e.axis() != Axis::Z;
            let bar = l
                .element
                .filter(|e| matches!(e, Element::Bar(b) if flat(b)));
            let foil = l.skin;
            let (Some(Element::Bar(b)), Some(inner)) = (bar, foil) else {
                out.push(l);
                continue;
            };
            // mu0 sigma t^2 and r w / l = 1 / (sigma t)
            let t = (inner.skin.tau() / (crate::policy::MU0 * COPPER_SIGMA)).sqrt();
            let (c, axis) = (b.centre(), b.axis());
            let half = [0, 1, 2].map(|k| 0.5 * b.extent(k));
            for k in 0..n {
                let z = c[2] + ((k as f64 + 0.5) / n as f64 - 0.5) * t;
                let lo = [c[0] - half[0], c[1] - half[1], z];
                let hi = [c[0] + half[0], c[1] + half[1], z];
                out.push(Link {
                    a: l.a,
                    b: l.b,
                    r: l.r * n as f64,
                    element: Some(Bar::new(lo, hi, axis).map_err(text)?.into()),
                    skin: Some(Inner {
                        skin: Skin::sheet(t / n as f64, n as f64 / (COPPER_SIGMA * t)),
                        counted: 0.5,
                    }),
                });
            }
        }
        self.links = out;
        Ok(())
    }

    /// Whether every part has a way to every other.
    fn whole(&self) -> Result<bool, String> {
        let root = self.pieces();
        let roots = self.parts[0].map(|x| root[x]);
        if roots[0] == roots[1] {
            return Err("the two nets touch".into());
        }
        let on = |p: &[usize; 2]| root[p[0]] == roots[0] && root[p[1]] == roots[1];
        Ok(self.parts.iter().all(on))
    }

    /// Per node the first node of the copper it is on.
    #[must_use]
    pub fn pieces(&self) -> Vec<usize> {
        let mut up: Vec<usize> = (0..self.nodes).collect();
        for l in &self.links {
            let (a, b) = (find(&mut up, l.a), find(&mut up, l.b));
            up[a.max(b)] = a.min(b);
        }
        (0..self.nodes).map(|x| find(&mut up, x)).collect()
    }

    /// Adds a part by its pads on the first net and on the second.
    fn part(&mut self, pads: &[Vec<Pad>; 2]) -> Result<(), String> {
        let hubs = [self.nodes, self.nodes + 1];
        self.nodes += 2;
        self.parts.push(hubs);
        for (i, j) in pairs(pads) {
            self.bridge((&pads[0][i], &pads[1][j]), hubs)?;
        }
        Ok(())
    }

    /// The part between pad `p` of the first net and `q` of the second: from
    /// the middle of the gap a current into each cell at the edge of its copper,
    /// as wide as what the cell shows of that edge. From there to the cell's own
    /// point it goes through its copper.
    fn bridge(&mut self, (p, q): (&Pad, &Pad), hubs: [usize; 2]) -> Result<(), String> {
        let gap = |c: usize| {
            (p.site.middle[c] - q.site.middle[c]).abs() - p.site.half[c] - q.site.half[c]
        };
        let way = Way::new(&p.site, &q.site);
        let c = way
            .as_ref()
            .map_or(usize::from(gap(1) > gap(0)), |w| w.along);
        let sign = (p.site.middle[c] - q.site.middle[c]).signum();
        let z = 0.5 * (p.site.middle[2] + q.site.middle[2]);
        let sides = |pad: &Pad| {
            let own = [-1.0, 1.0].map(|k| pad.site.middle[1 - c] + k * pad.site.half[1 - c]);
            way.as_ref().map_or(own, |w| w.sides)
        };
        let shown =
            [(p, -sign), (q, sign)].map(|(pad, to)| shown(&pad.spread, (c, to), sides(pad)));
        let edge = |k: usize| {
            let wide: f64 = shown[k].iter().map(Shown::wide).sum();
            let at = shown[k].iter().map(|s| s.edge * s.wide());
            at.sum::<f64>() / wide
        };
        let middle = 0.5 * (edge(0) + edge(1));
        for (k, (pad, to)) in [(p, -sign), (q, sign)].into_iter().enumerate() {
            for s in &shown[k] {
                // the middle lies beyond the edge, if the edge is straight
                let far = (to * (middle - s.at)).max(0.1 * FINEST);
                let from = middle - to * far;
                let (mut min, mut max) = ([0.0, 0.0, z], [0.0, 0.0, z]);
                (min[c], max[c]) = (from.min(middle), from.max(middle));
                (min[1 - c], max[1 - c]) = (s.sides[0], s.sides[1]);
                // along the positive axis
                let (a, b) = (s.unknown as usize, hubs[k]);
                let (a, b) = if to > 0.0 { (a, b) } else { (b, a) };
                let through = (to * (s.edge - s.at)).max(0.0);
                self.links.push(Link {
                    a,
                    b,
                    r: pad.site.sheet * (through + NONE * far) / s.wide(),
                    element: Some(
                        Bar::new(min, max, [Axis::X, Axis::Y][c])
                            .map_err(text)?
                            .into(),
                    ),
                    skin: None,
                });
            }
        }
        Ok(())
    }
}

/// What a cell shows of its copper's edge.
struct Shown {
    unknown: u32,
    /// Its point and the edge, along the way across the gap.
    at: f64,
    edge: f64,
    /// From where to where it is the first.
    sides: [f64; 2],
}

impl Shown {
    fn wide(&self) -> f64 {
        self.sides[1] - self.sides[0]
    }
}

/// Of `pieces` what is seen along axis `c` from `to` (1: from above) between
/// two `sides`.
fn shown(pieces: &[Piece], (c, to): (usize, f64), sides: [f64; 2]) -> Vec<Shown> {
    let front = |p: &Piece| p.within[usize::from(to > 0.0)][c];
    let mut all: Vec<&Piece> = pieces.iter().collect();
    all.sort_by(|a, b| (to * front(b)).total_cmp(&(to * front(a))));
    let mut free = vec![sides];
    let mut out = Vec::new();
    for p in all {
        let (lo, hi) = (p.within[0][1 - c], p.within[1][1 - c]);
        let mut left = Vec::new();
        for [a, b] in free {
            let (from, until) = (lo.max(a), hi.min(b));
            if until - from <= ASIDE {
                left.push([a, b]);
                continue;
            }
            out.push(Shown {
                unknown: p.unknown,
                at: p.at[c],
                edge: front(p),
                sides: [from, until],
            });
            left.extend(
                [[a, from], [until, b]]
                    .into_iter()
                    .filter(|x| x[1] - x[0] > ASIDE),
            );
        }
        free = left;
    }
    out
}

/// Each pad with the nearest of the other net, without a loop among them.
fn pairs(pads: &[Vec<Pad>; 2]) -> Vec<(usize, usize)> {
    let n = pads[0].len();
    let mut all: Vec<(f64, usize, usize)> = Vec::new();
    for (i, p) in pads[0].iter().enumerate() {
        for (j, q) in pads[1].iter().enumerate() {
            let d = [0, 1, 2].map(|k| p.site.middle[k] - q.site.middle[k]);
            all.push((d[0].hypot(d[1]) + d[2].abs(), i, j));
        }
    }
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut met = vec![false; n + pads[1].len()];
    let mut out = Vec::new();
    for (_, i, j) in all {
        if !(met[i] && met[n + j]) {
            (met[i], met[n + j]) = (true, true);
            out.push((i, j));
        }
    }
    out
}

fn tell(t: std::time::Instant, what: &str) {
    if std::env::var_os("TIMES").is_some() {
        eprintln!("  steady {:.2} s {what}", t.elapsed().as_secs_f64());
    }
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pad(u: u32, x: f64) -> Pad {
        Pad {
            spread: vec![Piece {
                unknown: u,
                at: [x, 0.0],
                within: [[x - 0.25e-3, -0.3e-3], [x + 0.25e-3, 0.3e-3]],
            }],
            site: Site {
                middle: [x, 0.0, 0.0],
                half: [0.25e-3, 0.3e-3],
                sheet: 0.5e-3,
            },
        }
    }

    #[test]
    fn a_part_s_current_passes_its_middle_only() -> Result<(), String> {
        let mut c = Circuit {
            links: Vec::new(),
            nodes: 2,
            parts: Vec::new(),
            area: vec![1.0; 2],
            facing: Vec::new(),
            thickest: 0.0,
        };
        c.part(&[vec![pad(0, 0.0)], vec![pad(1, 1e-3)]])?;
        let on = c.pieces();
        let [first, second] = c.parts[0];
        assert_eq!((on[0], on[1]), (on[first], on[second]));
        assert_ne!(on[0], on[1]);
        Ok(())
    }

    /// Way from `a` to `b` by the elements passed, along each axis.
    fn way(c: &Circuit, a: usize, b: usize) -> Option<[f64; 3]> {
        let mut at: BTreeMap<usize, [f64; 3]> = [(a, [0.0; 3])].into();
        for _ in 0..c.links.len() {
            for l in &c.links {
                let Some(Element::Bar(e)) = l.element else {
                    continue;
                };
                let k = [Axis::X, Axis::Y, Axis::Z]
                    .iter()
                    .position(|x| *x == e.axis())?;
                for (from, to, sign) in [(l.a, l.b, 1.0), (l.b, l.a, -1.0)] {
                    if let (Some(mut p), false) = (at.get(&from).copied(), at.contains_key(&to)) {
                        p[k] += sign * e.extent(k);
                        at.insert(to, p);
                    }
                }
            }
        }
        at.get(&b).copied()
    }

    #[test]
    fn a_link_leads_to_a_point_beside_its_axis() -> Result<(), String> {
        for (from, to) in [([0.0, 0.0], [1e-3, 0.4e-3]), ([0.0, 0.0], [1e-3, -0.4e-3])] {
            let bar = Bar::new([0.0, 0.0, 0.0], [1e-3, 0.2e-3, 0.0], Axis::X).map_err(text)?;
            let mut c = Circuit {
                links: vec![Link {
                    a: 0,
                    b: 1,
                    r: 1e-3,
                    element: Some(bar.into()),
                    skin: None,
                }],
                nodes: 2,
                parts: Vec::new(),
                area: vec![1.0; 2],
                facing: Vec::new(),
                thickest: 0.0,
            };
            c.aside(0, (from, to), 1)?;
            c.layered(2)?;
            let p = way(&c, 0, 1).ok_or("no way")?;
            assert!(
                (p[0] - to[0]).abs() < 1e-12 && (p[1] - to[1]).abs() < 1e-12,
                "{p:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_barrel_is_reached_by_way_of_its_own_side() -> Result<(), String> {
        let mut c = Circuit {
            links: Vec::new(),
            nodes: 1,
            parts: Vec::new(),
            area: vec![1.0],
            facing: Vec::new(),
            thickest: 0.0,
        };
        let end = c.leads(0, ([1e-3, 2e-3], [0.7e-3, 2.4e-3]), (0.0, 0.1e-3))?;
        let p = way(&c, 0, end).ok_or("no way")?;
        assert!(
            (p[0] + 0.3e-3).abs() < 1e-12 && (p[1] - 0.4e-3).abs() < 1e-12,
            "{p:?}"
        );
        Ok(())
    }

    #[test]
    fn every_pad_has_a_neighbour() {
        let pads = [
            vec![pad(0, 0.0), pad(1, 2e-3)],
            vec![pad(2, 1e-3), pad(3, 3e-3), pad(4, 4e-3)],
        ];
        let p = pairs(&pads);
        assert!((0..2).all(|i| p.iter().any(|x| x.0 == i)));
        assert!((0..3).all(|j| p.iter().any(|x| x.1 == j)));
    }
}
