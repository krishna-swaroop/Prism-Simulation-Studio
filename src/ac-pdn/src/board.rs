//! A rail's planes, barrels and ports from the design bundle.
//!
//! - A conductor is a plane when its net has a zone fill of at least
//!   [`MIN_PLANE_SIZE`] on that slice. Smaller copper (pads, lands, short
//!   tracks) is not a cavity; it belongs to the path from the pads to the
//!   planes ([`crate::pads`]).
//! - A barrel joins each plane of its net to the next one it meets.
//! - A port is where a part's barrels enter the plane stack: from the plane
//!   of its own net nearest the part, a post across every cavity toward the
//!   part, ending on a plane of the other net. The clearances it passes are
//!   closed, so the post drives the full cavity; the clearance itself is part
//!   of the pad path.
//! - Round holes are bridged by the field under them ([`crate::perforation`]).

use crate::assembly::via::Stitch;
use crate::assembly::{Gap, MlPost};
use crate::kernel::curve::{BoxGrid, Curve, Pt, dist};
use crate::kernel::shape::{Conductor, Role, Shape, Solid};
use crate::pads::{Copper, End, Reach, Zone, bounds};
use crate::policy::{CLOSE_MAX, MIN_HOLE, MIN_PLANE_SIZE, PLATING_M};
use pi_board as cell;
use std::collections::{BTreeMap, BTreeSet};

const NM: f64 = 1e-9;
/// Class group of a zone fill in `pi_board::copper`.
const FILL_GROUP: u32 = 3;
/// Class group of the discs that close clearances: no cut acts on it.
const DISC_GROUP: u32 = 5;
/// Directions a clearance is measured in.
const RAYS: usize = 32;
/// The smallest pad in a pour that is a port of its own (m).
const SMALLEST_PATCH: f64 = 50e-6;
/// Of those, how many must meet copper for a plane to surround a barrel.
const RAYS_MET: usize = 12;

/// The planes of a rail and its reference, and the ports on them.
pub struct Model {
    /// `(slice, net)` of each plane, top first.
    pub planes: Vec<(String, String)>,
    pub conductors: Vec<Conductor>,
    pub gaps: Vec<Gap>,
    /// Every port post.
    pub posts: Vec<MlPost>,
    /// Each port barrel's posts, in series, and the sign that makes their
    /// voltage rail minus reference.
    pub chains: Vec<Vec<(usize, f64)>>,
    /// Each part and its chains, tied at one voltage.
    pub parts: Vec<(String, Vec<usize>)>,
    pub stitches: Vec<Stitch>,
    /// Parts across the gap between two pieces of copper of one layer, by
    /// chain, whose posts are then none.
    pub strips: BTreeMap<usize, Strip>,
    /// The bridged holes ([`Model::bridge_holes`]).
    pub columns: Vec<crate::perforation::Column>,
    /// The bridged openings that are not round.
    pub openings: Vec<crate::perforation::Opening>,
    /// The copper from the parts' pads to their chains.
    pub zones: Vec<Zone>,
    /// Points along the rail's tracks that join barrels: there is no other way
    /// for its current.
    pub tracks: Vec<Pt>,
    /// The parts whose pads and barrels above the first plane are left out,
    /// and why.
    pub bare: Vec<(String, String)>,
}

/// Share of its pads' width a part's current takes: a hair outside of a pad
/// it would miss some of the voltage, which tells below 10 MHz.
const INSIDE: f64 = 0.96;

/// Lanes the current between two pads is cut into, of `pads` such pairs of a
/// part: of many each has little of the current.
fn lanes(pads: usize) -> usize {
    match pads {
        0..4 => 6,
        4..16 => 3,
        _ => 1,
    }
}

/// The current of a part across a layer's gap: from pad to pad, `width` wide.
#[derive(Clone, Copy, Debug)]
pub struct Strip {
    /// A conductor of the layer.
    pub on: usize,
    pub from: Pt,
    pub to: Pt,
    pub width: f64,
    /// Pairs of pads its part has.
    pub pairs: usize,
}

/// A drilled barrel: what it is made of and which conductors it meets.
pub struct Barrel {
    pub centre: Pt,
    pub r: f64,
    pub net: String,
    /// Conductor and the barrel's position there along its length (m).
    pub meets: BTreeMap<usize, f64>,
    /// Those of them that are planes there.
    pub planes: BTreeSet<usize>,
}

fn curve_of(c: &cell::curve::Curve) -> Curve {
    match *c {
        cell::curve::Curve::Line { a, b } => Curve::Line { a, b },
        cell::curve::Curve::Arc {
            c,
            r,
            t0,
            sweep,
            a,
            b,
        } => Curve::Arc {
            c,
            r,
            t0,
            sweep,
            a,
            b,
        },
    }
}

fn conductor_of(c: &cell::shape::Conductor) -> Conductor {
    let solid = |s: &cell::shape::Solid| Solid {
        shape: Shape::new(
            s.shape
                .loops
                .iter()
                .map(|l| l.iter().map(curve_of).collect())
                .collect(),
        ),
        role: match s.role {
            cell::shape::Role::Add => Role::Add,
            cell::shape::Role::Cut => Role::Cut,
            cell::shape::Role::Cutout => Role::Cutout,
        },
        group: s.group,
    };
    Conductor::new(c.solids.iter().map(solid).collect())
}

fn disc(centre: Pt, r: f64) -> Solid {
    Solid {
        shape: Shape::new(vec![vec![Curve::arc(
            centre,
            r,
            0.0,
            std::f64::consts::TAU,
        )]]),
        role: Role::Add,
        group: DISC_GROUP,
    }
}

fn is_plane(c: &cell::shape::Conductor) -> bool {
    c.solids.iter().any(|s| {
        let b = s.shape.bbox;
        s.group == FILL_GROUP
            && s.role == cell::shape::Role::Add
            && (b[1][0] - b[0][0]).max(b[1][1] - b[0][1]) >= MIN_PLANE_SIZE
    })
}

/// The barrels of the model's sections, joined by centre.
fn barrels(m: &cell::rail::RailModel) -> Vec<Barrel> {
    let mut out: BTreeMap<(i64, i64), Barrel> = BTreeMap::new();
    let mut sections: Vec<&cell::Stitch> = m.stitches.iter().collect();
    sections.sort_by_key(|s| (s.upper, s.lower));
    for s in sections {
        let key = s.centre.map(|x| (x / NM).round() as i64);
        let b = out.entry((key[0], key[1])).or_insert_with(|| Barrel {
            centre: s.centre,
            r: s.r,
            net: m.layers[s.upper].1.clone(),
            meets: BTreeMap::new(),
            planes: BTreeSet::new(),
        });
        let top = *b.meets.entry(s.upper).or_insert(0.0);
        b.meets.insert(s.lower, top + s.length);
    }
    out.into_values().collect()
}

/// The clearance of `c` round `p`: the largest distance from `p` to its
/// copper over the directions that meet it within [`CLOSE_MAX`]; `None`
/// where it does not surround `p`, 0 where `p` is on it.
fn clearance(c: &Conductor, p: Pt) -> Option<f64> {
    if c.contains(p) {
        return Some(0.0);
    }
    let step = 20e-6;
    let met: Vec<f64> = (0..RAYS)
        .filter_map(|k| {
            let t = std::f64::consts::TAU * (k as f64 + 0.5) / RAYS as f64;
            (1..=(CLOSE_MAX / step) as usize)
                .map(|n| n as f64 * step)
                .find(|d| c.contains([p[0] + d * t.cos(), p[1] + d * t.sin()]))
        })
        .collect();
    (met.len() >= RAYS_MET).then(|| met.into_iter().fold(0.0, f64::max))
}

/// The conductors of the other net a post crosses, going from the barrel's
/// plane `from` toward conductor `to`; the last is of net `end`.
fn crossed(
    (conductors, layers, planes): (&[Conductor], &[(String, String)], &BTreeSet<usize>),
    (b, end): (&Barrel, &str),
    (from, to): (usize, usize),
) -> Vec<(usize, f64)> {
    let between: Vec<usize> = if to < from {
        (to..from).rev().collect()
    } else {
        (from + 1..=to).collect()
    };
    let mut out: Vec<(usize, f64)> = between
        .into_iter()
        .filter(|k| planes.contains(k) && layers[*k].1 != b.net && layers[*k].0 != layers[from].0)
        .filter_map(|k| clearance(&conductors[k], b.centre).map(|r| (k, r)))
        .collect();
    let last = out.iter().rposition(|(k, _)| layers[*k].1 == end);
    out.truncate(last.map_or(0, |k| k + 1));
    out
}

/// Whether two shapes share copper.
fn touch(a: &Shape, b: &Shape) -> bool {
    if (0..2).any(|k| a.bbox[1][k] < b.bbox[0][k] || b.bbox[1][k] < a.bbox[0][k]) {
        return false;
    }
    let half = |x: &Shape, y: &Shape| {
        let mut points = x
            .loops
            .iter()
            .flatten()
            .flat_map(|c| (0..8).map(|i| c.at(f64::from(i) / 8.0)));
        points.any(|p| y.contains(p))
    };
    half(a, b) || half(b, a)
}

/// The pieces of a conductor: per added solid the number of its piece, and
/// per piece whether it holds a zone fill the size of a plane.
fn pieces(c: &Conductor) -> (Vec<Option<usize>>, Vec<bool>) {
    let added: Vec<usize> = (0..c.solids.len())
        .filter(|&i| c.solids[i].role == Role::Add)
        .collect();
    let grid = BoxGrid::new(added.iter().map(|&i| c.solids[i].shape.bbox).collect());
    let mut piece = vec![None; c.solids.len()];
    let mut planes = Vec::new();
    for &first in &added {
        if piece[first].is_some() {
            continue;
        }
        let n = planes.len();
        piece[first] = Some(n);
        let (mut queue, mut plane) = (vec![first], false);
        while let Some(i) = queue.pop() {
            plane |= is_fill(&c.solids[i]);
            for k in grid.overlapping(&c.solids[i].shape.bbox) {
                let j = added[k];
                if piece[j].is_none() && touch(&c.solids[i].shape, &c.solids[j].shape) {
                    piece[j] = Some(n);
                    queue.push(j);
                }
            }
        }
        planes.push(plane);
    }
    (piece, planes)
}

/// Points no farther apart than this tell where a track is (m).
const STEP: f64 = 0.4e-3;

/// Points from one end of a piece of track to the other.
fn along(s: &Solid) -> Vec<Pt> {
    let at: Vec<Pt> = s.shape.loops.iter().flatten().map(|c| c.at(0.0)).collect();
    let Some(&first) = at.first() else {
        return Vec::new();
    };
    let far = |from: Pt| {
        let all = at.iter().copied();
        all.max_by(|a, b| dist(from, *a).total_cmp(&dist(from, *b)))
            .unwrap_or(from)
    };
    let a = far(first);
    let b = far(a);
    let n = (dist(a, b) / STEP).ceil().max(1.0) as usize;
    let on = |i: usize| [0, 1].map(|k| a[k] + (b[k] - a[k]) * i as f64 / n as f64);
    (0..=n).map(on).collect()
}

/// Takes the pieces of conductor `k` that join two barrels or more for planes;
/// whether there are any.
fn join(c: &Conductor, (piece, plane): &mut Pieces, barrels: &[Barrel], k: usize) -> bool {
    let mut on = vec![0; plane.len()];
    for b in barrels.iter().filter(|b| b.meets.contains_key(&k)) {
        let solids = c.solids.iter().zip(piece.iter());
        let under = solids.filter(|(s, _)| s.role == Role::Add && s.shape.contains(b.centre));
        let mine: BTreeSet<usize> = under.filter_map(|(_, p)| *p).collect();
        mine.into_iter().for_each(|p| on[p] += 1);
    }
    let mut any = false;
    for (plane, _) in plane.iter_mut().zip(on).filter(|(_, n)| *n > 1) {
        *plane = true;
        any = true;
    }
    any
}

/// The pieces of a conductor that a pad is part of.
fn pieces_of(
    c: &Conductor,
    piece: &[Option<usize>],
    pad: &board_region::Region,
) -> BTreeSet<usize> {
    let held = |s: &Solid| {
        let mut rim = s.shape.loops.iter().flatten();
        rim.any(|c| board_region::contains(pad, c.at(0.5)))
            || board_region::corner(pad).is_some_and(|p| s.shape.contains(p))
    };
    let solids = c.solids.iter().zip(piece);
    solids
        .filter(|(s, _)| held(s))
        .filter_map(|(_, p)| *p)
        .collect()
}

/// A zone fill the size of a plane.
fn is_fill(s: &Solid) -> bool {
    let b = s.shape.bbox;
    s.group == FILL_GROUP
        && s.role == Role::Add
        && (b[1][0] - b[0][0]).max(b[1][1] - b[0][1]) >= MIN_PLANE_SIZE
}

/// A layer's planes with the pieces of copper that some pads are part of.
fn with_pads(
    c: &Conductor,
    (piece, _): &Pieces,
    (planes, pads): (&Conductor, &[&board_region::Region]),
) -> Conductor {
    let all = || c.solids.iter().zip(piece);
    let mine: BTreeSet<usize> = pads
        .iter()
        .flat_map(|pad| pieces_of(c, piece, pad))
        .collect();
    let mut solids = planes.solids.clone();
    let there = |s: &Solid| planes.solids.iter().any(|o| o.shape.bbox == s.shape.bbox);
    let more = all().filter(|(s, p)| p.is_some_and(|p| mine.contains(&p)) && !there(s));
    solids.extend(more.map(|(s, _)| s.clone()));
    Conductor::new(solids)
}

/// The copper a pad is part of: its barrels on that copper, those in the
/// pad alone where there are any, and whether the copper is a plane.
fn reached(
    (barrels, conductors, parts): (&[Barrel], &[Conductor], &[Pieces]),
    k: usize,
    pad: &board_region::Region,
) -> (Vec<usize>, bool) {
    let on = |b: &Barrel| b.meets.contains_key(&k);
    let inside: Vec<usize> = (0..barrels.len())
        .filter(|&i| on(&barrels[i]) && board_region::contains(pad, barrels[i].centre))
        .collect();
    let (piece, planes) = &parts[k];
    let solids = &conductors[k].solids;
    let mine = pieces_of(&conductors[k], piece, pad);
    let pour = mine.iter().any(|&p| planes[p]);
    if !inside.is_empty() || pour {
        return (inside, pour);
    }
    let on_mine = |b: &Barrel| {
        let mut own = solids.iter().zip(piece);
        own.any(|(s, p)| p.is_some_and(|p| mine.contains(&p)) && s.shape.contains(b.centre))
    };
    let joined = (0..barrels.len())
        .filter(|&i| on(&barrels[i]) && on_mine(&barrels[i]))
        .collect();
    (joined, false)
}

type Pieces = (Vec<Option<usize>>, Vec<bool>);

/// Pad copper as the board reader gives it (nm).
mod board_region {
    use super::{NM, Pt};
    pub type Region = Vec<Vec<Vec<[f64; 2]>>>;

    pub fn contains(r: &Region, p: Pt) -> bool {
        let q = [p[0] / NM, p[1] / NM];
        r.iter().any(|poly| {
            let odd = poly.iter().filter(|ring| in_ring(ring, q)).count();
            odd % 2 == 1
        })
    }

    fn in_ring(ring: &[[f64; 2]], q: Pt) -> bool {
        let mut inside = false;
        for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            if (a[1] > q[1]) != (b[1] > q[1])
                && q[0] < (b[0] - a[0]) * (q[1] - a[1]) / (b[1] - a[1]) + a[0]
            {
                inside = !inside;
            }
        }
        inside
    }

    /// A point just inside the first outline's first corner.
    pub fn corner(r: &Region) -> Option<Pt> {
        let ring = r.first()?.first()?;
        let n = ring.len() as f64;
        let mid = ring
            .iter()
            .fold([0.0, 0.0], |m, p| [m[0] + p[0] / n, m[1] + p[1] / n]);
        let c = ring.first()?;
        Some([0, 1].map(|k| (mid[k] + 0.9 * (c[k] - mid[k])) * NM))
    }
}

/// The model of `rail` against `reference` with a port at each of `parts`:
/// a component, or pads of one as `U1.45+U1.35`.
///
/// # Errors
/// The bundle, a net without a plane, or a part whose barrels cross no
/// cavity between the two nets.
pub fn model(bundle: &[u8], nets: (&str, &str), parts: &[String]) -> Result<Model, String> {
    let (mut m, _) = build(bundle, nets, (parts, None))?;
    m.bridge_holes();
    Ok(m)
}

/// The same with the copper as it is, for [`crate::sheet`].
///
/// # Errors
/// As [`model`].
pub fn plain(bundle: &[u8], nets: (&str, &str), parts: &[String]) -> Result<Model, String> {
    // a part whose barrels cross no cavity stands across a gap of its layer,
    // which then needs all the copper there
    let mut flat = BTreeSet::new();
    loop {
        let (m, more) = build(bundle, nets, (parts, Some(&flat)))?;
        if more.is_subset(&flat) {
            return Ok(m);
        }
        flat.extend(more);
    }
}

fn build(
    bundle: &[u8],
    (rail, reference): (&str, &str),
    (parts, flat): (&[String], Option<&BTreeSet<usize>>),
) -> Result<(Model, BTreeSet<usize>), String> {
    let bundle = prism_bundle::EngineBundle::open(bundle).map_err(|e| e.to_string())?;
    let board = cell::source::Board::of(&bundle)?;
    let groups: Vec<cell::rail::PortGroup> = parts
        .iter()
        .map(|p| cell::rail::PortGroup {
            name: p.clone(),
            pads: if p.contains('.') {
                cell::rail::PadSet::Pads(p.split('+').map(str::to_string).collect())
            } else {
                cell::rail::PadSet::Component(p.clone())
            },
        })
        .collect();
    let rails = [rail.to_string()];
    let nets = cell::rail::RailNets {
        rails: &rails,
        reference,
    };
    let m = cell::padports::rail_model(&board, &nets, &groups, MIN_HOLE)?;
    let mut planes: BTreeSet<usize> = (0..m.layers.len())
        .filter(|&k| is_plane(&m.conductors[k]))
        .collect();
    for net in [rail, reference] {
        if !planes.iter().any(|&k| m.layers[k].1 == net) {
            return Err(format!("{net} has no plane"));
        }
    }
    let conductors: Vec<Conductor> = m.conductors.iter().map(conductor_of).collect();
    let mut parts: Vec<Pieces> = conductors.iter().map(pieces).collect();
    let mut bars = barrels(&m);
    let mut tracks = Vec::new();
    if flat.is_some() {
        // a track that joins barrels carries current like a plane does
        for (k, c) in conductors.iter().enumerate() {
            let fills = parts[k].1.clone();
            if join(c, &mut parts[k], &bars, k) {
                planes.insert(k);
            }
            if m.layers[k].1 == rail {
                let new = |p: &usize| parts[k].1[*p] && !fills[*p];
                let mine = c.solids.iter().zip(&parts[k].0);
                let mine = mine.filter(|(s, p)| s.role == Role::Add && p.as_ref().is_some_and(new));
                tracks.extend(mine.flat_map(|(s, _)| along(s)));
            }
        }
    }
    // a plane is the pieces with a large fill; the lands beside it are not
    let whole: Vec<Conductor> = conductors
        .iter()
        .zip(&parts)
        .map(|(c, (piece, plane))| {
            let solids = c.solids.iter().zip(piece);
            let kept = solids.filter(|(_, p)| p.is_none_or(|p| plane[p]));
            Conductor::new(kept.map(|(s, _)| s.clone()).collect())
        })
        .collect();
    let mut whole = whole;
    if let Some(flat) = flat {
        // the layer of a part in a pour, with all its copper
        for (n, port) in m.pad_ports.iter().enumerate() {
            let pads = || port.plus.iter().chain(&port.minus);
            if flat.contains(&n)
                || pads().any(|(k, pad)| reached((&bars, &conductors, &parts), *k, pad).1)
            {
                let on = |k: usize| pads().any(|p| m.layers[p.0].0 == m.layers[k].0);
                for k in (0..m.layers.len()).filter(|&k| on(k)) {
                    let mine: Vec<_> = pads().filter(|p| p.0 == k).map(|p| &p.1).collect();
                    if mine.is_empty() && !planes.contains(&k) {
                        continue;
                    }
                    planes.insert(k);
                    whole[k] = with_pads(&conductors[k], &parts[k], (&whole[k], &mine));
                }
            }
        }
    }
    let planes = planes;
    for b in &mut bars {
        let met = b.meets.keys().copied();
        b.planes = met
            .filter(|&k| planes.contains(&k) && whole[k].contains(b.centre))
            .collect();
    }
    let bars = bars;
    let mut build = Builder {
        layers: &m.layers,
        planes: &planes,
        barrels: &bars,
        conductors: &whole,
        lands: &conductors,
        parts: &parts,
        discs: Vec::new(),
        posts: Vec::new(),
        chains: Vec::new(),
        ends: Vec::new(),
        index: BTreeMap::new(),
        strips: BTreeMap::new(),
        plain: flat.is_some(),
    };
    let copper = Copper {
        layers: &m.layers,
        conductors: &conductors,
        barrels: &bars,
        stack: &board.stack,
    };
    let (mut named, mut zones, mut bare) = (Vec::new(), Vec::new(), Vec::new());
    let mut more = BTreeSet::new();
    for (n, port) in m.pad_ports.iter().enumerate() {
        let own = build.fresh(port);
        let (chains, ends) = build.port(
            port,
            (rail, reference),
            flat.is_some_and(|f| f.contains(&n)),
        )?;
        if chains
            .iter()
            .any(|&c| build.ends[c].barrel == usize::MAX && !build.strips.contains_key(&c))
        {
            more.insert(n);
        }
        let on_barrels = chains.iter().all(|&c| build.ends[c].barrel < bars.len());
        let found = if own && on_barrels {
            let end = |&c: &usize| (c, build.ends[c]);
            let carried: Vec<(usize, End)> = chains.iter().map(end).collect();
            copper.zones((&ends.0, &ends.1), &carried)
        } else {
            Err("its pads are part of a plane".into())
        };
        match found {
            Ok(z) => zones.extend(z),
            Err(why) => bare.push((port.name.clone(), why)),
        }
        named.push((port.name.clone(), chains));
    }
    let (posts, chains, discs) = (build.posts, build.chains, build.discs);
    let strips = build.strips;
    let new: BTreeMap<usize, usize> = planes.iter().enumerate().map(|(n, &k)| (k, n)).collect();
    let post = |p: MlPost| MlPost {
        upper: new[&p.upper],
        lower: new[&p.lower],
        ..p
    };
    let closed = planes.iter().map(|&k| {
        let mut solids = whole[k].solids.clone();
        solids.extend(
            discs
                .iter()
                .filter(|d| d.0 == k)
                .map(|&(_, c, r)| disc(c, r)),
        );
        Conductor::new(solids)
    });
    let strip = |(c, s): (usize, Strip)| {
        let on = new[&s.on];
        (c, Strip { on, ..s })
    };
    let model = Model {
        strips: strips.into_iter().map(strip).collect(),
        planes: planes.iter().map(|&k| m.layers[k].clone()).collect(),
        conductors: closed.collect(),
        gaps: m
            .gaps
            .iter()
            .filter(|g| planes.contains(&g.upper) && planes.contains(&g.lower))
            .map(|g| Gap {
                upper: new[&g.upper],
                lower: new[&g.lower],
                stack: g.stack.clone(),
            })
            .collect(),
        posts: posts.into_iter().map(post).collect(),
        chains,
        parts: named,
        stitches: stitches(&bars, &new),
        columns: Vec::new(),
        openings: Vec::new(),
        zones,
        tracks,
        bare,
    };
    Ok((model, more))
}

fn stitches(bars: &[Barrel], new: &BTreeMap<usize, usize>) -> Vec<Stitch> {
    let mut out = Vec::new();
    for b in bars {
        let on: Vec<(usize, f64)> = b
            .meets
            .iter()
            .filter(|(k, _)| b.planes.contains(k))
            .map(|(k, z)| (*k, *z))
            .collect();
        out.extend(on.windows(2).map(|w| Stitch {
            post: MlPost {
                upper: new[&w[0].0],
                lower: new[&w[1].0],
                centre: b.centre,
                r: b.r,
            },
            through: Vec::new(),
            length: w[1].1 - w[0].1,
            plating: PLATING_M,
        }));
    }
    out
}

struct Builder<'a> {
    layers: &'a [(String, String)],
    planes: &'a BTreeSet<usize>,
    barrels: &'a [Barrel],
    /// The planes of each conductor, without its smaller pieces.
    conductors: &'a [Conductor],
    /// All copper of each conductor, and its pieces.
    lands: &'a [Conductor],
    parts: &'a [Pieces],
    /// Closed clearances: conductor, centre, radius.
    discs: Vec<(usize, Pt, f64)>,
    posts: Vec<MlPost>,
    chains: Vec<Vec<(usize, f64)>>,
    /// Where each chain ends.
    ends: Vec<End>,
    /// The chain of a barrel toward a conductor, once built.
    index: BTreeMap<(usize, usize), usize>,
    strips: BTreeMap<usize, Strip>,
    plain: bool,
}

impl Builder<'_> {
    /// Whether the part's pads are copper of their own, whose impedance keeps
    /// it apart from a part on the same barrels; its chains are then its own.
    fn fresh(&mut self, port: &cell::padports::PadPort) -> bool {
        let copper = (self.barrels, self.lands, self.parts);
        let mut pads = port.plus.iter().chain(&port.minus);
        let own = pads.all(|(k, pad)| !reached(copper, *k, pad).1);
        if own {
            self.index.clear();
        }
        own
    }

    /// The chains of one part: from its rail barrels where they cross the
    /// reference on the way to it, else from its reference barrels; and its
    /// pads, those of the chains first.
    fn port(
        &mut self,
        port: &cell::padports::PadPort,
        (rail, reference): (&str, &str),
        flat: bool,
    ) -> Result<(Vec<usize>, (Vec<Reach>, Vec<Reach>)), String> {
        let copper = (self.barrels, self.lands, self.parts);
        let reach = |pads: &[(usize, board_region::Region)]| -> Vec<Reach> {
            let one = |(k, pad): &(usize, board_region::Region)| {
                let (barrels, pour) = reached(copper, *k, pad);
                Reach {
                    on: *k,
                    bounds: bounds(pad),
                    barrels,
                    pour,
                }
            };
            pads.iter().map(one).collect()
        };
        let (plus, minus) = (reach(&port.plus), reach(&port.minus));
        if self.plain && (flat || plus.iter().chain(&minus).any(|p| p.pour)) {
            let chains = self.across((&plus, &minus));
            if !chains.is_empty() {
                return Ok((chains, (plus, minus)));
            }
        }
        let mut ends = (plus, minus);
        for (end, sign) in [(reference, 1.0), (rail, -1.0)] {
            let mut chains: Vec<usize> = Vec::new();
            for p in &ends.0 {
                let own = p.barrels.iter();
                chains.extend(own.filter_map(|&b| self.chain((b, p.on), end, sign)));
            }
            chains.sort_unstable();
            chains.dedup();
            if !chains.is_empty() {
                return Ok((chains, ends));
            }
            ends = (ends.1, ends.0);
        }
        let chains = self.patches((&ends.0, &ends.1));
        if !chains.is_empty() {
            return Ok((chains, ends));
        }
        let side = |net: &str, reach: &[Reach]| {
            let at = |r: &Reach| {
                let (slice, _) = &self.layers[r.on];
                let pour = if r.pour { ", in a pour" } else { "" };
                format!("{slice}{pour}, {} barrels", r.barrels.len())
            };
            let mut all: Vec<String> = reach.iter().map(at).collect();
            all.sort_unstable();
            all.dedup();
            format!("{net} pads on {}", all.join("; "))
        };
        Err(format!(
            "{}: no barrel of the part crosses a cavity between {rail} and {reference} ({}; {})",
            port.name,
            side(rail, &ends.0),
            side(reference, &ends.1),
        ))
    }

    /// The chains of a part whose pads sit in pours. The current enters a pour
    /// at the pad, so the pad is a post itself, through the gaps from the
    /// pour down to a plane that lies under the other pad too or is joined to
    /// it by a barrel. Each pad goes with the nearest of the other net: pairs
    /// without a loop among them, so that their matrix has an inverse.
    fn patches(&mut self, (plus, minus): (&[Reach], &[Reach])) -> Vec<usize> {
        let at = |r: &Reach| [0, 1].map(|k| 0.5 * (r.bounds[0][k] + r.bounds[1][k]));
        let near = |r: &Reach, others: &[Reach]| {
            (0..others.len()).min_by(|&a, &b| {
                let d = |i: usize| dist(at(r), at(&others[i]));
                d(a).total_cmp(&d(b))
            })
        };
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for (i, r) in plus.iter().enumerate() {
            pairs.extend(near(r, minus).map(|j| (i, j)));
        }
        for (j, r) in minus.iter().enumerate() {
            pairs.extend(near(r, plus).map(|i| (i, j)));
        }
        pairs.sort_unstable();
        pairs.dedup();
        // a pair that would close a loop says nothing new
        let mut group: Vec<usize> = (0..plus.len() + minus.len()).collect();
        let mut out = Vec::new();
        for (i, j) in pairs {
            let (a, b) = (group[i], group[plus.len() + j]);
            if a == b {
                continue;
            }
            let (up, down) = (self.way_down(&plus[i]), self.way_down(&minus[j]));
            // the fewest gaps to a plane both reach
            let common = up
                .iter()
                .enumerate()
                .flat_map(|(m, x)| down.iter().enumerate().map(move |(n, y)| (m, x, n, y)))
                .filter(|(m, x, n, y)| x.0 == y.0 && (m + n > 0))
                .min_by_key(|(m, _, n, _)| m + n);
            let Some((_, x, _, y)) = common else { continue };
            let mut chain = Vec::new();
            for (way, sign) in [(&x.1, 1.0), (&y.1, -1.0)] {
                for &(post, up) in way {
                    let known = self.posts.iter().position(|p| {
                        (p.upper, p.lower, p.centre) == (post.upper, post.lower, post.centre)
                    });
                    let k = known.unwrap_or_else(|| {
                        self.posts.push(post);
                        self.posts.len() - 1
                    });
                    chain.push((k, sign * up));
                }
            }
            if chain.is_empty() {
                continue;
            }
            group.iter_mut().filter(|g| **g == b).for_each(|g| *g = a);
            self.ends.push(End {
                barrel: usize::MAX,
                plane: x.0,
                next: x.0,
                hole: 0.0,
            });
            self.chains.push(chain);
            out.push(self.chains.len() - 1);
        }
        out
    }

    /// The chains of a part on a layer with pours: strips of current from
    /// each pad to the nearest of the other net, without a loop among them.
    fn across(&mut self, (plus, minus): (&[Reach], &[Reach])) -> Vec<usize> {
        let at = |r: &Reach| [0, 1].map(|k| 0.5 * (r.bounds[0][k] + r.bounds[1][k]));
        let slice = |r: &Reach| &self.layers[r.on].0;
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for (i, p) in plus.iter().enumerate() {
            for (j, q) in minus.iter().enumerate() {
                if slice(p) == slice(q) {
                    pairs.push((dist(at(p), at(q)), i, j));
                }
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut group: Vec<usize> = (0..plus.len() + minus.len()).collect();
        let mut out = Vec::new();
        for (_, i, j) in pairs {
            let (a, b) = (group[i], group[plus.len() + j]);
            // a pad that has its neighbour needs no other
            let alone = |n: usize| group.iter().filter(|g| **g == n).count() == 1;
            if a == b || !(alone(a) || alone(b)) {
                continue;
            }
            let (from, to) = (at(&plus[i]), at(&minus[j]));
            let d = [to[0] - from[0], to[1] - from[1]];
            let l = d[0].hypot(d[1]);
            // a pad's width through its middle across the current: that of the
            // ellipse in its box, which at a slant a round pad has too
            let wide = |r: &Reach| {
                let s = [0, 1].map(|k| r.bounds[1][k] - r.bounds[0][k]);
                (d[1] / l / s[0]).hypot(d[0] / l / s[1]).recip()
            };
            let width = wide(&plus[i]).min(wide(&minus[j]));
            group.iter_mut().filter(|g| **g == b).for_each(|g| *g = a);
            let on = plus[i].on;
            // side by side at one voltage: the current spreads over the pads
            // as it likes
            let pads = plus.len().min(minus.len());
            let lanes = lanes(pads);
            for n in 0..lanes {
                // narrower to the sides, where current crowds
                let side = |n: usize| {
                    let turn = std::f64::consts::PI * n as f64 / lanes as f64;
                    -0.5 * INSIDE * width * turn.cos()
                };
                let (off, wide) = (0.5 * (side(n) + side(n + 1)), side(n + 1) - side(n));
                let aside = |p: Pt| [p[0] - off * d[1] / l, p[1] + off * d[0] / l];
                self.ends.push(End {
                    barrel: usize::MAX,
                    plane: on,
                    next: on,
                    hole: 0.0,
                });
                out.push(self.chains.len());
                self.strips.insert(
                    self.chains.len(),
                    Strip {
                        on,
                        from: aside(from),
                        to: aside(to),
                        width: wide,
                        pairs: pads,
                    },
                );
                self.chains.push(Vec::new());
            }
        }
        out
    }

    /// The planes a pad reaches and the posts on the way, each with the sign
    /// that makes its voltage the pad's side minus the other: its own pour,
    /// then those under it; or the planes its barrels meet.
    fn way_down(&self, pad: &Reach) -> Vec<(usize, Vec<(MlPost, f64)>)> {
        let [lo, hi] = pad.bounds;
        let size = ((hi[0] - lo[0]) * (hi[1] - lo[1]) / std::f64::consts::PI).sqrt();
        let middle = [0, 1].map(|k| 0.5 * (lo[k] + hi[k]));
        if pad.pour {
            return self.ways_near(pad.on, middle, size);
        }
        // the planes its barrels join, and what lies beside those
        let mut out: Vec<(usize, Vec<(MlPost, f64)>)> = Vec::new();
        for &b in &pad.barrels {
            let bar = &self.barrels[b];
            for &k in &bar.planes {
                for w in self.ways_near(k, bar.centre, size) {
                    match out.iter_mut().find(|o| o.0 == w.0) {
                        Some(o) if o.1.len() <= w.1.len() => {}
                        Some(o) => *o = w,
                        None => out.push(w),
                    }
                }
            }
        }
        out
    }

    /// The ways from plane `on` at the nearest point to `middle` from which a
    /// plane of the other net is met: under a pad with a barrel is the
    /// barrel's clearance.
    fn ways_near(&self, on: usize, middle: Pt, size: f64) -> Vec<(usize, Vec<(MlPost, f64)>)> {
        let net = &self.layers[on].1;
        let rings = (0..=30).map(|n| f64::from(n) * 50e-6);
        let spots = rings.flat_map(|d| {
            (0..if d == 0.0 { 1 } else { 16 }).map(move |i| {
                let t = std::f64::consts::TAU * f64::from(i) / 16.0;
                [middle[0] + d * t.cos(), middle[1] + d * t.sin()]
            })
        });
        let mut best = vec![(on, Vec::new())];
        for centre in spots.filter(|&p| self.conductors[on].contains(p)) {
            let mut found = self.ways_at(on, centre, size, true);
            found.extend(self.ways_at(on, centre, size, false).into_iter().skip(1));
            if found.iter().any(|w| &self.layers[w.0].1 != net) {
                return found;
            }
            if found.len() > best.len() {
                best = found;
            }
        }
        best
    }

    /// The planes over or under one point of plane `on`, and the posts there.
    fn ways_at(
        &self,
        on: usize,
        centre: Pt,
        size: f64,
        below: bool,
    ) -> Vec<(usize, Vec<(MlPost, f64)>)> {
        let mut out = vec![(on, Vec::new())];
        let slice = |k: usize| &self.layers[k].0;
        let mut next: Vec<usize> = self
            .planes
            .iter()
            .copied()
            .filter(|&k| slice(k) != slice(on) && (k > on) == below)
            .filter(|&k| self.conductors[k].contains(centre))
            .collect();
        if !below {
            next.reverse();
        }
        // clear of every barrel, and on the copper of both planes all round
        let free = self
            .barrels
            .iter()
            .map(|b| dist(b.centre, centre) - b.r - 20e-6)
            .fold(size, f64::min);
        let (mut prev, mut way) = (on, Vec::new());
        for k in next {
            let fits = |r: &f64| {
                (0..RAYS).all(|i| {
                    let t = std::f64::consts::TAU * i as f64 / RAYS as f64;
                    let p = [centre[0] + r * t.cos(), centre[1] + r * t.sin()];
                    self.conductors[prev].contains(p) && self.conductors[k].contains(p)
                })
            };
            let sizes = (0..12).map(|i| free * 0.8f64.powi(i));
            let Some(r) = sizes.filter(|r| *r > SMALLEST_PATCH).find(fits) else {
                break;
            };
            let post = MlPost {
                upper: prev.min(k),
                lower: prev.max(k),
                centre,
                r,
            };
            way.push((post, if prev < k { 1.0 } else { -1.0 }));
            out.push((k, way.clone()));
            prev = k;
        }
        out
    }

    /// The chain of barrel `b` toward conductor `pad`, built once.
    fn chain(&mut self, (b, pad): (usize, usize), end: &str, sign: f64) -> Option<usize> {
        if let Some(&c) = self.index.get(&(b, pad)) {
            return Some(c);
        }
        let bar = &self.barrels[b];
        let from = *bar.planes.iter().min_by_key(|k| k.abs_diff(pad))?;
        let path = crossed(
            (self.conductors, self.layers, self.planes),
            (bar, end),
            (from, pad),
        );
        if path.is_empty() {
            return None;
        }
        let near = |p: Pt| {
            self.barrels
                .iter()
                .filter(|o| o.net != bar.net)
                .map(|o| dist(o.centre, p) - o.r)
                .fold(f64::INFINITY, f64::min)
        };
        let mut posts = Vec::new();
        let (mut prev, mut last) = (from, None);
        for (k, hole) in path {
            if hole > 0.0 {
                // short of the next barrel of another net
                let r = (hole + 1e-6).min(0.95 * near(bar.centre));
                self.discs.push((k, bar.centre, r));
            }
            posts.push(self.posts.len());
            self.posts.push(MlPost {
                upper: prev.min(k),
                lower: prev.max(k),
                centre: bar.centre,
                r: bar.r,
            });
            last = Some(End {
                barrel: b,
                plane: k,
                next: prev,
                hole,
            });
            prev = k;
        }
        // a post's voltage is upper minus lower, its first plane the barrel's
        let up = if from < pad { 1.0 } else { -1.0 };
        self.ends.push(last?);
        let sign = sign * up;
        self.chains
            .push(posts.into_iter().map(|p| (p, sign)).collect());
        self.index.insert((b, pad), self.chains.len() - 1);
        Some(self.chains.len() - 1)
    }
}
