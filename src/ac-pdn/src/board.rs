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
use crate::kernel::curve::{Curve, Pt, dist};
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
    pub chains: Vec<(Vec<usize>, f64)>,
    /// Each part and its chains, tied at one voltage.
    pub parts: Vec<(String, Vec<usize>)>,
    pub stitches: Vec<Stitch>,
    /// The bridged holes ([`Model::bridge_holes`]).
    pub columns: Vec<crate::perforation::Column>,
    /// The bridged openings that are not round.
    pub openings: Vec<crate::perforation::Opening>,
    /// The copper from the parts' pads to their chains.
    pub zones: Vec<Zone>,
    /// The parts whose pads and barrels above the first plane are left out,
    /// and why.
    pub bare: Vec<(String, String)>,
}

/// A drilled barrel: what it is made of and which conductors it meets.
pub struct Barrel {
    pub centre: Pt,
    pub r: f64,
    pub net: String,
    /// Conductor and the barrel's position there along its length (m).
    pub meets: BTreeMap<usize, f64>,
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

/// The barrels of `net` that a pad's copper on conductor `k` reaches: those
/// in the pad, else those joined to it by the copper of that conductor when
/// it is no plane.
fn reached(
    (barrels, conductors, planes): (&[Barrel], &[Conductor], &BTreeSet<usize>),
    k: usize,
    pad: &board_region::Region,
) -> Vec<usize> {
    let on = |b: &Barrel| b.meets.contains_key(&k);
    let inside: Vec<usize> = (0..barrels.len())
        .filter(|&i| on(&barrels[i]) && board_region::contains(pad, barrels[i].centre))
        .collect();
    if !inside.is_empty() || planes.contains(&k) {
        return inside;
    }
    let solids: Vec<&Shape> = conductors[k]
        .solids
        .iter()
        .filter(|s| s.role == Role::Add)
        .map(|s| &s.shape)
        .collect();
    let touch = |a: &Shape, b: &Shape| {
        let half = |x: &Shape, y: &Shape| {
            x.loops
                .iter()
                .flatten()
                .any(|c| (0..8).any(|i| y.contains(c.at(f64::from(i) / 8.0))))
        };
        half(a, b) || half(b, a)
    };
    let mut seen: Vec<bool> = solids
        .iter()
        .map(|s| {
            s.loops
                .iter()
                .flatten()
                .any(|c| board_region::contains(pad, c.at(0.5)))
                || board_region::corner(pad).is_some_and(|p| s.contains(p))
        })
        .collect();
    let mut queue: Vec<usize> = (0..solids.len()).filter(|&i| seen[i]).collect();
    while let Some(i) = queue.pop() {
        for j in 0..solids.len() {
            if !seen[j] && touch(solids[i], solids[j]) {
                seen[j] = true;
                queue.push(j);
            }
        }
    }
    (0..barrels.len())
        .filter(|&i| {
            on(&barrels[i])
                && solids
                    .iter()
                    .zip(&seen)
                    .any(|(s, hit)| *hit && s.contains(barrels[i].centre))
        })
        .collect()
}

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
pub fn model(
    bundle: &[u8],
    (rail, reference): (&str, &str),
    parts: &[String],
) -> Result<Model, String> {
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
    let planes: BTreeSet<usize> = (0..m.layers.len())
        .filter(|&k| is_plane(&m.conductors[k]))
        .collect();
    for net in [rail, reference] {
        if !planes.iter().any(|&k| m.layers[k].1 == net) {
            return Err(format!("{net} has no plane"));
        }
    }
    let conductors: Vec<Conductor> = m.conductors.iter().map(conductor_of).collect();
    let bars = barrels(&m);
    let mut build = Builder {
        layers: &m.layers,
        planes: &planes,
        barrels: &bars,
        conductors: &conductors,
        discs: Vec::new(),
        posts: Vec::new(),
        chains: Vec::new(),
        ends: Vec::new(),
        index: BTreeMap::new(),
    };
    let copper = Copper {
        layers: &m.layers,
        conductors: &conductors,
        barrels: &bars,
        stack: &board.stack,
    };
    let (mut named, mut zones, mut bare) = (Vec::new(), Vec::new(), Vec::new());
    for port in &m.pad_ports {
        let own = build.fresh(port);
        let (chains, ends) = build.port(port, (rail, reference))?;
        let found = if own {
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
    let new: BTreeMap<usize, usize> = planes.iter().enumerate().map(|(n, &k)| (k, n)).collect();
    let post = |p: MlPost| MlPost {
        upper: new[&p.upper],
        lower: new[&p.lower],
        ..p
    };
    let closed = planes.iter().map(|&k| {
        let mut solids = conductors[k].solids.clone();
        solids.extend(
            discs
                .iter()
                .filter(|d| d.0 == k)
                .map(|&(_, c, r)| disc(c, r)),
        );
        Conductor::new(solids)
    });
    let mut model = Model {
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
        stitches: stitches(&bars, &planes, &new),
        columns: Vec::new(),
        openings: Vec::new(),
        zones,
        bare,
    };
    model.bridge_holes();
    Ok(model)
}

fn stitches(
    bars: &[Barrel],
    planes: &BTreeSet<usize>,
    new: &BTreeMap<usize, usize>,
) -> Vec<Stitch> {
    let mut out = Vec::new();
    for b in bars {
        let on: Vec<(usize, f64)> = b
            .meets
            .iter()
            .filter(|(k, _)| planes.contains(k))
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
    conductors: &'a [Conductor],
    /// Closed clearances: conductor, centre, radius.
    discs: Vec<(usize, Pt, f64)>,
    posts: Vec<MlPost>,
    chains: Vec<(Vec<usize>, f64)>,
    /// Where each chain ends.
    ends: Vec<End>,
    /// The chain of a barrel toward a conductor, once built.
    index: BTreeMap<(usize, usize), usize>,
}

impl Builder<'_> {
    /// Whether the part's pads are copper of their own, whose impedance keeps
    /// it apart from a part on the same barrels; its chains are then its own.
    fn fresh(&mut self, port: &cell::padports::PadPort) -> bool {
        let own = port
            .plus
            .iter()
            .chain(&port.minus)
            .all(|(k, _)| !self.planes.contains(k));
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
    ) -> Result<(Vec<usize>, (Vec<Reach>, Vec<Reach>)), String> {
        let copper = (self.barrels, self.conductors, self.planes);
        let reach = |pads: &[(usize, board_region::Region)]| -> Vec<Reach> {
            let one = |(k, pad): &(usize, board_region::Region)| Reach {
                on: *k,
                bounds: bounds(pad),
                barrels: reached(copper, *k, pad),
            };
            pads.iter().map(one).collect()
        };
        let (plus, minus) = (reach(&port.plus), reach(&port.minus));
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
        let side = |net: &str, reach: &[Reach]| {
            let at = |r: &Reach| {
                let (slice, _) = &self.layers[r.on];
                let pour = if self.planes.contains(&r.on) {
                    ", in a pour"
                } else {
                    ""
                };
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

    /// The chain of barrel `b` toward conductor `pad`, built once.
    fn chain(&mut self, (b, pad): (usize, usize), end: &str, sign: f64) -> Option<usize> {
        if let Some(&c) = self.index.get(&(b, pad)) {
            return Some(c);
        }
        let bar = &self.barrels[b];
        let from = *bar
            .meets
            .keys()
            .filter(|k| self.planes.contains(k))
            .min_by_key(|k| k.abs_diff(pad))?;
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
        self.chains.push((posts, sign * up));
        self.index.insert((b, pad), self.chains.len() - 1);
        Some(self.chains.len() - 1)
    }
}
