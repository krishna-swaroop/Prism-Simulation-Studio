//! One rail end to end: the board, its mesh, the system, the sweep.

use crate::assembly::holes::Holes;
use crate::assembly::rims::Rims;
use crate::assembly::slots::Slots;
use crate::assembly::via::{Stitch, close_pairs, stitch_matrices};
use crate::assembly::{self, MlPost, Prefer, transfer};
use crate::board::Model;
use crate::kernel::agg::ETA;
use crate::kernel::bg::{BgSpec, background};
use crate::kernel::curve::bbox_union;
use crate::material::{Series, wall_impedance};
use crate::padpath::solve_all;
use crate::policy::{COPPER_SIGMA, MU0, PLATING_M};
use crate::sheet;
use crate::slow::Slow;
use crate::solve::{Column, Operator, tie};
use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;
use std::collections::BTreeMap;

/// How finely the planes are resolved and how much of the machine is used.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Largest element (m).
    pub h: f64,
    /// Element at a barrel (m).
    pub h_near: f64,
    pub threads: usize,
}

/// A rail's bare impedance.
pub struct Outcome {
    /// Parts, in the order of the matrices' rows.
    pub parts: Vec<String>,
    /// The part matrix at each frequency.
    pub z: Vec<CMatrix>,
    pub unknowns: usize,
    pub elements: usize,
    /// Openings that are not round and too large to bridge: taken as open,
    /// which reads their loops high.
    pub left_open: usize,
    /// Worst share of a port or barrel circle that bounds its gap (1: all).
    pub worst_circle: f64,
}

/// The impedance of `m` between its parts at `freqs`.
///
/// # Errors
/// A mesh, system or solve that fails, named.
pub fn run(m: &Model, s: Settings, freqs: &[f64]) -> Result<Outcome, String> {
    let mut posts = m.posts.clone();
    posts.extend(m.stitches.iter().flat_map(Stitch::posts));
    let regions = assembly::Regions::new(&m.conductors, &m.gaps, &posts);
    let mesh = background(&spec_of(m, s, &posts)?)?;
    let mut core = assembly::Core::new(&mesh, &regions, &m.gaps, s.threads);
    assembly::edges::apply(&mut core, &regions, &m.gaps, &m.conductors);
    let c = assembly::constrain(&core, ETA, Prefer::Upper);

    let (ports, on_ports) = assembly::post_vectors(&core, &c, &m.gaps, &m.posts);
    let spans: Vec<MlPost> = m.stitches.iter().flat_map(Stitch::posts).collect();
    let (sections, on_barrels) = assembly::post_vectors(&core, &c, &m.gaps, &spans);
    let mut at = 0;
    let barrels: Vec<Column> = m
        .stitches
        .iter()
        .map(|x| {
            let own: Vec<usize> = (at..at + x.through.len() + 1).collect();
            at += own.len();
            chain(&sections, &own, 1.0)
        })
        .collect();
    let holes = Holes::new(&core, (&m.columns, &m.gaps, &posts), s.threads);
    let classes = transfer::carries_weight(&m.gaps)
        .then(|| transfer::ClassPieces::new(&core, &regions, &m.gaps, s.threads));
    let mut extra = barrels.clone();
    if let Some(cp) = &classes {
        extra.extend(transfer::entries(cp, &c));
    }
    extra.extend(holes.entries(&c));
    let slots = Slots::new(&core, &c, &m.openings, (&m.gaps, s.threads))?;
    extra.extend(slots.entries());
    let rims = Rims::new(&core, &c, (&regions, &m.gaps, &m.conductors), &m.posts);
    extra.extend(rims.entries());
    let blocks = assembly::assemble_with(&core, &c, m.gaps.len(), &extra).map_err(text)?;
    let stitch = stitch_matrices(&blocks.pattern, &barrels, &m.stitches).map_err(text)?;
    let coupled = classes
        .as_ref()
        .map(|cp| transfer::Transfer::new(cp, &c, &blocks.pattern))
        .transpose()
        .map_err(text)?;
    let columns: Vec<Column> = m.chains.iter().map(|ch| signed(&ports, ch)).collect();
    let hole_terms = holes.terms(&c, &blocks.pattern).map_err(text)?;
    let slot_terms = slots.terms(&blocks.pattern).map_err(text)?;
    let rim_terms = rims.terms(&blocks.pattern, s.threads).map_err(text)?;
    let elements = mesh.t.len();
    let sys = Operator::new(blocks, &m.gaps, stitch, coupled.as_ref())
        .with_holes(&holes, hole_terms)
        .with_slots(&slots, slot_terms)
        .with_rims(rim_terms);
    let z = sys.sweep(&columns, freqs, s.threads).map_err(text)?;
    let z = from_pads(m, z, (freqs, s.threads))?;
    Ok(Outcome {
        parts: m.parts.iter().map(|p| p.0.clone()).collect(),
        z,
        unknowns: sys.n(),
        elements,
        left_open: slots.left_open,
        worst_circle: on_ports.into_iter().chain(on_barrels).fold(1.0, f64::min),
    })
}

/// The chains' matrix with what lies above the first plane, by part.
fn from_pads(
    m: &Model,
    z: Vec<CMatrix>,
    (freqs, threads): (&[f64], usize),
) -> Result<Vec<CMatrix>, String> {
    let nodes: Vec<Vec<usize>> = m.parts.iter().map(|p| p.1.clone()).collect();
    let paths: Vec<_> = m.zones.iter().map(|z| &z.path).collect();
    let above = solve_all(&paths, threads)?;
    z.into_iter()
        .zip(freqs)
        .map(|(mut z, f)| {
            let wall = wall_impedance(PLATING_M, COPPER_SIGMA, std::f64::consts::TAU * f);
            for (c, squares) in port_walls(m).into_iter().enumerate() {
                z.set(c, c, z.get(c, c) + wall * squares);
            }
            for (zone, p) in m.zones.iter().zip(&above) {
                let own = p.at(std::f64::consts::TAU * f);
                for (i, &a) in zone.chains.iter().enumerate() {
                    for (j, &b) in zone.chains.iter().enumerate() {
                        z.set(a, b, z.get(a, b) + own[i * p.n + j]);
                    }
                }
            }
            tie(&z, &nodes)
        })
        .collect()
}

/// Distance from the parts within which open space is felt as far as asked (m).
const NEAR: f64 = 3e-3;

/// The impedance of a model of [`crate::board::plain`] between its parts, by
/// closed planes and the field of what they lack ([`sheet`]).
///
/// # Errors
/// A mesh, system or solve that fails, named.
pub fn run_sheet(
    m: &Model,
    settings: (sheet::plan::Sizes, f64, usize),
    freqs: &[f64],
) -> Result<Outcome, String> {
    solve_sheet(m, settings, freqs).map(|x| x.0)
}

/// Largest impedance between parts beside that between the nets, below which
/// the parts are on common copper.
const APART: f64 = 0.5;

/// Skin depths in the thickest copper from which on its two faces are taken
/// as apart.
const DEPTHS: f64 = 2.0;

/// The frequency (Hz) from which the fields between the planes are solved.
///
/// # Errors
/// Planes without order.
pub fn meeting(m: &Model) -> Result<f64, String> {
    let layers = sheet::layers::Layers::new(&m.planes, &m.gaps)?;
    let thickest = layers.thickness.iter().copied().fold(0.0, f64::max);
    let depth = thickest / DEPTHS;
    Ok(1.0 / (std::f64::consts::PI * MU0 * COPPER_SIGMA * depth * depth))
}

/// The same from direct current up. The fields are solved where the faces of
/// copper are apart ([`meeting`]); below, current goes through the foils and
/// `slow` tells it. What the two differ by where they meet is taken as the
/// skin effect, which `slow` has for current on one face only: its loss and
/// its inductance both go with the square of frequency below.
///
/// # Errors
/// As [`run_sheet`], and parts of copper that no direct current joins.
pub fn run_from_dc(
    m: &Model,
    settings: (sheet::plan::Sizes, f64, usize),
    (slow, freqs): (&Slow, &[f64]),
) -> Result<Outcome, String> {
    use std::f64::consts::TAU;
    let layers = sheet::layers::Layers::new(&m.planes, &m.gaps)?;
    let from = meeting(m)?;
    let mut solved = vec![from];
    solved.extend(freqs.iter().filter(|f| **f > from));
    let (mut out, facing) = solve_sheet(m, settings, &solved)?;
    let common = |w: f64| {
        let one = |&((u, l), area): &((usize, usize), f64)| {
            let across: Complex64 = (u..l).map(|c| layers.cavities[c].shunt(w).inv()).sum();
            across.inv() * area
        };
        facing.iter().map(one).sum::<Complex64>().inv()
    };
    let w0 = TAU * from;
    let p = out.parts.len();
    let loops = CMatrix::from_fn(p, |i, j| out.z[0].get(i, j) - common(w0));
    // what direct current joins the fields must join too: a rail that hangs
    // together by tracks on a layer without planes does not in the model
    let much = (0..p)
        .flat_map(|i| (0..p).map(move |j| (i, j)))
        .map(|(i, j)| loops.get(i, j).norm())
        .fold(0.0, f64::max);
    if much > APART * common(w0).norm() {
        return Err("the parts are joined by tracks only, on a layer without planes".into());
    }
    let met = slow.at(w0)?;
    let mut above = std::mem::take(&mut out.z).into_iter().skip(1);
    out.z = freqs
        .iter()
        .map(|&f| {
            if f > from {
                return above.next().ok_or("a frequency without a solution".into());
            }
            let (z, k) = (slow.at(TAU * f)?, f / from);
            Ok(CMatrix::from_fn(p, |i, j| {
                let more = loops.get(i, j) - met.get(i, j);
                z.get(i, j) + common(TAU * f) + Complex64::new(more.re, more.im * k) * k * k
            }))
        })
        .collect::<Result<_, String>>()?;
    Ok(out)
}

/// Area over which two neighbouring layers have copper of different nets, by
/// the two layers.
type Facing = Vec<((usize, usize), f64)>;

fn facing(
    m: &Model,
    layers: &sheet::layers::Layers,
    (plan, missing): (&sheet::plan::Plan, &[Vec<bool>]),
) -> Facing {
    // each layer's net, asked once for each piece of copper
    let nets: Vec<Vec<usize>> = missing
        .iter()
        .enumerate()
        .map(|(l, missing)| {
            let mut net = vec![usize::MAX; plan.t.len()];
            for first in 0..plan.t.len() {
                if missing[first] || net[first] != usize::MAX {
                    continue;
                }
                let (mut piece, mut k, mut best) = (vec![first], 0, first);
                net[first] = 0;
                while k < piece.len() {
                    let t = piece[k];
                    k += 1;
                    if plan.area[t] > plan.area[best] {
                        best = t;
                    }
                    for o in plan.t2e[t].into_iter().flat_map(|e| plan.e2t[e as usize]) {
                        let o = o as usize;
                        if o < net.len() && !missing[o] && net[o] == usize::MAX {
                            net[o] = 0;
                            piece.push(o);
                        }
                    }
                }
                let at = plan.centre(best);
                let has = |k: &usize| layers.of[*k] == l && m.conductors[*k].contains(at);
                let of = (0..m.conductors.len()).find(has);
                let first = of.map(|k| m.planes.iter().position(|p| p.1 == m.planes[k].1));
                piece
                    .iter()
                    .for_each(|&t| net[t] = first.flatten().unwrap_or(0));
            }
            net
        })
        .collect();
    let mut out: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for t in 0..plan.t.len() {
        let mut last: Option<usize> = None;
        for l in (0..missing.len()).filter(|&l| !missing[l][t]) {
            if let Some(u) = last.replace(l).filter(|&u| nets[u][t] != nets[l][t]) {
                *out.entry((u, l)).or_default() += plan.area[t];
            }
        }
    }
    out.into_iter().collect()
}

fn solve_sheet(
    m: &Model,
    (mut sizes, reach, threads): (sheet::plan::Sizes, f64, usize),
    freqs: &[f64],
) -> Result<(Outcome, Facing), String> {
    let show = std::env::var_os("TIMES").is_some();
    let t0 = std::time::Instant::now();
    let tell = |what: &str| {
        if show {
            eprintln!("{:8.2} s {what}", t0.elapsed().as_secs_f64());
        }
    };
    let layers = sheet::layers::Layers::new(&m.planes, &m.gaps)?;
    let on_strips = m.strips.values().flat_map(|s| [s.from, s.to]);
    sizes.focus = m.posts.iter().map(|p| p.centre).chain(on_strips).collect();
    let local = sheet::plan::Local::new(&sizes);
    let edges = layers.edges(&m.conductors, &local, threads);
    tell("copper edges");
    let mut circles: Vec<_> = m.posts.iter().map(|p| (p.centre, p.r)).collect();
    circles.extend(m.stitches.iter().map(|s| (s.post.centre, s.post.r)));
    circles.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    circles.dedup_by(|a, b| a.0 == b.0);
    let ring = |p: &MlPost| {
        circles
            .iter()
            .position(|c| c.0 == p.centre)
            .ok_or("a barrel without a circle")
    };
    let mut more: Vec<([f64; 2], f64)> = Vec::new();
    let (plan, mut missing) = loop {
        let plan = sheet::plan::Plan::new(&edges, &circles, &more, &sizes)?;
        let missing = layers.missing(&plan, &m.conductors);
        // where a layer has no copper, cells no wider than its cavities let
        // the field between two planes be told
        let before = more.len();
        for t in 0..plan.t.len() {
            if let Some(size) = layers.too_wide((&plan, &missing), &local, t) {
                more.push((plan.centre(t), size));
            }
        }
        tell(&format!("{} triangles", plan.t.len()));
        if more.len() < before + before / 10 + 20 {
            break (plan, missing);
        }
    };
    let touching = layers.touching((&plan, &missing), (&m.conductors, &m.planes));
    if show {
        tell(&format!(
            "{} points where nets touch {:?}",
            touching.len(),
            &touching[..touching.len().min(3)]
        ));
    }
    if show {
        let mut n = 0;
        let mut at = Vec::new();
        for l in 0..layers.len() {
            for t in (0..plan.t.len()).filter(|&t| !missing[l][t]) {
                let c = plan.centre(t);
                let mut nets: Vec<&str> = (0..m.conductors.len())
                    .filter(|&k| layers.of[k] == l && m.conductors[k].contains(c))
                    .map(|k| m.planes[k].1.as_str())
                    .collect();
                nets.dedup();
                if nets.len() > 1 {
                    n += 1;
                    at.push((l, c.map(|x| (x * 1e5).round() / 100.0)));
                }
            }
        }
        tell(&format!(
            "{n} triangles of two nets {:?}",
            &at[..at.len().min(4)]
        ));
    }
    let mut held = vec![(Vec::new(), Vec::new()); layers.len()];
    let posts = m.stitches.iter().map(|s| &s.post).chain(&m.posts);
    for p in posts {
        for k in [p.upper, p.lower] {
            held[layers.of[k]].0.extend(&plan.rings[ring(p)?]);
        }
    }
    for s in m.strips.values() {
        held[layers.of[s.on]].1.extend([s.from, s.to]);
    }
    sheet::layers::Layers::drop_loose(&plan, &mut missing, &held);
    // far from the parts the openings' own detail matters less, and so does
    // what they feel of each other through the air
    let reach = (0..plan.t.len())
        .map(|t| reach * (NEAR / local.distance(plan.centre(t))).min(1.0))
        .collect();
    let sys = sheet::system::System::new((&plan, &layers, &missing), (reach, threads));
    let (groups, most, sparse) = sys.sizes();
    tell(&format!(
        "{} unknowns, {groups} openings of up to {most} edges, {sparse} edges besides",
        sys.n()
    ));
    if std::env::var_os("SIZES").is_some() {
        return Err("sizes only".into());
    }
    let span = |p: &MlPost| (layers.of[p.upper], layers.of[p.lower]);
    let radii = plan.radii();
    if show {
        let bad = |p: &MlPost| {
            ring(p).is_ok_and(|k| {
                let (a, b) = span(p);
                !sys.lands(k, a) || !sys.lands(k, b)
            })
        };
        let n = m.stitches.iter().filter(|s| bad(&s.post)).count();
        tell(&format!(
            "{n} of {} barrels off their copper",
            m.stitches.len()
        ));
        let n = m.posts.iter().filter(|p| bad(p)).count();
        tell(&format!("{n} of {} posts off their copper", m.posts.len()));
    }
    let barrels = m
        .stitches
        .iter()
        .map(|s| {
            let k = ring(&s.post)?;
            Ok(sheet::system::Barrel {
                voltage: sys.on_ring(k, span(&s.post), 1.0),
                squares: s.length / (std::f64::consts::TAU * s.post.r),
                plating: s.plating,
                more: sys.besides((k, s.post.r), span(&s.post), &radii),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let columns = m
        .chains
        .iter()
        .map(|chain| {
            let mut all = Vec::new();
            for &(p, sign) in chain {
                let p = &m.posts[p];
                all.extend(sys.on_ring(ring(p)?, span(p), sign));
            }
            Ok(all)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let strips = m.strips.iter().map(|(&c, s)| {
        let strip = sheet::system::Strip {
            layer: layers.of[s.on],
            ends: (s.from, s.to),
            width: s.width,
        };
        (c, strip)
    });
    let op = sys.operator(&barrels, (columns, &strips.collect()))?;
    tell(&format!("{} entries", op.pattern.nnz_lower()));
    let z = op.sweep(freqs)?;
    tell("solved");
    let facing = facing(m, &layers, (&plan, &missing));
    let out = Outcome {
        parts: m.parts.iter().map(|p| p.0.clone()).collect(),
        z: from_pads(m, z, (freqs, threads))?,
        unknowns: sys.n(),
        elements: plan.t.len(),
        left_open: 0,
        worst_circle: 1.0,
    };
    Ok((out, facing))
}

/// Squares of wall of each chain's barrel through its cavities.
fn port_walls(m: &Model) -> Vec<f64> {
    let one = |p: &MlPost| {
        let gap = m
            .gaps
            .iter()
            .find(|g| (g.upper, g.lower) == (p.upper, p.lower));
        gap.map_or(0.0, |g| g.stack.h / (std::f64::consts::TAU * p.r))
    };
    let chain = |c: &Vec<(usize, f64)>| c.iter().map(|p| one(&m.posts[p.0])).sum();
    m.chains.iter().map(chain).collect()
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn spec_of(m: &Model, s: Settings, posts: &[MlPost]) -> Result<BgSpec, String> {
    let b = m
        .conductors
        .iter()
        .flat_map(|c| c.solids.iter().map(|x| x.shape.bbox))
        .reduce(bbox_union)
        .ok_or("no copper")?;
    let mut circles: Vec<_> = m.posts.iter().map(|p| (p.centre, p.r)).collect();
    circles.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    circles.dedup();
    let mut sizes: Vec<_> = posts.iter().map(|p| (p.centre, s.h_near)).collect();
    let discs = m.columns.iter().flat_map(|c| &c.discs);
    sizes.extend(discs.map(|&(c, r, _)| (c, r.max(s.h_near))));
    for o in &m.openings {
        // the field between the planes changes over the opening's width, but
        // not faster than over their spacing; the wider side counts most
        let next = m.gaps.iter().filter(|g| g.upper + 1 == g.lower);
        let beside = next.filter(|g| g.upper == o.plane || g.lower == o.plane);
        let h = beside.map(|g| g.stack.h).fold(0.0, f64::max);
        let size = (0.5 * o.width().max(h)).max(s.h_near);
        let rim = o.shape.loops.iter().flatten();
        sizes.extend(rim.map(|c| (c.start(), size)));
    }
    sizes.extend(close_pairs(posts, s.h_near).sizes);
    Ok(BgSpec {
        lo: b[0].map(|x| x - s.h),
        hi: b[1].map(|x| x + s.h),
        h_max: s.h,
        circles,
        sizes,
    })
}

/// A chain's posts in series, as one column.
fn chain(posts: &[Column], chain: &[usize], sign: f64) -> Column {
    let own: Vec<(usize, f64)> = chain.iter().map(|&p| (p, sign)).collect();
    signed(posts, &own)
}

fn signed(posts: &[Column], chain: &[(usize, f64)]) -> Column {
    let mut sum: BTreeMap<usize, Complex64> = BTreeMap::new();
    for &(p, sign) in chain {
        for &(i, v) in &posts[p] {
            *sum.entry(i).or_default() += v * sign;
        }
    }
    sum.into_iter().filter(|(_, v)| v.norm() > 0.0).collect()
}
