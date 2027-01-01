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
use crate::padpath::{PathZ, solve_all};
use crate::policy::{COPPER_SIGMA, PLATING_M};
use crate::sheet;
use crate::slow::Slow;
use crate::solve::{Column, Operator, tie};
use crate::steady::{Circuit, holds_to};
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

/// Largest difference of a loop between two parts as the circuit and the fields
/// have it, over the circuit's: of its whole impedance, which is mostly
/// inductance, and of its resistance.
#[derive(Clone, Copy, Debug)]
pub struct Halves {
    pub impedance: f64,
    pub resistance: f64,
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
    /// How far the two differ where both hold; none if only one was asked.
    pub gap: Option<Halves>,
    /// What a reader of the answer has to know.
    pub warnings: Vec<String>,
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
    let every: Vec<usize> = (0..m.chains.len()).collect();
    let (above, warnings) = above_planes(m, s.threads);
    let z = from_pads(m, &above, (z, &every), freqs)?;
    Ok(Outcome {
        parts: m.parts.iter().map(|p| p.0.clone()).collect(),
        z,
        unknowns: sys.n(),
        elements,
        left_open: slots.left_open,
        gap: None,
        warnings,
        worst_circle: on_ports.into_iter().chain(on_barrels).fold(1.0, f64::min),
    })
}

/// What each zone's pads and barrels have above the first plane, and what a
/// reader has to know of those that have no answer.
fn above_planes(m: &Model, threads: usize) -> (Vec<Option<PathZ>>, Vec<String>) {
    let paths: Vec<_> = m.zones.iter().map(|z| &z.path).collect();
    let (mut out, mut without) = (Vec::new(), Vec::new());
    for (zone, path) in m.zones.iter().zip(solve_all(&paths, threads)) {
        if let Err(why) = &path {
            let of = |p: &&(String, Vec<usize>)| zone.chains.iter().any(|c| p.1.contains(c));
            let name = m.parts.iter().find(of).map_or("a part", |p| p.0.as_str());
            without.push(format!(
                "{name} without the way from its pads to the plane: {why}"
            ));
        }
        out.push(path.ok());
    }
    (out, without)
}

/// The chains' matrix with what lies above the first plane, by part.
fn from_pads(
    m: &Model,
    above: &[Option<PathZ>],
    (z, kept): (Vec<CMatrix>, &[usize]),
    freqs: &[f64],
) -> Result<Vec<CMatrix>, String> {
    let row = |c: &usize| kept.iter().position(|k| k == c);
    let nodes: Vec<Vec<usize>> = m
        .parts
        .iter()
        .map(|p| p.1.iter().filter_map(row).collect())
        .collect();
    z.into_iter()
        .zip(freqs)
        .map(|(mut z, f)| {
            let wall = wall_impedance(PLATING_M, COPPER_SIGMA, std::f64::consts::TAU * f);
            for (c, squares) in port_walls(m).into_iter().enumerate() {
                let Some(c) = row(&c) else { continue };
                z.set(c, c, z.get(c, c) + wall * squares);
            }
            for (zone, p) in m.zones.iter().zip(above) {
                let Some(p) = p else { continue };
                let own = p.at(std::f64::consts::TAU * f);
                for (i, a) in zone.chains.iter().enumerate() {
                    for (j, b) in zone.chains.iter().enumerate() {
                        let (Some(a), Some(b)) = (row(a), row(b)) else {
                            continue;
                        };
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

/// Largest difference of the two halves where both hold, over the circuit's
/// own answer, that still is an answer.
const APART: f64 = 0.5;

/// Share of its capacitance's impedance below which a rail is joined to its
/// reference.
const JOINED: f64 = 0.2;

/// The band over which one half goes over into the other, its top over its
/// bottom.
const OVERLAP: f64 = 4.0;

/// The band (Hz) in which the circuit and the fields between the planes both
/// hold: below it the circuit alone is asked, above it the fields.
///
/// # Errors
/// Planes without order.
pub fn meeting(m: &Model) -> Result<[f64; 2], String> {
    let layers = sheet::layers::Layers::new(&m.planes, &m.gaps)?;
    let thickest = layers.thickness.iter().copied().fold(0.0, f64::max);
    let top = holds_to(thickest);
    Ok([top / OVERLAP, top])
}

/// The share of the fields in the answer at `f`: smooth over the logarithm of
/// frequency, none below the band and all above.
fn share([low, high]: [f64; 2], f: f64) -> f64 {
    let x = ((f / low).ln() / (high / low).ln()).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The same from direct current up. At low frequency current goes through the
/// foils and `slow` tells it; at high frequency it keeps to their faces and
/// the fields between them are solved. In the band where both hold
/// ([`meeting`]) the one goes over into the other, and what they differ by
/// there is told: [`Outcome::gap`].
///
/// # Errors
/// As [`run_sheet`], and halves that do not tell the same board.
pub fn run_from_dc(
    m: &Model,
    settings: (sheet::plan::Sizes, f64, usize),
    (slow, freqs): (&Slow, &[f64]),
) -> Result<Outcome, String> {
    use std::f64::consts::TAU;
    let layers = sheet::layers::Layers::new(&m.planes, &m.gaps)?;
    let band = meeting(m)?;
    let middle = (band[0] * band[1]).sqrt();
    let mut solved: Vec<f64> = freqs.iter().copied().filter(|f| *f > band[0]).collect();
    solved.push(middle);
    solved.sort_by(f64::total_cmp);
    solved.dedup();
    let (mut out, facing) = solve_sheet(m, settings, &solved)?;
    let common = |w: f64| {
        let one = |&((u, l), area): &((usize, usize), f64)| {
            let across: Complex64 = (u..l).map(|c| layers.cavities[c].shunt(w).inv()).sum();
            across.inv() * area
        };
        facing.iter().map(one).sum::<Complex64>().inv()
    };
    let fields = std::mem::take(&mut out.z);
    let at = |f: f64| solved.iter().position(|x| *x == f).map(|k| &fields[k]);
    let p = out.parts.len();
    let low = |f: f64| -> Result<CMatrix, String> {
        let z = slow.at(TAU * f)?;
        Ok(CMatrix::from_fn(p, |i, j| z.get(i, j) + common(TAU * f)))
    };
    let (one, two) = (low(middle)?, at(middle).ok_or("no field in the band")?);
    // seen from a part two nets that nothing joins are a capacitor
    let (alone, seen) = (common(TAU * middle).norm(), two.get(0, 0).norm());
    if seen < JOINED * alone {
        return Err(format!(
            "the fields have {seen:.1e} ohm between the two nets, their capacitance \
             alone {alone:.1e}"
        ));
    }
    let (gap, lossy) = (apart(&one, two, |z| z), apart(&one, two, |z| z.re.into()));
    // a rail that hangs together by tracks on a layer without planes does so
    // in the circuit but not between the planes
    if gap > APART {
        return Err(format!(
            "the fields between the planes and the copper's circuit differ by {:.0} % at {:.1} MHz: \
             the parts are joined by tracks on a layer without planes",
            100.0 * gap,
            middle / 1e6
        ));
    }
    out.gap = Some(Halves {
        impedance: gap,
        resistance: lossy,
    });
    out.z = freqs
        .iter()
        .map(|&f| match (share(band, f), at(f)) {
            (0.0, _) => low(f),
            (_, None) => Err("a frequency without a solution".into()),
            (1.0, Some(high)) => Ok(high.clone()),
            (s, Some(high)) => {
                let low = low(f)?;
                let mix = |i, j| low.get(i, j) * (1.0 - s) + high.get(i, j) * s;
                Ok(CMatrix::from_fn(p, mix))
            }
        })
        .collect::<Result<_, String>>()?;
    let joined: Vec<(f64, &CMatrix)> = freqs.iter().copied().zip(&out.z).collect();
    if let Some((fell, f)) = falls(&joined, band[1]) {
        out.warnings.push(format!(
            "a loop's resistance falls by {:.0} % up to {:.1} MHz, which copper's does not: \
             the circuit and the fields differ there",
            100.0 * fell,
            f / 1e6
        ));
    }
    Ok(out)
}

/// Fall of a resistance over what it was at a lower frequency that is told.
const FELL: f64 = 0.02;

/// How far the resistance of a loop between two parts falls below what it was at
/// a lower frequency, up to `top`, and where: current in copper only gets
/// narrower. None if it does not.
fn falls(z: &[(f64, &CMatrix)], top: f64) -> Option<(f64, f64)> {
    let mut z: Vec<_> = z.iter().filter(|x| x.0 <= top).collect();
    z.sort_by(|a, b| a.0.total_cmp(&b.0));
    let p = z.first()?.1.n();
    let pairs = (0..p).flat_map(|i| (i + 1..p).map(move |j| (i, j)));
    let one = |(i, j)| {
        let mut most = 0.0_f64;
        let fell = z.iter().map(|(f, z)| {
            let r = between(z, i, j).re;
            most = most.max(r);
            (1.0 - r / most, *f)
        });
        fell.max_by(|a, b| a.0.total_cmp(&b.0))
    };
    let worst = pairs.filter_map(one).max_by(|a, b| a.0.total_cmp(&b.0));
    worst.filter(|x| x.0 > FELL)
}

/// Of the loop from part `i` to part `j`.
fn between(z: &CMatrix, i: usize, j: usize) -> Complex64 {
    z.get(i, i) + z.get(j, j) - z.get(i, j) - z.get(j, i)
}

/// A rail from direct current up, by whatever halves can tell it: `bundle`'s
/// copper of `nets` (rail, reference) inside `area` (m) for the circuit, and
/// the fields between its planes. Where the fields have no answer, as on a rail
/// without planes or one whose parts only tracks join, it is the circuit's
/// alone, and says why.
///
/// # Errors
/// Parts that no copper joins, and what neither half can tell.
pub fn answer(
    bundle: &[u8],
    (nets, parts): ((&str, &str), &[String]),
    settings: (sheet::plan::Sizes, f64, usize),
    (area, freqs): (Option<[[f64; 2]; 2]>, &[f64]),
) -> Result<Outcome, String> {
    let copper = crate::steady::circuit(bundle, nets, parts, area)?;
    let copper = copper.ok_or("no copper joins the parts")?;
    let model = crate::board::plain(bundle, nets, parts);
    let top = match &model {
        Ok(m) => meeting(m)?[1],
        Err(_) => copper.top(),
    };
    let slow = Slow::new(&copper, std::f64::consts::TAU * top, settings.2)?;
    let why = match &model {
        Ok(m) => match run_from_dc(m, settings, (&slow, freqs)) {
            Err(e) => e,
            done => return done,
        },
        Err(e) => e.clone(),
    };
    let mut out = alone(&copper, &slow, (top, freqs))?;
    out.parts = parts.to_vec();
    out.warnings
        .insert(0, format!("the circuit's answer alone: {why}"));
    Ok(out)
}

/// The circuit's answer at every frequency. Above `top` (Hz) its foils are too
/// coarse for how current crowds: the loops keep their inductance, and their
/// resistance grows as the skin gets thinner.
///
/// # Errors
/// Nets that nowhere face.
pub fn alone(
    copper: &Circuit,
    slow: &Slow,
    (top, freqs): (f64, &[f64]),
) -> Result<Outcome, String> {
    use std::f64::consts::TAU;
    let one = |&f: &f64| -> Result<CMatrix, String> {
        let common = copper.common(TAU * f).ok_or("the nets nowhere face")?;
        let z = slow.at(TAU * f.min(top))?;
        let over = (f / top).max(1.0);
        Ok(CMatrix::from_fn(z.n(), |i, j| {
            let v = z.get(i, j);
            Complex64::new(v.re * over.sqrt(), v.im * over) + common
        }))
    };
    let above = freqs.iter().any(|f| *f > top);
    let warning = format!(
        "above {:.0} MHz the inductance is the last one solved and resistance grows with the \
         root of frequency",
        top / 1e6
    );
    Ok(Outcome {
        parts: (0..slow.parts()).map(|k| k.to_string()).collect(),
        z: freqs.iter().map(one).collect::<Result<_, _>>()?,
        unknowns: slow.branches,
        elements: slow.branches,
        left_open: 0,
        worst_circle: 1.0,
        gap: None,
        warnings: above.then_some(warning).into_iter().collect(),
    })
}

/// The largest difference of `part` of the loops between any two parts, over the
/// first's.
fn apart(one: &CMatrix, two: &CMatrix, part: fn(Complex64) -> Complex64) -> f64 {
    let p = one.n();
    let pairs = (0..p).flat_map(|i| (i + 1..p).map(move |j| (i, j)));
    let off = |(i, j)| {
        let (a, b) = (part(between(one, i, j)), part(between(two, i, j)));
        (b - a).norm() / a.norm()
    };
    pairs.map(off).fold(0.0, f64::max)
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
    let (above, warnings) = above_planes(m, threads);
    let show = std::env::var_os("TIMES").is_some();
    let t0 = std::time::Instant::now();
    let tell = |what: &str| {
        if show {
            eprintln!("{:8.2} s {what}", t0.elapsed().as_secs_f64());
        }
    };
    let layers = sheet::layers::Layers::new(&m.planes, &m.gaps)?;
    // the current's way across a part's gap differs from lane to lane
    let along = |c: &usize| -> Vec<crate::kernel::curve::Pt> {
        let Some(s) = m.strips.get(c) else {
            let posts = m.chains[*c].iter();
            return posts.map(|&(p, _)| m.posts[p].centre).collect();
        };
        let at = |x: f64| [0, 1].map(|k| s.from[k] + x * (s.to[k] - s.from[k]));
        [0.0, 0.3, 0.5, 0.7, 1.0].map(at).to_vec()
    };
    for (_, chains) in &m.parts {
        let pairs = chains.iter().find_map(|c| m.strips.get(c).map(|s| s.pairs));
        let from = match pairs.unwrap_or(chains.len()) {
            0..4 => 0.0,
            4..16 => 1e-3,
            _ => 2e-3,
        };
        let all = chains.iter().flat_map(along);
        sizes.focus.extend(all.map(|p| (p, from)));
    }
    sizes.focus.extend(m.tracks.iter().map(|&p| (p, 0.0)));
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
        let missing = layers.missing(&plan, (&m.conductors, &m.planes), threads);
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
    // far from the parts cells are too coarse for the narrowest clearances:
    // the copper round such a point is taken back from one of the nets
    for last in [false, false, false, true] {
        let touching = layers.touching((&plan, &missing), (&m.conductors, &m.planes));
        let close = |p: &&(usize, crate::kernel::curve::Pt)| local.distance(p.1) < NEAR;
        let wrong = touching.iter().find(|p| last || close(p));
        if let Some(&(l, at)) = wrong {
            let [x, y] = at.map(|v| v * 1e3);
            return Err(format!(
                "copper of two nets touches at {} points, one at {x:.2}, {y:.2} mm on copper layer {}",
                touching.len(),
                l + 1
            ));
        }
        if touching.is_empty() {
            break;
        }
        layers.part((&plan, &mut missing), (&m.conductors, &m.planes), &touching);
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
        let layer = layers.of[s.on];
        let ends = (s.from, s.to);
        let free = sheet::layers::free_width(&plan, &missing[layer], ends);
        let strip = sheet::system::Strip {
            layer,
            ends,
            width: s.width.min(free),
        };
        if show && free < s.width {
            tell(&format!(
                "lane {c}: {:.3} of its {:.3} mm on copper",
                free * 1e3,
                s.width * 1e3
            ));
        }
        (c, strip)
    });
    // the lanes of a part's pads are at one voltage
    let ties: Vec<Vec<usize>> = m
        .parts
        .iter()
        .map(|p| {
            p.1.iter()
                .copied()
                .filter(|c| m.strips.contains_key(c))
                .collect()
        })
        .collect();
    let tied: std::collections::BTreeSet<usize> = ties
        .iter()
        .flat_map(|t| t.iter().skip(1).copied())
        .collect();
    let kept: Vec<usize> = (0..m.chains.len()).filter(|c| !tied.contains(c)).collect();
    let op = sys.operator(&barrels, (columns, &strips.collect(), &ties))?;
    tell(&format!("{} entries", op.pattern.nnz_lower()));
    let z = op.sweep(freqs)?;
    tell("solved");
    let facing = facing(m, &layers, (&plan, &missing));
    let out = Outcome {
        parts: m.parts.iter().map(|p| p.0.clone()).collect(),
        z: from_pads(m, &above, (z, &kept), freqs)?,
        unknowns: sys.n(),
        elements: plan.t.len(),
        left_open: 0,
        worst_circle: 1.0,
        gap: None,
        warnings,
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

#[cfg(test)]
mod tests {
    use super::{CMatrix, Complex64, falls, share};

    #[test]
    fn one_half_goes_over_into_the_other() {
        let band = [4e6, 16e6];
        assert_eq!((share(band, 1e6), share(band, 4e6)), (0.0, 0.0));
        assert_eq!((share(band, 16e6), share(band, 1e9)), (1.0, 1.0));
        assert!((share(band, 8e6) - 0.5).abs() < 1e-12);
        assert!(share(band, 6e6) < share(band, 7e6));
    }

    #[test]
    fn a_resistance_that_falls_is_told() {
        let at =
            |r: f64| CMatrix::from_fn(2, |i, j| Complex64::new(if i == j { r } else { 0.0 }, 1.0));
        let z = [1.0, 2.0, 1.5, 0.5].map(at);
        let all: Vec<(f64, &CMatrix)> = (1..).map(f64::from).zip(&z).collect();
        assert_eq!(falls(&all[..2], 4.0), None);
        assert_eq!(falls(&all, 3.0), Some((0.25, 3.0)));
        assert_eq!(falls(&all, 4.0), Some((0.75, 4.0)));
    }
}
