//! The currents of steady flow, and what lies between them and those of high
//! frequency.
//!
//! At given port currents, flow at high frequency has the least magnetic
//! energy of all flows and flow at direct current the least loss. The energy
//! between the first and any flow without port currents is then zero, and so
//! is the loss between the second and any such flow. A mix of the two flows
//! has therefore the impedance
//!
//! `Z(ω) = R_d + jωL_h + (ΔR⁻¹ + (jωΔL)⁻¹)⁻¹`, `ΔR = R_h − R_d`, `ΔL = L_d − L_h`,
//!
//! which is right at both ends (after Thomson's and Kelvin's theorems).
//!
//! [`flow`] takes `R_d` and the currents from the direct current engine's mesh
//! and its branches ([`peec_loop::dcmesh`]) and `L_d` from the currents'
//! energy. A part's own body carries its current straight between its pads.

use crate::kernel::cut::par_map_items;
use board_model::model::{BoardModel, ContactKind};
use board_model::poly::Rect;
use dc_grid::circuit::Plating;
use dc_grid::cutcell::{cell_rect, children};
use dc_grid::grid::{Descriptor, align};
use dc_grid::mesh::{
    Mesh, MeshOptions, PadAssociation, PadContact, ViaContact, build_refined, shared_grid,
};
use dc_grid::network::{Branch, Injection, Shunt, assemble, rhs};
use dc_grid::refine::Refinement;
use dc_grid::solve::{Backend, FaerCholesky};
use peec_loop::dcmesh;
use peec_loop::kernel::{Axis, Bar, Element, evaluate};
use peec_loop::region::{NM, Window, cropped};
use sim_numerics::Complex64;
use sim_numerics::matrix::CMatrix;
use std::collections::{BTreeMap, BTreeSet};

use crate::policy::{COPPER_SIGMA, COPPER_THICKNESS, MU0, PLATING_M};

/// Smallest cell, at the parts' pads (m), and halvings from the largest.
const FINEST: f64 = 0.1e-3;
const LEVELS: u8 = 3;
/// A cell may be as wide as this share of its way to the nearest pad.
const GROWS: f64 = 0.3;
/// Conductance that holds a part's pads on one net together (S).
const HELD: f64 = 1e5;
/// Lowering tolerance (nm).
const TOLERANCE: f64 = 1e3;

/// Resistance and inductance between parts in steady flow, row-major.
#[derive(Clone, Debug)]
pub struct Flow {
    pub parts: usize,
    pub resistance: Vec<f64>,
    pub inductance: Vec<f64>,
    pub branches: usize,
}

/// A pad.
struct Pad {
    /// Its unknowns, the share each takes and where they are.
    spread: Vec<(u32, f64, [f64; 2])>,
    middle: [f64; 3],
    /// Half its width each way (m).
    half: [f64; 2],
}

/// The flow between `parts` on the copper of `nets`, that inside `area` (m)
/// if there is one. `None`: some part has no way to another.
///
/// # Errors
/// A bundle, mesh or solve that fails, named.
pub fn flow(
    bundle: &[u8],
    nets: (&str, &str),
    parts: &[String],
    (area, threads): (Option<[[f64; 2]; 2]>, usize),
) -> Result<Option<Flow>, String> {
    let t0 = std::time::Instant::now();
    let bundle = prism_bundle::EngineBundle::open(bundle).map_err(text)?;
    let geometry = bundle.geometry().map_err(text)?;
    let both: BTreeSet<String> = [nets.0.to_string(), nets.1.to_string()].into();
    let (model, _) = board_model::planes::build(&geometry, &both, TOLERANCE).map_err(text)?;
    let model = match area {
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
    tell(t0, "copper");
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
    let mut boxes: Vec<Rect> = Vec::new();
    let mut found: Vec<[BTreeMap<String, ([f64; 3], [f64; 2])>; 2]> =
        parts.iter().map(|_| Default::default()).collect();
    for plane in &model.planes {
        let z = -model
            .conductor(&plane.slice_key)
            .map_or(0.0, |c| c.mid_depth_m);
        for c in &plane.contacts {
            let ContactKind::Pad(key) = &c.kind else {
                continue;
            };
            let Some(n) = mine(key) else { continue };
            let b = c.bounds;
            boxes.push(b);
            let at = [
                0.5 * (b.min_x + b.max_x) / NM,
                0.5 * (b.min_y + b.max_y) / NM,
                z,
            ];
            let half = [
                0.5 * (b.max_x - b.min_x) / NM,
                0.5 * (b.max_y - b.min_y) / NM,
            ];
            let side = usize::from(plane.net_key != nets.0);
            // of a drilled pad the first slice
            found[n][side].entry(key.clone()).or_insert((at, half));
        }
    }
    let mesh = cut(&model, &boxes)?;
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
    let net = dcmesh::extract(&model, &mesh, &sheets, &plating, &depths)
        .map_err(text)?
        .net;
    // where each unknown's copper is
    let mut place = vec![[0.0; 3]; mesh.unknowns as usize];
    for (f, &u) in mesh.fragments.iter().zip(&mesh.unknown_of) {
        let at = &mut place[u as usize];
        at[0] += f.area_m2 * f.centroid_m[0];
        at[1] += f.area_m2 * f.centroid_m[1];
        at[2] += f.area_m2;
    }
    let mut pads: Vec<[Vec<Pad>; 2]> = Vec::new();
    for sides in found {
        let one = |side: BTreeMap<String, ([f64; 3], [f64; 2])>| -> Vec<Pad> {
            let all = side.into_iter().filter_map(|(key, (middle, half))| {
                let spread = mesh.pad_spread.get(&key)?.iter().map(|&(u, w)| {
                    let [x, y, a] = place[u as usize];
                    (u, w, [x / a, y / a])
                });
                let spread: Vec<_> = spread.collect();
                (!spread.is_empty()).then_some(Pad {
                    spread,
                    middle,
                    half,
                })
            });
            all.collect()
        };
        pads.push(sides.map(one));
    }
    if pads.iter().flatten().any(Vec::is_empty) {
        return Ok(None);
    }
    solve(&mesh, &net, &pads, threads)
}

/// The mesh, fine at the parts' pads and wider away from them.
fn cut(model: &BoardModel, boxes: &[Rect]) -> Result<Mesh, String> {
    let base = FINEST * f64::from(1_u32 << LEVELS);
    let area: f64 = model.planes.iter().map(|p| p.bounds.area() / NM / NM).sum();
    let options = MeshOptions {
        budget: (area / (base * base)).ceil().max(1.0) as u64,
        accuracy_level: 8,
        pads: PadAssociation::Majority,
        vias: ViaContact::Wall,
        contact: PadContact::Distributed,
    };
    let (grid, _, _) = shared_grid(model, &options).map_err(text)?;
    let splits = |level: u8, cell: [i64; 2]| {
        let r = cell_rect(&grid, level, cell);
        let away = boxes
            .iter()
            .map(|b| peec_loop::region::gap(b, &r))
            .fold(f64::INFINITY, f64::min);
        level < LEVELS && (r.max_x - r.min_x) > GROWS * away.max(FINEST * NM)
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

fn solve(
    mesh: &Mesh,
    net: &peec_loop::network::Network,
    pads: &[[Vec<Pad>; 2]],
    threads: usize,
) -> Result<Option<Flow>, String> {
    let (n, p) = (net.nodes, pads.len());
    let name = |x: usize| u32::try_from(x).unwrap_or(u32::MAX);
    // a node for each part's pads on each net
    let node = |part: usize, side: usize| n + 2 * part + side;
    let size = n + 2 * p;
    let mut all: Vec<Branch> = net
        .branches
        .iter()
        .map(|b| Branch {
            a: name(b.nodes[0]),
            b: name(b.nodes[1]),
            conductance_s: 1.0 / b.r,
        })
        .collect();
    let copper = all.len();
    for (part, sides) in pads.iter().enumerate() {
        for (side, pads) in sides.iter().enumerate() {
            for &(u, w, _) in pads.iter().flat_map(|p| &p.spread) {
                all.push(Branch {
                    a: name(node(part, side)),
                    b: u,
                    conductance_s: HELD * w,
                });
            }
        }
    }
    let mut up: Vec<usize> = (0..size).collect();
    for b in &all {
        let (a, b) = (find(&mut up, b.a as usize), find(&mut up, b.b as usize));
        up[a.max(b)] = a.min(b);
    }
    let roots = [0, 1].map(|side| find(&mut up, node(0, side)));
    if roots[0] == roots[1] {
        return Err("the two nets touch".into());
    }
    for part in 0..p {
        if (0..2).any(|side| find(&mut up, node(part, side)) != roots[side]) {
            return Ok(None);
        }
    }
    // the current between the nets leaves each all over its copper
    let mut area = vec![0.0; size];
    for (f, &u) in mesh.fragments.iter().zip(&mesh.unknown_of) {
        area[u as usize] += f.area_m2;
    }
    let root: Vec<usize> = (0..size).map(|x| find(&mut up, x)).collect();
    let whole = [0, 1].map(|s| {
        (0..size)
            .filter(|&x| root[x] == roots[s])
            .map(|x| area[x])
            .sum::<f64>()
    });
    let shunts: Vec<Shunt> = (0..size)
        .filter(|&x| root[x] == x)
        .map(|x| Shunt {
            unknown: name(x),
            conductance_s: 1.0,
            voltage_v: 0.0,
            source: 0,
        })
        .collect();
    let t0 = std::time::Instant::now();
    let factor = FaerCholesky
        .factor(&assemble(size, &all, &shunts, &[]))
        .map_err(text)?;
    tell(t0, "factor");
    let ports: Vec<usize> = (0..p).collect();
    let volts: Vec<Vec<f64>> = par_map_items(&ports, threads, &|&part| {
        let mut out = vec![0.0; size];
        for (side, sign) in [(0, 1.0), (1, -1.0)] {
            // the engine's injections are what is drawn
            let mut i: Vec<Injection> = (0..size)
                .filter(|&x| root[x] == roots[side] && area[x] > 0.0)
                .map(|x| Injection {
                    unknown: name(x),
                    current_a: sign * area[x] / whole[side],
                    load: 0,
                })
                .collect();
            i.push(Injection {
                unknown: name(node(part, side)),
                current_a: -sign,
                load: 0,
            });
            let v = factor.solve(&rhs(size, &shunts, &i));
            out.iter_mut().zip(v).for_each(|(a, b)| *a += b);
        }
        out
    });
    // by loss, which mirrors itself
    let mut resistance = vec![0.0; p * p];
    let mut currents: Vec<Vec<f64>> = vec![vec![0.0; p]; copper];
    for (b, i) in all[..copper].iter().zip(&mut currents) {
        for (v, i) in volts.iter().zip(i.iter_mut()) {
            *i = b.conductance_s * (v[b.a as usize] - v[b.b as usize]);
        }
        for a in 0..p {
            for c in 0..p {
                resistance[a * p + c] += i[a] * i[c] / b.conductance_s;
            }
        }
    }
    let mut with: Vec<(Element, Vec<f64>)> = net
        .branches
        .iter()
        .zip(currents)
        .filter_map(|(b, i)| Some((b.element?, i)))
        .collect();
    for (part, sides) in pads.iter().enumerate() {
        let v = &volts[part];
        // what each place of each pad takes from the part
        let taken = [0, 1].map(|side| -> Vec<Vec<f64>> {
            let of = |p: &Pad| {
                let one = |&(u, w, _): &(u32, f64, [f64; 2])| {
                    HELD * w * (v[node(part, side)] - v[u as usize]).abs()
                };
                p.spread.iter().map(one).collect()
            };
            sides[side].iter().map(of).collect()
        });
        for (e, i) in body(sides, &taken)? {
            let mut all = vec![0.0; p];
            all[part] = i;
            with.push((e, all));
        }
    }
    tell(t0, "flows");
    let inductance = energy(&with, p, threads)?;
    tell(t0, "energy");
    Ok(Some(Flow {
        parts: p,
        resistance,
        inductance,
        branches: copper,
    }))
}

/// Steps of a part's current on its way from pad to pad.
const STEPS: usize = 4;

/// A flat piece of current along `c`, from `from` to `to`, at the middle
/// `mid` and `half` wide to each side.
fn flat(
    c: usize,
    (from, to): (f64, f64),
    (mid, half, z): (f64, f64, f64),
) -> Result<Element, String> {
    let (mut lo, mut hi) = ([0.0, 0.0, z], [0.0, 0.0, z]);
    (lo[c], hi[c]) = (from.min(to), from.max(to));
    (lo[1 - c], hi[1 - c]) = (mid - half, mid + half);
    let axis = [Axis::X, Axis::Y][c];
    Ok(Bar::new(lo, hi, axis).map_err(text)?.into())
}

/// A part's own current: from the middle of the pads of the second net to
/// those of the first as they carry it, each to near ones first, and from a
/// pad's middle to where its copper takes it.
fn body(pads: &[Vec<Pad>; 2], taken: &[Vec<Vec<f64>>; 2]) -> Result<Vec<(Element, f64)>, String> {
    let (a, b) = (pads[0].len(), pads[1].len());
    let total = |side: usize, k: usize| taken[side][k].iter().sum::<f64>();
    let away = |i: usize, j: usize| {
        let (p, q) = (pads[0][i].middle, pads[1][j].middle);
        (p[0] - q[0]).hypot(p[1] - q[1]).max(1e-6)
    };
    let mut share: Vec<f64> = (0..a * b).map(|k| away(k / b, k % b).powi(-4)).collect();
    // scaled in turns until both sides' currents are met
    for _ in 0..50 {
        for i in 0..a {
            let s: f64 = share[i * b..(i + 1) * b].iter().sum();
            let k = total(0, i) / s.max(1e-300);
            share[i * b..(i + 1) * b].iter_mut().for_each(|v| *v *= k);
        }
        for j in 0..b {
            let s: f64 = (0..a).map(|i| share[i * b + j]).sum();
            let k = total(1, j) / s.max(1e-300);
            (0..a).for_each(|i| share[i * b + j] *= k);
        }
    }
    let mut out = Vec::new();
    for (k, &s) in share.iter().enumerate().filter(|s| *s.1 > 1e-4) {
        let (p, q) = (&pads[1][k % b], &pads[0][k / b]);
        let half = [p.half, q.half]
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min);
        for n in 0..STEPS {
            let at = |n: usize, c: usize| {
                p.middle[c] + (q.middle[c] - p.middle[c]) * n as f64 / STEPS as f64
            };
            for c in 0..2 {
                let (from, to) = (at(n, c), at(n + 1, c));
                if (to - from).abs() > 1e-9 {
                    let mid = 0.5 * (at(n, 1 - c) + at(n + 1, 1 - c));
                    out.push((
                        flat(c, (from, to), (mid, half, q.middle[2]))?,
                        s * (to - from).signum(),
                    ));
                }
            }
        }
    }
    for (pads, taken, sign) in [(&pads[0], &taken[0], 1.0), (&pads[1], &taken[1], -1.0)] {
        for (pad, taken) in pads.iter().zip(taken) {
            for c in 0..2 {
                let step = pad.half[c] / STEPS as f64;
                for (n, way) in (0..STEPS).flat_map(|n| [(n, 1.0), (n, -1.0)]) {
                    // what is taken further out than the middle of this step
                    let past = (n as f64 + 0.5) * step;
                    let beyond = pad.spread.iter().zip(taken);
                    let beyond = beyond.filter(|(s, _)| way * (s.2[c] - pad.middle[c]) > past);
                    let i: f64 = beyond.map(|x| x.1).sum();
                    if i > 0.0 {
                        let at = |n: usize| pad.middle[c] + way * n as f64 * step;
                        let place = (pad.middle[1 - c], pad.half[1 - c], pad.middle[2]);
                        out.push((flat(c, (at(n), at(n + 1)), place)?, sign * way * i));
                    }
                }
            }
        }
    }
    Ok(out)
}

/// A current element as others far off see it.
struct Source<'a> {
    element: &'a Element,
    at: [f64; 3],
    size: f64,
    /// Current times length, per pattern.
    moment: Vec<f64>,
    long: f64,
    current: &'a [f64],
    /// Gauss points, two along the current and two across.
    few: [[f64; 3]; 4],
}

/// Points of a box along each way that stand for what is in it.
const POINTS: [usize; 3] = [4, 4, 3];
const LEAF: usize = 24;
/// A box is seen as its points from further off than this many of its radii.
const FAR: f64 = 1.7;
/// Two elements are points to each other past this many of their sizes.
const APART: f64 = 5.0;
/// Two elements are a few points each past this many; nearer, the closed form.
const BESIDE: f64 = 1.5;

struct Node {
    range: (usize, usize),
    centre: [f64; 3],
    radius: f64,
    points: Vec<[f64; 3]>,
    /// Per point and pattern.
    moments: Vec<f64>,
    parts: Option<(usize, usize)>,
}

/// `∫∫ J_a · J_b μ₀ / 4πR` of every pair of patterns, row-major.
fn energy(all: &[(Element, Vec<f64>)], p: usize, threads: usize) -> Result<Vec<f64>, String> {
    let mut out = vec![0.0; p * p];
    for axis in [Axis::X, Axis::Y, Axis::Z] {
        let mut some: Vec<Source> = all.iter().filter_map(|(e, i)| source(e, i, axis)).collect();
        if some.is_empty() {
            continue;
        }
        let mut nodes = Vec::new();
        let n = some.len();
        split(&mut some, (0, n), p, &mut nodes);
        let every: Vec<usize> = (0..n).collect();
        let chunks: Vec<&[usize]> = every.chunks(256).collect();
        let parts = par_map_items(&chunks, threads, &|some_of| {
            let mut sum = vec![0.0; p * p];
            for &i in *some_of {
                let s = &some[i];
                let a = potential(s, &some, &nodes, p)?;
                for (k, m) in s.current.iter().enumerate().filter(|m| *m.1 != 0.0) {
                    sum[k * p..(k + 1) * p]
                        .iter_mut()
                        .zip(&a)
                        .for_each(|(o, a)| *o += m * a);
                }
            }
            Ok::<_, String>(sum)
        });
        for part in parts {
            out.iter_mut().zip(part?).for_each(|(a, b)| *a += b);
        }
    }
    // what rounding and the points leave between the two halves
    Ok((0..p * p)
        .map(|k| 0.5 * (out[k] + out[k % p * p + k / p]))
        .collect())
}

fn source<'a>(element: &'a Element, current: &'a [f64], axis: Axis) -> Option<Source<'a>> {
    let (at, long, wide, flat) = match element {
        Element::Bar(b) if b.axis() == axis => {
            let k = axis.index();
            let wide = (0..3)
                .filter(|&i| i != k)
                .map(|i| b.extent(i))
                .fold(0.0, f64::max);
            let across = (0..3).find(|&i| i != k && b.extent(i) > 0.0);
            (b.centre(), b.length(), wide, across)
        }
        Element::Barrel(b) if axis == Axis::Z => {
            let ([x, y], [low, high]) = (b.centre(), b.z());
            (
                [x, y, 0.5 * (low + high)],
                b.length(),
                2.0 * b.r_outer(),
                Some(0),
            )
        }
        _ => return None,
    };
    let off = 0.5 / 3f64.sqrt();
    let few = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)].map(|(a, b)| {
        let mut p = at;
        p[axis.index()] += a * off * long;
        if let Some(k) = flat {
            p[k] += b * off * wide;
        }
        p
    });
    Some(Source {
        few,
        element,
        at,
        size: long.hypot(wide),
        moment: current.iter().map(|i| i * long).collect(),
        long,
        current,
    })
}

fn split(all: &mut [Source], (from, to): (usize, usize), p: usize, nodes: &mut Vec<Node>) -> usize {
    let mine = &mut all[from..to];
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for s in mine.iter() {
        for k in 0..3 {
            lo[k] = lo[k].min(s.at[k]);
            hi[k] = hi[k].max(s.at[k]);
        }
    }
    let centre = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
    let half = [0, 1, 2].map(|k| 0.5 * (hi[k] - lo[k]));
    let count = [0, 1, 2].map(|k| if half[k] > 1e-9 { POINTS[k] } else { 1 });
    // Chebyshev points along each way
    let along = |k: usize| -> Vec<f64> {
        let n = count[k];
        let one = |i: usize| ((2 * i + 1) as f64 * std::f64::consts::PI / (2 * n) as f64).cos();
        if n == 1 {
            vec![0.0]
        } else {
            (0..n).map(one).collect()
        }
    };
    let ways = [along(0), along(1), along(2)];
    let mut points = Vec::new();
    for x in &ways[0] {
        for y in &ways[1] {
            for z in &ways[2] {
                points.push([
                    centre[0] + half[0] * x,
                    centre[1] + half[1] * y,
                    centre[2] + half[2] * z,
                ]);
            }
        }
    }
    let mut moments = vec![0.0; points.len() * p];
    for s in mine.iter() {
        let share = [0, 1, 2].map(|k| -> Vec<f64> {
            let x = if half[k] > 1e-9 {
                (s.at[k] - centre[k]) / half[k]
            } else {
                0.0
            };
            let w = &ways[k];
            let one = |i: usize| {
                (0..w.len())
                    .filter(|&j| j != i)
                    .map(|j| (x - w[j]) / (w[i] - w[j]))
                    .product()
            };
            (0..w.len()).map(one).collect()
        });
        let mut n = 0;
        for x in &share[0] {
            for y in &share[1] {
                for z in &share[2] {
                    let w = x * y * z;
                    moments[n * p..(n + 1) * p]
                        .iter_mut()
                        .zip(&s.moment)
                        .for_each(|(a, m)| *a += w * m);
                    n += 1;
                }
            }
        }
    }
    let k = (0..3)
        .max_by(|&a, &b| half[a].total_cmp(&half[b]))
        .unwrap_or(0);
    let me = nodes.len();
    nodes.push(Node {
        range: (from, to),
        centre,
        radius: half[0].hypot(half[1]).hypot(half[2]),
        points,
        moments,
        parts: None,
    });
    if to - from > LEAF && half[k] > 1e-9 {
        let mid = (to - from) / 2;
        mine.select_nth_unstable_by(mid, |a, b| a.at[k].total_cmp(&b.at[k]));
        let a = split(all, (from, from + mid), p, nodes);
        let b = split(all, (from + mid, to), p, nodes);
        nodes[me].parts = Some((a, b));
    }
    me
}

fn away(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [0, 1, 2].map(|k| a[k] - b[k]);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// The flux of every pattern with `s` at one ampere.
fn potential(s: &Source, all: &[Source], nodes: &[Node], p: usize) -> Result<Vec<f64>, String> {
    let unit = MU0 / (4.0 * std::f64::consts::PI) * s.long;
    let mut out = vec![0.0; p];
    let mut stack = vec![0];
    while let Some(k) = stack.pop() {
        let node = &nodes[k];
        if away(s.at, node.centre) > FAR * node.radius + APART * s.size {
            for (x, m) in node.points.iter().zip(node.moments.chunks(p)) {
                let w = unit / away(s.at, *x);
                out.iter_mut().zip(m).for_each(|(o, m)| *o += w * m);
            }
        } else if let Some((a, b)) = node.parts {
            stack.extend([a, b]);
        } else {
            for o in &all[node.range.0..node.range.1] {
                let r = away(s.at, o.at);
                let size = s.size.max(o.size);
                let m = if r > APART * size {
                    unit * o.long / r
                } else if r > BESIDE * size {
                    let all = s
                        .few
                        .iter()
                        .flat_map(|a| o.few.iter().map(|b| away(*a, *b).recip()));
                    unit * o.long * all.sum::<f64>() / 16.0
                } else {
                    evaluate(s.element, o.element).map_err(text)?.value
                };
                out.iter_mut().zip(o.current).for_each(|(a, i)| *a += m * i);
            }
        }
    }
    Ok(out)
}

/// Steady flow joined to the flow at high frequency, known at one frequency
/// and above.
pub struct Mix {
    /// That frequency (rad/s).
    from: f64,
    /// `R_h` and `L_h` there.
    high: [Vec<f64>; 2],
    /// `ΔR` and `ΔL`.
    more: [Vec<f64>; 2],
    /// What `R_h` lacks where it is below `R_d`, which no flow can be.
    short: Vec<f64>,
}

impl Mix {
    /// `loops` is the parts' matrix at `from` (rad/s) without the voltage all
    /// have in common.
    ///
    /// # Errors
    /// Matrices without eigenvalues.
    pub fn new(flow: &Flow, loops: &CMatrix, from: f64) -> Result<Self, String> {
        let p = flow.parts;
        let at = |k: usize| 0.5 * (loops.get(k / p, k % p) + loops.get(k % p, k / p));
        let r: Vec<f64> = (0..p * p).map(|k| at(k).re).collect();
        let l: Vec<f64> = (0..p * p).map(|k| at(k).im / from).collect();
        let dr = positive(p, |k| r[k] - flow.resistance[k])?;
        let dl = positive(p, |k| flow.inductance[k] - l[k])?;
        let short = (0..p * p)
            .map(|k| flow.resistance[k] + dr[k] - r[k])
            .collect();
        Ok(Self {
            from,
            high: [r, l],
            more: [dr, dl],
            short,
        })
    }

    /// `R_h + jωL_h`.
    #[must_use]
    pub fn high(&self, w: f64) -> CMatrix {
        let n = self.high[0].len().isqrt();
        CMatrix::from_fn(n, |i, j| {
            Complex64::new(self.high[0][i * n + j], w * self.high[1][i * n + j])
        })
    }

    /// What `Z(ω)` has besides the flow at high frequency; it dies out
    /// above.
    ///
    /// # Errors
    /// Matrices the mix has no answer for.
    pub fn besides(&self, w: f64) -> Result<CMatrix, String> {
        let ([dr, dl], n) = (&self.more, self.short.len().isqrt());
        let sum = CMatrix::from_fn(n, |i, j| Complex64::new(dr[i * n + j], w * dl[i * n + j]));
        let right = CMatrix::from_fn(n, |i, j| Complex64::new(-dr[i * n + j], 0.0));
        // ΔR (ΔR + jωΔL)⁻¹ jωΔL − ΔR = −ΔR (ΔR + jωΔL)⁻¹ ΔR
        let x = sum.solve(&right).map_err(text)?;
        let left = 1.0 / (1.0 + (w / self.from).powi(2));
        Ok(CMatrix::from_fn(n, |i, j| {
            let mixed: Complex64 = (0..n).map(|k| dr[i * n + k] * x.get(k, j)).sum();
            mixed + left * self.short[i * n + j]
        }))
    }
}

/// The matrix without the parts whose energy is negative.
fn positive(n: usize, of: impl Fn(usize) -> f64) -> Result<Vec<f64>, String> {
    let m = faer::Mat::from_fn(n, n, |i, j| 0.5 * (of(i * n + j) + of(j * n + i)));
    let e = m
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|e| format!("{e:?}"))?;
    let (s, u) = (e.S(), e.U());
    let top = (0..n).map(|i| s[i].abs()).fold(0.0, f64::max);
    let kept: Vec<f64> = (0..n).map(|i| s[i].max(1e-9 * top)).collect();
    let one = |k: usize| {
        (0..n)
            .map(|i| u[(k / n, i)] * kept[i] * u[(k % n, i)])
            .sum()
    };
    Ok((0..n * n).map(one).collect())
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

    #[test]
    fn boxes_of_far_currents_have_the_energy_of_every_pair() -> Result<(), String> {
        // two sheets of 24 × 24 pieces that carry opposite currents
        let mut all = Vec::new();
        for (z, sign) in [(0.0, 1.0), (-0.2e-3, -1.0)] {
            for k in 0..576 {
                let (i, j) = (f64::from(k % 24), f64::from(k / 24));
                let d = 0.5e-3;
                let e = flat(0, (i * d, (i + 1.0) * d), (j * d, 0.5 * d, z))?;
                all.push((e, vec![sign, sign * (j - 11.5)]));
            }
        }
        let mut pairs = vec![0.0; 4];
        for (a, i) in &all {
            for (b, k) in &all {
                let m = evaluate(a, b).map_err(text)?.value;
                (0..4).for_each(|n| pairs[n] += m * i[n / 2] * k[n % 2]);
            }
        }
        let fast = energy(&all, 2, 2)?;
        for n in [0, 3] {
            assert!(
                (fast[n] / pairs[n] - 1.0).abs() < 1e-3,
                "{fast:?} {pairs:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn the_mix_is_right_at_both_ends() -> Result<(), String> {
        let (r, l) = (1e-3, 5e-9);
        let flow = Flow {
            parts: 1,
            resistance: vec![r],
            inductance: vec![l],
            branches: 0,
        };
        let w0 = 1e7;
        let (rh, lh) = (3e-3, 2e-9);
        let high = CMatrix::from_fn(1, |_, _| Complex64::new(rh, w0 * lh));
        let mix = Mix::new(&flow, &high, w0)?;
        let z = |w: f64| Ok::<_, String>(mix.high(w).get(0, 0) + mix.besides(w)?.get(0, 0));
        let low = z(1e2)?;
        assert!((low.re / r - 1.0).abs() < 1e-4 && (low.im / 1e2 / l - 1.0).abs() < 1e-4);
        assert!(mix.besides(1e10)?.get(0, 0).norm() < 2e-4);
        // a resistance below that of steady flow is not kept
        let least = CMatrix::from_fn(1, |_, _| Complex64::new(0.5e-3, w0 * lh));
        let mix = Mix::new(&flow, &least, w0)?;
        let z = mix.high(1e2).get(0, 0) + mix.besides(1e2)?.get(0, 0);
        assert!((z.re / r - 1.0).abs() < 1e-3, "{z}");
        Ok(())
    }
}
