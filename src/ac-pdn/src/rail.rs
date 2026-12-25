//! One rail end to end: the board, its mesh, the system, the sweep.

use crate::assembly::via::{close_pairs, stitch_matrices};
use crate::assembly::{self, MlPost, Prefer, transfer};
use crate::board::Model;
use crate::kernel::agg::ETA;
use crate::kernel::bg::{BgSpec, background};
use crate::kernel::curve::bbox_union;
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
    /// Worst share of a port or barrel circle that bounds its gap (1: all).
    pub worst_circle: f64,
}

/// The impedance of `m` between its parts at `freqs`.
///
/// # Errors
/// A mesh, system or solve that fails, named.
pub fn run(m: &Model, s: Settings, freqs: &[f64]) -> Result<Outcome, String> {
    let mut posts = m.posts.clone();
    posts.extend(m.stitches.iter().map(|x| x.post));
    let regions = assembly::Regions::new(&m.conductors, &m.gaps, &posts);
    let mesh = background(&spec_of(m, s, &posts)?)?;
    let mut core = assembly::Core::new(&mesh, &regions, &m.gaps, s.threads);
    assembly::edges::apply(&mut core, &regions, &m.gaps, &m.conductors);
    let c = assembly::constrain(&core, ETA, Prefer::Upper);

    let (ports, on_ports) = assembly::post_vectors(&core, &c, &m.gaps, &m.posts);
    let spans: Vec<MlPost> = m.stitches.iter().map(|x| x.post).collect();
    let (barrels, on_barrels) = assembly::post_vectors(&core, &c, &m.gaps, &spans);
    let classes = transfer::carries_weight(&m.gaps)
        .then(|| transfer::ClassPieces::new(&core, &regions, &m.gaps, s.threads));
    let mut extra = barrels.clone();
    if let Some(cp) = &classes {
        extra.extend(transfer::entries(cp, &c));
    }
    let blocks = assembly::assemble_with(&core, &c, m.gaps.len(), &extra).map_err(text)?;
    let stitch = stitch_matrices(&blocks.pattern, &barrels, &m.stitches).map_err(text)?;
    let coupled = classes
        .as_ref()
        .map(|cp| transfer::Transfer::new(cp, &c, &blocks.pattern))
        .transpose()
        .map_err(text)?;
    let columns: Vec<Column> = m
        .chains
        .iter()
        .map(|(ch, sign)| chain(&ports, ch, *sign))
        .collect();
    let elements = mesh.t.len();
    let sys = Operator::new(blocks, &m.gaps, stitch, coupled.as_ref());
    let nodes: Vec<Vec<usize>> = m.parts.iter().map(|p| p.1.clone()).collect();
    let z = sys
        .sweep(&columns, freqs, s.threads)
        .map_err(text)?
        .iter()
        .map(|z| tie(z, &nodes))
        .collect::<Result<_, _>>()?;
    Ok(Outcome {
        parts: m.parts.iter().map(|p| p.0.clone()).collect(),
        z,
        unknowns: sys.n(),
        elements,
        worst_circle: on_ports.into_iter().chain(on_barrels).fold(1.0, f64::min),
    })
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
    let mut sum: BTreeMap<usize, Complex64> = BTreeMap::new();
    for &p in chain {
        for &(i, v) in &posts[p] {
            *sum.entry(i).or_default() += v * sign;
        }
    }
    sum.into_iter().filter(|(_, v)| v.norm() > 0.0).collect()
}
