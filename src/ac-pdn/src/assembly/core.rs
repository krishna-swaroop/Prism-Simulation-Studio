//! Multilayer assembly.
//!
//! One potential per conductor, on a cut mesh of the conductor's *active*
//! region (where it faces another conductor). A gap is a pair of conductors
//! of the stack with no conductor of the analysis between them at that
//! point; its region is the two conductors minus every conductor between.
//! Its energy couples the two potentials through the difference
//! `u = φ_upper − φ_lower`: per piece of the gap region the element matrices
//! of `u` are stamped as `[[K, −K], [−K, K]]` on the two conductors' unknowns.
//!
//! Conductors are thick in this first version (`Z_tr = 0`; [`super::transfer`] adds the rest): each gap
//! has its own `jωμ₀h + Z_self + Z_self` and the gaps of a column decouple
//! except through shared potentials.
//!
//! The weak form sees only gap voltages, so adding a nodal function to every
//! conductor linked at a node changes nothing. Small cuts are aggregated by
//! the rules of [`super::constrain`] (one root element per node for every slaved unknown
//! there; the *difference* to an unslaved companion slaved when one exists;
//! left unslaved when a group-mate exists but no companion), and one unknown
//! per remaining (node, linked group) is removed as the reference (rule 4).

use super::ports::*;
use crate::kernel::curve::Pt;
use crate::kernel::cut::{CutMesh, Piece, par_map_items};
use crate::kernel::mesh::BgMesh;
use crate::kernel::poly::{element_integrals, full_element, physical};
use crate::kernel::region::Region;
use crate::kernel::shape::{Conductor, Shape};
use pi_board::material::Stack;
use std::collections::BTreeMap;

/// Breadth-first search depth when looking for a root (pieces).
pub(crate) const DEPTH: u32 = 8;

/// A pair of conductors (stack indices, top first) that face each other
/// where nothing of the analysis lies between, and the material between
/// their facing surfaces.
#[derive(Clone, Debug)]
pub struct Gap {
    pub upper: usize,
    pub lower: usize,
    pub stack: Stack,
}

/// Every pair `upper < lower`, with `stack(upper, lower)` the material
/// between their facing surfaces (sub-layers in series).
#[must_use]
pub fn all_pairs(n: usize, stack: &dyn Fn(usize, usize) -> Stack) -> Vec<Gap> {
    let mut out = Vec::new();
    for upper in 0..n {
        for lower in upper + 1..n {
            out.push(Gap {
                upper,
                lower,
                stack: stack(upper, lower),
            });
        }
    }
    out
}

/// Regions built at once. Each union holds a noded copy of the conductors
/// it names while it runs, so more threads raise the peak memory.
const REGION_THREADS: usize = 4;

/// The regions of a model: each conductor's active region and every gap's
/// region that is not empty.
pub struct Regions {
    pub active: Vec<Region>,
    /// `(index into the gaps, region)`.
    pub gaps: Vec<(usize, Region)>,
    /// The shared conductor list the regions' [`Region::global`] indices
    /// refer to: the stack, then per gap with posts one conductor of disks.
    pub all: Vec<Conductor>,
    /// The tolerance scale every region of the model is noded at.
    pub scale: f64,
}

impl Regions {
    #[must_use]
    /// `posts` are cut out of their own gap only (a port post joins its two
    /// conductors through that gap; the conductors keep their copper).
    pub fn new(conductors: &[Conductor], gaps: &[Gap], posts: &[MlPost]) -> Self {
        let n = conductors.len();
        // Shared conductor list: the stack, then per gap with posts one
        // conductor holding all their disks.
        let mut all: Vec<Conductor> = conductors.to_vec();
        let mut disks: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for gap in gaps {
            let key = (gap.upper, gap.lower);
            let solids: Vec<_> = posts
                .iter()
                .filter(|p| (p.upper, p.lower) == key)
                .flat_map(|p| p.disk().solids)
                .collect();
            if !solids.is_empty() {
                disks.insert(key, all.len());
                all.push(Conductor::new(solids));
            }
        }
        // copper extents: a gap whose two conductors' extents miss each
        // other is empty, and a conductor between them that misses their
        // common extent cannot cut it (with floating copper, most of the
        // every-pair gaps are of the first kind)
        let extent: Vec<Option<crate::kernel::curve::Bbox>> = all.iter().map(extent_of).collect();
        let common = |gap: &Gap| match (extent[gap.upper], extent[gap.lower]) {
            (Some(a), Some(b)) if crate::kernel::curve::bbox_overlap(&a, &b) => Some([
                [a[0][0].max(b[0][0]), a[0][1].max(b[0][1])],
                [a[1][0].min(b[1][0]), a[1][1].min(b[1][1])],
            ]),
            _ => None,
        };
        let clause = |gap: &Gap, ib: &crate::kernel::curve::Bbox| crate::kernel::region::Clause {
            all: vec![gap.upper, gap.lower],
            any: Vec::new(),
            none: (gap.upper + 1..gap.lower)
                .filter(|&k| extent[k].is_some_and(|e| crate::kernel::curve::bbox_overlap(&e, ib)))
                .chain(disks.get(&(gap.upper, gap.lower)).copied())
                .collect(),
        };
        // Every union is independent: each runs on its own thread, at most
        // REGION_THREADS at once. Each holds only the conductors its clauses
        // name (a gap: its two conductors, those between, its disks), all at
        // the model's tolerance scale.
        let scale = crate::kernel::region::scale_of(&all);
        let threads = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(REGION_THREADS);
        let model_gaps = gaps;
        let indexed: Vec<(usize, &Gap)> = gaps.iter().enumerate().collect();
        let indexed: Vec<(usize, &Gap, crate::kernel::curve::Bbox)> = indexed
            .into_iter()
            .filter_map(|(g, gap)| common(gap).map(|ib| (g, gap, ib)))
            .collect();
        let gaps: Vec<(usize, Region)> = par_map_items(&indexed, threads, &|&(g, gap, ib)| {
            // the region lies in the two conductors' common extent: solids
            // outside it cannot change it (grown by the coincidence
            // tolerance, so a solid touching its edge stays)
            let window =
                crate::kernel::curve::bbox_grow(ib, crate::kernel::region::COINCIDE * scale * 4.0);
            let r = Region::union_of_within(&all, &[clause(gap, &ib)], scale, Some(&window));
            (!r.curves.is_empty() && r.area() > 0.0).then_some((g, r))
        })
        .into_iter()
        .flatten()
        .collect();
        // A conductor's active region: the union of the gaps it bounds, by
        // their finished boundaries (unioning their clauses instead nodes
        // every conductor any of them names again: with floating copper,
        // nearly all of them for every conductor)
        let conductors: Vec<usize> = (0..n).collect();
        let active = par_map_items(&conductors, threads, &|&k| {
            let mine: Vec<&Region> = gaps
                .iter()
                .filter(|(g, _)| model_gaps[*g].upper == k || model_gaps[*g].lower == k)
                .map(|(_, r)| r)
                .collect();
            Region::union_of_regions(&mine, scale)
        });
        Self {
            active,
            gaps,
            all,
            scale,
        }
    }
}

/// The bounding box of a conductor's added copper; `None` without any.
fn extent_of(c: &Conductor) -> Option<crate::kernel::curve::Bbox> {
    c.solids
        .iter()
        .filter(|s| s.role == crate::kernel::shape::Role::Add)
        .map(|s| s.shape.bbox)
        .reduce(crate::kernel::curve::bbox_union)
}

/// One piece of a gap region: its gap, the unknowns of the upper conductor
/// then of the lower one (full numbering), and the element matrices of `u`.
#[derive(Clone, Debug)]
pub struct GapPiece {
    pub gap: u32,
    pub elem: u32,
    pub frac: f64,
    /// Arc parts of its boundary (post circles).
    pub arcs: Vec<crate::kernel::curve::Curve>,
    /// Region-boundary parts of its boundary, region on the left.
    pub bnd: Vec<crate::kernel::curve::Curve>,
    pub dofs: [u32; 12],
    pub k: [[f64; 6]; 6],
    pub m: [[f64; 6]; 6],
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct CoreStats {
    pub conductor_unknowns: Vec<usize>,
    pub gap_pieces: usize,
    /// Gap pieces whose owning conductor piece was not found (skipped).
    pub orphan_pieces: usize,
    pub groups: usize,
    pub seconds: f64,
}

/// Unknowns of every conductor (full numbering: conductor `k` from
/// `off[k]`), the gap pieces and the linked groups.
pub struct Core<'a> {
    pub mesh: &'a BgMesh,
    pub cms: Vec<CutMesh<'a>>,
    pub off: Vec<usize>,
    pub n: usize,
    pub dof_cond: Vec<u32>,
    pub dof_node: Vec<u32>,
    pub pieces: Vec<GapPiece>,
    /// Linked group of every unknown.
    pub group: Vec<u32>,
    pub stats: CoreStats,
    /// Each gap's cut mesh, kept for the error indicator
    /// ([`Core::new_keeping`]; empty otherwise).
    pub gap_cuts: Vec<GapCut<'a>>,
}

/// One gap's cut mesh and, per piece, its gap piece in [`Core::pieces`].
pub struct GapCut<'a> {
    pub gap: usize,
    pub cm: CutMesh<'a>,
    pub piece: Vec<Option<u32>>,
}

/// A point inside `p` (physical): its centroid when that is inside, else a
/// point just left of a boundary part (the piece is on the left).
pub(crate) fn interior_point(mesh: &BgMesh, p: &Piece) -> Pt {
    let m = &p.mom;
    let r = [
        p.centre[0] + m[1][0] / m[0][0],
        p.centre[1] + m[0][1] / m[0][0],
    ];
    let x = mesh.affine[p.elem as usize].to_phys(r);
    if p.loops.is_empty() {
        return x;
    }
    let shape = Shape::new(p.loops.clone());
    if shape.contains(x) {
        return x;
    }
    let eps = 1e-6 * mesh.affine[p.elem as usize].diam;
    for c in p.loops.iter().flatten() {
        let (q, t) = (c.at(0.5), c.tangent(0.5));
        let l = t[0].hypot(t[1]);
        if l > 0.0 {
            let y = [q[0] - t[1] / l * eps, q[1] + t[0] / l * eps];
            if shape.contains(y) {
                return y;
            }
        }
    }
    x
}

/// The piece of conductor mesh `cm` in element `e` that contains `x`.
pub(crate) fn owner_in(cm: &CutMesh, e: usize, x: Pt) -> Option<u32> {
    let list = &cm.elem_pieces[e];
    match list.len() {
        0 => None,
        1 => Some(list[0]),
        _ => list.iter().copied().find(|&p| {
            let loops = &cm.pieces[p as usize].loops;
            !loops.is_empty() && Shape::new(loops.clone()).contains(x)
        }),
    }
}

fn find(uf: &mut [u32], mut x: u32) -> u32 {
    while uf[x as usize] != x {
        uf[x as usize] = uf[uf[x as usize] as usize];
        x = uf[x as usize];
    }
    x
}

/// Connected groups of unknowns linked through gap pieces, numbered from 0.
fn groups(n: usize, pieces: &[GapPiece]) -> (Vec<u32>, usize) {
    let mut uf: Vec<u32> = (0..n as u32).collect();
    for gp in pieces {
        for i in 0..6 {
            let (a, b) = (find(&mut uf, gp.dofs[i]), find(&mut uf, gp.dofs[6 + i]));
            if a != b {
                uf[a.max(b) as usize] = a.min(b);
            }
        }
    }
    let mut label = vec![u32::MAX; n];
    let mut out = vec![0u32; n];
    let mut count = 0u32;
    for d in 0..n {
        let r = find(&mut uf, d as u32) as usize;
        if label[r] == u32::MAX {
            label[r] = count;
            count += 1;
        }
        out[d] = label[r];
    }
    (out, count as usize)
}

impl<'a> Core<'a> {
    #[must_use]
    pub fn new(mesh: &'a BgMesh, regions: &'a Regions, gaps: &[Gap], threads: usize) -> Self {
        Self::build(mesh, regions, gaps, (threads, false))
    }

    /// As [`Core::new`], keeping every gap's cut mesh for the indicator.
    #[must_use]
    pub fn new_keeping(
        mesh: &'a BgMesh,
        regions: &'a Regions,
        gaps: &[Gap],
        threads: usize,
    ) -> Self {
        Self::build(mesh, regions, gaps, (threads, true))
    }

    fn build(
        mesh: &'a BgMesh,
        regions: &'a Regions,
        gaps: &[Gap],
        (threads, keep): (usize, bool),
    ) -> Self {
        let start = std::time::Instant::now();
        let cms: Vec<CutMesh<'a>> = regions
            .active
            .iter()
            .map(|r| CutMesh::new(mesh, r, threads))
            .collect();
        let mut off = vec![0usize];
        for c in &cms {
            off.push(off[off.len() - 1] + c.ndof);
        }
        let n = off[cms.len()];
        let mut dof_cond = Vec::with_capacity(n);
        let mut dof_node = Vec::with_capacity(n);
        for (k, c) in cms.iter().enumerate() {
            dof_cond.extend(std::iter::repeat_n(k as u32, c.ndof));
            dof_node.extend_from_slice(&c.dof_node);
        }
        let mut stats = CoreStats {
            conductor_unknowns: cms.iter().map(|c| c.ndof).collect(),
            ..CoreStats::default()
        };
        let mut pieces = Vec::new();
        let mut gap_cuts = Vec::new();
        for (g, region) in &regions.gaps {
            let gap = &gaps[*g];
            let gc = CutMesh::new_with(mesh, region, threads, true);
            let mut map = Vec::with_capacity(gc.pieces.len());
            for gp in &gc.pieces {
                match gap_piece(mesh, &cms, &off, (*g, gap), gp) {
                    Some(p) => {
                        map.push(Some(pieces.len() as u32));
                        pieces.push(p);
                    }
                    None => {
                        map.push(None);
                        stats.orphan_pieces += 1;
                    }
                }
            }
            if keep {
                gap_cuts.push(GapCut {
                    gap: *g,
                    cm: gc,
                    piece: map,
                });
            }
        }
        stats.gap_pieces = pieces.len();
        let (group, ngroups) = groups(n, &pieces);
        stats.groups = ngroups;
        stats.seconds = start.elapsed().as_secs_f64();
        Self {
            mesh,
            cms,
            off,
            n,
            dof_cond,
            dof_node,
            pieces,
            group,
            stats,
            gap_cuts,
        }
    }
}

pub(crate) fn gap_piece(
    mesh: &BgMesh,
    cms: &[CutMesh],
    off: &[usize],
    (g, gap): (usize, &Gap),
    gp: &Piece,
) -> Option<GapPiece> {
    let e = gp.elem as usize;
    let x = interior_point(mesh, gp);
    let pu = owner_in(&cms[gap.upper], e, x)? as usize;
    let pl = owner_in(&cms[gap.lower], e, x)? as usize;
    let aff = &mesh.affine[e];
    let ints = if gp.frac == 1.0 && gp.centre == [0.0, 0.0] {
        *full_element()
    } else {
        element_integrals(gp.centre, &gp.mom)
    };
    let (k, m) = physical(&ints, aff.det, &aff.jinv);
    let mut dofs = [0u32; 12];
    for i in 0..6 {
        dofs[i] = (off[gap.upper] + cms[gap.upper].dofmap[pu][i] as usize) as u32;
        dofs[6 + i] = (off[gap.lower] + cms[gap.lower].dofmap[pl][i] as usize) as u32;
    }
    Some(GapPiece {
        gap: g as u32,
        elem: gp.elem,
        frac: gp.frac,
        arcs: gp.arcs.clone(),
        bnd: gp.bnd.clone(),
        dofs,
        k,
        m,
    })
}
