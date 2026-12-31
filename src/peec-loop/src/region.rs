//! The copper around a loop: cropped to a window, cut on a graded grid and
//! turned into a network of at most a given number of branches.
//!
//! Cells are fine over the loop's core (the boxes around its switches and
//! capacitors) and coarser further out, the same on the parts' layer and the
//! next, so a trace and its image in the plane below meet the same lattice.
//! Layers behind those two are cut coarser. The cell size is the smallest the branch budget allows. When it
//! would exceed [`COARSEST_M`], the layers furthest from the parts are left
//! out instead: a plane next to the loop screens those behind it.

use crate::dcmesh::{self, Extracted};
use crate::kernel::KernelError;
use board_model::model::{Barrel, BoardModel, Contact, ContactKind, Plane};
use board_model::poly::{self, PolyError, Rect};
use dc_grid::circuit::Plating;
use dc_grid::cutcell::{self};
use dc_grid::grid::{self, Descriptor};
use dc_grid::mesh::{self, Mesh, MeshError, MeshOptions, PadAssociation, PadContact, ViaContact};
use dc_grid::refine::Refinement;
use std::collections::BTreeMap;

/// Nanometres per metre.
pub const NM: f64 = 1e9;
/// Smallest and largest cell over the loop's core (m).
const FINEST_M: f64 = 0.1e-3;
pub const COARSEST_M: f64 = 0.4e-3;
/// Levels of the grid: the background cell is this many halvings coarser
/// than a core cell.
const CORE_LEVEL: u8 = 2;
/// Core cells reach this far beyond the core (nm). A change of cell size bends
/// the current's path, so none lies at a pad, where the current is densest.
const FINE_NM: f64 = 0.1e6;
/// Cells this much further out are at most twice a core cell (nm).
const SKIRT_NM: f64 = 0.5e6;
/// Layers this many places from the nearest part's are cut one level
/// coarser: the layer next to the parts screens them.
const FAR_LAYER: usize = 2;
/// Attempts to bring the network under its budget.
const TRIES: usize = 12;
/// Hole numbers from here on are sites, not the board's.
pub const FIRST_SITE: u32 = u32::MAX - 4096;

/// The board's copper with its resistances.
#[derive(Clone, Copy, Debug)]
pub struct Copper<'a> {
    pub model: &'a BoardModel,
    /// Sheet resistance by slice key (Ω/sq).
    pub sheet: &'a BTreeMap<String, f64>,
    pub plating: Plating,
}

/// A place a via could stand, joining two slices of one net.
#[derive(Clone, Debug, PartialEq)]
pub struct Site {
    /// Centre (nm).
    pub at: [f64; 2],
    pub net: String,
    /// Upper and lower slice.
    pub slices: [String; 2],
    /// Finished hole radius (m).
    pub radius_m: f64,
    pub plating_m: Option<f64>,
}

/// What to mesh.
#[derive(Clone, Debug)]
pub struct Window<'a> {
    pub nets: Vec<&'a str>,
    /// Copper outside this box is left out (nm).
    pub area: Rect,
    /// Boxes meshed finely (nm).
    pub core: Vec<Rect>,
    /// The slices the loop's pads are on.
    pub pad_slices: Vec<&'a str>,
    pub sites: &'a [Site],
    /// Most branches the network may have.
    pub budget: usize,
}

/// Why the region cannot be solved.
#[derive(Debug, thiserror::Error)]
pub enum RegionError {
    #[error(transparent)]
    Mesh(#[from] MeshError),
    #[error(transparent)]
    Poly(#[from] PolyError),
    #[error(transparent)]
    Kernel(#[from] KernelError),
    #[error("slice {0} has no sheet resistance")]
    Sheet(String),
    #[error("the copper around the loop needs {0} branches; the budget is {1}")]
    Budget(usize, usize),
}

/// The meshed region.
#[derive(Debug)]
pub struct Region {
    pub model: BoardModel,
    pub mesh: Mesh,
    pub extracted: Extracted,
    /// Core cell size (m).
    pub cell_m: f64,
    /// Slices with copper of the loop's nets left out for the budget.
    pub left_out: Vec<String>,
}

fn centre(r: &Rect) -> [f64; 2] {
    [(r.min_x + r.max_x) / 2.0, (r.min_y + r.max_y) / 2.0]
}

fn holds(area: &Rect, p: [f64; 2]) -> bool {
    p[0] >= area.min_x && p[0] <= area.max_x && p[1] >= area.min_y && p[1] <= area.max_y
}

/// Distance between two boxes (nm); 0 when they meet.
#[must_use]
pub fn gap(a: &Rect, b: &Rect) -> f64 {
    let dx = (a.min_x - b.max_x).max(b.min_x - a.max_x).max(0.0);
    let dy = (a.min_y - b.max_y).max(b.min_y - a.max_y).max(0.0);
    dx.hypot(dy)
}

/// `plane` inside `area`, without operation labels.
fn crop(plane: &Plane, area: &Rect) -> Result<Option<Plane>, PolyError> {
    if !plane.bounds.intersects(area) {
        return Ok(None);
    }
    let copper = poly::clip_rect(&plane.copper, area)?;
    let Some(bounds) = poly::region_bounds(&copper) else {
        return Ok(None);
    };
    let inside = |c: &&Contact| holds(area, centre(&c.bounds));
    Ok(Some(Plane {
        slice_key: plane.slice_key.clone(),
        net_key: plane.net_key.clone(),
        copper,
        bounds,
        contacts: plane.contacts.iter().filter(inside).cloned().collect(),
        operations: Vec::new(),
    }))
}

/// The barrels of `nets` in `area`; of holes that cut into each other the
/// first stands for both.
fn barrels(model: &BoardModel, w: &Window<'_>) -> Vec<Barrel> {
    let mut out: Vec<(Barrel, [f64; 2])> = Vec::new();
    for b in &model.barrels {
        let Some(at) = b.wall.as_ref().map(|c| centre(&c.bounds)) else {
            continue;
        };
        if !w.nets.contains(&b.net_key.as_str()) || !holds(&w.area, at) {
            continue;
        }
        let wall_m = b.radius_m + b.plating_m.unwrap_or(0.0);
        let cuts = |(o, c): &(Barrel, [f64; 2])| {
            let reach = o.radius_m + o.plating_m.unwrap_or(0.0) + wall_m;
            (c[0] - at[0]).hypot(c[1] - at[1]) < reach * NM * 1.2
        };
        if !out.iter().any(cuts) {
            out.push((b.clone(), at));
        }
    }
    out.into_iter().map(|x| x.0).collect()
}

/// Corners of the disc a site's wall meets.
const DISC_CORNERS: u32 = 16;

fn site_barrel(k: usize, s: &Site) -> Barrel {
    let hole = FIRST_SITE + u32::try_from(k).unwrap_or(0);
    let r = s.radius_m * NM;
    let ring = (0..DISC_CORNERS)
        .map(|i| {
            let a = std::f64::consts::TAU * f64::from(i) / f64::from(DISC_CORNERS);
            [s.at[0] + r * a.cos(), s.at[1] + r * a.sin()]
        })
        .collect();
    let bounds = Rect {
        min_x: s.at[0] - r,
        min_y: s.at[1] - r,
        max_x: s.at[0] + r,
        max_y: s.at[1] + r,
    };
    Barrel {
        hole,
        net_key: s.net.clone(),
        slices: s.slices.to_vec(),
        drilled: s.slices.to_vec(),
        radius_m: s.radius_m,
        plating_m: s.plating_m,
        wall: Some(Contact {
            kind: ContactKind::Via(hole),
            region: vec![vec![ring]],
            bounds,
        }),
        ..Barrel::default()
    }
}

/// The cropped board, and the slices that carry it from the parts outward.
///
/// # Errors
/// A copper operation that fails.
pub fn cropped(
    model: &BoardModel,
    w: &Window<'_>,
) -> Result<(BoardModel, Vec<String>), RegionError> {
    let mut planes = Vec::new();
    for plane in model
        .planes
        .iter()
        .filter(|p| w.nets.contains(&p.net_key.as_str()))
    {
        planes.extend(crop(plane, &w.area)?);
    }
    let mut all = barrels(model, w);
    all.extend(w.sites.iter().enumerate().map(|(k, s)| site_barrel(k, s)));
    let depth = |key: &str| model.conductor(key).map_or(0.0, |c| c.mid_depth_m);
    let from_parts = |key: &str| {
        let each = w.pad_slices.iter().map(|p| (depth(p) - depth(key)).abs());
        each.fold(f64::INFINITY, f64::min)
    };
    let mut slices: Vec<String> = planes.iter().map(|p: &Plane| p.slice_key.clone()).collect();
    slices.sort_by(|a, b| from_parts(a).total_cmp(&from_parts(b)).then(a.cmp(b)));
    slices.dedup();
    let out = BoardModel {
        conductors: model.conductors.clone(),
        planes,
        barrels: all,
    };
    Ok((out, slices))
}

/// The finest level cells of a plane may have at a place.
struct Grading<'a> {
    grid: Descriptor,
    w: &'a Window<'a>,
    /// Slices outward from the parts.
    slices: &'a [String],
}

impl Grading<'_> {
    /// Whether the cell `rect` of `level` on `slice` is split.
    fn splits(&self, slice: &str, level: u8, rect: &Rect) -> bool {
        let rank = self.slices.iter().position(|s| s == slice);
        let far = rank.is_some_and(|r| r >= FAR_LAYER);
        let near = |d: f64| self.w.core.iter().any(|b| gap(b, rect) <= d);
        match level {
            0 => near(FINE_NM + SKIRT_NM),
            1 => !far && near(FINE_NM),
            _ => false,
        }
    }

    fn refinement(&self, model: &BoardModel) -> Refinement {
        let mut out = Refinement::default();
        for (p, plane) in model.planes.iter().enumerate() {
            let p = u32::try_from(p).unwrap_or(u32::MAX);
            let b = &plane.bounds;
            let window = grid::align(
                &self.grid,
                [b.min_x / NM, b.min_y / NM],
                [b.max_x / NM, b.max_y / NM],
            );
            let columns = window.ix0..window.ix0 + window.nx;
            let mut stack: Vec<(u8, [i64; 2])> = columns
                .flat_map(|ix| (window.iy0..window.iy0 + window.ny).map(move |iy| (0, [ix, iy])))
                .collect();
            while let Some((level, cell)) = stack.pop() {
                let rect = cutcell::cell_rect(&self.grid, level, cell);
                if self.splits(&plane.slice_key, level, &rect) {
                    out.split(p, level, cell);
                    stack.extend(cutcell::children(cell).map(|c| (level + 1, c)));
                }
            }
        }
        out.balance(1);
        out
    }
}

/// Mesh and network of `model` with core cells of `cell_m`.
fn cut(
    model: &BoardModel,
    slices: &[String],
    (copper, w): (&Copper<'_>, &Window<'_>),
    cell_m: f64,
) -> Result<(Mesh, Extracted), RegionError> {
    let base = cell_m * f64::from(1_u32 << CORE_LEVEL);
    let area: f64 = model.planes.iter().map(|p| p.bounds.area() / NM / NM).sum();
    let options = MeshOptions {
        budget: (area / (base * base)).ceil().max(1.0) as u64,
        accuracy_level: 8,
        pads: PadAssociation::Majority,
        vias: ViaContact::Wall,
        contact: PadContact::Distributed,
    };
    let (grid, _, _) = mesh::shared_grid(model, &options)?;
    let refinement = Grading { grid, w, slices }.refinement(model);
    let mesh = mesh::build_refined(model, &options, refinement)?;
    let sheet = |p: &Plane| {
        let of = copper.sheet.get(&p.slice_key).copied();
        of.ok_or_else(|| RegionError::Sheet(p.slice_key.clone()))
    };
    let sheets = model
        .planes
        .iter()
        .map(sheet)
        .collect::<Result<Vec<_>, _>>()?;
    let extracted = dcmesh::extract(
        model,
        &mesh,
        &sheets,
        &copper.plating,
        &dcmesh::faces(model, &w.pad_slices),
    )?;
    Ok((mesh, extracted))
}

/// Meshes the copper of `w` as finely as its budget allows.
///
/// # Errors
/// No copper, a copper operation that fails, or a region too large for the
/// budget even on the parts' own layers.
pub fn build(copper: &Copper<'_>, w: &Window<'_>) -> Result<Region, RegionError> {
    let (mut model, mut slices) = cropped(copper.model, w)?;
    let mut left_out = Vec::new();
    let (mut cell_m, mut last) = (FINEST_M, 0);
    for _ in 0..TRIES {
        let (mesh, extracted) = cut(&model, &slices, (copper, w), cell_m)?;
        last = extracted.net.branches.len();
        if last <= w.budget {
            left_out.reverse();
            return Ok(Region {
                model,
                mesh,
                extracted,
                cell_m,
                left_out,
            });
        }
        let wanted = cell_m * (last as f64 / w.budget as f64).sqrt() * 1.03;
        if wanted <= COARSEST_M {
            cell_m = wanted;
            continue;
        }
        cell_m = COARSEST_M.min(wanted);
        let spare = slices
            .last()
            .is_some_and(|s| !w.pad_slices.contains(&s.as_str()) && slices.len() > 2);
        if let Some(slice) = spare.then(|| slices.pop()).flatten() {
            model.planes.retain(|p| p.slice_key != slice);
            left_out.push(slice);
        }
    }
    Err(RegionError::Budget(last, w.budget))
}
