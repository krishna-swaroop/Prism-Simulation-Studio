//! Builds the [`BoardModel`] from a bundle's materialization.
//!
//! Copper of one net on one slice is the union of its adds minus the union
//! of its subtracts; operations sharing a `group_key` form one item whose
//! subtracts remove only its own adds (the materializer's combination
//! rule). The drill of every hole on a solved net is then removed from the
//! copper of each conductor slice the hole spans.

use crate::NM_PER_M;
use crate::index::RectIndex;
use crate::lower::{self, LowerError};
use crate::model::{
    Barrel, BoardModel, ConductorSlice, Contact, ContactKind, HoleSource, OperationShape, Plane,
};
use crate::poly::{self, PolyError, Rect, Region};
pub use crate::stack::conductors;
use crate::stack::span;
use prism_geometry::Geometry;
use prism_geometry::model::{
    BindingSourceKind, BoardSide, HoleOperation, HolePlating, MaterialAction, MaterialOperation,
    SurfaceMaterial, SurfaceOperation,
};
use std::collections::{BTreeMap, BTreeSet};

/// Why the board model cannot be built.
#[derive(Debug, thiserror::Error)]
pub enum PlaneError {
    #[error("cannot read the materialization: {0}")]
    Geometry(String),
    #[error("copper operation {0} carries an offset, which this engine does not lower")]
    Offset(u32),
    #[error(transparent)]
    Lower(#[from] LowerError),
    #[error(transparent)]
    Poly(#[from] PolyError),
}

/// Findings that do not stop the build.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PlaneNotes {
    /// Holes whose back-drill removed barrel plating.
    pub backdrilled_holes: Vec<u32>,
    /// Holes with a back-drill that has no end layer, modelled at full length.
    pub unplaced_backdrills: Vec<u32>,
    /// Barrel segments the back-drills removed.
    pub backdrilled_segments: u64,
    pub filled_holes: Vec<u32>,
}

#[derive(Default)]
struct Item {
    adds: Region,
    subtracts: Region,
}

/// One add operation with what it belongs to.
struct OperationInput {
    index: u32,
    region: Region,
    hole: Option<u32>,
    zone_fill: bool,
}

#[derive(Default)]
struct PlaneInput {
    ungrouped: Item,
    groups: BTreeMap<String, Item>,
    operations: Vec<OperationInput>,
    contacts: Vec<(ContactKind, Region)>,
}

fn operations_on(
    geometry: &Geometry<'_>,
    nets: &BTreeSet<String>,
) -> Result<BTreeMap<u32, MaterialOperation>, PlaneError> {
    let positions: BTreeSet<usize> = nets
        .iter()
        .flat_map(|net| geometry.chunks_with_net(net).map(|(position, _)| position))
        .collect();
    let mut operations = BTreeMap::new();
    for position in positions {
        for operation in geometry
            .operations_at(position)
            .map_err(|error| PlaneError::Geometry(error.to_string()))?
        {
            let index = match &operation {
                MaterialOperation::SurfaceOperation(s) => s.index,
                MaterialOperation::HoleOperation(h) => h.index,
            };
            operations.insert(index, operation);
        }
    }
    Ok(operations)
}

struct Holes {
    barrels: Vec<Barrel>,
    drills: BTreeMap<String, Region>,
    by_uid: BTreeMap<String, u32>,
    notes: PlaneNotes,
}

fn hole_perimeter_m(region: &Region) -> f64 {
    region
        .iter()
        .filter_map(|polygon| polygon.first())
        .map(|ring| {
            ring.iter()
                .enumerate()
                .map(|(i, a)| {
                    let b = ring[(i + 1) % ring.len()];
                    (b[0] - a[0]).hypot(b[1] - a[1])
                })
                .sum::<f64>()
        })
        .sum::<f64>()
        / NM_PER_M
}

fn collect_holes(
    geometry: &Geometry<'_>,
    operations: &BTreeMap<u32, MaterialOperation>,
    conductors: &[ConductorSlice],
    tolerance: f64,
) -> Result<Holes, PlaneError> {
    let mut holes = Holes {
        barrels: Vec::new(),
        drills: BTreeMap::new(),
        by_uid: BTreeMap::new(),
        notes: PlaneNotes::default(),
    };
    for hole in operations.values().filter_map(|op| match op {
        MaterialOperation::HoleOperation(h) => Some(h),
        MaterialOperation::SurfaceOperation(_) => None,
    }) {
        let region = lower::lower(&hole.shape, &hole.affine, tolerance)?;
        let slices = span(conductors, &hole.start_slice_key, &hole.end_slice_key);
        for slice in &slices {
            holes
                .drills
                .entry(slice.clone())
                .or_default()
                .extend(region.iter().cloned());
        }
        for entry in geometry.binding_of(hole.index) {
            holes.by_uid.insert(entry.source_uid.clone(), hole.index);
        }
        let filled = note_hole(&mut holes.notes, hole);
        if hole.plating == HolePlating::Plated
            && let Some(net_key) = hole.net_key.clone()
        {
            let plated = backdrill(hole, conductors, &slices, &mut holes.notes);
            let source = if geometry
                .binding_of(hole.index)
                .iter()
                .any(|b| b.source_kind == BindingSourceKind::Pad)
            {
                HoleSource::Pad
            } else {
                HoleSource::Via
            };
            holes.barrels.push(Barrel {
                hole: hole.index,
                net_key,
                slices: plated,
                drilled: slices,
                source,
                filled,
                electrics: None,
                radius_m: hole_perimeter_m(&region) / std::f64::consts::TAU,
                wall: wall_ring(&region, hole.index, tolerance)?,
                plating_m: hole
                    .plating_thickness_nm
                    .as_ref()
                    .map(|t| t.0 as f64 / NM_PER_M),
            });
        }
    }
    Ok(holes)
}

/// Width of the ring that finds the copper meeting a drill wall (nm).
const WALL_BAND_NM: f64 = 1_000.0;

/// The ring between the drill wall and `WALL_BAND_NM` outside it.
fn wall_ring(drill: &Region, hole: u32, tolerance: f64) -> Result<Option<Contact>, PlaneError> {
    let ring = poly::difference(&poly::grow(drill, WALL_BAND_NM, tolerance)?, drill)?;
    Ok(poly::region_bounds(&ring).map(|bounds| Contact {
        kind: ContactKind::Via(hole),
        region: ring,
        bounds,
    }))
}

/// Records a filled hole; returns whether it is filled.
fn note_hole(notes: &mut PlaneNotes, hole: &HoleOperation) -> bool {
    let filled = hole
        .protection
        .as_ref()
        .is_some_and(|p| p.filled == prism_geometry::model::ProtectionState::Yes);
    if filled {
        notes.filled_holes.push(hole.index);
    }
    filled
}

/// The slices that keep their plating. A back-drill bores out the plating
/// from its drilled outer side through its end layer inclusive (as KiCad's
/// own 3D model removes the bore); without an end layer it cannot be
/// placed and the plating stays whole.
fn backdrill(
    hole: &HoleOperation,
    conductors: &[ConductorSlice],
    slices: &[String],
    notes: &mut PlaneNotes,
) -> Vec<String> {
    let position = |key: &str| conductors.iter().position(|c| c.key == key);
    let mut kept: Vec<String> = slices.to_vec();
    for drill in &hole.backdrills {
        let Some(end) = drill.until_slice_key.as_deref().and_then(position) else {
            notes.unplaced_backdrills.push(hole.index);
            continue;
        };
        kept.retain(|key| {
            position(key).is_some_and(|at| match drill.side {
                BoardSide::Front => at > end,
                BoardSide::Back => at < end,
            })
        });
    }
    if kept.len() < slices.len() {
        notes.backdrilled_holes.push(hole.index);
        notes.backdrilled_segments +=
            (slices.len().saturating_sub(1) - kept.len().saturating_sub(1)) as u64;
    }
    kept
}

fn add_surface(
    geometry: &Geometry<'_>,
    input: &mut PlaneInput,
    surface: &SurfaceOperation,
    holes: &Holes,
    tolerance: f64,
) -> Result<(), PlaneError> {
    if surface.offset_nm.is_some() {
        return Err(PlaneError::Offset(surface.index));
    }
    let region = lower::lower(&surface.shape, &surface.affine, tolerance)?;
    let item = match &surface.group_key {
        Some(key) => input.groups.entry(key.clone()).or_default(),
        None => &mut input.ungrouped,
    };
    if surface.action == MaterialAction::Subtract {
        item.subtracts.extend(region);
        return Ok(());
    }
    item.adds.extend(region.iter().cloned());
    let mut bound_hole = None;
    let mut zone_fill = false;
    for entry in geometry.binding_of(surface.index) {
        zone_fill |= entry.source_kind == BindingSourceKind::ZoneFill;
        if entry.source_kind == BindingSourceKind::Pad
            && let (Some(refdes), Some(pad)) = (&entry.refdes, &entry.pad_number)
        {
            {
                input
                    .contacts
                    .push((ContactKind::Pad(format!("{refdes}.{pad}")), region.clone()));
            }
        }
        if let Some(&hole) = holes.by_uid.get(&entry.source_uid) {
            bound_hole = Some(hole);
            input
                .contacts
                .push((ContactKind::Via(hole), region.clone()));
        }
    }
    input.operations.push(OperationInput {
        index: surface.index,
        region,
        hole: bound_hole,
        zone_fill,
    });
    Ok(())
}

/// The drills of one slice, indexed by bounding box.
struct SliceDrills<'a> {
    drills: &'a Region,
    index: RectIndex,
}

impl<'a> SliceDrills<'a> {
    fn new(drills: &'a Region) -> Self {
        let boxes = drills
            .iter()
            .map(|d| poly::polygon_bounds(d).unwrap_or(EMPTY_RECT))
            .collect();
        Self {
            drills,
            index: RectIndex::new(boxes),
        }
    }

    /// The drills that can change `subject` minus (`subtracts` and the
    /// drills): those whose boxes reach the subject's or a subtract's box,
    /// directly or through a chain of drills whose boxes overlap. Any other
    /// drill lies wholly apart from every kept edge, so leaving it out of
    /// the boolean leaves the result as it was. In slice order.
    fn near(&self, subject: &Region, subtracts: &Region) -> Region {
        let mut seeds: Vec<Rect> = subtracts.iter().filter_map(poly::polygon_bounds).collect();
        seeds.extend(poly::region_bounds(subject));
        let mut kept = vec![false; self.drills.len()];
        while let Some(rect) = seeds.pop() {
            for id in self.index.query(&rect) {
                if !kept[id] {
                    kept[id] = true;
                    seeds.push(*self.index.rect(id));
                }
            }
        }
        self.drills
            .iter()
            .zip(kept)
            .filter(|(_, keep)| *keep)
            .map(|(drill, _)| drill.clone())
            .collect()
    }
}

/// A box that intersects nothing.
const EMPTY_RECT: Rect = Rect {
    min_x: f64::INFINITY,
    min_y: f64::INFINITY,
    max_x: f64::NEG_INFINITY,
    max_y: f64::NEG_INFINITY,
};

fn finish(
    slice_key: String,
    net_key: String,
    input: PlaneInput,
    drills: Option<&SliceDrills<'_>>,
) -> Result<Option<Plane>, PlaneError> {
    let mut adds = input.ungrouped.adds;
    for item in input.groups.into_values() {
        adds.extend(poly::difference(&item.adds, &item.subtracts)?);
    }
    let united = poly::union(&adds)?;
    let mut removed = input.ungrouped.subtracts;
    if let Some(drills) = drills {
        let near = drills.near(&united, &removed);
        removed.extend(near);
    }
    let copper = poly::difference(&united, &removed)?;
    let Some(bounds) = poly::region_bounds(&copper) else {
        return Ok(None);
    };
    let shape = |region: Region| poly::region_bounds(&region).map(|bounds| (region, bounds));
    let contacts = input
        .contacts
        .into_iter()
        .filter_map(|(kind, region)| {
            shape(region).map(|(region, bounds)| Contact {
                kind,
                region,
                bounds,
            })
        })
        .collect();
    let operations = input
        .operations
        .into_iter()
        .filter_map(|op| {
            shape(op.region).map(|(region, bounds)| OperationShape {
                index: op.index,
                region,
                bounds,
                hole: op.hole,
                zone_fill: op.zone_fill,
            })
        })
        .collect();
    Ok(Some(Plane {
        slice_key,
        net_key,
        copper,
        bounds,
        contacts,
        operations,
    }))
}

/// The board model for `nets`, lowering at `tolerance` nanometres.
pub fn build(
    geometry: &Geometry<'_>,
    nets: &BTreeSet<String>,
    tolerance: f64,
) -> Result<(BoardModel, PlaneNotes), PlaneError> {
    let conductors = conductors(geometry)?;
    let operations = operations_on(geometry, nets)?;
    let holes = collect_holes(geometry, &operations, &conductors, tolerance)?;
    let mut inputs: BTreeMap<(String, String), PlaneInput> = BTreeMap::new();
    for operation in operations.values() {
        let MaterialOperation::SurfaceOperation(surface) = operation else {
            continue;
        };
        let Some(net) = surface.net_key.as_ref().filter(|n| nets.contains(*n)) else {
            continue;
        };
        if surface.material != SurfaceMaterial::Copper {
            continue;
        }
        let input = inputs
            .entry((surface.slice_key.clone(), net.clone()))
            .or_default();
        add_surface(geometry, input, surface, &holes, tolerance)?;
    }
    let order = |key: &str| {
        conductors
            .iter()
            .position(|c| c.key == key)
            .unwrap_or(usize::MAX)
    };
    let mut keys: Vec<(String, String)> = inputs.keys().cloned().collect();
    keys.sort_by(|a, b| (order(&a.0), &a.1).cmp(&(order(&b.0), &b.1)));
    let drills: BTreeMap<&str, SliceDrills<'_>> = holes
        .drills
        .iter()
        .map(|(slice, region)| (slice.as_str(), SliceDrills::new(region)))
        .collect();
    let mut planes = Vec::new();
    for key in keys {
        if let Some(input) = inputs.remove(&key) {
            let slice_drills = drills.get(key.0.as_str());
            planes.extend(finish(key.0, key.1, input, slice_drills)?);
        }
    }
    drop(drills);
    let barrels = holes
        .barrels
        .into_iter()
        .filter(|b| nets.contains(&b.net_key))
        .collect();
    Ok((
        BoardModel {
            conductors,
            planes,
            barrels,
        },
        holes.notes,
    ))
}

#[cfg(test)]
mod tests {
    use super::SliceDrills;
    use crate::poly::{self, Pt, Region, Ring};

    fn round(c: Pt, r: f64) -> Ring {
        (0..16)
            .map(|i| {
                let a = std::f64::consts::TAU * f64::from(i) / 16.0;
                [(c[0] + r * a.cos()).round(), (c[1] + r * a.sin()).round()]
            })
            .collect()
    }

    fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> Ring {
        vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    #[test]
    fn drills_reaching_the_copper_directly_or_through_a_chain_are_kept() {
        let copper: Region = vec![vec![square(0.0, 0.0, 10_000.0, 10_000.0)]];
        let drills: Region = vec![
            // Inside the copper.
            vec![round([5_000.0, 5_000.0], 300.0)],
            // Far away and alone.
            vec![round([50_000.0, 50_000.0], 300.0)],
            // Overlapping the copper's edge, and a drill overlapping it
            // whose own box misses the copper's.
            vec![round([10_100.0, 5_000.0], 300.0)],
            vec![round([10_500.0, 5_000.0], 300.0)],
            // Box touching the copper's box at its corner only.
            vec![square(10_000.0, 10_000.0, 10_500.0, 10_500.0)],
        ];
        let index = SliceDrills::new(&drills);
        let near = index.near(&copper, &Vec::new());
        assert_eq!(
            near,
            vec![
                drills[0].clone(),
                drills[2].clone(),
                drills[3].clone(),
                drills[4].clone()
            ]
        );
        // A subtract far from the copper brings its own neighbours in.
        let subtract: Region = vec![vec![round([50_000.0, 50_300.0], 300.0)]];
        assert_eq!(index.near(&copper, &subtract).len(), 5);
        // The kept drills cut the copper exactly as all of them do.
        let all = poly::difference(&copper, &drills).unwrap_or_default();
        let kept = poly::difference(&copper, &near).unwrap_or_default();
        assert_eq!(all, kept);
    }
}
