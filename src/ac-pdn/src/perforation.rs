//! The round holes of a model's planes, bridged by the field of
//! [`crate::aperture`] instead of ending it.
//!
//! Every round hole becomes copper, and [`Column`] says what that copper
//! lacks. So does every [`Opening`] of another shape, merged clearances
//! above all, up to a width where the planes no longer bridge it.

use crate::aperture::{Aperture, aperture};
use crate::board::Model;
use crate::kernel::curve::{Curve, Pt, dist};
use crate::kernel::shape::{Conductor, Role, Shape, Solid};
use std::collections::BTreeMap;
use std::sync::Arc;

/// `4π area / perimeter²` from which an outline is round.
const ROUND: f64 = 0.97;

/// Discs that share the planes present and what each plane lacks there.
pub struct Column {
    /// The planes present, top first.
    pub planes: Vec<usize>,
    /// Per plane, its aperture where it has the hole.
    pub holes: Vec<Option<Aperture>>,
    /// `(centre, outer radius, inner radius)`.
    pub discs: Vec<(Pt, f64, f64)>,
}

/// An opening wider than this many plane spacings stays open: the field dies
/// out within about one spacing of its rim.
const WIDE: f64 = 10.0;

/// Cells of one opening's grid at most, and the fewest across its width: a
/// longer one, as the clearance round a pour, stays open.
const MOST_CELLS: f64 = 250.0;
const FEWEST: f64 = 3.0;

/// An opening that is not round, filled in the model ([`crate::assembly::slots`]).
#[derive(Clone)]
pub struct Opening {
    pub plane: usize,
    pub shape: Shape,
    /// The plane's thickness (m).
    pub thickness: f64,
    /// The plane before it was filled: copper inside the opening stays.
    copper: Arc<Conductor>,
}

impl Opening {
    /// Mean width: a long strip's.
    #[must_use]
    pub fn width(&self) -> f64 {
        let length: f64 = self.shape.loops.iter().flatten().map(Curve::length).sum();
        2.0 * self.area() / length
    }

    #[must_use]
    pub fn area(&self) -> f64 {
        self.shape.area().abs()
    }

    #[must_use]
    pub fn is_open(&self, p: Pt) -> bool {
        self.shape.contains(p) && !self.copper.contains(p)
    }

    /// Whether a point of one lies in the other.
    #[must_use]
    pub fn overlaps(&self, o: &Self) -> bool {
        let inside = |a: &Self, b: &Self| {
            let mut points = a.shape.loops.iter().flatten().map(Curve::start);
            points.any(|p| b.shape.contains(p))
        };
        let (a, b) = (self.shape.bbox, o.shape.bbox);
        let apart = (0..2).any(|k| a[1][k] < b[0][k] || b[1][k] < a[0][k]);
        let same = || {
            // equal outlines: their corners are on each other's rims
            let mid = |x: &Self| [0, 1].map(|k| 0.5 * (x.shape.bbox[0][k] + x.shape.bbox[1][k]));
            dist(mid(self), mid(o)) < 0.1 * self.width()
        };
        !apart && (same() || inside(self, o) || inside(o, self))
    }
}

/// A round hole of one plane.
#[derive(Clone, Copy, Debug)]
struct Hole {
    plane: usize,
    centre: Pt,
    r: f64,
}

/// Centre and radius of a round loop (of the circle of its area).
fn round(l: &[Curve]) -> Option<(Pt, f64)> {
    let area = l.iter().map(Curve::x_dy).sum::<f64>().abs();
    let length: f64 = l.iter().map(Curve::length).sum();
    let pi = std::f64::consts::PI;
    if area <= 0.0 || 4.0 * pi * area < ROUND * length * length {
        return None;
    }
    let b = l
        .iter()
        .map(Curve::bbox)
        .reduce(crate::kernel::curve::bbox_union)?;
    let mid = [0, 1].map(|k| 0.5 * (b[0][k] + b[1][k]));
    Some((mid, (area / pi).sqrt()))
}

/// `c` with its round holes filled, and the holes. A hole with copper of the
/// plane at its centre (a closed port clearance, a thermal land) stays.
fn fill(plane: usize, c: &Conductor, widest: f64) -> (Conductor, Vec<Hole>, Vec<Shape>) {
    let mut holes = Vec::new();
    let mut slots = Vec::new();
    let mut take = |l: &[Curve]| {
        let Some((centre, r)) = round(l).filter(|(p, _)| !c.contains(*p)) else {
            return false;
        };
        holes.push(Hole { plane, centre, r });
        true
    };
    let mut solids = Vec::new();
    for s in &c.solids {
        match s.role {
            Role::Cut if s.shape.loops.len() == 1 && take(&s.shape.loops[0]) => {}
            Role::Add if s.shape.loops.len() > 1 => {
                let mut loops = s.shape.loops.clone();
                // the outline is the longest loop
                let length = |l: &[Curve]| l.iter().map(Curve::length).sum::<f64>();
                let outer = (0..loops.len())
                    .max_by(|&a, &b| length(&loops[a]).total_cmp(&length(&loops[b])))
                    .unwrap_or(0);
                loops.swap(0, outer);
                let mut keep = vec![loops[0].clone()];
                for l in &loops[1..] {
                    if take(l) {
                        continue;
                    }
                    let length: f64 = l.iter().map(Curve::length).sum();
                    let area = l.iter().map(Curve::x_dy).sum::<f64>().abs();
                    let width = 2.0 * area / length;
                    let long = area > MOST_CELLS * (width / FEWEST).powi(2);
                    if round(l).is_none() && width < widest && !long {
                        slots.push(Shape::new(vec![l.clone()]));
                    } else {
                        keep.push(l.clone());
                    }
                }
                solids.push(Solid {
                    shape: Shape::new(keep),
                    ..s.clone()
                });
            }
            _ => solids.push(s.clone()),
        }
    }
    let filled = Conductor::new(solids);
    // another cut may still hold the place open
    holes.retain(|h| filled.contains(h.centre));
    holes.sort_by(|a, b| {
        (a.centre, a.r)
            .partial_cmp(&(b.centre, b.r))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    holes.dedup_by(|a, b| dist(a.centre, b.centre) < 1e-6);
    (filled, holes, slots)
}

fn plane_thickness(gaps: &[crate::assembly::Gap], plane: usize) -> f64 {
    gaps.iter()
        .find_map(|g| match plane {
            k if k == g.upper => g.stack.thickness[0],
            k if k == g.lower => g.stack.thickness[1],
            _ => None,
        })
        .unwrap_or(crate::policy::COPPER_THICKNESS)
}

impl Model {
    /// Fills the holes and records what their copper lacks; a barrel
    /// then crosses the planes it passes cavity by cavity.
    pub fn bridge_holes(&mut self) {
        let mut holes = Vec::new();
        for (k, c) in self.conductors.iter_mut().enumerate() {
            let beside = || self.gaps.iter().filter(|g| g.upper == k || g.lower == k);
            let h = beside().map(|g| g.stack.h).fold(0.0, f64::max);
            let (filled, mine, slots) = fill(k, c, WIDE * h);
            let copper = Arc::new(std::mem::replace(c, filled));
            holes.extend(mine);
            let thickness = plane_thickness(&self.gaps, k);
            self.openings.extend(slots.into_iter().map(|shape| Opening {
                plane: k,
                shape,
                thickness,
                copper: Arc::clone(&copper),
            }));
        }
        for s in &mut self.stitches {
            let p = s.post;
            s.through = (p.upper + 1..p.lower)
                .filter(|&k| self.conductors[k].contains(p.centre))
                .collect();
        }
        self.columns = self.columns_of(holes);
    }

    fn columns_of(&self, mut holes: Vec<Hole>) -> Vec<Column> {
        let mut out: BTreeMap<Vec<(usize, u64, u64)>, Column> = BTreeMap::new();
        let mut known: BTreeMap<[u64; 4], Aperture> = BTreeMap::new();
        while let Some(first) = holes.pop() {
            // the holes one barrel makes: one centre, planes above each other
            let mut group = vec![first];
            holes.retain(|h| {
                let same = dist(h.centre, first.centre) < 0.1 * first.r.min(h.r);
                if same {
                    group.push(*h);
                }
                !same
            });
            let planes: Vec<usize> = (0..self.conductors.len())
                .filter(|&k| self.conductors[k].contains(first.centre))
                .collect();
            let mut radii: Vec<f64> = group.iter().map(|h| h.r).collect();
            radii.sort_by(f64::total_cmp);
            radii.dedup_by(|a, b| (*a - *b).abs() < 0.02 * *a);
            for (i, &r) in radii.iter().enumerate() {
                let inner = if i == 0 { 0.0 } else { radii[i - 1] };
                let apertures: Vec<Option<Aperture>> = planes
                    .iter()
                    .map(|&k| {
                        let h = group.iter().find(|h| h.plane == k && h.r > 0.98 * r)?;
                        Some(self.aperture_of(h, (&planes, &group), &mut known))
                    })
                    .collect();
                let key = planes
                    .iter()
                    .zip(&apertures)
                    .map(|(&k, a)| {
                        a.map_or((k, 0, 0), |a| (k, a.sheet.to_bits(), a.lost.to_bits()))
                    })
                    .collect();
                out.entry(key)
                    .or_insert_with(|| Column {
                        planes: planes.clone(),
                        holes: apertures,
                        discs: Vec::new(),
                    })
                    .discs
                    .push((first.centre, r, inner));
            }
        }
        out.into_values().collect()
    }

    /// The aperture of `h`, its next planes the nearest of `planes`. Where
    /// the next plane has the same hole, the field between the two is even
    /// about their middle and no flux crosses it: a wall at half the way.
    fn aperture_of(
        &self,
        h: &Hole,
        (planes, group): (&[usize], &[Hole]),
        known: &mut BTreeMap<[u64; 4], Aperture>,
    ) -> Aperture {
        let spacing = |next: Option<&usize>| {
            let Some(&q) = next else {
                return f64::INFINITY;
            };
            let (u, l) = (q.min(h.plane), q.max(h.plane));
            let gap = self.gaps.iter().find(|g| (g.upper, g.lower) == (u, l));
            let half = group.iter().any(|o| o.plane == q);
            gap.map_or(f64::INFINITY, |g| g.stack.h * if half { 0.5 } else { 1.0 })
        };
        let at = planes.iter().position(|&k| k == h.plane).unwrap_or(0);
        let near = [
            spacing(at.checked_sub(1).and_then(|i| planes.get(i))),
            spacing(planes.get(at + 1)),
        ];
        let t = plane_thickness(&self.gaps, h.plane);
        // drawn circles of one size differ in the last digits
        let r = (h.r * 1e7).round() * 1e-7;
        let key = [r, near[0], near[1], t].map(f64::to_bits);
        *known.entry(key).or_insert_with(|| aperture(r, near, t))
    }
}
