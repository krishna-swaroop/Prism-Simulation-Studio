//! The integration domain of one gap: the intersection of conductor
//! regions, with its exact boundary.
//!
//! The boundary is found once per region: every curve of every solid is
//! split where it meets another, and a piece is kept when the domain is on
//! exactly one side of it (tested at `±δ` along the normal at its middle),
//! oriented with the domain on its left. Duplicates (coincident curves of
//! two solids) are kept once and end points within the coincidence
//! tolerance are merged, so consecutive boundary pieces share end points
//! exactly. No boundary of one conductor is moved onto another: near
//! coincident curves stay what they are.

use crate::kernel::curve::{Bbox, BoxGrid, Curve, Pt, bbox_grow, bbox_union, dist, intersect};
use crate::kernel::shape::{Conductor, Role, Shape, Solid};
use std::collections::BTreeMap;

/// Relative tolerances (of the region's bounding-box diagonal).
/// Curves closer than `COINCIDE` are one curve; the side tests step
/// `SIDE_OFFSET`, a quarter of it, so two curves further apart than the
/// coincidence tolerance are never straddled by a side test (a pair that
/// diverges from a shared point is at least half as far apart at the middle
/// of its shorter part).
pub const COINCIDE: f64 = 1e-10;
pub const SIDE_OFFSET: f64 = 2.5e-11;

#[derive(Debug)]
pub struct Region {
    /// The conductors the clauses refer to, while the boundary is built;
    /// empty afterwards, when [`Region::contains`] tests the boundary
    /// itself ([`Region::inside`]).
    pub conductors: Vec<Conductor>,
    /// A point is in the region when it satisfies at least one clause.
    pub clauses: Vec<Clause>,
    /// Boundary pieces, domain on the left.
    pub curves: Vec<Curve>,
    grid: BoxGrid,
    /// Bounding-box diagonal of the input.
    pub scale: f64,
    /// The model-wide index of each of `conductors` (empty: the same
    /// indices), for a region built from part of a model's conductors
    /// ([`Region::union_of`]).
    pub global: Vec<usize>,
    /// The finished boundary as one shape (crossing parity): membership
    /// once the conductors are dropped.
    inside: Option<Shape>,
    pub stats: BoundaryStats,
}

/// Indices into the region's conductors: a point in every one of `all`, in
/// at least one of `any` (when not empty) and in none of `none`.
#[derive(Clone, Debug, Default)]
pub struct Clause {
    pub all: Vec<usize>,
    pub any: Vec<usize>,
    pub none: Vec<usize>,
}

impl Clause {
    fn holds(&self, inside: &dyn Fn(usize) -> bool) -> bool {
        self.all.iter().all(|&k| inside(k))
            && (self.any.is_empty() || self.any.iter().any(|&k| inside(k)))
            && !self.none.iter().any(|&k| inside(k))
    }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct BoundaryStats {
    pub input_curves: usize,
    pub crossings: usize,
    pub pieces: usize,
    pub kept: usize,
    pub duplicates: usize,
    pub merged_ends: usize,
    pub noding: crate::kernel::node::NodeStats,
    pub seconds: f64,
}

/// Bounding-box diagonal of `conductors`' curves: the scale of a region's
/// tolerances.
#[must_use]
pub fn scale_of(conductors: &[Conductor]) -> f64 {
    let bb = conductors
        .iter()
        .flat_map(Conductor::curves)
        .filter(|c| c.length() > 0.0)
        .map(Curve::bbox)
        .reduce(bbox_union)
        .unwrap_or([[0.0; 2], [1.0; 2]]);
    dist(bb[0], bb[1]).max(f64::MIN_POSITIVE)
}

impl Region {
    /// The intersection of `conductors`.
    #[must_use]
    pub fn new(conductors: Vec<Conductor>) -> Self {
        Self::with(conductors, Vec::new(), Vec::new())
    }

    /// Points in every conductor of `all`, in at least one of `any` (when
    /// it is not empty) and in none of `none`. A multilayer gap is
    /// `with([upper, lower], [], [conductors between])`; a conductor's
    /// active region is `with([it], [the others], [])`.
    #[must_use]
    pub fn with(all: Vec<Conductor>, any: Vec<Conductor>, none: Vec<Conductor>) -> Self {
        let (na, ny, nn) = (all.len(), any.len(), none.len());
        let conductors: Vec<Conductor> = all.into_iter().chain(any).chain(none).collect();
        let clause = Clause {
            all: (0..na).collect(),
            any: (na..na + ny).collect(),
            none: (na + ny..na + ny + nn).collect(),
        };
        Self::union(conductors, vec![clause])
    }

    /// Points satisfying at least one of `clauses` over `conductors`.
    #[must_use]
    pub fn union(conductors: Vec<Conductor>, clauses: Vec<Clause>) -> Self {
        let scale = scale_of(&conductors);
        Self::union_at(conductors, clauses, scale)
    }

    /// [`Region::union`] over only the conductors of `all` that `clauses`
    /// name, at the tolerances of `scale` (the whole model's, so that every
    /// region of one model nodes alike). The region keeps those conductors,
    /// its clauses renumbered to them, and their model-wide indices in
    /// [`Region::global`].
    #[must_use]
    pub fn union_of(all: &[Conductor], clauses: &[Clause], scale: f64) -> Self {
        Self::union_of_within(all, clauses, scale, None)
    }

    /// [`Region::union_of`] for a region known to lie inside `window`:
    /// each conductor keeps only its solids that meet the window
    /// ([`Conductor::within`]), so a plane's holes far from a small gap are
    /// not noded with it.
    #[must_use]
    pub fn union_of_within(
        all: &[Conductor],
        clauses: &[Clause],
        scale: f64,
        window: Option<&Bbox>,
    ) -> Self {
        let global: Vec<usize> = clauses
            .iter()
            .flat_map(|c| c.all.iter().chain(&c.any).chain(&c.none).copied())
            .collect::<std::collections::BTreeSet<usize>>()
            .into_iter()
            .collect();
        let local = |k: &usize| global.binary_search(k).unwrap_or_default();
        let renumber = |v: &[usize]| v.iter().map(local).collect();
        let clauses = clauses
            .iter()
            .map(|c| Clause {
                all: renumber(&c.all),
                any: renumber(&c.any),
                none: renumber(&c.none),
            })
            .collect();
        let conductors = global
            .iter()
            .map(|&k| match window {
                Some(w) => all[k].within(w),
                None => all[k].clone(),
            })
            .collect();
        let mut region = Self::union_at(conductors, clauses, scale);
        region.global = global;
        region
    }

    /// The clauses in model-wide conductor indices.
    #[must_use]
    pub fn global_clauses(&self) -> Vec<Clause> {
        if self.global.is_empty() {
            return self.clauses.clone();
        }
        let map = |v: &[usize]| v.iter().map(|&k| self.global[k]).collect();
        self.clauses
            .iter()
            .map(|c| Clause {
                all: map(&c.all),
                any: map(&c.any),
                none: map(&c.none),
            })
            .collect()
    }

    fn union_at(conductors: Vec<Conductor>, clauses: Vec<Clause>, scale: f64) -> Self {
        let start = std::time::Instant::now();
        let (conductors, noding) = crate::kernel::node::node(conductors, COINCIDE * scale);
        let raw: Vec<Curve> = conductors
            .iter()
            .flat_map(Conductor::curves)
            .filter(|c| c.length() > 0.0)
            .copied()
            .collect();
        let mut region = Self {
            conductors,
            clauses,
            curves: Vec::new(),
            grid: BoxGrid::default(),
            scale,
            global: Vec::new(),
            inside: None,
            stats: BoundaryStats {
                input_curves: raw.len(),
                noding,
                ..BoundaryStats::default()
            },
        };
        let pieces = region.split_all(&raw);
        region.stats.pieces = pieces.len();
        let kept = region.classify(pieces);
        region.curves = region.dedupe_and_merge(kept);
        region.stats.kept = region.curves.len();
        region.grid = BoxGrid::new(region.curves.iter().map(Curve::bbox).collect());
        // The boundary is the region: test membership against it and drop
        // the conductors (a model's regions kept a copy each).
        region.inside = Some(Shape::new(vec![region.curves.clone()]));
        region.conductors = Vec::new();
        region.stats.seconds = start.elapsed().as_secs_f64();
        region
    }

    /// This region intersected with `extra` (a port patch, say).
    #[must_use]
    pub fn and(&self, extra: Conductor) -> Self {
        // the region itself, by its boundary, is the first conductor
        let clause = Clause {
            all: vec![0, 1],
            any: Vec::new(),
            none: Vec::new(),
        };
        Self::union_at(vec![self.as_conductor(), extra], vec![clause], self.scale)
    }

    /// The region, by its boundary, as a conductor of one solid.
    fn as_conductor(&self) -> Conductor {
        Conductor::new(vec![Solid {
            shape: Shape::new(vec![self.curves.clone()]),
            role: Role::Add,
            group: 0,
        }])
    }

    /// The union of finished `regions` at the tolerances of `scale`: their
    /// boundaries only, so nothing of the conductors they came from is
    /// noded again.
    #[must_use]
    pub fn union_of_regions(regions: &[&Region], scale: f64) -> Self {
        if regions.is_empty() {
            return Self::union_at(Vec::new(), Vec::new(), scale);
        }
        let clause = Clause {
            all: Vec::new(),
            any: (0..regions.len()).collect(),
            none: Vec::new(),
        };
        let parts = regions.iter().map(|r| r.as_conductor()).collect();
        Self::union_at(parts, vec![clause], scale)
    }

    #[must_use]
    pub fn tol(&self) -> f64 {
        COINCIDE * self.scale
    }

    #[must_use]
    pub fn delta(&self) -> f64 {
        SIDE_OFFSET * self.scale
    }

    /// Side-test offset for pieces lying along another curve.
    #[must_use]
    pub fn delta_along(&self) -> f64 {
        4.0 * COINCIDE * self.scale
    }

    #[must_use]
    pub fn contains(&self, p: Pt) -> bool {
        if let Some(shape) = &self.inside {
            return shape.contains(p);
        }
        let inside = |k: usize| self.conductors[k].contains(p);
        self.clauses.iter().any(|c| c.holds(&inside))
    }

    /// Exact area by Green's theorem on the boundary.
    #[must_use]
    pub fn area(&self) -> f64 {
        self.curves.iter().map(Curve::x_dy).sum()
    }

    /// Boundary pieces whose box overlaps `b`.
    #[must_use]
    pub fn candidates(&self, b: &Bbox) -> Vec<usize> {
        self.grid.overlapping(b)
    }

    fn split_all(&mut self, raw: &[Curve]) -> Vec<(Curve, bool)> {
        let tol = self.tol();
        let boxes: Vec<Bbox> = raw.iter().map(|c| bbox_grow(c.bbox(), tol)).collect();
        let grid = BoxGrid::new(boxes.clone());
        let mut splits: Vec<Vec<(f64, Pt)>> = raw
            .iter()
            .map(|c| vec![(0.0, c.start()), (1.0, c.end())])
            .collect();
        // Parameter spans along which a curve lies on another.
        let mut along: Vec<Vec<(f64, f64)>> = vec![Vec::new(); raw.len()];
        for i in 0..raw.len() {
            for j in grid.overlapping(&boxes[i]) {
                if j <= i {
                    continue;
                }
                let xs = intersect(&raw[i], &raw[j], tol);
                let mut span = [(f64::INFINITY, f64::NEG_INFINITY); 2];
                for x in &xs {
                    self.stats.crossings += 1;
                    splits[i].push((x.s, x.p));
                    splits[j].push((x.u, x.p));
                    if x.along {
                        span[0] = (span[0].0.min(x.s), span[0].1.max(x.s));
                        span[1] = (span[1].0.min(x.u), span[1].1.max(x.u));
                    }
                }
                if span[0].1 > span[0].0 {
                    along[i].push(span[0]);
                    along[j].push(span[1]);
                }
            }
        }
        let mut out = Vec::new();
        for ((c, mut s), spans) in raw.iter().zip(splits).zip(&along) {
            s.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut kept: Vec<(f64, Pt)> = Vec::with_capacity(s.len());
            let len = c.length();
            for (t, p) in s {
                match kept.last() {
                    Some(&(tl, q)) if dist(p, q) <= tol && (t - tl) * len <= 4.0 * tol => {
                        // Keep an end point of the curve when it is one.
                        if t == 1.0
                            && let Some(last) = kept.last_mut()
                        {
                            *last = (t, p);
                        }
                    }
                    _ => kept.push((t, p)),
                }
            }
            for w in kept.windows(2) {
                if w[1].0 > w[0].0 {
                    let mid = 0.5 * (w[0].0 + w[1].0);
                    let on = spans.iter().any(|&(a, b)| a <= mid && mid <= b);
                    out.push((c.part(w[0].0, w[1].0, w[0].1, w[1].1), on));
                }
            }
        }
        out
    }

    /// Which side the domain is on: kept and oriented, or dropped.
    /// After noding, pieces that lay along each other are identical, so
    /// every piece is tested at the small offset (`tol / 4`).
    fn classify(&self, pieces: Vec<(Curve, bool)>) -> Vec<Curve> {
        let delta = self.delta();
        pieces
            .into_iter()
            .filter_map(|(c, _along)| {
                let m = c.at(0.5);
                let t = c.tangent(0.5);
                let l = t[0].hypot(t[1]);
                if l == 0.0 {
                    return None;
                }
                let n = [-t[1] / l * delta, t[0] / l * delta];
                let left = self.contains([m[0] + n[0], m[1] + n[1]]);
                let right = self.contains([m[0] - n[0], m[1] - n[1]]);
                match (left, right) {
                    (true, false) => Some(c),
                    (false, true) => Some(c.reversed()),
                    _ => None,
                }
            })
            .collect()
    }

    fn dedupe_and_merge(&mut self, kept: Vec<Curve>) -> Vec<Curve> {
        let tol = self.tol();
        // Merge end points within tol (cluster on a grid of 4 tol).
        let mut reps: BTreeMap<(i64, i64), Vec<Pt>> = BTreeMap::new();
        let q = 4.0 * tol;
        let key = |p: Pt| ((p[0] / q).round() as i64, (p[1] / q).round() as i64);
        let mut rep_of = |p: Pt, merged: &mut usize| -> Pt {
            let (kx, ky) = key(p);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(list) = reps.get(&(kx + dx, ky + dy))
                        && let Some(&q) = list.iter().find(|q| dist(**q, p) <= tol)
                    {
                        if q != p {
                            *merged += 1;
                        }
                        return q;
                    }
                }
            }
            reps.entry((kx, ky)).or_default().push(p);
            p
        };
        let mut merged = 0;
        let mut duplicates = 0;
        let mut out = Vec::with_capacity(kept.len());
        let mut seen: BTreeMap<((i64, i64), (i64, i64), (i64, i64)), ()> = BTreeMap::new();
        for c in kept {
            let a = rep_of(c.start(), &mut merged);
            let b = rep_of(c.end(), &mut merged);
            if a == b && c.length() <= tol {
                continue;
            }
            let fixed = match c {
                Curve::Line { .. } => Curve::Line { a, b },
                Curve::Arc {
                    c: centre,
                    r,
                    t0,
                    sweep,
                    ..
                } => Curve::Arc {
                    c: centre,
                    r,
                    t0,
                    sweep,
                    a,
                    b,
                },
            };
            let dup_key = (key(a), key(b), key(fixed.at(0.5)));
            if seen.insert(dup_key, ()).is_some() {
                duplicates += 1;
                continue;
            }
            out.push(fixed);
        }
        self.stats.merged_ends = merged;
        self.stats.duplicates = duplicates;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::shape::{Role, Shape, Solid};
    use std::f64::consts::{PI, TAU};

    fn rect(x0: f64, y0: f64, w: f64, h: f64) -> Vec<Curve> {
        let p = [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]];
        (0..4)
            .map(|k| Curve::Line {
                a: p[k],
                b: p[(k + 1) % 4],
            })
            .collect()
    }

    fn solid(loops: Vec<Vec<Curve>>, role: Role) -> Solid {
        Solid {
            shape: Shape::new(loops),
            role,
            group: 0,
        }
    }

    #[test]
    fn rectangle_minus_overlapping_disks() {
        let mut solids = vec![solid(vec![rect(0.0, 0.0, 1.0, 1.0)], Role::Add)];
        // Two overlapping holes and one crossing the edge.
        for (c, r) in [([0.3, 0.3], 0.1), ([0.4, 0.3], 0.1), ([1.0, 0.5], 0.2)] {
            solids.push(solid(vec![vec![Curve::arc(c, r, 0.0, TAU)]], Role::Cut));
        }
        let region = Region::new(vec![Conductor::new(solids)]);
        // Lens of two r = 0.1 circles 0.1 apart, half disk at the edge.
        let lens = 2.0 * 0.01 * (0.5_f64).acos() - 0.05 * (0.03_f64).sqrt();
        let exact = 1.0 - (2.0 * PI * 0.01 - lens) - PI * 0.04 / 2.0;
        assert!(
            (region.area() - exact).abs() < 1e-14,
            "{}",
            region.area() - exact
        );
    }

    #[test]
    fn gap_and_active_regions() {
        let sq = |x0, y0, w| Conductor::new(vec![solid(vec![rect(x0, y0, w, w)], Role::Add)]);
        // Top and bottom 1 x 1; middle plane 1 x 1 with a 0.4 x 0.4 opening.
        let top = sq(0.0, 0.0, 1.0);
        let bottom = sq(0.0, 0.0, 1.0);
        let mid = Conductor::new(vec![
            solid(vec![rect(0.0, 0.0, 1.0, 1.0)], Role::Add),
            solid(vec![rect(0.3, 0.3, 0.4, 0.4)], Role::Cut),
        ]);
        let through = Region::with(
            vec![top.clone(), bottom.clone()],
            Vec::new(),
            vec![mid.clone()],
        );
        assert!((through.area() - 0.16).abs() < 1e-15, "{}", through.area());
        // A plane that reaches past the others: active only where they are.
        let wide = Conductor::new(vec![solid(vec![rect(-1.0, 0.0, 2.0, 1.0)], Role::Add)]);
        let active = Region::with(vec![wide], vec![top, mid], Vec::new());
        assert!((active.area() - 1.0).abs() < 1e-15, "{}", active.area());
        assert!(!active.contains([-0.5, 0.5]) && active.contains([0.5, 0.5]));
    }

    #[test]
    fn intersection_of_two_conductors_and_coincident_edges() {
        let a = Conductor::new(vec![solid(vec![rect(0.0, 0.0, 1.0, 1.0)], Role::Add)]);
        let b = Conductor::new(vec![solid(vec![rect(0.5, 0.0, 1.0, 1.0)], Role::Add)]);
        let region = Region::new(vec![a, b]);
        assert!((region.area() - 0.5).abs() < 1e-15);
        assert_eq!(region.curves.len(), 4);
    }
}
