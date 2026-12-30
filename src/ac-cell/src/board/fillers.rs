//! Via padstack completion: which slices of a barrel carry a pad, and
//! therefore metal and a node of the barrel.
//!
//! Each barrel's pads come in the fabrication export's order (first slice
//! of the span, last slice, then the inner slices in stack order). One
//! synthetic pad (hole radius × 1.01) is appended on the first or last
//! slice of the span where the barrel has no pad and no copper of its net
//! at the centre. When the
//! barrel's padstack is then completed, the pads in list order give the
//! first and last stack ordinals `F` and `L`. With `n` pads, `1 < n < L −
//! F + 1` fills every padless slice between the first and the last pad
//! with a round pad of the finished drill (the barrel's own disc); any
//! other list is left as it is. These rules are empirical: they decide which
//! padless layers a barrel couples to, and were set by comparison with
//! another solver on real boards.

use super::pieces::{self, Pieces, Role, Via};
use board_model::classify::GeometryClass;
use board_model::poly::{self, Pt, Ring};
use std::collections::HashMap;

/// The synthetic outer pad: the hole radius times this.
pub(crate) const OUTER_PAD_SCALE: f64 = 1.01;

/// Sampling tolerance of the copper rings (nm).
const RING_TOLERANCE_NM: f64 = 1e3;

/// Every copper piece of a slice and net: role, class, bounding box, rings,
/// and whether it is a pad or a via land.
struct Piece {
    role: Role,
    class: GeometryClass,
    bbox: [Pt; 2],
    ring: Vec<Ring>,
    pad: bool,
}

/// The copper of `input` (its added and cut pieces), keyed by `(slice, net)`
/// and restricted to the analysed `nets`, with a spatial `RectIndex` per bucket.
pub(crate) struct CopperIndex {
    buckets: HashMap<(String, String), (Vec<Piece>, board_model::index::RectIndex)>,
}

impl CopperIndex {
    pub(crate) fn of(input: &Pieces, nets: &[&str]) -> Self {
        let mut slices: HashMap<&str, Vec<&pieces::Piece>> = HashMap::new();
        for p in &input.pieces {
            if p.net
                .as_deref()
                .is_some_and(|n| nets.is_empty() || nets.contains(&n))
            {
                slices.entry(p.slice.as_str()).or_default().push(p);
            }
        }
        let mut raw: HashMap<(String, String), Vec<Piece>> = HashMap::new();
        for (slice, pieces) in slices {
            // a fill's stored hole is a hole of its own island only (as
            // the conductors take it): it joins that island's rings
            let owner = super::copper::island_of_holes(&pieces);
            let mut own: HashMap<usize, Vec<Ring>> = HashMap::new();
            for (k, o) in owner.iter().enumerate() {
                if let Some(i) = o {
                    own.entry(*i)
                        .or_default()
                        .push(pieces[k].shape.outer.sample(RING_TOLERANCE_NM));
                }
            }
            for (k, p) in pieces.iter().enumerate() {
                let Some(net) = p.net.clone() else { continue };
                if owner[k].is_some() {
                    continue;
                }
                let ring = p.shape.outer.sample(RING_TOLERANCE_NM);
                let Some(bbox) = bounds(&ring) else { continue };
                let rings = std::iter::once(ring)
                    .chain(p.shape.holes.iter().map(|h| h.sample(RING_TOLERANCE_NM)))
                    .chain(own.remove(&k).into_iter().flatten())
                    .collect();
                raw.entry((slice.to_string(), net))
                    .or_default()
                    .push(Piece {
                        role: p.role,
                        class: p.class,
                        bbox,
                        ring: rings,
                        pad: matches!(p.class, GeometryClass::ViaLand | GeometryClass::Pad),
                    });
            }
        }
        let buckets = raw
            .into_iter()
            .map(|(k, v)| {
                let rects = v
                    .iter()
                    .map(|p| board_model::poly::Rect {
                        min_x: p.bbox[0][0],
                        min_y: p.bbox[0][1],
                        max_x: p.bbox[1][0],
                        max_y: p.bbox[1][1],
                    })
                    .collect();
                (k, (v, board_model::index::RectIndex::new(rects)))
            })
            .collect();
        Self { buckets }
    }

    /// The pieces of `net` on `slice` in `role` holding `c` (`pads`: pads
    /// and via lands only).
    fn at<'a>(
        &'a self,
        (slice, net): (&'a str, &'a str),
        c: Pt,
        (role, pads): (Role, bool),
    ) -> impl Iterator<Item = &'a Piece> + 'a {
        let q = board_model::poly::Rect {
            min_x: c[0],
            min_y: c[1],
            max_x: c[0],
            max_y: c[1],
        };
        let found = self
            .buckets
            .get(&(slice.to_string(), net.to_string()))
            .map(|(pieces, idx)| {
                let ids = idx.query(&q);
                (pieces, ids)
            });
        found.into_iter().flat_map(move |(pieces, ids)| {
            ids.into_iter().filter_map(move |id| {
                let p = &pieces[id];
                (p.role == role
                    && (!pads || p.pad)
                    && (p.bbox[0][0]..=p.bbox[1][0]).contains(&c[0])
                    && (p.bbox[0][1]..=p.bbox[1][1]).contains(&c[1])
                    && poly::contains(&p.ring, c))
                .then_some(p)
            })
        })
    }

    /// The size (nm, the larger side of its box) of `net`'s smallest pad
    /// holding `c` on `slice`.
    fn pad(&self, at: (&str, &str), c: Pt) -> Option<f64> {
        self.at(at, c, (Role::Add, true))
            .map(|p| (p.bbox[1][0] - p.bbox[0][0]).max(p.bbox[1][1] - p.bbox[0][1]))
            .reduce(f64::min)
    }

    /// Whether `net` has any copper at `c` on `slice`: a piece adds it
    /// there that no cut of its class takes away; a fill's own holes are
    /// holes of its island.
    /// A barrel standing in a fill's clearance has no copper of the fill
    /// there.
    fn copper(&self, at: (&str, &str), c: Pt) -> bool {
        let cut = |class| self.at(at, c, (Role::Cut, false)).any(|p| p.class == class);
        self.at(at, c, (Role::Add, false)).any(|p| !cut(p.class))
    }
}

fn bounds(ring: &Ring) -> Option<[Pt; 2]> {
    let first = *ring.first()?;
    Some(ring.iter().fold([first, first], |[lo, hi], p| {
        [
            [lo[0].min(p[0]), lo[1].min(p[1])],
            [hi[0].max(p[0]), hi[1].max(p[1])],
        ]
    }))
}

/// A barrel's completed padstack: per slice of its span (stack order),
/// whether it carries a pad, and the slices the completion adds metal on
/// with their pad radius (nm; `None`: a filler, the barrel's own disc).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Padstack {
    pub pads: Vec<bool>,
    pub added: Vec<(String, Option<f64>)>,
}

/// Two pad sizes closer than this are the same pad (nm).
const SAME_PAD_NM: f64 = 1.0;

/// A padstack under completion: which slices hold a pad, the pads added,
/// their diameters (nm), and the slices in the exporter's order.
struct Draft {
    pads: Vec<bool>,
    added: Vec<(String, Option<f64>)>,
    sizes: Vec<f64>,
    order: Vec<usize>,
}

impl Draft {
    /// The pads `v`'s slices hold already.
    fn of(v: &Via, copper: &CopperIndex) -> Self {
        let n = v.slices.len();
        let size: Vec<Option<f64>> = v
            .slices
            .iter()
            .map(|s| copper.pad((s, v.net_key.as_str()), v.centre))
            .collect();
        let pads: Vec<bool> = size.iter().map(Option::is_some).collect();
        // the exporter's order: first, last, then the inner slices
        let mut order: Vec<usize> = [0, n.saturating_sub(1)]
            .into_iter()
            .chain(1..n.saturating_sub(1))
            .filter(|&k| pads.get(k) == Some(&true))
            .collect();
        order.dedup();
        Self {
            pads,
            added: Vec::new(),
            sizes: size.iter().flatten().copied().collect(),
            order,
        }
    }

    /// The import's missed pads, appended in stack order: the net's copper
    /// at the centre, else on an outer slice its synthetic circle.
    fn missed(&mut self, v: &Via, copper: &CopperIndex, hole_nm: f64) {
        let n = v.slices.len();
        for k in 0..n {
            if self.pads[k] {
                continue;
            }
            let slice = &v.slices[k];
            if !copper.copper((slice, v.net_key.as_str()), v.centre) {
                if k != 0 && k != n - 1 {
                    continue;
                }
                let r = hole_nm * OUTER_PAD_SCALE;
                self.added.push((slice.clone(), Some(r)));
                self.sizes.push(2.0 * r);
            }
            self.pads[k] = true;
            self.order.push(k);
        }
    }

    /// The default pad's radius: the common pad's, else the smallest's.
    fn default_radius(&self) -> Option<f64> {
        let small = self.sizes.iter().copied().reduce(f64::min);
        let common = small.filter(|s| self.sizes.iter().all(|x| (x - s).abs() < SAME_PAD_NM));
        common.or(small).map(|s| 0.5 * s)
    }

    /// Pads on the slices between the outermost ones that hold one.
    fn between(&mut self, v: &Via) {
        let (Some(&first), Some(&last)) = (self.order.first(), self.order.last()) else {
            return;
        };
        let lo = self.order.iter().copied().fold(first, usize::min);
        let hi = self.order.iter().copied().fold(last, usize::max);
        let held = self.order.len();
        let fill = held > 1 && (held as i64) < last as i64 - first as i64 + 1;
        let r = if fill { None } else { self.default_radius() };
        for k in lo..=hi {
            if !self.pads[k] {
                self.pads[k] = true;
                self.added.push((v.slices[k].clone(), r));
            }
        }
    }
}

/// `v`'s completed padstack, its hole radius `hole_nm` (the finished hole
/// before plating).
pub(crate) fn padstack(v: &Via, copper: &CopperIndex, hole_nm: f64) -> Padstack {
    let mut draft = Draft::of(v, copper);
    draft.missed(v, copper, hole_nm);
    draft.between(v);
    Padstack {
        pads: draft.pads,
        added: draft.added,
    }
}

/// Per barrel (by hole), the slices its completed padstack holds a pad on.
pub(crate) type PadSlices = HashMap<u32, Vec<String>>;

/// Completes the padstacks of the barrels of `nets` (the analysed nets) in
/// `input`, adding the pads the completion makes as via-land copper: the
/// import's outer pad at its radius, a filler at the barrel's (`holes`:
/// hole radius and plating, m). Returns every such barrel's pad slices (a slot's: its own pads, not completed).
pub(crate) fn complete(
    input: &mut Pieces,
    holes: &super::rail::Holes,
    nets: &[&str],
    slots: &std::collections::HashSet<u32>,
) -> PadSlices {
    let copper = CopperIndex::of(input, nets);
    let (mut add, mut slices) = (Vec::new(), PadSlices::new());
    for v in input
        .vias
        .iter()
        .filter(|v| nets.contains(&v.net_key.as_str()))
    {
        // a slot (`slots`: holes whose drill is not round) is no round
        // hole to complete a padstack from: its slices keep only the pads
        // they have
        if slots.contains(&v.hole) {
            let on = v
                .slices
                .iter()
                .filter(|s| copper.pad((s, &v.net_key), v.centre).is_some())
                .cloned()
                .collect();
            slices.insert(v.hole, on);
            continue;
        }
        let Some(&(r, plating)) = holes.get(&v.hole) else {
            continue;
        };
        let (hole_nm, nm) = (r / super::rail::NM, super::rail::NM);
        let barrel_nm = (r + plating.unwrap_or(super::rail::PLATING_M)) / nm;
        let p = padstack(v, &copper, hole_nm);
        for (s, radius) in &p.added {
            add.push(super::copper::new_piece(
                s,
                Some(&v.net_key),
                // pads like the listed ones: they refine the shared leaf
                // grid
                GeometryClass::ViaLand,
                Role::Add,
                board_model::curve::Loop::circle(v.centre, radius.unwrap_or(barrel_nm)),
            ));
        }
        let on: Vec<String> = v
            .slices
            .iter()
            .zip(&p.pads)
            .filter(|(_, pad)| **pad)
            .map(|(s, _)| s.clone())
            .collect();
        slices.insert(v.hole, on);
    }
    input.pieces.extend(add);
    slices
}

#[cfg(test)]
mod tests {
    use super::*;

    fn via(slices: &[&str]) -> Via {
        Via {
            hole: 0,
            net_key: "N".into(),
            centre: [0.0, 0.0],
            slices: slices.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    fn lands(on: &[&str]) -> CopperIndex {
        let square = vec![
            [-225.0, -225.0],
            [225.0, -225.0],
            [225.0, 225.0],
            [-225.0, 225.0],
        ];
        let rect = board_model::poly::Rect {
            min_x: -225.0,
            min_y: -225.0,
            max_x: 225.0,
            max_y: 225.0,
        };
        CopperIndex {
            buckets: on
                .iter()
                .map(|s| {
                    (
                        ((*s).to_string(), "N".to_string()),
                        (
                            vec![Piece {
                                role: Role::Add,
                                class: GeometryClass::ViaLand,
                                bbox: [[-225.0, -225.0], [225.0, 225.0]],
                                ring: vec![square.clone()],
                                pad: true,
                            }],
                            board_model::index::RectIndex::new(vec![rect]),
                        ),
                    )
                })
                .collect(),
        }
    }

    const SIX: [&str; 6] = ["f", "i1", "i2", "i3", "i4", "b"];

    fn filled(on: &[&str]) -> Vec<String> {
        padstack(&via(&SIX), &lands(on), 100.0)
            .added
            .into_iter()
            .map(|a| a.0)
            .collect()
    }

    #[test]
    fn inner_pads_fill_only_an_ordered_list() {
        // f, b only: every inner slice filled
        assert_eq!(filled(&["f", "b"]), ["i1", "i2", "i3", "i4"]);
        // f, b, in2: the list ends at in2, no fill: default pads instead
        let p = padstack(&via(&SIX), &lands(&["f", "b", "i2"]), 100.0);
        assert_eq!(
            p.added,
            [("i1", 225.0), ("i3", 225.0), ("i4", 225.0)].map(|(s, r)| (s.to_string(), Some(r)))
        );
        // f, b, in2, in3: no fill, default pads on in1 and in4
        assert_eq!(filled(&["f", "b", "i2", "i3"]), ["i1", "i4"]);
        // f, b, in3: in1, in2 (to in3) and in4 (to b) filled
        assert_eq!(filled(&["f", "b", "i3"]), ["i1", "i2", "i4"]);
        // f, b, in1, in4: in2, in3 filled
        assert_eq!(filled(&["f", "b", "i1", "i4"]), ["i2", "i3"]);
        // all six: nothing
        assert!(filled(&SIX).is_empty());
    }

    #[test]
    fn a_missing_top_pad_is_appended_and_stops_the_fill() {
        // b, in1, in4 then the synthetic f pad: the list runs upward, so
        // no fill: the smallest pad (the synthetic one) on in2 and in3
        let p = padstack(&via(&SIX), &lands(&["b", "i1", "i4"]), 100.0);
        let want = [("f", 101.0), ("i2", 101.0), ("i3", 101.0)];
        assert_eq!(p.added, want.map(|(s, r)| (s.to_string(), Some(r))));
    }

    #[test]
    fn a_fill_hole_around_the_barrel_is_no_copper() {
        // a fill of N on i2 whose clearance hole holds the barrel: no
        // copper there, so f, b alone fill every inner slice
        let mut fill = super::super::copper::new_piece(
            "i2",
            Some("N"),
            GeometryClass::ZoneFill,
            Role::Add,
            board_model::curve::Loop::circle([0.0, 0.0], 5000.0),
        );
        fill.shape.holes =
            vec![board_model::curve::Loop::circle([0.0, 0.0], 1000.0).oriented(false)];
        // and a second fill on i3 whose clearance is a cut piece
        let disc = |slice: &str, role, r: f64| {
            super::super::copper::new_piece(
                slice,
                Some("N"),
                GeometryClass::ZoneFill,
                role,
                board_model::curve::Loop::circle([0.0, 0.0], r),
            )
        };
        let input = Pieces {
            pieces: vec![
                fill,
                disc("i3", Role::Add, 5000.0),
                disc("i3", Role::Cut, 1000.0),
            ],
            ..Default::default()
        };
        let copper = CopperIndex::of(&input, &["N"]);
        for s in ["i2", "i3"] {
            assert!(!copper.copper((s, "N"), [0.0, 0.0]));
            assert!(copper.copper((s, "N"), [3000.0, 0.0]));
        }
    }

    #[test]
    fn a_missing_bottom_pad_is_appended_and_the_fill_follows() {
        let p = padstack(&via(&SIX), &lands(&["f", "i1", "i4"]), 100.0);
        let names: Vec<_> = p.added.iter().map(|a| a.0.as_str()).collect();
        assert_eq!(names, ["b", "i2", "i3"]);
    }
}
