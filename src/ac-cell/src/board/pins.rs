//! The board's pins: which component pads are pins of the model, and each
//! pin's pad as one record. The rules follow what a fabrication export
//! (IPC-2581) states of a part.
//!
//! - Such an export holds one package pin per (part, pin
//!   number): the first pad of that number in the footprint. Only a package
//!   pin makes a pin, and so a pin via from its padstack. The footprint's
//!   other pads of that number are neither pins nor pads of a via: they are
//!   not pad records. A drilled one (round hole) stays copper on a slice
//!   where it touches another pad of its net (a mounting hole's ring of
//!   vias, an exposed pad over its thermal vias); elsewhere, a pour's
//!   thermal spokes included, its drill's barrel disc alone stands for it.
//!   An undrilled one stays copper where it touches any copper of its net
//!   and is left out where it stands alone. This is an empirical choice,
//!   made by comparing copper with another solver's on real boards; it does
//!   not follow from physics. A repeated pad's
//!   drill stays a plated hole of its net.
//! - A slotted pad (a pad whose drill is not round) standing alone on a
//!   slice is no copper there, with no land in its place: a padstack whose
//!   hole is a slot carries no round hole, so nothing completes it on a
//!   slice where its pad touches nothing (an empirical choice, as above).
//! - A pin's pad is one record whatever number of copper operations draw
//!   it (a custom pad's anchor, its polygon and the polygon's stroke): the
//!   pin point is the centre of the whole pad's box and its radius the
//!   whole pad's.
//! - The footprint's pad order is the board file's, from the bundle's
//!   design facts (KiCad's export writes the first pad of each
//!   number as the package pin; the operation order is spatial and
//!   differs).

use super::pieces::{Piece, Pieces, Role, Via};
use crate::board::shape::Shape;
use board_model::classify::GeometryClass;
use board_model::poly::{self, Rect, Region};
use prism_geometry::Geometry;
use prism_geometry::model::BindingSourceKind;
use std::collections::{BTreeMap, HashMap, HashSet};

/// One pin's pad on one slice: the copper shapes that draw it.
#[derive(Clone, Debug)]
pub struct PinPad {
    pub slice: String,
    pub net: String,
    pub shapes: Vec<Shape>,
}

/// One pad of a part as the bundle states it ([`footprints`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartPad {
    pub uid: String,
    pub number: String,
    /// Net name; `None` for no net.
    pub net: Option<String>,
}

/// Every part's pads from the bundle (materialization a1
/// `design_facts.footprint_pads`), by reference, in board file order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Footprints {
    pub parts: BTreeMap<String, Vec<PartPad>>,
    /// Each pad uid's rank in the board file.
    pub order: HashMap<String, usize>,
}

impl Footprints {
    /// A part's pins: its distinct, non-empty pad numbers that carry a net.
    #[must_use]
    pub fn pin_count(&self, reference: &str) -> Option<usize> {
        let pads = self.parts.get(reference)?;
        let mut names: Vec<&str> = pads
            .iter()
            .filter(|p| p.net.is_some() && !p.number.is_empty())
            .map(|p| p.number.as_str())
            .collect();
        names.sort_unstable();
        names.dedup();
        Some(names.len())
    }

    /// The net of pad `number` of `reference` (its first pad of that number).
    #[must_use]
    pub fn net_of(&self, reference: &str, number: &str) -> Option<Option<&str>> {
        self.parts
            .get(reference)?
            .iter()
            .find(|p| p.number == number)
            .map(|p| p.net.as_deref())
    }
}

/// The parts' pads from `geometry`'s design facts; `None` when the bundle
/// carries none (materialization a0, or an older producer).
#[must_use]
pub fn footprints(geometry: &Geometry<'_>) -> Option<Footprints> {
    let refdes: HashMap<&str, &str> = geometry
        .components()
        .iter()
        .map(|c| (c.source_uid.as_str(), c.refdes.as_str()))
        .collect();
    let names: HashMap<&str, &str> = geometry
        .nets()
        .iter()
        .map(|n| (n.key.as_str(), n.name.as_str()))
        .collect();
    footprints_from(geometry.footprint_pads(), &refdes, &names)
}

/// [`footprints`] from the footprint pads, component references by
/// `source_uid` and net names by key.
#[must_use]
pub fn footprints_from(
    fps: &[prism_geometry::FootprintPads],
    refdes: &HashMap<&str, &str>,
    names: &HashMap<&str, &str>,
) -> Option<Footprints> {
    if fps.is_empty() {
        return None;
    }
    let mut out = Footprints::default();
    for fp in fps {
        let Some(r) = refdes.get(fp.source_uid.as_str()) else {
            continue;
        };
        let pads = out.parts.entry((*r).to_string()).or_default();
        for p in &fp.pads {
            let n = out.order.len();
            out.order.entry(p.source_uid.clone()).or_insert(n);
            let net = p
                .net_key
                .as_deref()
                .map(|k| names.get(k).copied().unwrap_or(k).to_string());
            pads.push(PartPad {
                uid: p.source_uid.clone(),
                number: p.number.clone(),
                net,
            });
        }
    }
    Some(out)
}

/// The pad a piece draws: its part, pin number and pad uid.
fn pad_of<'g>(geometry: &'g Geometry<'_>, op: u32) -> Option<(&'g str, &'g str, &'g str)> {
    geometry.binding_of(op).iter().find_map(|e| {
        (e.source_kind == BindingSourceKind::Pad).then_some(())?;
        Some((
            e.refdes.as_deref()?,
            e.pad_number.as_deref()?,
            e.source_uid.as_str(),
        ))
    })
}

/// A component pad's copper piece.
fn is_pad(p: &Piece) -> bool {
    p.class == GeometryClass::Pad && p.role == Role::Add && p.net.is_some()
}

/// Per pad uid its first operation, and per (part, number) its pads' uids.
type Groups<'g> = (
    HashMap<&'g str, u32>,
    BTreeMap<(&'g str, &'g str), Vec<&'g str>>,
);

/// The pads of `input` grouped by (part, pin number).
fn groups<'g>(input: &Pieces, geometry: &'g Geometry<'_>) -> Groups<'g> {
    let mut first: HashMap<&str, u32> = HashMap::new();
    let mut pins: BTreeMap<(&str, &str), Vec<&str>> = BTreeMap::new();
    for p in input.pieces.iter().filter(|p| is_pad(p)) {
        let Some(op) = p.operation else { continue };
        let Some((part, number, uid)) = pad_of(geometry, op) else {
            continue;
        };
        let f = first.entry(uid).or_insert(op);
        *f = (*f).min(op);
        let uids = pins.entry((part, number)).or_default();
        if !uids.contains(&uid) {
            uids.push(uid);
        }
    }
    (first, pins)
}

/// Sampling tolerance of the touch test's rings (nm).
const TOUCH_TOLERANCE_NM: f64 = 100.0;

/// One copper piece a pad may touch: its pad uid (`None`: not a pad),
/// role, class, box and region (nm).
struct Near {
    uid: Option<String>,
    role: Role,
    class: GeometryClass,
    rect: Rect,
    region: Region,
}

/// The copper of a slice and net that a pad may touch.
#[derive(Default)]
struct Metal(HashMap<(String, String), Vec<Near>>);

/// `p`'s region, its outline, its holes and `more` holes sampled
/// (even-odd), and its box.
fn sampled(p: &Piece, more: Vec<poly::Ring>) -> Option<(Rect, Region)> {
    let rings: Vec<poly::Ring> = std::iter::once(&p.shape.outer)
        .chain(&p.shape.holes)
        .map(|l| l.sample(TOUCH_TOLERANCE_NM))
        .chain(more)
        .collect();
    let region = poly::even_odd(&rings).ok()?;
    Some((poly::region_bounds(&region)?, region))
}

impl Metal {
    /// Every piece of `pieces` on the (slice, net)s of `wanted`, a fill's
    /// own holes folded into its island (as the conductors take them).
    fn of(
        pieces: &[Piece],
        wanted: &HashSet<(String, String)>,
        uid: &dyn Fn(&Piece) -> Option<String>,
    ) -> Self {
        let mut groups: HashMap<(String, String), Vec<&Piece>> = HashMap::new();
        for p in pieces {
            let Some(net) = &p.net else { continue };
            let key = (p.slice.clone(), net.clone());
            if wanted.contains(&key) {
                groups.entry(key).or_default().push(p);
            }
        }
        let mut by: HashMap<(String, String), Vec<Near>> = HashMap::new();
        for (key, group) in groups {
            let owner = super::copper::island_of_holes(&group);
            let mut own: HashMap<usize, Vec<poly::Ring>> = HashMap::new();
            for (k, o) in owner.iter().enumerate() {
                if let Some(i) = o {
                    own.entry(*i)
                        .or_default()
                        .push(group[k].shape.outer.sample(TOUCH_TOLERANCE_NM));
                }
            }
            for (k, p) in group.iter().enumerate() {
                if owner[k].is_some() {
                    continue;
                }
                let holes = own.remove(&k).unwrap_or_default();
                if let Some((rect, region)) = sampled(p, holes) {
                    by.entry(key.clone()).or_default().push(Near {
                        uid: (p.class == GeometryClass::Pad).then(|| uid(p)).flatten(),
                        role: p.role,
                        class: p.class,
                        rect,
                        region,
                    });
                }
            }
        }
        Self(by)
    }

    /// Whether pad piece `p` (of pad `uid`) overlaps other copper of its
    /// slice and net: per class, its added pieces (a fill island with its
    /// own holes) less the other cuts, other pads than `uid`
    /// included.
    fn touches(&self, p: &Piece, uid: &str, pads_only: bool) -> bool {
        let (Some(net), Some((rect, region))) = (&p.net, sampled(p, Vec::new())) else {
            return false;
        };
        let near: Vec<&Near> = self
            .0
            .get(&(p.slice.clone(), net.clone()))
            .into_iter()
            .flatten()
            .filter(|n| n.uid.as_deref() != Some(uid) && n.rect.intersects(&rect))
            .filter(|n| !pads_only || n.class == GeometryClass::Pad)
            .collect();
        let gather = |role: Role, class: GeometryClass| -> Region {
            near.iter()
                .filter(|n| n.role == role && n.class == class)
                .filter(|n| poly::clipped_area(&n.region, &rect).abs() > 0.0)
                .filter_map(|n| poly::clip_rect(&n.region, &rect).ok())
                .flatten()
                .collect()
        };
        let mut classes: Vec<GeometryClass> = near
            .iter()
            .filter(|n| n.role == Role::Add)
            .map(|n| n.class)
            .collect();
        classes.sort_unstable();
        classes.dedup();
        classes.into_iter().any(|class| {
            let add = gather(Role::Add, class);
            let copper = poly::difference(&add, &gather(Role::Cut, class))
                .and_then(|c| poly::intersect(&region, &c));
            copper.is_ok_and(|x| x.iter().map(|q| poly::polygon_area(q).abs()).sum::<f64>() > 1.0)
        })
    }
}

/// The pads repeating a pin number: the uids of all but each number's
/// package pin (the first pad of the number in the footprint's `order`,
/// else in operation order).
fn repeats((first, pins): &Groups<'_>, order: &HashMap<String, usize>) -> HashSet<String> {
    let rank = |u: &str| {
        order.get(u).map_or(
            (1, first.get(u).map_or(usize::MAX, |&f| f as usize)),
            |&r| (0, r),
        )
    };
    let mut out = HashSet::new();
    for uids in pins.values().filter(|uids| uids.len() > 1) {
        let pin = uids.iter().min_by_key(|u| rank(u)).copied();
        let others = uids.iter().filter(|u| Some(**u) != pin);
        out.extend(others.map(|u| (*u).to_string()));
    }
    out
}

/// The pins read so far.
#[derive(Default)]
struct Import {
    /// The bound pads' records, by (pad uid, slice, net).
    records: BTreeMap<(String, String, String), PinPad>,
    /// The records of pads without a binding.
    loose: Vec<PinPad>,
}

impl Import {
    /// Records pad piece `p` of pad `uid`.
    fn record(&mut self, p: &Piece, uid: Option<String>) {
        let net = p.net.clone().unwrap_or_default();
        let shape = super::copper::shape_of(&p.shape);
        let empty = |net: String| PinPad {
            slice: p.slice.clone(),
            net,
            shapes: Vec::new(),
        };
        let Some(uid) = uid else {
            let mut pad = empty(net);
            pad.shapes.push(shape);
            self.loose.push(pad);
            return;
        };
        self.records
            .entry((uid, p.slice.clone(), net.clone()))
            .or_insert_with(|| empty(net))
            .shapes
            .push(shape);
    }
}

/// Applies the pin rules (module docs) to `input`'s pads: removes
/// the copper of every repeated pad that is not its pin number's package
/// pin where it touches no other copper of its net, and the copper of a
/// slotted pad (`slots`: pad uids whose drill is not round) where it
/// touches none (`drilled`: pad uids with a round drill, whose repeated
/// pads count only other pads); returns every remaining package pin's
/// pad as one record
/// per (pad, slice). Pads without a binding are records of their own.
/// `order`: the footprint pad order; empty: operation order.
pub fn import(
    input: &mut Pieces,
    geometry: &Geometry<'_>,
    order: &HashMap<String, usize>,
    (drilled, slots): (&HashSet<String>, &HashSet<String>),
) -> Vec<PinPad> {
    let repeats = repeats(&groups(input, geometry), order);
    let uid_of = |p: &Piece| -> Option<String> {
        p.operation
            .and_then(|op| pad_of(geometry, op))
            .map(|(_, _, u)| u.to_string())
    };
    let pieces = std::mem::take(&mut input.pieces);
    // the copper a repeated or slotted pad may touch, on their slices
    let tested = |u: &str| repeats.contains(u) || slots.contains(u);
    let wanted: HashSet<(String, String)> = pieces
        .iter()
        .filter(|p| is_pad(p) && uid_of(p).is_some_and(|u| tested(&u)))
        .filter_map(|p| Some((p.slice.clone(), p.net.clone()?)))
        .collect();
    let metal = Metal::of(&pieces, &wanted, &uid_of);
    let mut found = Import::default();
    for p in pieces {
        if !is_pad(&p) {
            input.pieces.push(p);
            continue;
        }
        match uid_of(&p) {
            // a slotted pad alone on its slice: no copper, no land
            Some(u) if slots.contains(&u) && !metal.touches(&p, &u, false) => {}
            // a repeated pad touching its net's copper stays copper (no
            // record); alone, its barrel disc stands for it
            Some(u) if repeats.contains(&u) => {
                if metal.touches(&p, &u, drilled.contains(&u)) {
                    input.pieces.push(p);
                }
            }
            uid => {
                found.record(&p, uid);
                input.pieces.push(p);
            }
        }
    }
    let mut out: Vec<PinPad> = found.records.into_values().collect();
    out.extend(found.loose);
    out
}

/// One slot of a drilled padstack: a plated hole's span slice on an
/// analysed layer of the hole's net, with the hole's finished drill.
#[derive(Clone, Debug)]
pub struct Drill {
    pub slice: String,
    pub net: String,
    /// Drill centre, nanometres.
    pub centre: [f64; 2],
    /// Finished drill diameter (the barrel's), nanometres.
    pub finished_nm: f64,
    /// The drill spans every conductor of the stack (a through via), so
    /// its padstack has a pad on the board's first layer: the condition
    /// for the default (shared) land a pin merge makes.
    pub through: bool,
}

/// Every slot of every drilled padstack in `vias` on an analysed layer
/// (`layers`: slice, net), for the per-slot drill clamp: each slice of
/// the drill's span, whether or not it carries a pad of its own (a span
/// slot without one gets the padstack's default pad). A hole of zero drill
/// is no drilled padstack (it is not clamped). `holes`: hole radius and
/// plating, m; the finished drill is the barrel's diameter. `stack`: the
/// board's conductor keys, for [`Drill::through`].
#[must_use]
pub fn drills(
    vias: &[Via],
    holes: &super::rail::Holes,
    layers: &[(String, String)],
    stack: &[String],
) -> Vec<Drill> {
    let mut out = Vec::new();
    for v in vias {
        let Some(&(r, plating)) = holes.get(&v.hole) else {
            continue;
        };
        if r <= 0.0 {
            continue;
        }
        let finished_nm = 2.0 * (r + plating.unwrap_or(super::rail::PLATING_M)) / super::rail::NM;
        let through = stack.iter().all(|k| v.slices.contains(k));
        for s in &v.slices {
            if layers.iter().any(|l| l.0 == *s && l.1 == v.net_key) {
                out.push(Drill {
                    slice: s.clone(),
                    net: v.net_key.clone(),
                    centre: v.centre,
                    finished_nm,
                    through,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_geometry::{FootprintPad, FootprintPads};

    fn disc(role: Role, class: GeometryClass, c: [f64; 2], r: f64) -> Piece {
        super::super::copper::new_piece(
            "s",
            Some("N"),
            class,
            role,
            board_model::curve::Loop::circle(c, r),
        )
    }

    #[test]
    fn a_pad_touches_copper_of_its_net_outside_fill_clearances() {
        use Role::{Add, Cut};
        let pad = disc(Add, GeometryClass::Pad, [0.0, 0.0], 500_000.0);
        let fill = disc(Add, GeometryClass::ZoneFill, [0.0, 0.0], 5_000_000.0);
        let wanted: HashSet<(String, String)> = [("s".to_string(), "N".to_string())].into();
        // the pad's own piece is not other copper
        let uid = |p: &Piece| (p.class == GeometryClass::Pad).then(|| "p".to_string());
        // a fill around the pad: touching
        let m = Metal::of(&[pad.clone(), fill.clone()], &wanted, &uid);
        assert!(m.touches(&pad, "p", false));
        // the fill's own clearance around the pad: alone
        let clear = disc(Cut, GeometryClass::ZoneFill, [0.0, 0.0], 800_000.0);
        let m = Metal::of(&[pad.clone(), fill.clone(), clear.clone()], &wanted, &uid);
        assert!(!m.touches(&pad, "p", false));
        // an island of the fill inside that clearance, under the pad: touching
        let island = disc(Add, GeometryClass::ZoneFill, [300_000.0, 0.0], 300_000.0);
        let m = Metal::of(&[pad.clone(), fill.clone(), clear, island], &wanted, &uid);
        assert!(m.touches(&pad, "p", false));
        // a drilled repeated pad counts only other pads: the fill alone is
        // not enough, another pad under it is
        let m = Metal::of(&[pad.clone(), fill.clone()], &wanted, &uid);
        assert!(!m.touches(&pad, "p", true));
        let other = disc(Add, GeometryClass::Pad, [400_000.0, 0.0], 200_000.0);
        let uid2 = |q: &Piece| {
            (q.class == GeometryClass::Pad).then(|| {
                if q.shape.outer.signed_area().abs() > 5e11 {
                    "p"
                } else {
                    "q"
                }
                .to_string()
            })
        };
        let m = Metal::of(&[pad.clone(), fill, other], &wanted, &uid2);
        assert!(m.touches(&pad, "p", true));
    }

    fn pad(uid: &str, number: &str, net: Option<&str>) -> FootprintPad {
        FootprintPad {
            source_uid: uid.into(),
            number: number.into(),
            net_key: net.map(String::from),
        }
    }

    #[test]
    fn footprint_pads_give_pins_nets_and_board_order() {
        let fps = vec![
            FootprintPads {
                source_uid: "c-u1".into(),
                pads: vec![
                    pad("p1", "1", Some("n1")),
                    pad("p2", "2", Some("n2")),
                    pad("p3", "2", Some("n2")),
                    pad("p4", "", Some("n2")),
                    pad("p5", "MP", None),
                ],
            },
            FootprintPads {
                source_uid: "c-c1".into(),
                pads: vec![pad("p6", "1", Some("n1")), pad("p7", "2", Some("n2"))],
            },
            FootprintPads {
                source_uid: "unknown".into(),
                pads: vec![pad("p8", "1", None)],
            },
        ];
        let refdes: HashMap<&str, &str> = [("c-u1", "U1"), ("c-c1", "C1")].into_iter().collect();
        let names: HashMap<&str, &str> = [("n1", "VCC"), ("n2", "GND")].into_iter().collect();
        let f = footprints_from(&fps, &refdes, &names).unwrap_or_default();
        // pins with a net, distinct non-empty numbers: 1 and 2 (a repeated
        // 2, an unnamed pad and a no-net mounting pad left out)
        assert_eq!(f.pin_count("U1"), Some(2));
        assert_eq!(f.pin_count("C1"), Some(2));
        assert_eq!(f.pin_count("R9"), None);
        assert_eq!(f.net_of("U1", "2"), Some(Some("GND")));
        assert_eq!(f.net_of("U1", "MP"), Some(None));
        assert_eq!(f.order.get("p3"), Some(&2));
        assert_eq!(f.order.get("p7"), Some(&6));
        assert!(!f.order.contains_key("p8"));
        assert!(footprints_from(&[], &refdes, &names).is_none());
    }
}
