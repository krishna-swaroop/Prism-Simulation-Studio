//! Ports at the pads: every analysed
//! net's copper on every slice is a layer (pads and tracks as well as
//! pours), no clearance is closed, and each port is its part's pads on the
//! rail against its pads on the reference net. The cell engine joins them
//! through the cavities between (`ac-cell`'s `padport`).

use super::copper::{conductor, ignore_small_holes};
use super::layers::gaps_of;
use super::pieces::{self, Pieces, Role, Via};
use super::rail::{Holes, NM, PortGroup, RailModel, RailNets};
use super::source::Board;
use crate::board::Stitch;
use crate::board::shape::Conductor;
use board_model::model::{Barrel, BoardModel, ConductorSlice, ContactKind};
use board_model::poly::Region;
use prism_geometry::Geometry;
use prism_geometry::model::BindingSourceKind;
use std::collections::HashSet;

/// One port: its name and its pads, as `(layer index, copper)` (nm), on
/// the rail (`plus`) and on the reference (`minus`).
#[derive(Clone, Debug, serde::Serialize)]
pub struct PadPort {
    pub name: String,
    pub plus: Vec<(usize, Region)>,
    pub minus: Vec<(usize, Region)>,
}

/// The analysed layers: every slice holding copper of a rail or the
/// reference, stack order.
fn layers_of(input: &Pieces, keys: &[String], nets: &RailNets) -> Vec<(String, String)> {
    let has = |s: &str, n: &str| {
        input
            .pieces
            .iter()
            .any(|p| p.slice == s && p.net.as_deref() == Some(n) && p.role == Role::Add)
    };
    let own = || {
        nets.rails
            .iter()
            .map(String::as_str)
            .chain([nets.reference])
    };
    keys.iter()
        .flat_map(|s| own().map(move |n| (s, n)))
        .filter(|(s, n)| has(s, n))
        .map(|(s, n)| (s.clone(), n.to_string()))
        .collect()
}

/// Tolerance of the pour test's rings (nm).
const POUR_TOLERANCE_NM: f64 = 1e3;

/// The pours (zone fills) of every slice and net, as polygons (nm).
struct Pours(Vec<(String, String, board_model::poly::Polygon)>);

impl Pours {
    fn of(input: &Pieces) -> Self {
        use board_model::classify::GeometryClass;
        Self(
            input
                .pieces
                .iter()
                .filter(|p| p.class == GeometryClass::ZoneFill && p.role == Role::Add)
                .filter_map(|p| {
                    let ring = p
                        .shape
                        .loops()
                        .map(|l| l.sample(POUR_TOLERANCE_NM))
                        .collect();
                    Some((p.slice.clone(), p.net.clone()?, ring))
                })
                .collect(),
        )
    }

    /// Whether a pour of `net` on `slice` touches the barrel of radius
    /// `rb` at `c` (nm): its centre or a point of its rim inside, a plane
    /// connection (touching counts).
    fn touch(&self, (slice, net): (&str, &str), c: [f64; 2], rb: f64) -> bool {
        self.0.iter().any(|(s, n, region)| {
            s == slice
                && n == net
                && std::iter::once(c)
                    .chain((0..LAND_PROBES).map(|i| {
                        let t = std::f64::consts::TAU * i as f64 / LAND_PROBES as f64;
                        [c[0] + rb * t.cos(), c[1] + rb * t.sin()]
                    }))
                    .any(|q| board_model::poly::contains(region, q))
        })
    }
}

/// A via's barrel radius (m): the finished hole plus its plating.
fn barrel_r(holes: &Holes, hole: u32) -> Option<(f64, f64)> {
    let &(r, plating) = holes.get(&hole)?;
    let plating = plating.unwrap_or(super::rail::PLATING_M);
    Some((r + plating, plating))
}

/// Roundness (4πA/P²) below which a drill is a slot, not a round hole.
const ROUND_DRILL: f64 = 0.99;

/// Whether `b`'s drill is not round (a slot): its outline, the inner edge
/// of its wall ring, is less round than [`ROUND_DRILL`].
fn slotted(b: &board_model::model::Barrel) -> bool {
    let Some(wall) = &b.wall else { return false };
    // the drill outline: the wall ring's smallest ring
    let drill = wall.region.iter().flatten().min_by(|a, c| {
        board_model::poly::ring_area(a)
            .abs()
            .total_cmp(&board_model::poly::ring_area(c).abs())
    });
    let Some(ring) = drill else { return false };
    let area = board_model::poly::ring_area(ring).abs();
    let perimeter: f64 = ring
        .iter()
        .zip(ring.iter().cycle().skip(1))
        .map(|(a, c)| (c[0] - a[0]).hypot(c[1] - a[1]))
        .sum();
    perimeter > 0.0 && 4.0 * std::f64::consts::PI * area / (perimeter * perimeter) < ROUND_DRILL
}

/// The hole discs unioned with every layer's metal:
/// each via's and plated pin's barrel disc (finished hole plus plating, its
/// `hole/2`) on every analysed layer of its net it passes, beside the
/// padstack's own land there. Metal only: the pads and their radii are the
/// lands'. A slot (`slots`: holes whose drill is not round) has no disc: a
/// padstack whose hole is a slot carries no round hole to complete a land
/// from, and a circle of the slot's mean radius is wider than its pad.
fn hole_discs(
    input: &mut Pieces,
    holes: &Holes,
    layers: &[(String, String)],
    slots: &std::collections::HashSet<u32>,
) {
    let mut add = Vec::new();
    for v in input.vias.iter().filter(|v| !slots.contains(&v.hole)) {
        let Some((r, _)) = barrel_r(holes, v.hole) else {
            continue;
        };
        for s in &v.slices {
            if layers.iter().any(|l| l.0 == *s && l.1 == v.net_key) {
                add.push(super::copper::new_piece(
                    s,
                    Some(&v.net_key),
                    // metal only: never a pad record or contact, so
                    // not in the lands' class group
                    board_model::classify::GeometryClass::Other,
                    Role::Add,
                    board_model::curve::Loop::circle(v.centre, r / NM),
                ));
            }
        }
    }
    input.pieces.extend(add);
}

/// How far outside the barrel a land is probed (m).
const LAND_PROBE_M: f64 = 20e-6;
/// Probe directions around the barrel.
const LAND_PROBES: usize = 8;

/// The barrel sections of `vias` between consecutive layers of their own
/// net where the barrel has a pad: its completed padstack's
/// ([`super::fillers`], `pads`) where it has one, else copper around the
/// barrel (a land, connected or not). A slot (`slots`: holes whose drill
/// is not round) is a routed cut-out, not a drilled hole, and makes no
/// barrel: its pads join no other layer through it.
fn land_stitches(
    vias: &[Via],
    (layers, conductors): (&[(String, String)], &[Conductor]),
    depth: &[f64],
    (holes, pours, pads, slots): (
        &Holes,
        &Pours,
        &super::fillers::PadSlices,
        &std::collections::HashSet<u32>,
    ),
) -> Vec<Stitch> {
    let mut out = Vec::new();
    for v in vias.iter().filter(|v| !slots.contains(&v.hole)) {
        let Some(&(r, plating)) = holes.get(&v.hole) else {
            continue;
        };
        // the barrel radius: the finished hole plus its plating
        let r = r + plating.unwrap_or(super::rail::PLATING_M);
        let rr = r + LAND_PROBE_M;
        let c = [v.centre[0] * NM, v.centre[1] * NM];
        let stack = pads.get(&v.hole);
        let land = |k: usize| {
            if let Some(on) = stack {
                return on.contains(&layers[k].0);
            }
            (0..LAND_PROBES).any(|i| {
                let t = std::f64::consts::TAU * i as f64 / LAND_PROBES as f64;
                conductors[k].contains([c[0] + rr * t.cos(), c[1] + rr * t.sin()])
            })
        };
        let joins: Vec<usize> = (0..layers.len())
            .filter(|&k| layers[k].1 == v.net_key && v.slices.contains(&layers[k].0) && land(k))
            .collect();
        // the layers where the via meets a pour of its net: they cut the
        // multiport blocks
        let plane = |k: usize| pours.touch((&layers[k].0, &v.net_key), v.centre, r / NM);
        for w in joins.windows(2) {
            let ends = if depth[w[0]] <= depth[w[1]] {
                [plane(w[0]), plane(w[1])]
            } else {
                [plane(w[1]), plane(w[0])]
            };
            out.push(Stitch {
                upper: w[0],
                lower: w[1],
                centre: c,
                r,
                length: (depth[w[1]] - depth[w[0]]).abs(),
                planes: ends,
            });
        }
    }
    out
}

/// A pad of a port group on an analysed net: its net, `REF.PAD` key,
/// layer index and copper.
type NetPad = (String, String, usize, Region);

/// The parts mounted on the back of the board, by designator.
struct BackParts(Vec<String>);

impl BackParts {
    fn of(geometry: &prism_geometry::Geometry<'_>) -> Self {
        Self(
            geometry
                .components()
                .iter()
                .filter(|c| c.side == prism_geometry::model::BoardSide::Back)
                .map(|c| c.refdes.clone())
                .collect(),
        )
    }

    /// Whether the pad `key` (`REF.PAD`) is a back part's.
    fn has(&self, key: &str) -> bool {
        self.0.iter().any(|r| {
            key.strip_prefix(r.as_str())
                .is_some_and(|k| k.starts_with('.'))
        })
    }

    /// Each pad's copper on one layer only, the one its part sits on: a
    /// drilled pin has a land on every layer it passes, but the part's
    /// current enters at its own side and reaches the others through the
    /// pin's barrel, which the model holds. A port on all of its lands
    /// would tie them together and short that barrel out, for this port
    /// and for every other near it.
    fn one_side(&self, mut pads: Vec<NetPad>) -> Vec<NetPad> {
        let mut at: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for (_, key, layer, _) in &pads {
            let back = self.has(key);
            at.entry(key.clone())
                .and_modify(|k| {
                    *k = if back {
                        (*k).max(*layer)
                    } else {
                        (*k).min(*layer)
                    }
                })
                .or_insert(*layer);
        }
        pads.retain(|p| at.get(&p.1) == Some(&p.2));
        pads
    }
}

/// A part with no pin on the reference (a series resistor, bead or 0 Ω
/// link): its terminals are its two pins, the first pin's pads (`plus`)
/// against the second's (`minus`), whatever analysed nets they are on; a
/// pin is its pad key. A part of more pins has two terminals when they are
/// on two nets, each tied to its own. Pins in key order. `None` for any
/// other part (a pin off the analysed nets leaves a two-pin part out). Two
/// pins on one net still make a port; the cell engine refuses it if no
/// cavity lies between them.
#[must_use]
pub fn series_port(part: &str, pads: &[NetPad]) -> Option<PadPort> {
    let mut keys: Vec<(&str, &str)> = pads.iter().map(|p| (p.1.as_str(), p.0.as_str())).collect();
    keys.sort_unstable();
    keys.dedup();
    let first = keys.first()?.1;
    let second = keys.iter().find(|k| k.1 != first).map_or(first, |k| k.1);
    let on_two = keys.iter().all(|k| k.1 == first || k.1 == second) && first != second;
    if keys.len() < 2 || (keys.len() > 2 && !on_two) {
        return None;
    }
    let two = keys.len() == 2;
    let side = |end: usize| -> Vec<(usize, Region)> {
        let net = [first, second][end];
        pads.iter()
            .filter(|p| if two { p.1 == keys[end].0 } else { p.0 == net })
            .map(|p| (p.2, p.3.clone()))
            .collect()
    };
    Some(PadPort {
        name: format!("{part}@{first}>{second}"),
        plus: side(0),
        minus: side(1),
    })
}

/// Where ports look for their pads: the board's contacts on the analysed
/// layers.
struct PadFinder<'a> {
    model: &'a board_model::model::BoardModel,
    layers: &'a [(String, String)],
    back: &'a BackParts,
}

impl PadFinder<'_> {
    /// `g`'s pads on `net`, of one board side.
    fn keyed(&self, net: &str, g: &PortGroup) -> Vec<NetPad> {
        let pads = self
            .model
            .planes
            .iter()
            .filter(|p| p.net_key == net)
            .filter_map(|p| {
                let k = self
                    .layers
                    .iter()
                    .position(|l| l.0 == p.slice_key && l.1 == p.net_key)?;
                Some((k, p))
            })
            .flat_map(|(k, p)| {
                p.contacts.iter().filter_map(move |c| match &c.kind {
                    ContactKind::Pad(key) if g.pads.has(key) => {
                        Some((net.to_string(), key.clone(), k, c.region.clone()))
                    }
                    _ => None,
                })
            })
            .collect();
        self.back.one_side(pads)
    }

    /// [`Self::keyed`] as `(layer index, copper)`.
    fn pads_on(&self, net: &str, g: &PortGroup) -> Vec<(usize, Region)> {
        self.keyed(net, g).into_iter().map(|p| (p.2, p.3)).collect()
    }

    /// The port of a series part (no pin on the reference), pin to pin,
    /// from its pads on `rails`; `None` without a second pin.
    fn series(&self, rails: &[String], g: &PortGroup) -> Option<PadPort> {
        let all: Vec<NetPad> = rails.iter().flat_map(|r| self.keyed(r, g)).collect();
        series_port(&g.name, &all)
    }
}

/// The ports at `groups`' pads (see [`rail_model`]) and the
/// names of those with no pad on the reference and no second pin on the
/// analysed nets.
fn pad_ports_of(
    find: &PadFinder<'_>,
    nets: &RailNets,
    groups: &[PortGroup],
) -> Result<Vec<PadPort>, String> {
    let several = nets.rails.len() > 1;
    let mut pad_ports = Vec::new();
    for (i, rail) in nets.rails.iter().enumerate() {
        for g in groups {
            let plus = find.pads_on(rail, g);
            if plus.is_empty() {
                continue;
            }
            let name = if several {
                format!("{}@{rail}", g.name)
            } else {
                g.name.clone()
            };
            let minus = find.pads_on(nets.reference, g);
            if !minus.is_empty() {
                pad_ports.push(PadPort { name, plus, minus });
                continue;
            }
            // a series part's port is built once, at the first rail it has
            // a pad on
            if nets.rails[..i]
                .iter()
                .any(|r| !find.pads_on(r, g).is_empty())
            {
                continue;
            }
            pad_ports.extend(find.series(&nets.rails[i..], g));
        }
    }
    if pad_ports.is_empty() {
        return Err(format!(
            "no port: no listed part has pads on both {} and {}",
            nets.rails.join(", "),
            nets.reference
        ));
    }
    Ok(pad_ports)
}

/// An error naming the first rail or reference net with no analysed layer.
fn every_net_has_copper(layers: &[(String, String)], nets: &RailNets) -> Result<(), String> {
    let all = nets
        .rails
        .iter()
        .map(String::as_str)
        .chain([nets.reference]);
    for n in all {
        if !layers.iter().any(|l| l.1 == n) {
            return Err(format!("no copper of {n}"));
        }
    }
    Ok(())
}

/// The drills that are slots, and the pads by their drill's shape.
struct DrillShapes {
    /// The holes that are slots.
    slot_holes: HashSet<u32>,
    /// The uids of the pads drilled as slots.
    slotted: HashSet<String>,
    /// The uids of the pads with a round drill.
    round: HashSet<String>,
}

impl DrillShapes {
    fn of(geometry: &Geometry<'_>, barrels: &[Barrel]) -> Self {
        let slot_holes: HashSet<u32> = barrels
            .iter()
            .filter(|b| slotted(b))
            .map(|b| b.hole)
            .collect();
        let pads_of = |hole: u32| {
            geometry
                .binding_of(hole)
                .iter()
                .filter(|e| e.source_kind == BindingSourceKind::Pad)
                .map(|e| e.source_uid.clone())
        };
        Self {
            slotted: slot_holes.iter().flat_map(|&h| pads_of(h)).collect(),
            round: barrels
                .iter()
                .filter(|b| !slot_holes.contains(&b.hole))
                .flat_map(|b| pads_of(b.hole))
                .collect(),
            slot_holes,
        }
    }
}

/// The analysed nets' copper as the bundle has it, its pins read and its
/// padstacks completed.
struct Copper {
    model: BoardModel,
    input: Pieces,
    pins: Vec<super::pins::PinPad>,
    slot_holes: HashSet<u32>,
    holes: Holes,
    pad_slices: super::fillers::PadSlices,
}

/// Reads the copper of `nets`; voids narrower than `min_hole` (m) in x are
/// filled.
fn copper_of(board: &Board<'_>, nets: &RailNets, min_hole: f64) -> Result<Copper, String> {
    let geometry = &board.geometry;
    // every track is copper here (a pad's only link to its net may be a
    // narrow one), and the fills as stored (their holes the fill's own
    // polygons); the analysed nets too: a rail of tracks alone has no fill
    let own: Vec<&str> = nets
        .rails
        .iter()
        .map(String::as_str)
        .chain([nets.reference])
        .collect();
    let also = own.iter().map(|n| (*n).to_string()).collect();
    let (mut input, model) = pieces::read(geometry, &also)?;
    // the pins as fabrication data has them: repeated pads out, one record
    // per pad
    let order = board
        .pads
        .as_ref()
        .map(|f| f.order.clone())
        .unwrap_or_default();
    let drills = DrillShapes::of(geometry, &model.barrels);
    let pins = super::pins::import(
        &mut input,
        geometry,
        &order,
        (&drills.round, &drills.slotted),
    );
    ignore_small_holes(&mut input, min_hole);
    let holes: Holes = model
        .barrels
        .iter()
        .map(|b| (b.hole, (b.radius_m, b.plating_m)))
        .collect();
    let pad_slices = super::fillers::complete(&mut input, &holes, &own, &drills.slot_holes);
    Ok(Copper {
        model,
        input,
        pins,
        slot_holes: drills.slot_holes,
        holes,
        pad_slices,
    })
}

/// The rail model with ports at the pads of `groups` (one port per group
/// and rail, named `NAME@RAIL` with several rails).
///
/// # Errors
/// The bundle, or a net without copper.
pub fn rail_model(
    board: &Board<'_>,
    nets: &RailNets,
    groups: &[PortGroup],
    min_hole: f64,
) -> Result<RailModel, String> {
    let (geometry, stack) = (&board.geometry, &board.stack);
    let mut copper = copper_of(board, nets, min_hole)?;
    let stack_keys: Vec<String> = stack.iter().map(|c| c.key.clone()).collect();
    let layers = layers_of(&copper.input, &stack_keys, nets);
    every_net_has_copper(&layers, nets)?;
    // every drilled padstack's span slots, for the drill clamp
    let drills = super::pins::drills(&copper.input.vias, &copper.holes, &layers, &stack_keys);
    let find = PadFinder {
        model: &copper.model,
        layers: &layers,
        back: &BackParts::of(geometry),
    };
    let pad_ports = pad_ports_of(&find, nets, groups)?;
    let pours = Pours::of(&copper.input);
    hole_discs(
        &mut copper.input,
        &copper.holes,
        &layers,
        &copper.slot_holes,
    );
    let conductors: Vec<_> = layers
        .iter()
        .map(|(s, n)| conductor(&copper.input, s, n))
        .collect();
    let stitches = land_stitches(
        &copper.input.vias,
        (&layers, &conductors),
        &depths(&layers, stack),
        (
            &copper.holes,
            &pours,
            &copper.pad_slices,
            &copper.slot_holes,
        ),
    );
    // the cavity height: the dielectric between the walls only
    let gaps = gaps_of(geometry, stack, &layers)?;
    Ok(RailModel {
        layers,
        conductors,
        gaps,
        pins: copper.pins,
        drills,
        stitches,
        pad_ports,
        plating_assumed: copper.holes.values().filter(|h| h.1.is_none()).count(),
    })
}

/// The mid depth (m) of each layer's slice; 0 off the stack.
fn depths(layers: &[(String, String)], stack: &[ConductorSlice]) -> Vec<f64> {
    layers
        .iter()
        .map(|(s, _)| {
            stack
                .iter()
                .find(|c| c.key == *s)
                .map_or(0.0, |c| c.mid_depth_m)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn via(hole: u32) -> Via {
        Via {
            hole,
            net_key: "GND".into(),
            centre: [0.0, 0.0],
            slices: vec!["F.Cu".into(), "B.Cu".into()],
        }
    }

    fn pad(net: &str, key: &str, layer: usize) -> NetPad {
        (net.into(), key.into(), layer, Region::default())
    }

    #[test]
    fn a_series_part_is_pin_to_pin() {
        // pin 1 on VCC, pin 2 on VCC2
        let pads = [pad("VCC2", "R1.2", 0), pad("VCC", "R1.1", 0)];
        let p = series_port("R1", &pads).expect("two pins");
        assert_eq!(p.name, "R1@VCC>VCC2");
        assert_eq!(p.plus.iter().map(|x| x.0).collect::<Vec<_>>(), [0]);
        assert_eq!(p.minus.iter().map(|x| x.0).collect::<Vec<_>>(), [0]);
        // both pins on one net: still a port (refused later if shorted)
        let same = series_port("R2", &[pad("VCC", "R2.1", 0), pad("VCC", "R2.2", 0)]);
        assert_eq!(same.map(|p| p.name).as_deref(), Some("R2@VCC>VCC"));
        // a wide shunt: two pins on each net
        let wide = [("VCC", "1"), ("VCC", "2"), ("VCC2", "3"), ("VCC2", "4")];
        let wide = wide.map(|(net, pin)| pad(net, &format!("R4.{pin}"), 0));
        let p = series_port("R4", &wide).expect("two nets");
        assert_eq!((p.name.as_str(), p.plus.len()), ("R4@VCC>VCC2", 2));
        assert_eq!(p.minus.len(), 2);
        // three nets are no pair
        let three = [("A", "1"), ("B", "2"), ("C", "3")];
        let three = three.map(|(net, pin)| pad(net, &format!("U5.{pin}"), 0));
        assert!(series_port("U5", &three).is_none());
        // a pin off the analysed nets: left out
        assert!(series_port("R3", &[pad("VCC", "R3.1", 0)]).is_none());
    }

    #[test]
    fn a_drilled_pin_is_contacted_on_its_parts_side() {
        let back = BackParts(vec!["J1".into()]);
        let pads = vec![
            pad("GND", "J1.1", 0),
            pad("GND", "J1.1", 3),
            // two pieces of one pad on one layer: both stay
            pad("GND", "J1.2", 3),
            pad("GND", "J1.2", 3),
            // another part, whose name starts alike, on the front
            pad("GND", "J10.1", 3),
            pad("GND", "J10.1", 0),
        ];
        let kept: Vec<(String, usize)> = back
            .one_side(pads)
            .into_iter()
            .map(|p| (p.1, p.2))
            .collect();
        let want = [("J1.1", 3), ("J1.2", 3), ("J1.2", 3), ("J10.1", 0)];
        assert_eq!(kept, want.map(|(k, l)| (k.to_string(), l)));
    }

    #[test]
    fn a_slot_makes_no_barrel() {
        let layers = [
            ("F.Cu".to_string(), "GND".to_string()),
            ("B.Cu".to_string(), "GND".to_string()),
        ];
        let holes: Holes = [(1, (0.3e-3, None)), (2, (0.3e-3, None))].into();
        let pads: super::super::fillers::PadSlices = [1, 2]
            .into_iter()
            .map(|h| (h, vec!["F.Cu".to_string(), "B.Cu".to_string()]))
            .collect();
        let pours = Pours::of(&Pieces::default());
        let slots: std::collections::HashSet<u32> = [2].into();
        let out = land_stitches(
            &[via(1), via(2)],
            (&layers, &[]),
            &[0.0, 1.6e-3],
            (&holes, &pours, &pads, &slots),
        );
        assert_eq!(out.len(), 1);
    }
}
