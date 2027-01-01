//! Copper of which the direct current resistance is known. The limits were set
//! before the circuit was first held against it.

use super::{COPPER_SIGMA, Circuit, NM, PLATING_M, assembled};
use board_model::model::{
    Barrel, BoardModel, ConductorSlice, Contact, ContactKind, OperationShape, Plane,
};
use board_model::poly::{self, Rect, Region};
use std::f64::consts::{PI, TAU};

const MM: f64 = 1e-3 * NM;
const FOIL: f64 = 35e-6;
const DRILL: f64 = 0.125e-3;
const DEPTH: f64 = 0.2e-3;

fn strip(x: [f64; 2], w: f64) -> Rect {
    Rect {
        min_x: x[0] * MM,
        max_x: x[1] * MM,
        min_y: -0.5 * w * MM,
        max_y: 0.5 * w * MM,
    }
}

fn circle(x: f64, r: f64) -> Region {
    let at = |k: u32| {
        let (s, c) = (TAU * f64::from(k) / 180.0).sin_cos();
        [(x + r * c) * MM, r * s * MM]
    };
    vec![vec![(0..180).map(at).collect()]]
}

fn plane(slice: &str, net: &str, copper: Region, pads: &[(&str, Rect)]) -> Plane {
    let pad = |&(key, area): &(&str, Rect)| Contact {
        kind: ContactKind::Pad(key.into()),
        region: vec![vec![area.ring()]],
        bounds: area,
    };
    let bounds = poly::region_bounds(&copper).expect("copper");
    Plane {
        slice_key: slice.into(),
        net_key: net.into(),
        bounds,
        contacts: pads.iter().map(pad).collect(),
        operations: vec![OperationShape {
            index: 0,
            region: copper.clone(),
            bounds,
            hole: None,
            zone_fill: false,
        }],
        copper,
    }
}

fn foil(key: &str, depth: f64) -> ConductorSlice {
    ConductorSlice {
        key: key.into(),
        thickness_m: Some(FOIL),
        mid_depth_m: depth,
    }
}

/// Resistance from one part's rail side to the other's.
fn between(model: &BoardModel) -> f64 {
    let parts = ["A", "B"].map(String::from);
    let (c, _) = assembled(model, ("rail", "gnd"), &parts)
        .expect("a mesh")
        .expect("pads");
    resistance(&c, c.parts[0][0], c.parts[1][0])
}

/// Of the links at direct current, by conjugate gradients.
fn resistance(c: &Circuit, from: usize, to: usize) -> f64 {
    let root = c.pieces();
    assert_eq!(root[from], root[to], "two pieces");
    let links: Vec<(usize, usize, f64)> = c
        .links
        .iter()
        .filter(|l| root[l.a] == root[from] && l.a != l.b)
        .map(|l| (l.a, l.b, 1.0 / l.r))
        .collect();
    let times = |x: &[f64]| {
        let mut y = vec![0.0; x.len()];
        for &(a, b, g) in &links {
            let i = g * (x[a] - x[b]);
            y[a] += i;
            y[b] -= i;
        }
        // held at the far end
        y[to] = x[to];
        y
    };
    let mut own = vec![0.0; c.nodes];
    for &(a, b, g) in &links {
        own[a] += g;
        own[b] += g;
    }
    own.iter_mut().filter(|d| **d == 0.0).for_each(|d| *d = 1.0);
    own[to] = 1.0;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let (mut x, mut r) = (vec![0.0; c.nodes], vec![0.0; c.nodes]);
    r[from] = 1.0;
    let scaled = |r: &[f64]| r.iter().zip(&own).map(|(r, d)| r / d).collect::<Vec<f64>>();
    let mut z = scaled(&r);
    let (mut p, mut rz) = (z.clone(), dot(&r, &z));
    for _ in 0..50_000 {
        // the held node stays out
        p[to] = 0.0;
        let mut q = times(&p);
        q[to] = 0.0;
        let a = rz / dot(&p, &q);
        x.iter_mut().zip(&p).for_each(|(x, p)| *x += a * p);
        r.iter_mut().zip(&q).for_each(|(r, q)| *r -= a * q);
        z = scaled(&r);
        z[to] = 0.0;
        let next = dot(&r, &z);
        if next < 1e-22 * own[from].recip() {
            break;
        }
        p.iter_mut()
            .zip(&z)
            .for_each(|(p, z)| *p = z + next / rz * *p);
        rz = next;
    }
    x[from]
}

/// Two parts at the ends of a strip `l` long and `w` wide (mm).
fn track(l: f64, w: f64) -> BoardModel {
    let on = |x: [f64; 2]| vec![vec![strip(x, w).ring()]];
    let (a, b) = (strip([0.0, 0.3], w), strip([l - 0.3, l], w));
    BoardModel {
        conductors: vec![foil("top", 0.5 * FOIL)],
        planes: vec![
            plane("top", "rail", on([0.0, l]), &[("A.1", a), ("B.1", b)]),
            plane(
                "top",
                "gnd",
                on([-1.2, -0.2]),
                &[("A.2", strip([-0.5, -0.2], w))],
            ),
            plane(
                "top",
                "gnd",
                on([l + 0.2, l + 1.2]),
                &[("B.2", strip([l + 0.2, l + 0.5], w))],
            ),
        ],
        barrels: Vec::new(),
    }
}

#[test]
fn a_strip_between_two_parts_has_its_own_resistance() {
    let sheet = 1.0 / (COPPER_SIGMA * FOIL);
    for (l, w) in [(3.0, 1.0), (3.0, 0.5), (1.5, 0.5)] {
        let (r, exact) = (between(&track(l, w)), sheet * l / w);
        assert!(
            (r / exact - 1.0).abs() < 0.01,
            "{l} by {w} mm: {:.4} for {:.4} mOhm",
            1e3 * r,
            1e3 * exact
        );
    }
}

/// From a part `l` along a strip `w` wide to a barrel in its middle, and as far
/// back on the layer below. Beyond the barrel each strip goes on and ends.
fn through_a_barrel(l: f64, w: f64) -> BoardModel {
    let r = DRILL * 1e3;
    let hole = circle(l, r);
    let on = |x: [f64; 2]| vec![vec![strip(x, w).ring()]];
    let drilled = |x: [f64; 2]| poly::difference(&on(x), &hole).expect("a hole");
    let wall = poly::difference(&circle(l, r + 1e-3), &hole).expect("a wall");
    let wall = Contact {
        kind: ContactKind::Via(7),
        bounds: poly::region_bounds(&wall).expect("a wall"),
        region: wall,
    };
    let end = 2.0 * l;
    BoardModel {
        conductors: vec![foil("top", 0.5 * FOIL), foil("low", 0.5 * FOIL + DEPTH)],
        planes: vec![
            plane(
                "top",
                "rail",
                drilled([0.0, l + 2.0]),
                &[("A.1", strip([0.0, 0.3], w))],
            ),
            plane(
                "top",
                "gnd",
                on([-1.2, -0.2]),
                &[("A.2", strip([-0.5, -0.2], w))],
            ),
            plane(
                "low",
                "rail",
                drilled([l - 2.0, end]),
                &[("B.1", strip([end - 0.3, end], w))],
            ),
            plane(
                "low",
                "gnd",
                on([end + 0.2, end + 1.2]),
                &[("B.2", strip([end + 0.2, end + 0.5], w))],
            ),
        ],
        barrels: vec![Barrel {
            hole: 7,
            net_key: "rail".into(),
            slices: vec!["top".into(), "low".into()],
            drilled: vec!["top".into(), "low".into()],
            radius_m: DRILL,
            plating_m: Some(PLATING_M),
            wall: Some(wall),
            ..Barrel::default()
        }],
    }
}

/// A well in a strip, by its images in the strip's two sides: for a barrel small
/// beside the strip.
#[test]
fn a_barrel_in_a_strip_has_the_way_round_it() {
    let sheet = 1.0 / (COPPER_SIGMA * FOIL);
    let wall = DEPTH / (COPPER_SIGMA * TAU * (DRILL + 0.5 * PLATING_M) * PLATING_M);
    for (l, w) in [(3.0, 1.0), (5.0, 1.0), (8.0, 2.0)] {
        let to_barrel = l / w - (TAU * DRILL * 1e3 / w).ln() / (2.0 * PI);
        let exact = 2.0 * sheet * to_barrel + wall;
        let r = between(&through_a_barrel(l, w));
        assert!(
            (r / exact - 1.0).abs() < 0.02,
            "{l} by {w} mm: {:.4} for {:.4} mOhm",
            1e3 * r,
            1e3 * exact
        );
    }
}
