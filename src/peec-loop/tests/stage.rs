//! A power stage on synthetic copper: closed forms for the loop over a
//! plane, and terminations against solving the board they describe.

#![allow(clippy::unwrap_used, clippy::panic, reason = "tests")]

use board_model::model::{Barrel, BoardModel, ConductorSlice, Contact, ContactKind, Plane};
use board_model::poly::{self, Rect};
use dc_grid::circuit::Plating;
use peec_loop::MU0;
use peec_loop::multiport::Skin;
use peec_loop::region::{self, Copper, Region, Site, Window};
use peec_loop::stage::{Device, Devices, Stage};
use peec_loop::trace;
use sim_numerics::Complex64;
use std::collections::BTreeMap;

const MM: f64 = 1e6; // nm
const T: f64 = 35e-6;
const SIGMA: f64 = 5.8e7;
const SHORT: Option<Complex64> = Some(Complex64::new(0.0, 0.0));

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Rect {
    Rect {
        min_x: x0 * MM,
        min_y: y0 * MM,
        max_x: x1 * MM,
        max_y: y1 * MM,
    }
}

type Pads<'a> = &'a [(&'a str, Rect)];

fn plane(slice: &str, net: &str, copper: &[Rect], pads: Pads<'_>) -> Plane {
    let raw = copper.iter().map(|r| vec![r.ring()]).collect();
    let copper = poly::union(&raw).unwrap();
    let contact = |(key, area): &(&str, Rect)| Contact {
        kind: ContactKind::Pad((*key).into()),
        region: vec![vec![area.ring()]],
        bounds: *area,
    };
    Plane {
        slice_key: slice.into(),
        net_key: net.into(),
        bounds: poly::region_bounds(&copper).unwrap(),
        copper,
        contacts: pads.iter().map(contact).collect(),
        operations: Vec::new(),
    }
}

fn via(hole: u32, at: [f64; 2]) -> Barrel {
    let r = 0.1;
    let area = rect(at[0] - r, at[1] - r, at[0] + r, at[1] + r);
    Barrel {
        hole,
        net_key: "GND".into(),
        slices: vec!["top".into(), "in1".into()],
        radius_m: r * 1e-3,
        wall: Some(Contact {
            kind: ContactKind::Via(hole),
            region: vec![vec![area.ring()]],
            bounds: area,
        }),
        ..Barrel::default()
    }
}

/// Two layers whose facing copper surfaces are `gap` (m) apart.
fn board(gap: f64, planes: Vec<Plane>, barrels: Vec<Barrel>) -> BoardModel {
    let slice = |key: &str, depth: f64| ConductorSlice {
        key: key.into(),
        thickness_m: Some(T),
        mid_depth_m: depth,
    };
    BoardModel {
        conductors: vec![slice("top", T / 2.0), slice("in1", 1.5 * T + gap)],
        planes,
        barrels,
    }
}

fn mesh(model: &BoardModel, sites: &[Site], budget: usize) -> Region {
    let sheet: BTreeMap<String, f64> = ["top", "in1"]
        .map(|k| (k.to_owned(), 1.0 / (SIGMA * T)))
        .into();
    let copper = Copper {
        model,
        sheet: &sheet,
        plating: Plating {
            default_thickness_m: 25e-6,
            override_thickness_m: None,
            resistivity_ohm_m: 1.0 / SIGMA,
        },
    };
    let area = model.planes.iter().map(|p| p.bounds);
    let area = area.reduce(|a, b| a.union(&b)).unwrap().grown(MM);
    let contacts = model.planes.iter().flat_map(|p| &p.contacts);
    let pads: Vec<Rect> = contacts.map(|c| c.bounds).collect();
    let core = pads.iter().copied().reduce(|a, b| a.union(&b)).unwrap();
    let window = Window {
        nets: vec!["VIN", "GND"],
        area,
        core: vec![core.grown(0.5 * MM)],
        pad_slices: vec!["top"],
        sites,
        budget,
    };
    region::build(&copper, &window).unwrap()
}

fn device(part: &str) -> Device {
    Device {
        part: part.into(),
        upper: vec![format!("{part}.1")],
        lower: vec![format!("{part}.2")],
    }
}

fn devices(capacitors: &[&str]) -> Devices {
    Devices {
        high: vec![device("U1")],
        low: Vec::new(),
        capacitors: capacitors.iter().map(|c| device(c)).collect(),
        ideal: false,
    }
}

/// A 2 mm strip `len` mm long over a wide plane, driven at one end between
/// strip and plane and shorted at the other.
fn strip_over_plane(gap: f64, len: f64, f_hz: f64) -> Stage {
    let ends = [rect(0.0, 0.0, 0.2, 2.0), rect(len - 0.2, 0.0, len, 2.0)];
    let top = plane(
        "top",
        "VIN",
        &[rect(0.0, 0.0, len, 2.0)],
        &[("U1.1", ends[0]), ("C1.1", ends[1])],
    );
    let ground = plane(
        "in1",
        "GND",
        &[rect(-3.0, -3.0, len + 3.0, 5.0)],
        &[("U1.2", ends[0]), ("C1.2", ends[1])],
    );
    let model = board(gap, vec![top, ground], Vec::new());
    let region = mesh(&model, &[], 2500);
    Stage::solve(region, devices(&["C1"]), 0, &[f_hz]).unwrap()
}

#[test]
fn a_strip_over_a_plane_has_the_microstrip_inductance() {
    // per length from two lengths, so the ends cancel
    let gap = 0.2e-3;
    let l = |len| {
        let stage = strip_over_plane(gap, len, 1e8);
        stage.answer(0, &[SHORT], &[]).unwrap().inductance_h
    };
    let per = (l(10.0) - l(6.0)) / 4e-3;
    // Hammerstad's wide-strip impedance in air over c: L = mu0 / (u + 1.393
    // + 0.667 ln(u + 1.444)), u = w / h (0.5 % for u >= 1, thin strip)
    // the current sits half a skin depth inside each face
    let depth = (1.0 / (std::f64::consts::PI * 1e8 * MU0 * SIGMA)).sqrt();
    let u = 2e-3 / (gap + depth);
    let closed = MU0 / (u + 1.393 + 0.667 * (u + 1.444).ln());
    assert!((per / closed - 1.0).abs() < 0.06, "{per:e} vs {closed:e}");
}

#[test]
fn a_sheets_impedance_is_exact_for_facing_plates() {
    let rs = 1.0 / (SIGMA * T);
    let skin = Skin::sheet(T, rs);
    // inductance per square of one plate beyond its facing surface
    let extra = |f: f64| {
        let w = std::f64::consts::TAU * f;
        (skin.factor(w) * rs).im / w / MU0
    };
    assert!((extra(1e3) / (T / 3.0) - 1.0).abs() < 1e-3);
    let depth = (1.0 / (std::f64::consts::PI * 1e10 * MU0 * SIGMA)).sqrt();
    assert!((extra(1e10) / (depth / 2.0) - 1.0).abs() < 1e-3);
    let ratio = skin.factor(std::f64::consts::TAU * 1e10).re;
    assert!((ratio / (T / depth) - 1.0).abs() < 1e-3);
    assert!((skin.factor(1.0) - Complex64::new(1.0, 0.0)).norm() < 1e-6);
}

/// Switch part with VIN and GND pads on top, two capacitors either side of
/// it at `reach` mm, returns through vias to the plane.
fn two_capacitors(reach: [f64; 2]) -> BoardModel {
    let cap = |x: f64| {
        (
            rect(x - 0.3, 1.0, x + 0.3, 1.6),
            rect(x - 0.3, -1.6, x + 0.3, -1.0),
        )
    };
    let (a, b) = (cap(-reach[0]), cap(reach[1]));
    let ic = (rect(-0.2, 0.3, 0.2, 0.7), rect(-0.2, -0.7, 0.2, -0.3));
    let hot = rect(-reach[0] - 0.5, 0.2, reach[1] + 0.5, 1.8);
    let lands = |x: f64| rect(x - 0.4, -2.4, x + 0.4, -0.9);
    let top_ground = [
        lands(-reach[0]),
        lands(reach[1]),
        rect(-0.4, -1.5, 0.4, -0.2),
    ];
    let planes = vec![
        plane(
            "top",
            "VIN",
            &[hot],
            &[("U1.1", ic.0), ("C1.1", a.0), ("C2.1", b.0)],
        ),
        plane(
            "top",
            "GND",
            &top_ground,
            &[("U1.2", ic.1), ("C1.2", a.1), ("C2.2", b.1)],
        ),
        plane("in1", "GND", &[rect(-8.0, -4.0, 8.0, 4.0)], &[]),
    ];
    let vias = vec![
        via(1, [-reach[0], -2.1]),
        via(2, [reach[1], -2.1]),
        via(3, [0.0, -1.2]),
    ];
    board(0.1e-3, planes, vias)
}

fn solve(model: &BoardModel, capacitors: &[&str], sites: &[Site]) -> Stage {
    let region = mesh(model, sites, 3000);
    Stage::solve(region, devices(capacitors), sites.len(), &[0.0, 1e7]).unwrap()
}

#[test]
fn equal_capacitors_share_equally_and_the_nearer_one_carries_more() {
    let even = solve(&two_capacitors([2.0, 2.0]), &["C1", "C2"], &[]);
    let a = even.answer(1, &[SHORT, SHORT], &[]).unwrap();
    assert!((a.capacitors[0] - 0.5).norm() < 0.02, "{:?}", a.capacitors);
    let sum: Complex64 = a.capacitors.iter().sum();
    assert!((sum - 1.0).norm() < 1e-9);
    let uneven = solve(&two_capacitors([1.2, 4.0]), &["C1", "C2"], &[]);
    let b = uneven.answer(1, &[SHORT, SHORT], &[]).unwrap();
    assert!(b.capacitors[0].re > 0.55, "{:?}", b.capacitors);
    assert!(uneven.answer(1, &[None, None], &[]).is_none());
}

/// A switch part with a VIN pad on either side of its GND pad. The capacitor
/// stands on the right, `reach` mm away, over the plane.
fn two_input_pads(reach: f64) -> BoardModel {
    let hot = |x: f64| rect(x - 0.15, -0.35, x + 0.15, 0.35);
    let copper = [
        rect(-0.8, -0.5, -0.3, 1.0),
        rect(-0.8, 0.6, reach + 0.4, 1.0),
        rect(0.3, -0.5, reach + 0.4, 1.0),
    ];
    let vin = [
        ("U1.1", hot(-0.5)),
        ("U1.3", hot(0.5)),
        ("C1.1", rect(reach - 0.3, 0.2, reach + 0.3, 0.8)),
    ];
    let gnd = [
        ("U1.2", hot(0.0)),
        ("C1.2", rect(reach - 0.3, -1.6, reach + 0.3, -1.0)),
    ];
    let ground = [
        rect(-0.2, -1.7, 0.2, 0.4),
        rect(-0.2, -1.7, reach + 0.4, -0.9),
    ];
    let planes = vec![
        plane("top", "VIN", &copper, &vin),
        plane("top", "GND", &ground, &gnd),
        plane("in1", "GND", &[rect(-4.0, -4.0, 6.0, 4.0)], &[]),
    ];
    let vias = vec![via(1, [0.0, -1.3]), via(2, [reach, -1.3])];
    board(0.1e-3, planes, vias)
}

#[test]
fn every_pad_of_a_switch_carries_what_its_copper_lets_it() {
    let model = two_input_pads(1.5);
    let solve = |high: Vec<Device>| {
        let devices = Devices {
            high,
            ..devices(&["C1"])
        };
        let stage = Stage::solve(mesh(&model, &[], 3000), devices, 0, &[1e8]).unwrap();
        let answer = stage.answer(0, &[SHORT], &[]).unwrap();
        (stage, answer)
    };
    let of = |pads: &[&str]| Device {
        upper: pads.iter().map(|p| (*p).to_owned()).collect(),
        ..device("U1")
    };
    let (stage, both) = solve(vec![of(&["U1.1", "U1.3"])]);
    let ports = stage.high_ports()[0].clone();
    assert_eq!(ports.len(), 2);
    let i: Vec<f64> = both.ports.i[ports].iter().map(|i| i.re).collect();
    assert!((i[0] + i[1] - 1.0).abs() < 1e-9);
    // the pad towards the capacitor is the shorter way
    assert!(i[1] > 0.6 && i[0] > 0.0, "{i:?}");
    // one part with two pads is two parts switching together
    let (_, apart) = solve(vec![of(&["U1.1"]), of(&["U1.3"])]);
    assert!((both.z / apart.z - 1.0).norm() < 1e-9);
    // a second way for the current only helps
    let (_, near) = solve(vec![of(&["U1.3"])]);
    let (_, far) = solve(vec![of(&["U1.1"])]);
    assert!(both.inductance_h < near.inductance_h);
    assert!(near.inductance_h < far.inductance_h);
}

#[test]
fn an_unfitted_capacitor_answers_as_the_board_without_it() {
    let model = two_capacitors([1.2, 4.0]);
    let both = solve(&model, &["C1", "C2"], &[]);
    let one = solve(&model, &["C2"], &[]);
    for k in 0..2 {
        let open = both.answer(k, &[None, SHORT], &[]).unwrap();
        let without = one.answer(k, &[SHORT], &[]).unwrap();
        let change = (open.z / without.z - 1.0).norm();
        // the edges its strip would stand on stay one node each
        assert!(change < 1e-3, "frequency {k}: {change:e}");
    }
    // a part's own impedance adds to its branch
    let z = Complex64::new(0.0, 1.0);
    let short = one.answer(1, &[SHORT], &[]).unwrap();
    let with = one.answer(1, &[Some(z)], &[]).unwrap();
    assert!((with.z - short.z - z).norm() < 1e-9);
}

#[test]
fn a_site_closed_is_the_board_with_that_via() {
    let model = two_capacitors([2.0, 2.0]);
    let at = [1.75, -2.1];
    let site = Site {
        at: at.map(|v| v * MM),
        net: "GND".into(),
        slices: ["top".into(), "in1".into()],
        radius_m: 0.1e-3,
        plating_m: None,
    };
    let asked = solve(&model, &["C1", "C2"], &[site]);
    assert!(asked.has_site(0));
    let caps = [SHORT, SHORT];
    let before = asked.answer(1, &caps, &[]).unwrap().inductance_h;
    let after = asked.answer(1, &caps, &[0]).unwrap().inductance_h;
    let mut built = model.clone();
    built.barrels.push(via(9, at));
    let real = solve(&built, &["C1", "C2"], &[]);
    let real = real.answer(1, &caps, &[]).unwrap().inductance_h;
    assert!(after < before);
    assert!((after / real - 1.0).abs() < 0.01, "{after:e} vs {real:e}");
}

#[test]
fn currents_balance_and_the_path_runs_round_the_loop() {
    let stage = solve(&two_capacitors([1.2, 4.0]), &["C1", "C2"], &[]);
    let answer = stage.answer(1, &[SHORT, SHORT], &[]).unwrap();
    let currents = stage.branch_currents(1, &answer);
    let mut net = vec![Complex64::new(0.0, 0.0); stage.net.nodes];
    for (b, i) in stage.net.branches.iter().zip(&currents) {
        net[b.nodes[0]] -= i;
        net[b.nodes[1]] += i;
    }
    for (p, i) in stage.net.ports.iter().zip(&answer.ports.i) {
        net[p[0]] += i;
        net[p[1]] -= i;
    }
    assert!(net.iter().all(|v| v.norm() < 1e-9));
    let path = trace::path(&stage, &answer, &currents);
    let slices: Vec<&str> = path.iter().map(|p| p.slice_key.as_str()).collect();
    assert!(slices.contains(&"in1") && slices.first() == Some(&"top"));
    // through the nearer capacitor, on the left
    assert!(path.iter().any(|p| p.at[0] < -0.8e-3));
    assert!(path.iter().all(|p| p.at[0] < 2e-3));
    let density = trace::density(&stage, &currents);
    let peak = density.iter().map(|j| j[0].norm()).fold(0.0, f64::max);
    // one ampere over roughly a millimetre of 35 um copper
    assert!(peak > 5e6 && peak < 1e9, "{peak:e}");
}

#[test]
fn high_frequency_resistance_is_that_of_a_skin_depth() {
    let (gap, f) = (0.1e-3, 1e9);
    let r = |len| {
        let stage = strip_over_plane(gap, len, f);
        stage.answer(0, &[SHORT], &[]).unwrap().z.re
    };
    let per = (r(10.0) - r(6.0)) / 4e-3;
    let depth = (1.0 / (std::f64::consts::PI * f * MU0 * SIGMA)).sqrt();
    // strip and plane, each over the strip's width; the plane spreads the
    // current a little, the strip's edges crowd it
    let closed = 2.0 / (SIGMA * depth * 2e-3);
    assert!((per / closed - 1.0).abs() < 0.12, "{per:e} vs {closed:e}");
}
