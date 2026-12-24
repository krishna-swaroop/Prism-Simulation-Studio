//! The PEEC network extracted from a
//! `dc-grid` mesh has, at `f = 0`, the DC engine's resistance between two
//! pads to 1e-6, on a strip, an L-corner and a diagonal neck (cut cells),
//! and on a refined strip (hanging faces).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests"
)]

use board_model::model::{BoardModel, ConductorSlice, Contact, ContactKind, OperationShape, Plane};
use board_model::poly::{self, Rect, Region};
use dc_grid::circuit::{self, Draw, PadSet, PlaneElectrics, Plating, Problem, Supply};
use dc_grid::mesh::{self, Mesh, MeshOptions};
use dc_grid::solve::FaerLu;
use peec_loop::dcmesh::extract;
use peec_loop::multiport::{Multiport, Termination};
use peec_loop::network::Network;
use sim_numerics::Complex64;

const MM: f64 = 1e6; // nm
const SHEET: f64 = 0.5e-3; // Ω/sq
const PIN: f64 = 1e-6;

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Rect {
    Rect {
        min_x: x0 * MM,
        min_y: y0 * MM,
        max_x: x1 * MM,
        max_y: y1 * MM,
    }
}

fn pad(key: &str, area: Rect) -> Contact {
    Contact {
        kind: ContactKind::Pad(key.into()),
        region: vec![vec![area.ring()]],
        bounds: area,
    }
}

fn board(copper: Region, pads: [Rect; 2]) -> BoardModel {
    let bounds = poly::region_bounds(&copper).expect("copper");
    let operations = copper
        .iter()
        .enumerate()
        .map(|(k, p)| OperationShape {
            index: k as u32,
            region: vec![p.clone()],
            bounds: poly::polygon_bounds(p).expect("bounds"),
            hole: None,
            zone_fill: false,
        })
        .collect();
    BoardModel {
        conductors: vec![ConductorSlice {
            key: "copper.top".into(),
            thickness_m: Some(35e-6),
            mid_depth_m: 17.5e-6,
        }],
        planes: vec![Plane {
            slice_key: "copper.top".into(),
            net_key: "n1".into(),
            copper,
            bounds,
            contacts: vec![pad("A.1", pads[0]), pad("B.1", pads[1])],
            operations,
        }],
        barrels: Vec::new(),
    }
}

fn union(parts: Vec<Vec<[f64; 2]>>) -> Region {
    let raw: Region = parts
        .into_iter()
        .map(|ring| vec![ring.into_iter().map(|p| [p[0] * MM, p[1] * MM]).collect()])
        .collect();
    poly::union(&raw).expect("union")
}

fn options(budget: u64) -> MeshOptions {
    MeshOptions {
        budget,
        accuracy_level: 8,
        pads: dc_grid::mesh::PadAssociation::Touch,
        vias: dc_grid::mesh::ViaContact::Land,
        contact: dc_grid::mesh::PadContact::Ideal,
    }
}

fn plating() -> Plating {
    Plating {
        default_thickness_m: 25e-6,
        override_thickness_m: None,
        resistivity_ohm_m: 1.72e-8,
    }
}

/// The DC engine's resistance between the pads: 1 A from A to B.
fn dc_resistance(model: &BoardModel, mesh: &Mesh) -> f64 {
    let n = model.planes.len();
    let electrics = PlaneElectrics {
        sheet_ohm_per_sq: vec![SHEET; n],
        resistivity_ohm_m: vec![SHEET * 35e-6; n],
        thickness_m: vec![35e-6; n],
    };
    let set = |id: &str, p: &str| PadSet {
        id: id.into(),
        pads: vec![p.into()],
    };
    let supplies = [Supply {
        pads: set("a", "A.1"),
        voltage_v: 1.0,
        sense: None,
        reference: None,
    }];
    let draws = [Draw {
        pads: set("b", "B.1"),
        current_a: 1.0,
        reference: None,
    }];
    let problem = Problem {
        model,
        mesh,
        electrics: &electrics,
        plating: plating(),
        supplies: &supplies,
        draws: &draws,
        couplings: &[],
        pin_resistance_ohm: PIN,
        drop_floating_islands: true,
        scale: None,
    };
    let s = circuit::solve(&problem, &FaerLu).expect("dc solve");
    let v = |p: &str| s.voltages[mesh.pads[p].expect("pad unknown") as usize];
    v("A.1") - v("B.1")
}

/// The extracted network, seen from the two pads.
fn extracted(model: &BoardModel, mesh: &Mesh) -> Network {
    let slices = model.conductors.iter();
    let depths = slices.map(|c| (c.key.clone(), c.mid_depth_m)).collect();
    let tagged = extract(model, mesh, &[SHEET], &plating(), &depths).expect("extract");
    let mut net = tagged.net;
    let pad = |p: &str| mesh.pads[p].expect("pad unknown") as usize;
    net.ports.push([pad("A.1"), pad("B.1")]);
    net
}

fn impedance(net: &Network, f: f64) -> Complex64 {
    let solved = Multiport::prepare(net, &[]).expect("prepare").solve(f);
    let on = [Termination::Source(Complex64::new(1.0, 0.0))];
    1.0 / solved.expect("solve").terminate(&on).expect("closed").i[0]
}

fn check(name: &str, model: &BoardModel, mesh: &Mesh) {
    let dc = dc_resistance(model, mesh);
    let net = extracted(model, mesh);
    let (peec, branches) = (impedance(&net, 0.0).re, net.branches.len());
    assert!(
        (peec / dc - 1.0).abs() < 1e-6,
        "{name}: PEEC {peec:e} vs DC {dc:e} over {branches} branches"
    );
}

#[test]
fn a_strip_has_the_dc_resistance() {
    let model = board(
        union(vec![
            rect(0.0, 0.0, 10.0, 2.0)
                .ring()
                .iter()
                .map(|p| [p[0] / MM, p[1] / MM])
                .collect(),
        ]),
        [rect(0.0, 0.0, 1.0, 2.0), rect(9.0, 0.0, 10.0, 2.0)],
    );
    check(
        "strip",
        &model,
        &mesh::build(&model, &options(400)).expect("mesh"),
    );
}

#[test]
fn an_l_corner_has_the_dc_resistance() {
    let model = board(
        union(vec![vec![
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [8.0, 10.0],
            [8.0, 2.0],
            [0.0, 2.0],
        ]]),
        [rect(0.0, 0.0, 1.0, 2.0), rect(8.0, 9.0, 10.0, 10.0)],
    );
    check(
        "L-corner",
        &model,
        &mesh::build(&model, &options(400)).expect("mesh"),
    );
}

#[test]
fn a_diagonal_neck_has_the_dc_resistance() {
    // two squares joined by a 45° neck: cut cells along the diagonal
    let model = board(
        union(vec![
            vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
            vec![[3.0, 2.0], [10.0, 9.0], [9.0, 10.0], [2.0, 3.0]],
            vec![[8.0, 8.0], [12.0, 8.0], [12.0, 12.0], [8.0, 12.0]],
        ]),
        [rect(0.0, 0.0, 1.0, 1.0), rect(11.0, 11.0, 12.0, 12.0)],
    );
    let mesh = mesh::build(&model, &options(600)).expect("mesh");
    assert!(
        mesh.fragments.iter().any(|f| f.outline.is_some()),
        "expected cut cells"
    );
    check("diagonal neck", &model, &mesh);
}

#[test]
fn a_refined_strip_with_hanging_faces_has_the_dc_resistance() {
    let model = board(
        union(vec![
            rect(0.0, 0.0, 10.0, 2.0)
                .ring()
                .iter()
                .map(|p| [p[0] / MM, p[1] / MM])
                .collect(),
        ]),
        [rect(0.0, 0.0, 1.0, 2.0), rect(9.0, 0.0, 10.0, 2.0)],
    );
    let mut refinement = dc_grid::refine::Refinement::default();
    refinement.split(0, 0, [4, 0]);
    refinement.split(0, 0, [5, 1]);
    refinement.balance(1);
    let mesh = mesh::build_refined(&model, &options(20), refinement).expect("mesh");
    assert!(!mesh.hanging.is_empty(), "expected hanging faces");
    check("refined strip", &model, &mesh);
}

#[test]
fn the_extracted_strip_has_inductance() {
    // the bars carry the strip's partial inductance
    let model = board(
        union(vec![
            rect(0.0, 0.0, 10.0, 2.0)
                .ring()
                .iter()
                .map(|p| [p[0] / MM, p[1] / MM])
                .collect(),
        ]),
        [rect(0.0, 0.0, 1.0, 2.0), rect(9.0, 0.0, 10.0, 2.0)],
    );
    let mesh = mesh::build(&model, &options(400)).expect("mesh");
    let w = std::f64::consts::TAU * 1e6;
    let l = impedance(&extracted(&model, &mesh), 1e6).im / w;
    // a 2 mm wide, 8 mm long sheet between the pads: a few nH
    assert!(l > 1e-9 && l < 1e-8, "{l:e}");
}
