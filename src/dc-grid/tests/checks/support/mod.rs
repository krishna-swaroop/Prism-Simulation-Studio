//! Synthetic boards for these tests. Lengths in nanometres in the
//! board model, metres in the checks.

use board_model::model::{
    Barrel, BoardModel, ConductorSlice, Contact, ContactKind, OperationShape, Plane,
};
use board_model::poly::{self, Polygon, Rect, Region};
use dc_grid::circuit::{
    self, Coupling, Draw, PadSet, PlaneElectrics, Plating, Problem, Solution, Supply,
};
use dc_grid::engine::{self, BudgetRecord, Run};
use dc_grid::material::{Conductor, Origin};
use dc_grid::mesh::{self, MeshOptions, PadAssociation, PadContact, ViaContact};
use dc_grid::solve::FaerLu;
use dc_grid::vias::Classified;
use serde_json::{Value, json};
use sim_contracts::SimSetup;

pub const MM: f64 = 1_000_000.0;
pub const SHEET_OHM_PER_SQ: f64 = 0.5e-3;
pub const THICKNESS_M: f64 = 35e-6;
pub const PIN_OHM: f64 = 1e-6;
pub const CURRENT_A: f64 = 1.0;

pub fn rect(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Rect {
    Rect {
        min_x,
        min_y,
        max_x,
        max_y,
    }
}

pub fn region_of(rects: &[Rect]) -> Region {
    let raw: Region = rects.iter().map(|r| vec![r.ring()]).collect();
    poly::union(&raw).expect("union")
}

pub fn pad(key: &str, area: Rect) -> Contact {
    Contact {
        kind: ContactKind::Pad(key.into()),
        region: vec![vec![area.ring()]],
        bounds: area,
    }
}

pub fn via_land(hole: u32, area: Rect) -> Contact {
    Contact {
        kind: ContactKind::Via(hole),
        region: vec![vec![area.ring()]],
        bounds: area,
    }
}

pub fn plane(slice: &str, copper: Region, contacts: Vec<Contact>) -> Plane {
    let bounds = poly::region_bounds(&copper).expect("copper bounds");
    let operations = copper
        .iter()
        .enumerate()
        .map(|(index, polygon): (usize, &Polygon)| OperationShape {
            index: index as u32,
            region: vec![polygon.clone()],
            bounds: poly::polygon_bounds(polygon).expect("polygon bounds"),
            hole: None,
            zone_fill: false,
        })
        .collect();
    Plane {
        slice_key: slice.into(),
        net_key: "n1".into(),
        copper,
        bounds,
        contacts,
        operations,
    }
}

pub fn conductor(key: &str, thickness_m: f64, mid_depth_m: f64) -> ConductorSlice {
    ConductorSlice {
        key: key.into(),
        thickness_m: Some(thickness_m),
        mid_depth_m,
    }
}

pub fn pad_set(id: &str, pad: &str) -> PadSet {
    PadSet {
        id: id.into(),
        pads: vec![pad.into()],
    }
}

pub fn pads(id: &str, pads: &[&str]) -> PadSet {
    PadSet {
        id: id.into(),
        pads: pads.iter().map(|p| (*p).to_owned()).collect(),
    }
}

pub fn supply(id: &str, pad: &str) -> Supply {
    Supply {
        pads: pad_set(id, pad),
        voltage_v: 1.0,
        sense: None,
        reference: None,
    }
}

pub fn draw(id: &str, pad: &str, current_a: f64) -> Draw {
    Draw {
        pads: pad_set(id, pad),
        current_a,
        reference: None,
    }
}

pub fn plating() -> Plating {
    Plating {
        default_thickness_m: 25e-6,
        override_thickness_m: None,
        resistivity_ohm_m: 1.72e-8,
    }
}

pub fn electrics(planes: usize) -> PlaneElectrics {
    PlaneElectrics {
        sheet_ohm_per_sq: vec![SHEET_OHM_PER_SQ; planes],
        resistivity_ohm_m: vec![SHEET_OHM_PER_SQ * THICKNESS_M; planes],
        thickness_m: vec![THICKNESS_M; planes],
    }
}

fn plane_conductor(slice_key: &str, thickness_m: f64, sheet: f64) -> Conductor {
    let rho = sheet * thickness_m;
    Conductor {
        slice_key: slice_key.into(),
        thickness_m,
        thickness_origin: Origin::Bundle,
        base_resistivity_ohm_m: rho,
        resistivity_origin: Origin::Bundle,
        reference_temperature_c: 25.0,
        temperature_coefficient_per_k: 0.0,
        board_temperature_c: 25.0,
        temperature_factor: 1.0,
        effective_resistivity_ohm_m: rho,
    }
}

fn build_conductors(model: &BoardModel, electrics: &PlaneElectrics) -> Vec<Conductor> {
    let mut out = Vec::new();
    for plane in &model.planes {
        let key = &plane.slice_key;
        if out.iter().any(|c: &Conductor| c.slice_key == *key) {
            continue;
        }
        let plane_id = model
            .planes
            .iter()
            .position(|p| p.slice_key == *key)
            .expect("plane");
        let sheet = electrics.sheet_ohm_per_sq[plane_id];
        let thickness = electrics.thickness_m[plane_id];
        out.push(plane_conductor(key, thickness, sheet));
    }
    out
}

/// A solved run assembled from the public dc-grid pieces.
pub struct Case {
    pub model: BoardModel,
    pub supplies: Vec<Supply>,
    pub draws: Vec<Draw>,
    pub couplings: Vec<Coupling>,
    pub plating: Plating,
    pub electrics: PlaneElectrics,
    pub budget: u64,
    pub via_contact: ViaContact,
}

pub fn solve_run(case: Case) -> Run {
    let options = MeshOptions {
        budget: case.budget,
        accuracy_level: 16,
        pads: PadAssociation::Touch,
        vias: case.via_contact,
        contact: PadContact::Ideal,
    };
    let mesh = mesh::build(&case.model, &options).expect("mesh");
    let problem = Problem {
        model: &case.model,
        mesh: &mesh,
        electrics: &case.electrics,
        plating: case.plating,
        supplies: &case.supplies,
        draws: &case.draws,
        couplings: &case.couplings,
        pin_resistance_ohm: PIN_OHM,
        drop_floating_islands: true,
        scale: None,
    };
    let solution: Solution = circuit::solve(&problem, &FaerLu).expect("solve");
    let fields = engine::fields(&mesh, &solution, &case.electrics, None);
    let conductors = build_conductors(&case.model, &case.electrics);
    let mut resolved = dc_grid::settings::resolve(None).expect("settings");
    resolved.source_pin_resistance_ohm = PIN_OHM;
    resolved.backend = "faer-sparse-lu".into();
    Run {
        resolved,
        model: case.model,
        notes: board_model::planes::PlaneNotes::default(),
        mesh,
        budget: BudgetRecord {
            target: case.budget,
            final_budget: case.budget,
            adaptive: None,
        },
        conductors,
        plating: case.plating,
        vias: Classified::default(),
        supplies: case.supplies,
        draws: case.draws,
        couplings: case.couplings,
        solution,
        fields,
        warnings: Vec::new(),
        reused_mesh: false,
        ports: Vec::new(),
        port_outputs: None,
    }
}

fn strip_model(width_mm: f64) -> BoardModel {
    let w = width_mm * MM;
    let copper = region_of(&[rect(0.0, 0.0, 10.0 * MM, w)]);
    let contacts = vec![
        pad("SRC.1", rect(0.0, 0.0, 0.5 * MM, w)),
        pad("LOAD.1", rect(9.5 * MM, 0.0, 10.0 * MM, w)),
    ];
    BoardModel {
        conductors: vec![conductor("copper.top", THICKNESS_M, 17.5e-6)],
        planes: vec![plane("copper.top", copper, contacts)],
        barrels: Vec::new(),
    }
}

/// A 10 mm x 2 mm strip with source and load pads on its last half
/// millimetre columns: 9.5 mm between pad centres.
pub fn strip_case(width_mm: f64) -> Case {
    Case {
        model: strip_model(width_mm),
        supplies: vec![supply("src", "SRC.1")],
        draws: vec![draw("load", "LOAD.1", CURRENT_A)],
        couplings: Vec::new(),
        plating: plating(),
        electrics: electrics(1),
        budget: (width_mm * 40.0).round() as u64,
        via_contact: ViaContact::Land,
    }
}

/// A 30 x 2 mm strip with 2 mm long necks 0.5 mm wide at x 9 and 0.8 mm
/// wide at x 19.
pub fn two_neck_case() -> Case {
    let mut case = neck_case(6_000);
    let copper = region_of(&[
        rect(0.0, 0.0, 9.0 * MM, 2.0 * MM),
        rect(9.0 * MM, 0.75 * MM, 11.0 * MM, 1.25 * MM),
        rect(11.0 * MM, 0.0, 19.0 * MM, 2.0 * MM),
        rect(19.0 * MM, 0.6 * MM, 21.0 * MM, 1.4 * MM),
        rect(21.0 * MM, 0.0, 30.0 * MM, 2.0 * MM),
    ]);
    let contacts = vec![
        pad("SRC.1", rect(0.0, 0.0, 0.5 * MM, 2.0 * MM)),
        pad("LOAD.1", rect(29.5 * MM, 0.0, 30.0 * MM, 2.0 * MM)),
    ];
    case.model.planes = vec![plane("copper.top", copper, contacts)];
    case
}

/// Two 10 mm x 2 mm layers joined at one centre point by `n` parallel
/// plated barrels, source on top-left, load on bottom-right.
pub fn via_case(n: u32) -> Case {
    let copper = region_of(&[rect(0.0, 0.0, 10.0 * MM, 2.0 * MM)]);
    let land = rect(4.8 * MM, 0.8 * MM, 5.2 * MM, 1.2 * MM);
    let mut barrels = Vec::new();
    let mut top_contacts = vec![pad("SRC.1", rect(0.0, 0.0, 0.5 * MM, 2.0 * MM))];
    let mut bottom_contacts = vec![pad("LOAD.1", rect(9.5 * MM, 0.0, 10.0 * MM, 2.0 * MM))];
    for k in 0..n {
        let hole = 7 + k;
        let barrel = Barrel {
            hole,
            net_key: "n1".into(),
            slices: vec!["copper.top".into(), "copper.bottom".into()],
            drilled: vec!["copper.top".into(), "copper.bottom".into()],
            radius_m: 0.15e-3,
            plating_m: Some(20e-6),
            ..Barrel::default()
        };
        barrels.push(barrel);
        top_contacts.push(via_land(hole, land));
        bottom_contacts.push(via_land(hole, land));
    }
    let model = BoardModel {
        conductors: vec![
            conductor("copper.top", THICKNESS_M, 17.5e-6),
            conductor("copper.bottom", THICKNESS_M, 1.5e-3),
        ],
        planes: vec![
            plane("copper.top", copper.clone(), top_contacts),
            plane("copper.bottom", copper, bottom_contacts),
        ],
        barrels,
    };
    Case {
        model,
        supplies: vec![supply("src", "SRC.1")],
        draws: vec![draw("load", "LOAD.1", CURRENT_A)],
        couplings: Vec::new(),
        plating: plating(),
        electrics: electrics(2),
        budget: 80,
        via_contact: ViaContact::Land,
    }
}

/// A 20 x 2 mm strip with a 2 mm long, 0.5 mm wide neck in the middle.
pub fn neck_case(budget: u64) -> Case {
    let copper = region_of(&[
        rect(0.0, 0.0, 9.0 * MM, 2.0 * MM),
        rect(9.0 * MM, 0.75 * MM, 11.0 * MM, 1.25 * MM),
        rect(11.0 * MM, 0.0, 20.0 * MM, 2.0 * MM),
    ]);
    let contacts = vec![
        pad("SRC.1", rect(0.0, 0.0, 0.5 * MM, 2.0 * MM)),
        pad("LOAD.1", rect(19.5 * MM, 0.0, 20.0 * MM, 2.0 * MM)),
    ];
    Case {
        model: BoardModel {
            conductors: vec![conductor("copper.top", THICKNESS_M, 17.5e-6)],
            planes: vec![plane("copper.top", copper, contacts)],
            barrels: Vec::new(),
        },
        supplies: vec![supply("src", "SRC.1")],
        draws: vec![draw("load", "LOAD.1", CURRENT_A)],
        couplings: Vec::new(),
        plating: plating(),
        electrics: electrics(1),
        budget,
        via_contact: ViaContact::Land,
    }
}

/// A horizontal strip of copper with the pads of `columns` (key, x in mm)
/// as 1 mm columns across it.
pub struct Strip<'a> {
    pub y_mm: f64,
    pub length_mm: f64,
    pub columns: &'a [(&'a str, f64)],
}

/// Strips 2 mm wide on one layer, meshed at 1 mm: a step between two
/// columns is half a square, `SHEET_OHM_PER_SQ / 2` per mm.
pub fn strips_case(strips: &[Strip<'_>], supplies: Vec<Supply>, draws: Vec<Draw>) -> Case {
    let copper = region_of(
        &strips
            .iter()
            .map(|s| rect(0.0, s.y_mm * MM, s.length_mm * MM, (s.y_mm + 2.0) * MM))
            .collect::<Vec<_>>(),
    );
    let contacts = strips
        .iter()
        .flat_map(|s| {
            s.columns.iter().map(|(key, x)| {
                pad(
                    key,
                    rect(x * MM, s.y_mm * MM, (x + 1.0) * MM, (s.y_mm + 2.0) * MM),
                )
            })
        })
        .collect();
    // One cell per square millimetre of the strips' joint bounding box.
    let width = strips.iter().map(|s| s.length_mm).fold(0.0, f64::max);
    let height = strips.iter().map(|s| s.y_mm + 2.0).fold(0.0, f64::max);
    Case {
        model: BoardModel {
            conductors: vec![conductor("copper.top", THICKNESS_M, 17.5e-6)],
            planes: vec![plane("copper.top", copper, contacts)],
            barrels: Vec::new(),
        },
        supplies,
        draws,
        couplings: Vec::new(),
        plating: plating(),
        electrics: electrics(1),
        budget: (width * height) as u64,
        via_contact: ViaContact::Land,
    }
}

/// A setup with the given loads (id, rail) and converters (id, input rail).
pub fn setup_of(loads: &[(&str, &str)], converters: &[(&str, &str)]) -> SimSetup {
    let mut rails: Vec<&str> = loads.iter().chain(converters).map(|l| l.1).collect();
    rails.sort_unstable();
    rails.dedup();
    let value: Value = json!({
        "schema": "prism.sim.setup",
        "version": "a0",
        "name": "dc-checks-test",
        "bundle": {"board_id": "main"},
        "rails": rails.iter().map(|r| json!({"id": r, "net": "main:n1", "voltage_v": 1.0})).collect::<Vec<_>>(),
        "terminals": [],
        "sources": [],
        "loads": loads.iter().map(|(id, rail)| json!({
            "id": id, "rail": rail, "terminal": id, "current_a": 1.0, "distribution": "uniform"
        })).collect::<Vec<_>>(),
        "converters": converters.iter().map(|(id, rail)| json!({
            "id": id, "component": id, "input_rail": rail, "input_terminal": id,
            "output_source": id, "efficiency": 0.9
        })).collect::<Vec<_>>(),
        "probes": [],
        "analyses": []
    });
    serde_json::from_value(value).expect("setup")
}

pub fn setup(load_id: &str, rail_id: &str) -> SimSetup {
    setup_of(&[(load_id, rail_id)], &[])
}
