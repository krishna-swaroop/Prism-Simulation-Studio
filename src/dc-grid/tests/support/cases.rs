//! Synthetic boards with known answers: each comes with its circuit
//! and, where one exists, the exact drop. Lengths in nanometres, as the
//! board model holds them; sheet resistance 0.5 mOhm/sq, 1 A.

use board_model::model::{
    Barrel, BoardModel, ConductorSlice, Contact, ContactKind, OperationShape, Plane,
};
use board_model::poly::{self, PolyError, Pt, Rect, Region};
use dc_grid::circuit::{Draw, PadSet, PlaneElectrics, Plating, Supply};
use std::f64::consts::{PI, TAU};

/// Sheet resistance of every case plane, ohms per square.
pub const SHEET_OHM_PER_SQ: f64 = 0.5e-3;
/// Plane thickness, metres.
pub const THICKNESS_M: f64 = 35e-6;
/// Barrel plating resistivity and thickness of the via case.
pub const PLATING_OHM_M: f64 = 1.72e-8;
pub const PLATING_M: f64 = 20e-6;
/// Every case draws this current, A.
pub const CURRENT_A: f64 = 1.0;
/// Source pin resistance every case is solved with; the exact drops include it.
pub const PIN_OHM: f64 = 1e-6;
const MM: f64 = 1e6;

/// One case.
pub struct Case {
    pub name: &'static str,
    pub model: BoardModel,
    pub supplies: Vec<Supply>,
    pub draws: Vec<Draw>,
    pub electrics: PlaneElectrics,
    pub plating: Plating,
    /// Exact source-to-load drop, V, when the case has a closed form.
    pub exact_drop_v: Option<f64>,
}

fn circle(cx: f64, cy: f64, r: f64) -> Vec<Pt> {
    (0..720)
        .map(|k| {
            let a = TAU * f64::from(k) / 720.0;
            [cx + r * a.cos(), cy + r * a.sin()]
        })
        .collect()
}

fn ring(r_in: f64, r_out: f64) -> Result<Region, PolyError> {
    poly::difference(
        &vec![vec![circle(0.0, 0.0, r_out)]],
        &vec![vec![circle(0.0, 0.0, r_in)]],
    )
}

fn contact(kind: ContactKind, region: Region) -> Option<Contact> {
    poly::region_bounds(&region).map(|bounds| Contact {
        kind,
        region,
        bounds,
    })
}

fn pad(key: &str, region: Region) -> Option<Contact> {
    contact(ContactKind::Pad(key.into()), region)
}

fn plane(slice: &str, copper: Region, contacts: Vec<Contact>) -> Option<Plane> {
    let bounds = poly::region_bounds(&copper)?;
    let operations = vec![OperationShape {
        index: 0,
        region: copper.clone(),
        bounds,
        hole: None,
        zone_fill: false,
    }];
    Some(Plane {
        slice_key: slice.into(),
        net_key: "n".into(),
        copper,
        bounds,
        contacts,
        operations,
    })
}

fn set(id: &str, pad: &str) -> PadSet {
    PadSet {
        id: id.into(),
        pads: vec![pad.into()],
    }
}

fn circuit(source_pad: &str, load_pad: &str) -> (Vec<Supply>, Vec<Draw>) {
    (
        vec![Supply {
            pads: set("src", source_pad),
            voltage_v: 1.0,
            sense: None,
            reference: None,
        }],
        vec![Draw {
            pads: set("load", load_pad),
            current_a: CURRENT_A,
            reference: None,
        }],
    )
}

fn electrics(planes: usize) -> PlaneElectrics {
    PlaneElectrics {
        sheet_ohm_per_sq: vec![SHEET_OHM_PER_SQ; planes],
        resistivity_ohm_m: vec![SHEET_OHM_PER_SQ * THICKNESS_M; planes],
        thickness_m: vec![THICKNESS_M; planes],
    }
}

fn plating() -> Plating {
    Plating {
        default_thickness_m: PLATING_M,
        override_thickness_m: None,
        resistivity_ohm_m: PLATING_OHM_M,
    }
}

fn slice(key: &str, mid_depth_m: f64) -> ConductorSlice {
    ConductorSlice {
        key: key.into(),
        thickness_m: Some(THICKNESS_M),
        mid_depth_m,
    }
}

/// Radial spreading between an inner disk pad of radius `a` and an outer
/// ring pad from `b`: `dV = I Rs ln(b/a) / 2 pi`.
pub fn radial_pads() -> Result<Case, PolyError> {
    let (a, b, outer) = (0.5 * MM, 4.0 * MM, 4.5 * MM);
    let copper = vec![vec![circle(0.0, 0.0, outer)]];
    let contacts = [
        pad("SRC.1", vec![vec![circle(0.0, 0.0, a)]]),
        pad("LOAD.1", ring(b, outer + 1.0)?),
    ];
    let plane = plane(
        "copper.top",
        copper,
        contacts.into_iter().flatten().collect(),
    )
    .ok_or(PolyError)?;
    let (supplies, draws) = circuit("SRC.1", "LOAD.1");
    Ok(Case {
        name: "radial spreading between ideal pads (exact)",
        model: BoardModel {
            conductors: vec![slice("copper.top", 17.5e-6)],
            planes: vec![plane],
            barrels: Vec::new(),
        },
        supplies,
        draws,
        electrics: electrics(1),
        plating: plating(),
        exact_drop_v: Some(CURRENT_A * (PIN_OHM + SHEET_OHM_PER_SQ * (b / a).ln() / TAU)),
    })
}

/// Current spreads in on the top disk to a central via, down its barrel,
/// and out on the bottom disk. With the barrel meeting the copper at the
/// drill wall (radius `r`): `dV = 2 I Rs ln(b/r) / 2 pi + I R_barrel`.
pub fn via_spreading() -> Result<Case, PolyError> {
    let (r, land, b, outer) = (0.15 * MM, 0.3 * MM, 4.0 * MM, 4.5 * MM);
    let depth = 1.6e-3 - THICKNESS_M;
    let copper = ring(r, outer)?;
    let land_region = ring(r, land)?;
    let wall = contact(ContactKind::Via(7), ring(r, r + 1_000.0)?);
    let layer = |key: &str, pad_key: &str| -> Result<Plane, PolyError> {
        let contacts = [
            contact(ContactKind::Via(7), land_region.clone()),
            pad(pad_key, ring(b, outer + 1.0)?),
        ];
        plane(
            key,
            copper.clone(),
            contacts.into_iter().flatten().collect(),
        )
        .ok_or(PolyError)
    };
    let planes = vec![
        layer("copper.top", "SRC.1")?,
        layer("copper.bottom", "LOAD.1")?,
    ];
    let area = TAU * (r / MM * 1e-3) * PLATING_M + PI * PLATING_M * PLATING_M;
    let barrel_ohm = PLATING_OHM_M * depth / area;
    let (supplies, draws) = circuit("SRC.1", "LOAD.1");
    Ok(Case {
        name: "via spreading through a plated barrel (exact with the wall contact)",
        model: BoardModel {
            conductors: vec![
                slice("copper.top", 17.5e-6),
                slice("copper.bottom", 17.5e-6 + depth),
            ],
            planes,
            barrels: vec![Barrel {
                hole: 7,
                net_key: "n".into(),
                slices: vec!["copper.top".into(), "copper.bottom".into()],
                drilled: vec!["copper.top".into(), "copper.bottom".into()],
                radius_m: r / MM * 1e-3,
                plating_m: Some(PLATING_M),
                wall,
                ..Barrel::default()
            }],
        },
        supplies,
        draws,
        electrics: electrics(2),
        plating: plating(),
        exact_drop_v: Some(
            CURRENT_A * (PIN_OHM + 2.0 * SHEET_OHM_PER_SQ * (b / r).ln() / TAU + barrel_ohm),
        ),
    })
}

/// Two pours joined by a 0.25 mm diagonal neck: no closed form.
pub fn diagonal_neck() -> Result<Case, PolyError> {
    let rect = |x0: f64, y0: f64, x1: f64, y1: f64| Rect {
        min_x: x0 * MM,
        min_y: y0 * MM,
        max_x: x1 * MM,
        max_y: y1 * MM,
    };
    let neck = vec![
        [2.9 * MM, 2.6 * MM],
        [3.0 * MM, 2.5 * MM],
        [6.0 * MM, 5.5 * MM],
        [5.9 * MM, 5.6 * MM],
    ];
    let copper = poly::union(&vec![
        vec![rect(0.0, 0.0, 3.0, 3.0).ring()],
        vec![rect(5.5, 5.5, 8.5, 8.5).ring()],
        vec![neck],
    ])?;
    let contacts = [
        pad("SRC.1", vec![vec![rect(0.3, 0.3, 1.3, 1.3).ring()]]),
        pad("LOAD.1", vec![vec![rect(7.2, 7.2, 8.2, 8.2).ring()]]),
    ];
    let plane = plane(
        "copper.top",
        copper,
        contacts.into_iter().flatten().collect(),
    )
    .ok_or(PolyError)?;
    let (supplies, draws) = circuit("SRC.1", "LOAD.1");
    Ok(Case {
        name: "diagonal neck between pours (no closed form)",
        model: BoardModel {
            conductors: vec![slice("copper.top", 17.5e-6)],
            planes: vec![plane],
            barrels: Vec::new(),
        },
        supplies,
        draws,
        electrics: electrics(1),
        plating: plating(),
        exact_drop_v: None,
    })
}

/// An L-shaped trace: the re-entrant corner is a field singularity.
pub fn l_corner() -> Result<Case, PolyError> {
    let rect = |x0: f64, y0: f64, x1: f64, y1: f64| Rect {
        min_x: x0 * MM,
        min_y: y0 * MM,
        max_x: x1 * MM,
        max_y: y1 * MM,
    };
    let copper = poly::union(&vec![
        vec![rect(0.0, 0.0, 6.0, 1.0).ring()],
        vec![rect(5.0, 0.0, 6.0, 6.0).ring()],
    ])?;
    let contacts = [
        pad("SRC.1", vec![vec![rect(0.0, 0.0, 0.5, 1.0).ring()]]),
        pad("LOAD.1", vec![vec![rect(5.0, 5.5, 6.0, 6.0).ring()]]),
    ];
    let plane = plane(
        "copper.top",
        copper,
        contacts.into_iter().flatten().collect(),
    )
    .ok_or(PolyError)?;
    let (supplies, draws) = circuit("SRC.1", "LOAD.1");
    Ok(Case {
        name: "L-shaped trace with a re-entrant corner (no closed form)",
        model: BoardModel {
            conductors: vec![slice("copper.top", 17.5e-6)],
            planes: vec![plane],
            barrels: Vec::new(),
        },
        supplies,
        draws,
        electrics: electrics(1),
        plating: plating(),
        exact_drop_v: None,
    })
}

/// Every case.
pub fn all() -> Result<Vec<Case>, PolyError> {
    Ok(vec![
        radial_pads()?,
        via_spreading()?,
        diagonal_neck()?,
        l_corner()?,
    ])
}
