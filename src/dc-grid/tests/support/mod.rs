//! Synthetic board models for the dc-grid tests. Lengths in nanometres.

#![allow(dead_code, reason = "each test crate uses a different subset")]

pub mod cases;
pub mod study;

use board_model::model::{BoardModel, ConductorSlice, Contact, ContactKind, OperationShape, Plane};
use board_model::poly::{self, Polygon, Rect, Region};
use dc_grid::mesh::MeshOptions;

pub const UM: f64 = 1_000.0;
pub const MM: f64 = 1_000_000.0;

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

pub fn polygon_region(points: &[[f64; 2]]) -> Region {
    let raw: Region = vec![vec![points.to_vec()]];
    poly::union(&raw).expect("union")
}

pub fn pad(key: &str, area: Rect) -> Contact {
    Contact {
        kind: ContactKind::Pad(key.into()),
        region: vec![vec![area.ring()]],
        bounds: area,
    }
}

pub fn plane(slice: &str, copper: Region, contacts: Vec<Contact>) -> Plane {
    let bounds = poly::region_bounds(&copper).expect("copper");
    let operations = copper
        .iter()
        .enumerate()
        .map(|(index, polygon): (usize, &Polygon)| OperationShape {
            index: index as u32,
            region: vec![polygon.clone()],
            bounds: poly::polygon_bounds(polygon).expect("bounds"),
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

pub fn single_plane(copper: Region, contacts: Vec<Contact>) -> BoardModel {
    BoardModel {
        conductors: vec![conductor("copper.top", 35e-6, 17.5e-6)],
        planes: vec![plane("copper.top", copper, contacts)],
        barrels: Vec::new(),
    }
}

pub fn options(budget: u64) -> MeshOptions {
    MeshOptions {
        budget,
        accuracy_level: 8,
        pads: dc_grid::mesh::PadAssociation::Touch,
        vias: dc_grid::mesh::ViaContact::Land,
        contact: dc_grid::mesh::PadContact::Ideal,
    }
}
