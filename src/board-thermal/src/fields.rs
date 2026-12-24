//! The board's temperature as the viewers draw it: per conductor slice a
//! raster block and a mesh pack, the plated holes' temperatures, and the
//! hot spots.

use crate::components::Placed;
use crate::error::ThermalError;
use crate::mesh::{Cell, Neighbours, ThermalMesh, nominal_area};
use crate::model::Model;
use crate::stack::RowKind;
use board_model::poly;
use dc_grid::cutcell::{self, Side};
use dc_grid::raster::{MAX_RASTER_CELLS, MAX_RASTER_SIDE, SliceRaster};
use mesh_pack::{Data, Nm, Pieces, SCHEMA, VERSION, nm};
use serde_json::{Value, json};
use sim_contracts::{FieldPoint, PointsField, Quantity, ResultField};
use std::collections::{BTreeMap, HashMap};

pub const QUANTITY: &str = "temperature_c";
pub const UNIT: &str = "degC";
/// Hot spots listed at most.
pub const MAX_HOT_SPOTS: usize = 10;
/// A peak rising less than this share of the highest rise is no hot spot.
pub const HOT_SPOT_SHARE: f64 = 0.2;

/// The conductor rows of the mesh.
fn conductors(mesh: &ThermalMesh) -> impl Iterator<Item = usize> + '_ {
    (0..mesh.rows.len()).filter(|&r| mesh.rows[r].kind == RowKind::Conductor)
}

/// The refinement level the rasters are drawn on: the finest within the DC
/// engine's raster limits.
#[must_use]
pub fn display_level(mesh: &ThermalMesh) -> u8 {
    let slices = conductors(mesh).count().max(1) as u64;
    let deepest = mesh.cells.iter().map(|c| c.level).max().unwrap_or(0);
    let fits = |level: u8| {
        let g = mesh.grid.at(level);
        (g.nx * g.ny).saturating_mul(slices) <= MAX_RASTER_CELLS
            && g.nx.max(g.ny) <= MAX_RASTER_SIDE.unsigned_abs()
    };
    (0..=deepest).rev().find(|&l| fits(l)).unwrap_or(0)
}

/// A cell's value with its slope, held within its neighbours' values.
struct Slope {
    value: f64,
    gradient: [f64; 2],
    bounds: [f64; 2],
}

impl Slope {
    fn at(&self, offset: [f64; 2]) -> f64 {
        let v = self.value + self.gradient[0] * offset[0] + self.gradient[1] * offset[1];
        v.clamp(self.bounds[0], self.bounds[1])
    }
}

fn slope(mesh: &ThermalMesh, near: &Neighbours, cell: usize, t: &[f64]) -> Slope {
    let value = t[cell];
    let width = |c: usize, x: bool| {
        let g = mesh.grid.at(mesh.cells[c].level);
        if x { g.dx_m } else { g.dy_m }
    };
    let mut bounds = [value, value];
    // The mean temperature across a side, and how far away it is.
    let mut beyond = |side: Side| {
        let n = near.across(mesh, cell, side);
        let first = n.first()?.cell;
        let sum: f64 = n.iter().map(|n| t[n.cell]).sum();
        for n in &n {
            bounds = [bounds[0].min(t[n.cell]), bounds[1].max(t[n.cell])];
        }
        let distance = 0.5 * (width(cell, side.is_x()) + width(first, side.is_x()));
        Some((sum / n.len() as f64, distance))
    };
    let mut gradient = [0.0; 2];
    for (axis, sides) in [(0, [Side::Left, Side::Right]), (1, [Side::Low, Side::High])] {
        let low = beyond(sides[0]);
        let high = beyond(sides[1]);
        let (a, b) = (low.unwrap_or((value, 0.0)), high.unwrap_or((value, 0.0)));
        if a.1 + b.1 > 0.0 {
            gradient[axis] = (b.0 - a.0) / (a.1 + b.1);
        }
    }
    Slope {
        value,
        gradient,
        bounds,
    }
}

/// The temperature of each conductor slice over the whole board, on the
/// lattice of `level`; NaN off the board.
#[must_use]
pub fn rasters(model: &Model, temperature_c: &[f64], level: u8) -> Vec<SliceRaster> {
    let mesh = &model.mesh;
    let near = Neighbours::new(mesh);
    let g = mesh.grid.at(level);
    let side = |n: u64| i64::try_from(n).unwrap_or(0);
    let (nx, ny) = (side(g.nx), side(g.ny));
    let width = nx as usize;
    let size = width * ny as usize;
    conductors(mesh)
        .map(|row| {
            let first = model.net.node(row, 0);
            let t = &temperature_c[first..first + mesh.cells.len()];
            let mut sum = vec![(0.0f64, 0.0f64); size];
            let mut add = |ix: i64, iy: i64, value: f64, area: f64| {
                if (0..nx).contains(&ix) && (0..ny).contains(&iy) {
                    let slot = &mut sum[iy as usize * width + ix as usize];
                    slot.0 += value * area;
                    slot.1 += area;
                }
            };
            for (i, cell) in mesh.cells.iter().enumerate() {
                if cell.level >= level {
                    let up = cell.level - level;
                    add(cell.cell[0] >> up, cell.cell[1] >> up, t[i], cell.area_m2);
                } else {
                    fill(
                        cell,
                        level,
                        &slope(mesh, &near, i, t),
                        [g.dx_m, g.dy_m],
                        &mut add,
                    );
                }
            }
            SliceRaster {
                slice_key: mesh.rows[row].key.clone(),
                ix0: 0,
                iy0: 0,
                nx,
                ny,
                values: sum
                    .iter()
                    .map(|s| {
                        if s.1 > 0.0 {
                            (s.0 / s.1) as f32
                        } else {
                            f32::NAN
                        }
                    })
                    .collect(),
            }
        })
        .collect()
}

/// A cell coarser than the raster, over the raster cells it covers.
fn fill(
    cell: &Cell,
    level: u8,
    slope: &Slope,
    [dx, dy]: [f64; 2],
    add: &mut impl FnMut(i64, i64, f64, f64),
) {
    let down = level - cell.level;
    let n = 1i64 << down;
    let middle = 0.5 * n as f64;
    for j in 0..n {
        for i in 0..n {
            let offset = [
                (i as f64 + 0.5 - middle) * dx,
                (j as f64 + 0.5 - middle) * dy,
            ];
            let (ix, iy) = ((cell.cell[0] << down) + i, (cell.cell[1] << down) + j);
            add(ix, iy, slope.at(offset), 1.0);
        }
    }
}

/// Each plated hole's temperature, the mean over the copper it joins.
#[must_use]
pub fn barrels(model: &Model, temperature_c: &[f64]) -> BTreeMap<u32, f64> {
    let holes = model.board.barrels.iter().zip(&model.net.barrel_cells);
    holes
        .filter(|(_, cells)| !cells.is_empty())
        .map(|(barrel, cells)| {
            let around = |row: usize| -> f64 {
                let at = |&(cell, share): &(usize, f64)| {
                    share * temperature_c[model.net.node(row, cell)]
                };
                cells.iter().map(at).sum()
            };
            let sum: f64 = barrel.rows.iter().map(|r| around(r.0)).sum();
            (barrel.hole, sum / barrel.rows.len() as f64)
        })
        .collect()
}

/// The elements every slice's pack shares.
struct Elements {
    nodes: Vec<Nm>,
    quads: Vec<u32>,
    pieces: Pieces,
    area_nm2: f64,
    size: Vec<f32>,
    level: Vec<f32>,
}

fn elements(model: &Model) -> Result<Elements, ThermalError> {
    let mesh = &model.mesh;
    let mut out = Elements {
        nodes: Vec::new(),
        quads: Vec::with_capacity(4 * mesh.cells.len()),
        pieces: Pieces::default(),
        area_nm2: 0.0,
        size: Vec::with_capacity(mesh.cells.len()),
        level: Vec::with_capacity(mesh.cells.len()),
    };
    let mut index: HashMap<Nm, u32> = HashMap::new();
    for (e, cell) in mesh.cells.iter().enumerate() {
        let r = cutcell::cell_rect(&mesh.grid, cell.level, cell.cell);
        let corners = [
            [r.min_x, r.min_y],
            [r.max_x, r.min_y],
            [r.max_x, r.max_y],
            [r.min_x, r.max_y],
        ]
        .map(nm);
        for p in corners {
            let next = out.nodes.len() as u32;
            let k = *index.entry(p).or_insert(next);
            if k == next {
                out.nodes.push(p);
            }
            out.quads.push(k);
        }
        // A cell the outline cuts holds only its part of the board.
        if cell.area_m2 < nominal_area(&mesh.grid, cell) * (1.0 - 1e-9) {
            for (id, polygon) in poly::clip_rect(&model.board.outline, &r)?
                .iter()
                .enumerate()
            {
                out.area_nm2 += poly::polygon_area(polygon);
                out.pieces.polygon(polygon, e, id);
            }
        } else {
            out.area_nm2 += (r.max_x - r.min_x) * (r.max_y - r.min_y);
            out.pieces.tri([corners[0], corners[1], corners[2]], e, 0);
            out.pieces.tri([corners[0], corners[2], corners[3]], e, 0);
        }
        out.size
            .push((r.max_x - r.min_x).max(r.max_y - r.min_y) as f32);
        out.level.push(f32::from(cell.level));
    }
    Ok(out)
}

/// One mesh pack per conductor slice, compressed: the thermal cells as quad
/// elements, the board in each as its pieces, and the slice's temperature
/// per element. The field covers the slice, not one net, so its layer has no
/// `net_key`.
///
/// # Errors
/// When a boolean fails.
pub fn mesh_packs(
    model: &Model,
    temperature_c: &[f64],
    meta: &Value,
) -> Result<Vec<(String, Vec<u8>)>, ThermalError> {
    let shared = elements(model)?;
    let mesh = &model.mesh;
    let count = mesh.cells.len();
    let mut out = Vec::new();
    for row in conductors(mesh) {
        let key = &mesh.rows[row].key;
        let mut d = Data::default();
        let nodes = d.pts(&shared.nodes);
        let quads = d.u32s(&shared.quads);
        let first = model.net.node(row, 0);
        let t: Vec<f32> = temperature_c[first..first + count]
            .iter()
            .map(|&v| v as f32)
            .collect();
        let copper: Vec<f32> = (0..count)
            .map(|c| mesh.area_fraction(row, c) as f32)
            .collect();
        let temperature = d.field("temperature", UNIT, &t);
        let layer = shared.pieces.write(
            &mut d,
            json!({"slice_key": key, "net_key": null, "exact_area_nm2": shared.area_nm2,
                "element_fields": [temperature]}),
        );
        let fields = [
            d.field("size", "nm", &shared.size),
            d.field("level", "1", &shared.level),
            d.field("copper_fraction", "1", &copper),
        ];
        let mut h = meta.clone();
        h["schema"] = json!(SCHEMA);
        h["version"] = json!(VERSION);
        h["kind"] = json!("quadtree");
        h["group"] = json!("board-thermal");
        h["slice_key"] = json!(key);
        h["label"] = json!(key);
        h["nodes"] = json!({"count": shared.nodes.len(), "offset": nodes});
        h["quads"] = json!({"count": count, "offset": quads});
        h["layers"] = json!([layer]);
        h["element_fields"] = json!(fields);
        h["markers"] = json!([]);
        h["summary"] = json!({"elements": count, "unknowns": model.net.network.nodes,
            "max_level": mesh.cells.iter().map(|c| c.level).max()});
        out.push((key.clone(), mesh_pack::pack(&h, &d.bytes)));
    }
    Ok(out)
}

/// The board's peaks: cells no cooler than any neighbour, hottest first,
/// each with the parts over it.
#[must_use]
pub fn hot_spots(
    model: &Model,
    temperature_c: &[f64],
    (ambient_c, board_id): (f64, &str),
) -> ResultField {
    let mesh = &model.mesh;
    let near = Neighbours::new(mesh);
    // A column's hottest conductor.
    let column: Vec<(usize, f64)> = (0..mesh.cells.len())
        .map(|c| {
            conductors(mesh)
                .map(|r| (r, temperature_c[model.net.node(r, c)]))
                .fold((0, f64::MIN), |a, b| if b.1 > a.1 { b } else { a })
        })
        .collect();
    let peak = column.iter().map(|c| c.1).fold(f64::MIN, f64::max);
    let floor = ambient_c + HOT_SPOT_SHARE * (peak - ambient_c);
    let is_peak = |c: usize| {
        column[c].1 > floor
            && Side::ALL.iter().all(|&side| {
                let across = near.across(mesh, c, side);
                across.iter().all(|n| column[n.cell].1 <= column[c].1)
            })
    };
    let mut peaks: Vec<usize> = (0..column.len()).filter(|&c| is_peak(c)).collect();
    peaks.sort_by(|&a, &b| column[b].1.total_cmp(&column[a].1));
    let over = |c: usize| -> Vec<&Placed> {
        let covers = |p: &&Placed| p.footprint.iter().any(|f| f.0 % model.net.cells == c);
        model.placed.iter().filter(covers).collect()
    };
    let mut points: Vec<FieldPoint> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for c in peaks {
        let refs: Vec<String> = over(c)
            .iter()
            .map(|p| format!("{board_id}:{}", p.component))
            .collect();
        // One spot per part, however many of its cells tie.
        if !refs.is_empty() && refs.iter().all(|r| seen.contains(r)) {
            continue;
        }
        seen.extend(refs.iter().cloned());
        let cell = &mesh.cells[c];
        let [x_m, y_m] = mesh
            .grid
            .at(cell.level)
            .cell_centre(cell.cell[0], cell.cell[1]);
        points.push(FieldPoint {
            x_m,
            y_m,
            slice_key: Some(mesh.rows[column[c].0].key.clone()),
            value: Some(column[c].1),
            axis_value: None,
            refs: (!refs.is_empty()).then_some(refs),
        });
        if points.len() == MAX_HOT_SPOTS {
            break;
        }
    }
    ResultField::Points(PointsField {
        id: "hot-spots".into(),
        quantity: Quantity {
            name: QUANTITY.into(),
            unit: UNIT.into(),
        },
        role: "hot-spot".into(),
        axis: None,
        points,
    })
}
