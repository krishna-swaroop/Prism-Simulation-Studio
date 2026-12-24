//! The cells as mesh packs for the viewer: one quadtree pack
//! per slice, all of one run in one group, each layer's copper per cell as
//! pieces.

use crate::cells::Cells;
use crate::copper::Layer;
use mesh_pack::{Data, Nm, Pieces, SCHEMA, VERSION, nm};
use serde_json::{Value, json};
use std::collections::HashMap;

/// Per-layer values over time to show with the cells: frame names and the
/// value of frame `f` on leaf `k`, layer `l` (NaN: none).
pub struct Frames<'a> {
    pub names: Vec<String>,
    pub value: &'a dyn Fn(usize, usize, usize) -> f32,
}

/// One layer's pieces, conductance ratio and frames over the pack's
/// `leaves`.
fn layer_entry(
    cells: &Cells,
    (leaves, l): (&[usize], usize),
    (layer, slice, frames): (&Layer, &str, &Frames),
    d: &mut Data,
) -> Value {
    let mut pieces = Pieces::default();
    for (e, &k) in leaves.iter().enumerate() {
        for (pid, poly) in cells.leaves[k].copper[l].iter().enumerate() {
            pieces.polygon(poly, e, pid);
        }
    }
    // the smallest half-cell conductance over the full value: where the
    // copper constricts the current (NaN where the layer has no copper)
    let ratio: Vec<f32> = leaves
        .iter()
        .map(|&k| {
            let c = &cells.leaves[k];
            match c.g.get(l) {
                Some(g) if !c.copper[l].is_empty() => (0..4)
                    .map(|s| g[s] / c.full_g(s))
                    .fold(f64::INFINITY, f64::min)
                    as f32,
                _ => f32::NAN,
            }
        })
        .collect();
    let mut fields = vec![d.field("conductance_ratio", "1", &ratio)];
    for (f, name) in frames.names.iter().enumerate() {
        let v: Vec<f32> = leaves.iter().map(|&k| (frames.value)(f, k, l)).collect();
        fields.push(d.field(name, "V", &v));
    }
    let fields = json!(fields);
    pieces.write(
        d,
        json!({"slice_key": slice, "net_key": layer.net, "element_fields": fields}),
    )
}

/// The pack of `slice`: the leaves where one of its layers has copper.
fn slice_pack(
    cells: &Cells,
    layers: &[Layer],
    slice: &str,
    (meta, frames): (&Value, &Frames),
) -> (Value, Vec<u8>) {
    let mine: Vec<usize> = (0..layers.len())
        .filter(|&l| layers[l].slice == slice)
        .collect();
    let leaves: Vec<usize> = (0..cells.leaves.len())
        .filter(|&k| mine.iter().any(|&l| !cells.leaves[k].copper[l].is_empty()))
        .collect();
    let mut d = Data::default();
    let mut nodes: Vec<Nm> = Vec::new();
    let mut node_of: HashMap<Nm, u32> = HashMap::new();
    let mut quads = Vec::with_capacity(4 * leaves.len());
    let (mut size, mut level, mut fill) = (Vec::new(), Vec::new(), Vec::new());
    for &k in &leaves {
        let c = &cells.leaves[k];
        let r = c.rect;
        for p in [
            [r.min_x, r.min_y],
            [r.max_x, r.min_y],
            [r.max_x, r.max_y],
            [r.min_x, r.max_y],
        ] {
            let p = nm(p);
            let n = nodes.len() as u32;
            quads.push(*node_of.entry(p).or_insert_with(|| {
                nodes.push(p);
                n
            }));
        }
        size.push((r.max_x - r.min_x) as f32);
        level.push(f32::from(c.level));
        let copper: f64 = mine
            .iter()
            .flat_map(|&l| c.copper[l].iter())
            .map(board_model::poly::polygon_area)
            .sum();
        fill.push((copper / r.area()) as f32);
    }
    let nodes_at = d.pts(&nodes);
    let quads_at = d.u32s(&quads);
    let out_layers: Vec<Value> = mine
        .iter()
        .map(|&l| layer_entry(cells, (&leaves, l), (&layers[l], slice, frames), &mut d))
        .collect();
    let fields = vec![
        d.field("size", "nm", &size),
        d.field("level", "1", &level),
        d.field("copper_fraction", "1", &fill),
    ];
    let mut h = meta.clone();
    h["schema"] = json!(SCHEMA);
    h["version"] = json!(VERSION);
    h["kind"] = json!("quadtree");
    h["slice_key"] = json!(slice);
    h["label"] = json!(format!("cells {slice}"));
    h["nodes"] = json!({"count": nodes.len(), "offset": nodes_at});
    h["quads"] = json!({"count": leaves.len(), "offset": quads_at});
    h["layers"] = json!(out_layers);
    h["element_fields"] = json!(fields);
    h["markers"] = json!([]);
    h["summary"] = json!({"elements": leaves.len(),
        "max_level": cells.leaves.iter().map(|c| c.level).max()});
    (h, d.bytes)
}

/// One pack per slice of `layers`: `(slice, header, data)`. `meta` carries
/// `bundle_sha256`, `producer` and `group`.
#[must_use]
pub fn packs(
    cells: &Cells,
    layers: &[Layer],
    meta: &Value,
    frames: &Frames,
) -> Vec<(String, Value, Vec<u8>)> {
    let mut slices: Vec<String> = layers.iter().map(|l| l.slice.clone()).collect();
    slices.dedup();
    slices
        .into_iter()
        .map(|s| {
            let (h, d) = slice_pack(cells, layers, &s, (meta, frames));
            (s, h, d)
        })
        .collect()
}
