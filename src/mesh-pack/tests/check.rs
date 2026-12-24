//! The checker on a hand-made quadtree pack: two cells, one split into four
//! (a hanging node), one net's copper as an L, a per-layer field and vector.

use mesh_pack::{Data, Pieces, SCHEMA, VERSION, check, pack};
use serde_json::{Value, json};

/// Header and data; `um` = 1000 nm.
fn quad_pack() -> (Value, Vec<u8>) {
    let um = 1000;
    let mut d = Data::default();
    // Cell A: [0,2]x[0,2]; cell B: [2,4]x[0,2] split into four.
    let nodes = [
        [0, 0],
        [2, 0],
        [2, 2],
        [0, 2], // A
        [3, 0],
        [4, 0],
        [4, 1],
        [3, 1],
        [2, 1],
        [4, 2],
        [3, 2],
    ]
    .map(|[x, y]| [x * um, y * um]);
    let quads: Vec<u32> = vec![
        0, 1, 2, 3, // A
        1, 4, 7, 8, // B0
        4, 5, 6, 7, // B1
        8, 7, 10, 2, // B2
        7, 6, 9, 10, // B3
    ];
    let nodes_at = d.pts(&nodes);
    let quads_at = d.u32s(&quads);
    // Copper: all of A, and the lower half of B (cells B0, B1).
    let mut p = Pieces::default();
    p.polygon(
        &[vec![
            [0.0, 0.0],
            [2000.0, 0.0],
            [2000.0, 2000.0],
            [0.0, 2000.0],
        ]],
        0,
        0,
    );
    p.polygon(
        &[vec![
            [2000.0, 0.0],
            [3000.0, 0.0],
            [3000.0, 1000.0],
            [2000.0, 1000.0],
        ]],
        1,
        0,
    );
    p.polygon(
        &[vec![
            [3000.0, 0.0],
            [4000.0, 0.0],
            [4000.0, 1000.0],
            [3000.0, 1000.0],
        ]],
        2,
        0,
    );
    let nan = f32::NAN;
    let v = d.field("voltage", "V", &[1.0, 0.9, 0.8, nan, nan]);
    let j = json!({"name": "current_density", "unit": "A/m", "offset":
        d.f32s(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, nan, nan, nan, nan])});
    let layer = p.write(
        &mut d,
        json!({"slice_key": "copper.top", "net_key": "P", "exact_area_nm2": 6.0e6,
            "element_fields": [v], "element_vectors": [j]}),
    );
    let size = d.field("size", "nm", &[2000.0, 1000.0, 1000.0, 1000.0, 1000.0]);
    let h = json!({
        "schema": SCHEMA, "version": VERSION, "kind": "quadtree", "group": "test-run", "empty_elements": true,
        "bundle_sha256": "", "producer": {"engine": "test", "revision": "0"}, "label": "two cells",
        "nodes": {"count": nodes.len(), "offset": nodes_at},
        "quads": {"count": 5, "offset": quads_at},
        "layers": [layer], "element_fields": [size],
        "markers": [{"kind": "terminal", "id": 0, "x": 500, "y": 500, "radius": null, "slice_keys": ["copper.top"], "net_key": "P"}],
        "summary": {"unknowns": 3, "elements": 5, "cut_elements": 0, "slaved": 0, "min_cut_fraction": null},
    });
    (h, d.bytes)
}

#[test]
fn quadtree_pack_checks() {
    let (h, d) = quad_pack();
    let r = check(&pack(&h, &d)).expect("valid");
    assert_eq!(r["elements"], 5);
    assert_eq!(r["quads"], 5);
    assert_eq!(r["group"], "test-run");
    let l = &r["layers"][0];
    assert!(l["area_rel_err"].as_f64().expect("area").abs() < 1e-12);
    assert_eq!(l["element_fields"], 1);
    assert_eq!(l["element_vectors"], 1);
}

#[test]
fn broken_quadtree_packs_are_refused() {
    let (h, d) = quad_pack();
    let mut bad = h.clone();
    bad["quads"]["count"] = json!(6);
    assert!(check(&pack(&bad, &d)).is_err(), "quads past the data");
    let mut bad = h.clone();
    bad["layers"][0]["element_vectors"][0]["offset"] = json!(d.len() - 8);
    assert!(check(&pack(&bad, &d)).is_err(), "vector past the data");
    let mut bad = h.clone();
    bad["layers"][0]["exact_area_nm2"] = json!(7.0e6);
    assert!(check(&pack(&bad, &d)).is_err(), "area");
    let mut bad = h.clone();
    bad.as_object_mut()
        .expect("object")
        .remove("empty_elements");
    assert!(
        check(&pack(&bad, &d)).is_err(),
        "empty elements without the flag"
    );
    let mut bad = h.clone();
    bad["group"] = json!(3);
    assert!(check(&pack(&bad, &d)).is_err(), "group");
    let mut bad = h;
    bad["kind"] = json!("octree");
    assert!(check(&pack(&bad, &d)).is_err(), "kind");
}

#[test]
fn arc_points_keep_the_area() {
    // A full circle of radius 0.35 mm (nm units): polygon area = pi r^2.
    let r = 350_000.0;
    let pts = mesh_pack::arc_points(
        [0.0, 0.0],
        r,
        (0.0, std::f64::consts::TAU),
        ([r, 0.0], [r, 0.0]),
        1e-9,
    );
    let a: f64 = (0..pts.len())
        .map(|k| {
            let (p, q) = (pts[k], pts[(k + 1) % pts.len()]);
            p[0] * q[1] - q[0] * p[1]
        })
        .sum::<f64>()
        / 2.0;
    assert!((a / (std::f64::consts::PI * r * r) - 1.0).abs() < 1e-12);
    for p in &pts {
        assert!((p[0].hypot(p[1]) - r).abs() <= 1000.0);
    }
}

#[test]
fn loops_that_cross_themselves_are_drawn_without_a_crash() {
    // A seeded walk over a coarse grid: crossings, repeats and overlaps.
    let mut seed = 7u64;
    let mut next = |n: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 33) % n) as f64
    };
    for _ in 0..20_000 {
        let n = 4 + next(8) as usize;
        let ring: Vec<[f64; 2]> = (0..n).map(|_| [next(12), next(12)]).collect();
        let (triangles, _) = mesh_pack::triangulate(&[ring]);
        assert!(triangles.iter().all(|&t| mesh_pack::area2(t) > 0));
    }
}
