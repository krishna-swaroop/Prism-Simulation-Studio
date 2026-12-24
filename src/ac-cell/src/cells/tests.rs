use super::*;

fn area(r: &Region) -> f64 {
    r.iter().map(poly::polygon_area).sum()
}
use crate::copper::Layer;

const MM: f64 = 1e6;

fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
    vec![
        [x0 * MM, y0 * MM],
        [x1 * MM, y0 * MM],
        [x1 * MM, y1 * MM],
        [x0 * MM, y1 * MM],
    ]
}

fn layer(copper: Region, pads: Vec<Pad>) -> Layer {
    Layer {
        slice: "copper.in1".into(),
        net: "GND".into(),
        copper,
        pads,
    }
}

#[test]
fn a_plain_plane_keeps_its_root_cells() {
    let c = build(
        &[layer(vec![vec![rect(0.0, 0.0, 3.0, 3.0)]], Vec::new())],
        2,
        None,
    )
    .unwrap();
    assert_eq!(c.leaves.len(), 4);
    assert!(c.leaves.iter().all(|l| l.level == 1));
    let area: f64 = c.leaves.iter().map(|l| area(&l.copper[0])).sum();
    assert!((area / (9.0 * MM * MM) - 1.0).abs() < 1e-9);
}

#[test]
fn copper_joined_only_outside_a_cell_splits_it() {
    // a U: two prongs joined below the first root row; within the top
    // root cells the prongs are apart
    let u = poly::difference(
        &vec![vec![rect(0.0, 0.0, 3.0, 3.0)]],
        &vec![vec![rect(0.6, 0.0, 0.9, 2.0)]],
    )
    .unwrap();
    let c = build(&[layer(u, Vec::new())], 1, None).unwrap();
    assert!(c.leaves.iter().any(|l| l.level > 1));
}

#[test]
fn two_pads_in_one_root_split_it_once() {
    let pads = vec![
        Pad {
            centre: [0.4 * MM, 0.4 * MM],
            r: 0.5 * 0.3 * MM,
        },
        Pad {
            centre: [1.1 * MM, 1.1 * MM],
            r: 0.5 * 0.3 * MM,
        },
    ];
    let c = build(
        &[layer(vec![vec![rect(0.0, 0.0, 1.5, 1.5)]], pads)],
        1,
        None,
    )
    .unwrap();
    assert!(c.leaves.iter().all(|l| l.level == 2));
}

#[test]
fn a_run_of_solid_planes_coarsens_between_its_ends() {
    // slices 0..5: 1 split by its own pads; 2, 3 and 5 solid; 4 empty
    let own = [false, true, false, false, false, false];
    let pass = [true, false, true, true, false, true];
    let forms = [true, true, true, true, false, true];
    let (below, above) = runs(&own, &pass, &forms);
    // from 2 down to 5 (4 has nothing but lies inside the run); 0
    // stops at its neighbour 1, which split itself
    assert_eq!(below, 0b01_1100);
    assert_eq!(above, 0b11_1000);
}

#[test]
fn planes_under_a_refined_layer_form_a_coarse_cell() {
    // a pad pair on the top layer splits the root; three solid planes
    // below it follow only by synchronisation
    let plane = |slice: &str| Layer {
        slice: slice.into(),
        net: "GND".into(),
        copper: vec![vec![rect(0.0, 0.0, 1.5, 1.5)]],
        pads: Vec::new(),
    };
    let pads = vec![
        Pad {
            centre: [0.4 * MM, 0.4 * MM],
            r: 0.5 * 0.3 * MM,
        },
        Pad {
            centre: [1.1 * MM, 1.1 * MM],
            r: 0.5 * 0.3 * MM,
        },
    ];
    let mut top = layer(vec![vec![rect(0.0, 0.0, 1.5, 1.5)]], pads);
    top.slice = "copper.front".into();
    let c = build(
        &[
            top,
            plane("copper.in1"),
            plane("copper.in2"),
            plane("copper.in3"),
        ],
        1,
        None,
    )
    .unwrap();
    assert_eq!(c.coarse.len(), 1);
    let x = &c.coarse[0];
    assert_eq!((x.below, x.above), (0b0110, 0b1100));
    assert_eq!(x.leaves, [0, 4]);
}

#[test]
fn a_pad_far_from_its_cell_centre_refines_while_its_net_fills_little() {
    // a pad in the corner of a sparse cell: a pad-sized square and a
    // small square in the opposite corner span one root
    let copper = vec![
        vec![rect(0.0, 0.0, 0.5, 0.5)],
        vec![rect(1.4, 1.4, 1.5, 1.5)],
    ];
    let pads = vec![Pad {
        centre: [0.25 * MM, 0.25 * MM],
        r: 0.5 * 0.5 * MM,
    }];
    let c = build(&[layer(copper, pads)], 1, None).unwrap();
    assert!(c.leaves.iter().any(|l| l.level > 1));
}

/// Two pours meeting at a vertex and parting at a slant: a slit of a
/// fraction of a nanometre between them, inside one polygon.
fn slit() -> Polygon {
    // left pour: x 0..A(y), right pour: x B(y)..2 mm, the slit from the
    // shared vertex (1 mm, 2 mm) down to y = 0, where it is 0.3 nm wide
    vec![vec![
        [0.0, 0.0],
        [1_000_380.0, 0.0],
        [1_000_000.0, 2_000_000.0],
        [1_000_381.0, -1.0],
        [2_000_000.0, -1.0],
        [2_000_000.0, 3_000_000.0],
        [0.0, 3_000_000.0],
    ]]
}

#[test]
fn a_thin_slit_keeps_its_sides_apart() {
    // a box below the shared vertex, across the slit: two pieces
    let box_ = Rect {
        min_x: 500_000.0,
        min_y: 200_000.0,
        max_x: 1_500_000.0,
        max_y: 1_200_000.0,
    };
    let c = clip(&[(slit(), 0)], &box_).unwrap();
    assert_eq!(c.len(), 2);
    // a box around the vertex: one piece
    let box_ = Rect {
        min_x: 500_000.0,
        min_y: 1_500_000.0,
        max_x: 1_500_000.0,
        max_y: 2_500_000.0,
    };
    assert_eq!(clip(&[(slit(), 0)], &box_).unwrap().len(), 1);
}

#[test]
fn pieces_sharing_an_edge_join_in_the_child() {
    // the parent's two pieces, one edge in common: one piece below it
    let a = vec![rect(0.0, 0.0, 1.0, 1.0)];
    let b = vec![rect(1.0, 0.0, 2.0, 1.0)];
    let child = Rect {
        min_x: 0.5 * MM,
        min_y: 0.0,
        max_x: 1.5 * MM,
        max_y: 1.0 * MM,
    };
    let upper = [(a.clone(), 0), (b.clone(), 1)];
    assert_eq!(clip(&upper, &child).unwrap().len(), 2);
    assert_eq!(
        clip(&merged(&upper, &child).unwrap(), &child)
            .unwrap()
            .len(),
        1
    );
    // apart by a nanometre: two pieces still
    let c = vec![rect(1.000_001, 0.0, 2.0, 1.0)];
    let upper = [(a, 0), (c, 1)];
    assert_eq!(
        clip(&merged(&upper, &child).unwrap(), &child)
            .unwrap()
            .len(),
        2
    );
}
