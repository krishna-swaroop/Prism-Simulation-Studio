//! Copper coverage on the thermal mesh: area fraction `f` per cell and
//! face coverage `e` per cell side.

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;

use board_model::poly::{self, Region};
use board_thermal::mesh::{self, Neighbours, ThermalMesh};
use dc_grid::cutcell::Side;
use dc_grid::grid::{self, Descriptor};
use dc_grid::refine::Refinement;
use support::{MM, UM, close, copper_area, one_layer, polygon_region, rect, region_of};

/// A board of `n x n` cells of 1 mm, from the origin.
fn square(n: f64) -> (Region, Descriptor) {
    (
        region_of(&[rect(0.0, 0.0, n * MM, n * MM)]),
        grid::descriptor(0.0, 0.0, n * 1e-3, n * 1e-3, 1e-3),
    )
}

fn mesh_of(outline: Region, copper: Region, lattice: Descriptor) -> ThermalMesh {
    ThermalMesh::build(&one_layer(outline, copper), lattice, Refinement::default()).expect("mesh")
}

/// Boundary length of a region, metres.
fn perimeter(region: &Region) -> f64 {
    region
        .iter()
        .flatten()
        .map(|ring| {
            (0..ring.len())
                .map(|i| {
                    let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
                    (b[0] - a[0]).hypot(b[1] - a[1])
                })
                .sum::<f64>()
        })
        .sum::<f64>()
        / 1e9
}

fn at(mesh: &ThermalMesh, ix: i64, iy: i64) -> usize {
    Neighbours::new(mesh).find((0, ix, iy)).expect("cell")
}

fn faces(mesh: &ThermalMesh, cell: usize) -> [f64; 4] {
    Side::ALL.map(|s| mesh.face_coverage(0, cell, s))
}

#[test]
fn cells_inside_copper_are_one_and_outside_are_zero() {
    let (outline, lattice) = square(4.0);
    let copper = region_of(&[rect(0.0, 0.0, 2.0 * MM, 4.0 * MM)]);
    let mesh = mesh_of(outline, copper, lattice);
    assert_eq!(mesh.cells.len(), 16);
    for iy in 0..4 {
        for ix in 0..2 {
            let c = at(&mesh, ix, iy);
            assert_eq!(mesh.area_fraction(0, c), 1.0);
            assert_eq!(faces(&mesh, c), [1.0; 4]);
        }
        for ix in 2..4 {
            let c = at(&mesh, ix, iy);
            assert_eq!(mesh.area_fraction(0, c), 0.0);
            assert_eq!(faces(&mesh, c), [0.0; 4]);
        }
    }
    // The dielectric row has no copper anywhere.
    assert_eq!(mesh.area_fraction(1, 0), 0.0);
    assert_eq!(mesh.face_coverage(1, 0, Side::Left), 0.0);
}

#[test]
fn a_thin_track_covers_only_the_faces_it_crosses() {
    let (outline, lattice) = square(3.0);
    // 100 um track along x through the middle row; 150 um track along y
    // through the middle column.
    let horizontal = region_of(&[rect(0.0, 1.4 * MM, 3.0 * MM, 1.5 * MM)]);
    let mesh = mesh_of(outline.clone(), horizontal, lattice);
    let c = at(&mesh, 0, 1);
    assert!(close(mesh.area_fraction(0, c), 0.1, 1e-12));
    let [left, right, low, high] = faces(&mesh, at(&mesh, 1, 1));
    assert!(close(left, 0.1, 1e-12) && close(right, 0.1, 1e-12));
    assert_eq!((low, high), (0.0, 0.0));
    assert_eq!(faces(&mesh, at(&mesh, 1, 0)), [0.0; 4]);

    let vertical = region_of(&[rect(1.2 * MM, 0.0, 1.35 * MM, 3.0 * MM)]);
    let mesh = mesh_of(outline, vertical, lattice);
    let [left, right, low, high] = faces(&mesh, at(&mesh, 1, 1));
    assert_eq!((left, right), (0.0, 0.0));
    assert!(close(low, 0.15, 1e-12) && close(high, 0.15, 1e-12));
}

#[test]
fn a_diagonal_track_covers_the_two_faces_it_crosses() {
    let (outline, lattice) = square(3.0);
    // A 45-degree band of normal width w through cell (1, 1), entering on
    // its left side and leaving on its low side: each side is crossed over
    // w * sqrt(2). Corners at whole nanometres: the band is the strip
    // 0.9 mm <= x + y <= 0.9 mm + s with s = 141_421 nm (w = s / sqrt 2).
    let s = 141_421.0;
    // Build it as a quadrilateral between the two lines x + y = c and
    // x + y = c + s, clipped to the cell row: crosses x = 1 mm and y = 1 mm.
    let c = 2.4 * MM;
    let quad = polygon_region(&[
        [1.0 * MM - 0.5 * MM, c - 0.5 * MM],
        [c - 0.5 * MM, 0.5 * MM],
        [c + s - 0.5 * MM, 0.5 * MM],
        [1.0 * MM - 0.5 * MM, c + s - 0.5 * MM],
    ]);
    let mesh = mesh_of(outline, quad, lattice);
    // In cell (1, 1) = [1, 2] mm^2 the band x + y in [c, c + s] meets the
    // left side x = 1 mm over y in [1.4, 1.4 + s] mm and the low side
    // y = 1 mm over x in [1.4, 1.4 + s] mm.
    let [left, right, low, high] = faces(&mesh, at(&mesh, 1, 1));
    let e = s / MM;
    assert!(close(left, e, 1e-9) && close(low, e, 1e-9), "{left} {low}");
    assert_eq!((right, high), (0.0, 0.0));
}

#[test]
fn coverage_adds_up_to_the_copper_area_and_refinement_keeps_it() {
    let (outline, lattice) = square(4.0);
    // A ring and a pad: curved boundaries cut through many cells.
    let disk = |cx: f64, cy: f64, r: f64| -> Vec<[f64; 2]> {
        (0..720)
            .map(|i| {
                let a = f64::from(i) * std::f64::consts::TAU / 720.0;
                [(cx + r * a.cos()).round(), (cy + r * a.sin()).round()]
            })
            .collect()
    };
    let ring = poly::difference(
        &polygon_region(&disk(1.7 * MM, 1.9 * MM, 1.3 * MM)),
        &polygon_region(&disk(1.7 * MM, 1.9 * MM, 0.6 * MM)),
    )
    .expect("ring");
    let copper = poly::union(
        &[
            ring,
            region_of(&[rect(3.1 * MM, 0.3 * MM, 3.77 * MM, 3.5 * MM)]),
        ]
        .concat(),
    )
    .expect("copper");
    let area: f64 = copper.iter().map(poly::polygon_area).sum::<f64>() / (MM * MM * 1e6);
    // Booleans snap every new vertex to whole nanometres (`poly`), so each
    // cut can move the area by up to about the cut length of the boundary
    // times a nanometre; bound it by the perimeter times 1 nm.
    let snap = perimeter(&copper) * 1e-9;
    let board = one_layer(outline, copper);
    let coarse = ThermalMesh::build(&board, lattice, Refinement::default()).expect("mesh");
    assert!((copper_area(&coarse, 0) - area).abs() <= snap);
    // Split twice by the contrast rule, then split everything once more.
    let mut mesh = coarse.clone();
    for _ in 0..2 {
        let marks = mesh::contrast_marks(&mesh);
        assert!(!marks.is_empty());
        mesh = ThermalMesh::build(&board, lattice, mesh::split(&mesh, &marks)).expect("mesh");
    }
    let all: Vec<usize> = (0..mesh.cells.len()).collect();
    let fine = ThermalMesh::build(&board, lattice, mesh::split(&mesh, &all)).expect("mesh");
    assert!(fine.refinement.max_level() >= 3);
    for m in [&mesh, &fine] {
        assert!((copper_area(m, 0) - area).abs() <= snap);
        assert!((copper_area(m, 0) - copper_area(&coarse, 0)).abs() <= snap);
        assert!(close(m.board_area_m2, 16e-6, 1e-12));
        let f_weighted: f64 = (0..m.cells.len())
            .map(|i| m.area_fraction(0, i) * m.cells[i].area_m2)
            .sum();
        assert!(close(f_weighted, copper_area(m, 0), 1e-12));
    }
}

#[test]
fn the_outline_and_its_cutouts_bound_the_cells() {
    // A 4 x 3 mm board with a 1.5 x 1 mm cut-out and a corner chamfer, on
    // 1 mm cells; copper covers the whole board.
    let board_region = poly::difference(
        &polygon_region(&[
            [0.0, 0.0],
            [4.0 * MM, 0.0],
            [4.0 * MM, 2.5 * MM],
            [3.5 * MM, 3.0 * MM],
            [0.0, 3.0 * MM],
        ]),
        &region_of(&[rect(1.2 * MM, 0.8 * MM, 2.7 * MM, 1.8 * MM)]),
    )
    .expect("board");
    let outline_area: f64 = board_region.iter().map(poly::polygon_area).sum::<f64>() / 1e18;
    let lattice = grid::descriptor(0.0, 0.0, 4e-3, 3e-3, 1e-3);
    let mesh = mesh_of(board_region.clone(), board_region, lattice);
    assert!(close(mesh.board_area_m2, outline_area, 1e-12));
    // Copper everywhere on the board: f = 1 and e = 1 wherever the board is,
    // cut cells included (fractions are of the board inside the cell).
    for i in 0..mesh.cells.len() {
        assert!(close(mesh.area_fraction(0, i), 1.0, 1e-12));
        for side in Side::ALL {
            let e = mesh.face_coverage(0, i, side);
            let board_side = mesh.cells[i].face_m[side as usize];
            assert!(if board_side > 0.0 {
                close(e, 1.0, 1e-12)
            } else {
                e == 0.0
            });
        }
    }
    // Cell (1, 1) = [1, 2] x [1, 2] mm loses [1.2, 2] x [1, 1.8]: board area
    // 1 - 0.8 * 0.8 mm^2; its low side keeps [1, 1.2] mm, its left side all.
    let c = at(&mesh, 1, 1);
    assert!(close(mesh.cells[c].area_m2, (1.0 - 0.64) * 1e-6, 1e-12));
    assert!(close(
        mesh.cells[c].face_m[Side::Low as usize],
        0.2e-3,
        1e-12
    ));
    assert!(close(
        mesh.cells[c].face_m[Side::Left as usize],
        1e-3,
        1e-12
    ));
    // The chamfered corner cell (3, 2): area 1 - 0.125 mm^2.
    let corner = at(&mesh, 3, 2);
    assert!(close(mesh.cells[corner].area_m2, 0.875e-6, 1e-12));
    assert!(close(
        mesh.cells[corner].face_m[Side::High as usize],
        0.5e-3,
        1e-12
    ));
}

#[test]
fn neighbours_cross_levels_under_two_to_one_balance() {
    let (outline, lattice) = square(3.0);
    let mut tree = Refinement::default();
    tree.split(0, 0, [1, 1]);
    tree.split(0, 1, [2, 2]);
    tree.balance(mesh::MAX_JUMP);
    let mesh = mesh_of(outline, Vec::new(), lattice);
    let mesh = ThermalMesh::build(
        &one_layer(region_of(&[rect(0.0, 0.0, 3.0 * MM, 3.0 * MM)]), Vec::new()),
        mesh.grid,
        tree,
    )
    .expect("mesh");
    let near = Neighbours::new(&mesh);
    for i in 0..mesh.cells.len() {
        for side in Side::ALL {
            for n in near.across(&mesh, i, side) {
                assert!(n.jump.abs() <= 1);
                // Reciprocal: the neighbour sees this cell across the opposite side.
                let back = near.across(&mesh, n.cell, side.opposite());
                assert!(back.iter().any(|b| b.cell == i), "cell {i} side {side:?}");
            }
        }
    }
    // Base cell (2, 1) stays whole beside the split base cell (1, 1): it
    // sees that cell's two level-1 children.
    let coarse = near.find((0, 2, 1)).expect("cell");
    let left = near.across(&mesh, coarse, Side::Left);
    assert_eq!(left.len(), 2);
    assert!(left.iter().all(|n| n.jump == 1));
    // Area and faces still close on the refined mesh.
    assert!(close(mesh.board_area_m2, 9e-6, 1e-12));
    let _ = UM;
}

#[test]
fn contrast_marks_a_half_covered_cell_beside_full_and_empty_ones() {
    let (outline, lattice) = square(3.0);
    // Copper from x = 0 to 1.45 mm: cells in column 1 are 45 % covered,
    // 55 points below their full left neighbour. (At exactly 50 % neither
    // neighbour differs by more than 50 points and nothing is marked.)
    let copper = region_of(&[rect(0.0, 0.0, 1.45 * MM, 3.0 * MM)]);
    let mesh = mesh_of(outline, copper, lattice);
    let marks = mesh::contrast_marks(&mesh);
    let expected: Vec<usize> = (0..3).map(|iy| at(&mesh, 1, iy)).collect();
    let mut marks_sorted = marks.clone();
    marks_sorted.sort_unstable();
    let mut expected_sorted = expected.clone();
    expected_sorted.sort_unstable();
    assert_eq!(marks_sorted, expected_sorted);
}

#[test]
fn the_mesh_is_deterministic() {
    let (outline, lattice) = square(4.0);
    let copper = region_of(&[
        rect(0.3 * MM, 0.3 * MM, 3.2 * MM, 0.55 * MM),
        rect(1.1 * MM, 0.2 * MM, 1.4 * MM, 3.9 * MM),
    ]);
    let board = one_layer(outline, copper);
    let build = || {
        let first = ThermalMesh::build(&board, lattice, Refinement::default()).expect("mesh");
        let marks = mesh::contrast_marks(&first);
        ThermalMesh::build(&board, lattice, mesh::split(&first, &marks)).expect("mesh")
    };
    let a = build();
    let b = build();
    assert_eq!(a, b);
    // Cells and coverage serialize identically. (The refinement tree is a
    // hash set and serializes in hash order; it compares equal above.)
    let bytes =
        |m: &ThermalMesh| serde_json::to_string(&(&m.grid, &m.cells, &m.coverage)).expect("json");
    assert_eq!(bytes(&a), bytes(&b));
}
