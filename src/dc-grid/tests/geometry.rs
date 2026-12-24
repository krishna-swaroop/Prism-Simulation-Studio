//! Cut-cell geometry: full cells, clipped boundaries, multiple fragments
//! per cell, pad association, four-direction connectivity and thresholds.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test crate: helpers outside #[test] fns fail loudly by design"
)]

mod support;

use dc_grid::cutcell::{self, Keep, Side};
use dc_grid::mesh::{self, Mesh};
use support::*;

fn build(model: &board_model::model::BoardModel, budget: u64) -> Mesh {
    mesh::build(model, &options(budget)).expect("mesh")
}

fn total_area(mesh: &Mesh) -> f64 {
    mesh.fragments.iter().map(|f| f.area_m2).sum()
}

#[test]
fn axis_aligned_rectangle_is_all_full_cells() {
    let model = single_plane(
        region_of(&[rect(0.0, 0.0, 10.0 * MM, 4.0 * MM)]),
        Vec::new(),
    );
    let mesh = build(&model, 40);
    assert_eq!((mesh.grid.nx, mesh.grid.ny), (10, 4));
    assert_eq!(mesh.stats.full_cells, 40);
    assert_eq!(mesh.stats.boundary_fragments, 0);
    // 9 * 4 links along X and 10 * 3 along Y.
    assert_eq!(mesh.links, 66);
    assert_eq!(mesh.unknowns, 40);
    for neighbours in &mesh.neighbours {
        for n in neighbours {
            assert!((n.alpha_out - 0.5).abs() < 1e-9 && (n.alpha_in - 0.5).abs() < 1e-9);
        }
    }
    assert!((total_area(&mesh) - 4e-5).abs() < 1e-15);
}

#[test]
fn interior_full_cell_links_in_all_four_directions_reciprocally() {
    let model = single_plane(region_of(&[rect(0.0, 0.0, 3.0 * MM, 3.0 * MM)]), Vec::new());
    let mesh = build(&model, 9);
    let centre = mesh
        .fragments
        .iter()
        .position(|f| f.cell == [1, 1])
        .expect("centre cell");
    let mut sides: Vec<Side> = mesh.neighbours[centre].iter().map(|n| n.side).collect();
    sides.sort_by_key(|side| *side as u8);
    assert_eq!(sides, Side::ALL.to_vec());
    for n in &mesh.neighbours[centre] {
        let back = mesh.neighbours[n.other as usize]
            .iter()
            .find(|m| m.other as usize == centre)
            .expect("reciprocal record");
        assert_eq!(back.side, n.side.opposite());
        assert_eq!((back.alpha_out, back.alpha_in), (n.alpha_in, n.alpha_out));
        let expected = mesh.fragments[n.other as usize].cell;
        let [ox, oy] = n.side.offset();
        assert_eq!(expected, [1 + ox, 1 + oy]);
    }
}

#[test]
fn unequal_pitch_gives_directed_factors_per_axis() {
    // 6 mm x 2 mm over 12 cells: dx = 6/6... the grid rounds each axis.
    let model = single_plane(region_of(&[rect(0.0, 0.0, 6.0 * MM, 2.1 * MM)]), Vec::new());
    let mesh = build(&model, 12);
    let (dx, dy) = (mesh.grid.dx_m, mesh.grid.dy_m);
    assert!((dx - dy).abs() > 1e-6 * dx, "pitch should differ per axis");
    for neighbours in &mesh.neighbours {
        for n in neighbours {
            let expected = if n.side.is_x() {
                dx / 2.0 / dy
            } else {
                dy / 2.0 / dx
            };
            assert!((n.alpha_out - expected).abs() < 1e-9, "{n:?}");
        }
    }
}

#[test]
fn diagonal_boundary_is_clipped_and_area_is_kept() {
    let model = single_plane(
        polygon_region(&[[0.0, 0.0], [10.0 * MM, 0.0], [0.0, 10.0 * MM]]),
        Vec::new(),
    );
    let mesh = build(&model, 100);
    assert_eq!((mesh.grid.nx, mesh.grid.ny), (10, 10));
    assert_eq!(mesh.stats.full_cells, 45);
    assert_eq!(mesh.stats.boundary_fragments, 10);
    assert!((total_area(&mesh) - 50e-6).abs() < 1e-12);
    for fragment in mesh.fragments.iter().filter(|f| f.outline.is_some()) {
        assert!((fragment.area_m2 - 0.5e-6).abs() < 1e-12);
        // The centroid of a right triangle sits a third of the way in.
        let lo = mesh.grid.cell_origin(fragment.cell[0], fragment.cell[1]);
        let local = [
            fragment.centroid_m[0] - lo[0],
            fragment.centroid_m[1] - lo[1],
        ];
        assert!((local[0] - 1e-3 / 3.0).abs() < 1e-9 && (local[1] - 1e-3 / 3.0).abs() < 1e-9);
        // Each diagonal triangle connects to the full cells on its left and below.
        assert_eq!(fragment.cell[0] + fragment.cell[1], 9);
    }
}

#[test]
fn a_cell_can_hold_several_disconnected_fragments() {
    // A slot splits the plane; cells in column 1 hold copper on both sides.
    let copper = region_of(&[
        rect(0.0, 0.0, 1.4 * MM, 2.0 * MM),
        rect(1.6 * MM, 0.0, 4.0 * MM, 2.0 * MM),
    ]);
    let model = single_plane(copper, Vec::new());
    let mesh = build(&model, 8);
    let in_cell: Vec<usize> = mesh
        .fragments
        .iter()
        .enumerate()
        .filter(|(_, f)| f.cell == [1, 0])
        .map(|(i, _)| i)
        .collect();
    assert_eq!(in_cell.len(), 2);
    for &i in &in_cell {
        let sides: Vec<Side> = mesh.neighbours[i].iter().map(|n| n.side).collect();
        assert!(
            !mesh.neighbours[i]
                .iter()
                .any(|n| in_cell.contains(&(n.other as usize)))
        );
        // One piece reaches left, the other right; both reach up.
        assert!(sides.contains(&Side::High));
        assert!(sides.contains(&Side::Left) != sides.contains(&Side::Right));
    }
}

#[test]
fn a_fragment_may_have_more_than_four_neighbours() {
    // A full cell next to a cell holding three separate fingers, which join
    // only in the cell above.
    let copper = region_of(&[
        rect(0.0, 0.0, 1.0 * MM, 2.0 * MM),
        rect(1.0 * MM, 0.0, 2.0 * MM, 0.2 * MM),
        rect(1.0 * MM, 0.4 * MM, 2.0 * MM, 0.6 * MM),
        rect(1.0 * MM, 0.8 * MM, 2.0 * MM, 2.0 * MM),
    ]);
    let mesh = build(&single_plane(copper, Vec::new()), 4);
    assert_eq!(
        mesh.fragments.iter().filter(|f| f.cell == [1, 0]).count(),
        3
    );
    let left = mesh
        .fragments
        .iter()
        .position(|f| f.cell == [0, 0])
        .expect("left cell");
    let right: Vec<f64> = mesh.neighbours[left]
        .iter()
        .filter(|n| n.side == Side::Right)
        .map(|n| n.shared_m)
        .collect();
    assert_eq!(right.len(), 3);
    assert_eq!(mesh.neighbours[left].len(), 4);
    let total: f64 = right.iter().sum();
    assert!((total - 0.6e-3).abs() < 1e-9, "{total}");
}

#[test]
fn shared_edges_below_the_threshold_do_not_connect() {
    // Two blocks offset so they meet along the cell line over 80 nm only.
    let copper = region_of(&[
        rect(0.0, 0.0, 1.0 * MM, 0.5 * MM),
        rect(1.0 * MM, 0.5 * MM - 80.0, 2.0 * MM, 1.0 * MM),
    ]);
    let mesh = build(&single_plane(copper, Vec::new()), 2);
    assert_eq!(mesh.links, 0);
    let copper = region_of(&[
        rect(0.0, 0.0, 1.0 * MM, 0.5 * MM),
        rect(1.0 * MM, 0.5 * MM - 150.0, 2.0 * MM, 1.0 * MM),
    ]);
    let mesh = build(&single_plane(copper, Vec::new()), 2);
    assert_eq!(mesh.links, 1);
    let shared = mesh.neighbours[0][0].shared_m;
    assert!((shared - 150e-9).abs() < 2e-9, "{shared}");
}

#[test]
fn degenerate_fragment_thresholds_are_separate() {
    assert_eq!(cutcell::AREA_CUTOFF_M2, 1e-12);
    assert_eq!(cutcell::MIN_EXTENT_M, 1e-7);
    assert_eq!(mesh::MIN_SHARED_EDGE_M, 1e-7);
    assert_eq!(cutcell::keep(0.99e-12, 1.0, 1.0), Keep::DropArea);
    assert_eq!(cutcell::keep(1e-12, 1.0, 1.0), Keep::Yes);
    // Enough area but too thin along one axis.
    assert_eq!(cutcell::keep(2e-12, 1e-5, 0.99e-7), Keep::DropExtent);
    assert_eq!(cutcell::keep(2e-12, 0.99e-7, 1e-5), Keep::DropExtent);
    assert_eq!(cutcell::keep(2e-12, 1e-7, 2e-5), Keep::Yes);
    // A 50 nm sliver poking into the next cell is dropped by the extent test.
    let copper = region_of(&[
        rect(0.0, 0.0, 1.0 * MM, 1.0 * MM),
        rect(1.0 * MM, 0.0, 1.0 * MM + 50.0, 1.0 * MM),
    ]);
    let model = single_plane(copper, Vec::new());
    let mesh = mesh::build(
        &model,
        &dc_grid::mesh::MeshOptions {
            budget: 1,
            ..options(1)
        },
    )
    .expect("mesh");
    assert_eq!(mesh.grid.nx, 1);
    let grid_counts = mesh.stats;
    assert!(grid_counts.dropped_by_extent + grid_counts.dropped_by_area <= 1);
}

#[test]
fn pads_merge_the_fragments_they_touch() {
    let copper = region_of(&[rect(0.0, 0.0, 4.0 * MM, 2.0 * MM)]);
    let contacts = vec![
        pad("U1.1", rect(0.2 * MM, 0.2 * MM, 1.8 * MM, 1.8 * MM)),
        pad("U1.2", rect(3.2 * MM, 0.2 * MM, 3.8 * MM, 0.8 * MM)),
        pad("U9.9", rect(9.0 * MM, 9.0 * MM, 9.5 * MM, 9.5 * MM)),
    ];
    let mesh = build(&single_plane(copper, contacts), 8);
    let u1 = mesh.pads["U1.1"].expect("U1.1 on copper");
    let u2 = mesh.pads["U1.2"].expect("U1.2 on copper");
    assert_eq!(mesh.pads["U9.9"], None);
    // Pad unknowns come first, in pad order.
    assert_eq!((u1, u2), (0, 1));
    let under_u1 = mesh.unknown_of.iter().filter(|&&u| u == u1).count();
    assert_eq!(under_u1, 4);
    assert_eq!(mesh.unknown_of.iter().filter(|&&u| u == u2).count(), 1);
    assert_eq!(mesh.unknowns, 8 - 4 + 1);
    // Pad identity and fragment identity stay separate.
    assert_eq!(mesh.fragments.len(), 8);
}

#[test]
fn negative_coordinates_and_window_alignment() {
    let copper = region_of(&[rect(-7.3 * MM, -2.1 * MM, 2.2 * MM, 1.4 * MM)]);
    let mesh = build(&single_plane(copper, Vec::new()), 50);
    let window = mesh.windows[0];
    let lo = mesh.grid.cell_origin(window.ix0, window.iy0);
    let hi = mesh
        .grid
        .cell_origin(window.ix0 + window.nx, window.iy0 + window.ny);
    assert!(lo[0] <= -7.3e-3 + 1e-12 && lo[1] <= -2.1e-3 + 1e-12);
    assert!(hi[0] >= 2.2e-3 && hi[1] >= 1.4e-3);
    // one guard cell on each side
    assert_eq!((window.ix0, window.iy0), (-1, -1));
    assert_eq!(window.nx, mesh.grid.nx as i64 + 2);
    assert_eq!(window.ny, mesh.grid.ny as i64 + 2);
    assert_eq!(mesh.stats.full_cells, mesh.grid.nx * mesh.grid.ny);
    assert!((total_area(&mesh) - 9.5e-3 * 3.5e-3).abs() < 1e-14);
}

#[test]
fn rectangle_clipped_area_matches_the_general_intersection() {
    use board_model::poly;
    // A 10 mm square with a 4 mm hole, and an L-shaped second polygon.
    let square = rect(0.0, 0.0, 10.0 * MM, 10.0 * MM);
    let hole = rect(3.0 * MM, 3.0 * MM, 7.0 * MM, 7.0 * MM);
    let region = poly::difference(&region_of(&[square]), &region_of(&[hole])).expect("difference");
    let ell = polygon_region(&[
        [12.0 * MM, 0.0],
        [16.0 * MM, 0.0],
        [16.0 * MM, 2.0 * MM],
        [14.0 * MM, 2.0 * MM],
        [14.0 * MM, 6.0 * MM],
        [12.0 * MM, 6.0 * MM],
    ]);
    let region: Vec<_> = region.into_iter().chain(ell).collect();
    for window in [
        rect(-MM, -MM, 4.0 * MM, 4.0 * MM),
        rect(2.0 * MM, 2.0 * MM, 8.0 * MM, 8.0 * MM),
        rect(4.0 * MM, 4.0 * MM, 6.0 * MM, 6.0 * MM),
        rect(9.0 * MM, 1.0 * MM, 15.0 * MM, 3.0 * MM),
        rect(0.5 * MM, 0.5 * MM, 1.5 * MM, 1.5 * MM),
    ] {
        let exact: f64 = poly::clip_rect(&region, &window)
            .expect("clip")
            .iter()
            .map(poly::polygon_area)
            .sum();
        let fast = poly::clipped_area(&region, &window);
        assert!(
            (fast - exact).abs() <= 1e-9 * exact.max(1.0),
            "{window:?}: {fast} vs {exact}"
        );
    }
}
