//! Adaptive refinement indicators: footprint resolution reached in a few
//! passes with the tree 2:1 balanced, and the recovered-gradient jump zero
//! on a linear field and `2 c h^2` on `T = c x^2`.

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;

use board_thermal::adaptive::{self, AdaptSettings, Solved};
use board_thermal::assemble::{self, Base, Materials, Mixing};
use board_thermal::board::{ThermalBarrel, ThermalBoard};
use board_thermal::mesh::{self, Neighbours, ThermalMesh};
use board_thermal::stack::RowKind;
use dc_grid::cutcell::Side;
use dc_grid::grid;
use dc_grid::refine::Refinement;
use support::{MM, one_layer, rect, region_of, row};

fn board() -> ThermalBoard {
    let outline = region_of(&[rect(0.0, 0.0, 20.0 * MM, 20.0 * MM)]);
    ThermalBoard {
        rows: vec![row("core", RowKind::Dielectric, 1.6e-3)],
        copper: vec![Vec::new()],
        outline,
        ..ThermalBoard::default()
    }
}

fn materials() -> Materials {
    Materials {
        copper_k: 400.0,
        copper_rho_c: 3.4e6,
        copper: Vec::new(),
        base: vec![Base {
            k_xy: 0.3,
            k_z: 0.3,
            rho_c: 2e6,
        }],
        plating_m: 25e-6,
        fill_k: None,
        mixing: Mixing::FaceCoverage,
    }
}

fn settings() -> AdaptSettings {
    AdaptSettings {
        max_passes: 10,
        max_cells: 100_000,
        min_cells_across_footprint: 4,
        source_power_fraction: None,
        gradient_tolerance_k: None,
        bridge_fraction: None,
        contrast: false,
        bulk_fraction: None,
    }
}

fn mesh_on(b: &ThermalBoard, refinement: Refinement) -> ThermalMesh {
    let lattice = grid::descriptor(0.0, 0.0, 20e-3, 20e-3, 2e-3);
    ThermalMesh::build(b, lattice, refinement).expect("mesh")
}

#[test]
fn footprints_are_resolved_and_the_tree_stays_balanced() {
    let b = board();
    let footprint = [7.3e-3, 8.1e-3, 10.3e-3, 10.1e-3]; // 3 x 2 mm
    let mut mesh = mesh_on(&b, Refinement::default());
    for _ in 0..10 {
        let net = assemble::assemble(&b, &mesh, &materials()).expect("net");
        let zeros = vec![0.0; net.network.nodes];
        let solved = Solved {
            net: &net,
            temperature_c: &zeros,
            heat_w: &zeros,
            footprints: &[footprint],
        };
        match adaptive::next(&mesh, &solved, &settings()) {
            (Some(r), _) => mesh = mesh_on(&b, r),
            (None, _) => break,
        }
    }
    // 2 mm short side over 4 cells: 0.5 mm or finer wherever it overlaps.
    for c in &mesh.cells {
        let g = mesh.grid.at(c.level);
        let x = g.origin_x_m + c.cell[0] as f64 * g.dx_m;
        let y = g.origin_y_m + c.cell[1] as f64 * g.dy_m;
        let inside = x < footprint[2]
            && footprint[0] < x + g.dx_m
            && y < footprint[3]
            && footprint[1] < y + g.dy_m;
        if inside {
            assert!(
                g.dx_m <= 0.5e-3 * (1.0 + 1e-9),
                "cell {:?} at level {}",
                c.cell,
                c.level
            );
        }
    }
    let near = Neighbours::new(&mesh);
    for i in 0..mesh.cells.len() {
        for side in Side::ALL {
            assert!(
                near.across(&mesh, i, side)
                    .iter()
                    .all(|n| n.jump.abs() <= 1)
            );
        }
    }
}

#[test]
fn gradient_jump_is_zero_on_a_linear_field_and_2ch2_on_a_parabola() {
    let b = board();
    let mesh = mesh_on(&b, Refinement::default());
    let net = assemble::assemble(&b, &mesh, &materials()).expect("net");
    let centre = |i: usize| {
        let c = &mesh.cells[i];
        let g = mesh.grid.at(c.level);
        g.origin_x_m + (c.cell[0] as f64 + 0.5) * g.dx_m
    };
    let linear: Vec<f64> = (0..net.network.nodes)
        .map(|i| 25.0 + 1e3 * centre(i))
        .collect();
    let zeros = vec![0.0; net.network.nodes];
    let s = |t: &[f64]| {
        adaptive::gradient_marks(
            &mesh,
            &Solved {
                net: &net,
                temperature_c: t,
                heat_w: &zeros,
                footprints: &[],
            },
            1e-9,
        )
    };
    assert!(s(&linear).is_empty(), "{:?}", s(&linear));
    let c = 5e4; // K/m^2
    let parabola: Vec<f64> = (0..net.network.nodes)
        .map(|i| c * centre(i).powi(2))
        .collect();
    let h: f64 = 2e-3;
    let jump = 2.0 * c * h * h; // 0.4 K
    let at = |tol: f64| {
        adaptive::gradient_marks(
            &mesh,
            &Solved {
                net: &net,
                temperature_c: &parabola,
                heat_w: &zeros,
                footprints: &[],
            },
            tol,
        )
        .len()
    };
    // Interior columns (8 of 10 along x, all 10 along y) carry the jump.
    assert_eq!(at(jump * 0.999), 80);
    assert_eq!(at(jump * 1.001), 0);
}

#[test]
fn bulk_marking_takes_the_largest_indicators_up_to_the_share() {
    let eta = [0.1, 3.0, 0.2, 2.0, 1.0, 0.05];
    // Squares: 9, 4, 1, ... of 14.0525: half needs only the 3.0.
    assert_eq!(adaptive::bulk_marks(&eta, 0.5, 0.0), vec![1]);
    assert_eq!(adaptive::bulk_marks(&eta, 0.9, 0.0), vec![1, 3]);
    // Within the tolerance a cell is never marked.
    assert_eq!(adaptive::bulk_marks(&eta, 1.0, 1.5), vec![1, 3]);
}

/// Net heat into each node from the in-plane couplings under `t`, W.
fn residual(net: &board_thermal::network::Network, t: &[f64]) -> Vec<f64> {
    let mut r = vec![0.0; net.nodes];
    for l in net.links.iter().chain(&net.corrections) {
        let q = l.conductance_w_per_k * (t[l.b] - t[l.a]);
        r[l.a] += q;
        r[l.b] -= q;
    }
    r
}

#[test]
fn hanging_faces_carry_a_linear_field_exactly() {
    let b = board();
    let coarse = mesh_on(&b, Refinement::default());
    // Split a 2 x 2 block in the middle: eight hanging faces around it.
    let block: Vec<usize> = (0..coarse.cells.len())
        .filter(|&i| {
            let c = coarse.cells[i].cell;
            (4..6).contains(&c[0]) && (4..6).contains(&c[1])
        })
        .collect();
    let mesh = mesh_on(&b, mesh::split(&coarse, &block));
    let net = assemble::assemble(&b, &mesh, &materials()).expect("net");
    assert!(!net.network.corrections.is_empty());
    let near = Neighbours::new(&mesh);
    let interior: Vec<usize> = (0..mesh.cells.len())
        .filter(|&i| {
            Side::ALL
                .iter()
                .all(|&s| !near.across(&mesh, i, s).is_empty())
        })
        .collect();
    let centre = |i: usize| {
        let c = &mesh.cells[i];
        let g = mesh.grid.at(c.level);
        [
            g.origin_x_m + (c.cell[0] as f64 + 0.5) * g.dx_m,
            g.origin_y_m + (c.cell[1] as f64 + 0.5) * g.dy_m,
        ]
    };
    for axis in 0..2 {
        let t: Vec<f64> = (0..net.network.nodes)
            .map(|i| 25.0 + 1e3 * centre(i)[axis])
            .collect();
        let r = residual(&net.network, &t);
        // Scale: one coarse face's flux, k t c = 0.3 * 1.6e-3 * 1e3.
        let worst = interior.iter().map(|&i| r[i].abs()).fold(0.0, f64::max);
        assert!(worst < 1e-9 * 0.48, "axis {axis}: residual {worst:e} W");
    }
    // Without the corrections the fine cells see the coarse cell off their
    // normal: a tangential field leaves a residual.
    let bare = board_thermal::network::Network {
        corrections: Vec::new(),
        ..net.network.clone()
    };
    let t: Vec<f64> = (0..net.network.nodes).map(|i| 1e3 * centre(i)[1]).collect();
    let r = residual(&bare, &t);
    assert!(interior.iter().any(|&i| r[i].abs() > 1e-5));
}

/// Heat along copper with a 0.3 mm gap inside 2 mm cells: the cells holding
/// the gap are marked, and none are in unbroken copper.
#[test]
fn a_gap_the_heat_crosses_inside_a_cell_is_marked() {
    let outline = region_of(&[rect(0.0, 0.0, 20.0 * MM, 20.0 * MM)]);
    let split = region_of(&[
        rect(0.0, 0.0, 10.9 * MM, 20.0 * MM),
        rect(11.2 * MM, 0.0, 20.0 * MM, 20.0 * MM),
    ]);
    let marked = |copper| {
        let b = one_layer(outline.clone(), copper);
        let mesh = mesh_on(&b, Refinement::default());
        let mut m = materials();
        m.base.push(m.base[0]);
        let net = assemble::assemble(&b, &mesh, &m).expect("net");
        let along: Vec<f64> = (0..net.network.nodes)
            .map(|n| mesh.cells[n % net.cells].cell[0] as f64)
            .collect();
        let mut heat_w = vec![0.0; net.network.nodes];
        heat_w[0] = 1.0;
        let solved = Solved {
            net: &net,
            temperature_c: &along,
            heat_w: &heat_w,
            footprints: &[],
        };
        let marks = adaptive::bridge_marks(&mesh, &solved, 0.002);
        marks
            .iter()
            .map(|&i| mesh.cells[i].cell[0])
            .collect::<Vec<_>>()
    };
    assert_eq!(marked(split), vec![5; 10]);
    assert!(marked(outline.clone()).is_empty());
}

/// Cells far smaller than a drill: the barrel still meets the pad's copper
/// round the hole, not the empty cell at its centre.
#[test]
fn a_barrel_holds_on_to_its_pad_in_cells_smaller_than_the_drill() {
    let circle = |r: f64, turn: f64| -> Vec<[f64; 2]> {
        (0..64)
            .map(|k| turn * f64::from(k) * std::f64::consts::TAU / 64.0)
            .map(|a| [10.0 * MM + r * a.cos(), 10.0 * MM + r * a.sin()])
            .collect()
    };
    let ring = |inner: f64, outer: f64| vec![vec![circle(outer, 1.0), circle(inner, -1.0)]];
    let (drill, pad) = (0.15 * MM, 0.5 * MM);
    let mut b = one_layer(
        region_of(&[rect(0.0, 0.0, 20.0 * MM, 20.0 * MM)]),
        ring(drill, pad),
    );
    b.barrels.push(ThermalBarrel {
        hole: 1,
        net_key: "N".into(),
        wall: ring(drill, drill + 1e3),
        center_m: [10e-3, 10e-3],
        radius_m: 0.15e-3,
        plating_m: None,
        filled: false,
        rows: vec![(0, 0.0), (1, 0.8e-3)],
    });
    let mut mesh = mesh_on(&b, Refinement::default());
    for per_side in [2, 4, 8, 16] {
        let hole = [9.85e-3, 9.85e-3, 10.15e-3, 10.15e-3];
        while let marks = adaptive::footprint_marks(&mesh, &[hole], per_side)
            && !marks.is_empty()
        {
            mesh = mesh_on(&b, mesh::split(&mesh, &marks));
        }
        let cells = assemble::barrel_cells(&mesh, &Neighbours::new(&mesh), &b.barrels[0]);
        let cells = cells.expect("cells");
        let shares: f64 = cells.iter().map(|c| c.1).sum();
        assert!((shares - 1.0).abs() < 1e-12);
        let copper = |c: &(usize, f64)| mesh.area_fraction(0, c.0) > 0.0;
        assert!(
            cells.iter().all(copper),
            "{per_side} cells across the drill"
        );
    }
}
