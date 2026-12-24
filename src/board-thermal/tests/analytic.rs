//! Analytic checks of the assembled network and the steady solve:
//! a layered slab, a fin, a point source on a convecting plate (Bessel
//! K0), radiation-only equilibrium, and the energy balance of each.

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;

use board_thermal::assemble::{self, Base, Materials, Mixing};
use board_thermal::board::ThermalBoard;
use board_thermal::boundary::{Convection, FaceBoundary, KELVIN_OFFSET, SIGMA_W_PER_M2_K4};
use board_thermal::mesh::ThermalMesh;
use board_thermal::stack::RowKind;
use board_thermal::steady::{self, Environment, SteadyOptions};
use dc_grid::grid;
use dc_grid::refine::Refinement;
use support::{bessel_k0, rect, region_of, row};

const AMBIENT_C: f64 = 25.0;

fn fixed(h: f64) -> FaceBoundary {
    FaceBoundary {
        convection: Convection::Fixed { h_w_per_m2_k: h },
        emissivity: 0.0,
    }
}

fn environment(top: FaceBoundary, bottom: FaceBoundary) -> Environment {
    Environment {
        ambient_c: AMBIENT_C,
        surroundings_c: AMBIENT_C,
        top,
        bottom,
        edges: FaceBoundary::ADIABATIC,
    }
}

fn materials(base: Vec<Base>) -> Materials {
    Materials {
        copper_k: 400.0,
        copper_rho_c: 3.45e6,
        copper: Vec::new(),
        base,
        plating_m: 25e-6,
        fill_k: None,
        mixing: Mixing::FaceCoverage,
    }
}

/// A rectangular board of dielectric rows `(thickness, k)` meshed at
/// `pitch_m`.
fn plate(w_m: f64, h_m: f64, rows: &[(f64, f64)], pitch_m: f64) -> (ThermalBoard, ThermalMesh) {
    let mut board = ThermalBoard {
        outline: region_of(&[rect(0.0, 0.0, w_m * 1e9, h_m * 1e9)]),
        ..ThermalBoard::default()
    };
    for (i, &(t, _)) in rows.iter().enumerate() {
        board
            .rows
            .push(row(&format!("d{i}"), RowKind::Dielectric, t));
        board.copper.push(Vec::new());
    }
    let lattice = grid::descriptor(0.0, 0.0, w_m, h_m, pitch_m);
    let mesh = ThermalMesh::build(&board, lattice, Refinement::default()).expect("mesh");
    (board, mesh)
}

fn bases(rows: &[(f64, f64)]) -> Vec<Base> {
    rows.iter()
        .map(|&(_, k)| Base {
            k_xy: k,
            k_z: k,
            rho_c: 2.0e6,
        })
        .collect()
}

fn options() -> SteadyOptions {
    SteadyOptions {
        tolerance_k: 1e-9,
        max_iterations: 100,
        ..SteadyOptions::default()
    }
}

#[test]
fn layered_slab_with_convection_and_generation() {
    let rows = [(0.4e-3, 0.3), (1.2e-3, 0.8)];
    let (h_top, h_bottom, q_w_per_m2) = (12.0, 7.0, 500.0);
    let (board, mesh) = plate(3e-3, 3e-3, &rows, 1e-3);
    let net = assemble::assemble(&board, &mesh, &materials(bases(&rows))).expect("net");
    let mut source = vec![0.0; net.network.nodes];
    for cell in 0..net.cells {
        source[net.node(0, cell)] = q_w_per_m2 * mesh.cells[cell].area_m2;
    }
    let env = environment(fixed(h_top), fixed(h_bottom));
    let s = steady::solve_with(&net.network, &env, &source, (None, &mut None), &options())
        .expect("solve");
    // Per unit area: heat enters at the middle of row 0.
    let (t0, k0) = rows[0];
    let (t1, k1) = rows[1];
    let up = t0 / (2.0 * k0) + 1.0 / h_top;
    let down = t0 / (2.0 * k0) + t1 / k1 + 1.0 / h_bottom;
    let rise = q_w_per_m2 * up * down / (up + down);
    for cell in 0..net.cells {
        let t = s.temperature_c[net.node(0, cell)];
        assert!(((t - AMBIENT_C) / rise - 1.0).abs() < 1e-9, "{t} vs {rise}");
    }
    assert!(s.balance.relative_error().abs() < 1e-9, "{:?}", s.balance);
}

#[test]
fn fin_with_fixed_root_and_convecting_faces() {
    let (length, width, t, k, h) = (0.1, 2e-3, 1e-3, 20.0, 25.0);
    let pitch = 0.5e-3;
    let (board, mesh) = plate(length, width, &[(t, k)], pitch);
    let mut net = assemble::assemble(&board, &mesh, &materials(bases(&[(t, k)]))).expect("net");
    let root = 50.0;
    for (cell, c) in mesh.cells.iter().enumerate() {
        if c.cell[0] == 0 {
            // Half a cell of conduction from the root face to the node.
            let g = k * t * pitch / (0.5 * pitch);
            net.network.tie(net.node(0, cell), g, AMBIENT_C + root);
        }
    }
    let env = environment(fixed(h), fixed(h));
    let source = vec![0.0; net.network.nodes];
    let s = steady::solve_with(&net.network, &env, &source, (None, &mut None), &options())
        .expect("solve");
    let m = (2.0 * h / (k * t)).sqrt();
    let mut worst = 0.0f64;
    for (cell, c) in mesh.cells.iter().enumerate() {
        let x = (c.cell[0] as f64 + 0.5) * pitch;
        let exact = root * (m * (length - x)).cosh() / (m * length).cosh();
        let got = s.temperature_c[net.node(0, cell)] - AMBIENT_C;
        worst = worst.max((got - exact).abs() / root);
    }
    assert!(worst < 1e-4, "fin error {worst:e} of the root rise");
    assert!(s.balance.relative_error().abs() < 1e-9, "{:?}", s.balance);
}

#[test]
fn point_source_on_a_convecting_plate_follows_k0() {
    let (t, k, h, power) = (1e-3, 50.0, 10.0, 1.0);
    let pitch = 2e-3;
    let n = 201.0;
    let (board, mesh) = plate(n * pitch, n * pitch, &[(t, k)], pitch);
    let net = assemble::assemble(&board, &mesh, &materials(bases(&[(t, k)]))).expect("net");
    let centre = (n as i64) / 2;
    let mut source = vec![0.0; net.network.nodes];
    let at = |ix: i64| {
        mesh.cells
            .iter()
            .position(|c| c.cell == [ix, centre])
            .expect("cell")
    };
    source[net.node(0, at(centre))] = power;
    let env = environment(fixed(h), fixed(h));
    let s = steady::solve_with(&net.network, &env, &source, (None, &mut None), &options())
        .expect("solve");
    let lambda = (k * t / (2.0 * h)).sqrt();
    for steps in [8, 12, 20, 40] {
        let r = steps as f64 * pitch;
        let exact = power / (2.0 * std::f64::consts::PI * k * t) * bessel_k0(r / lambda);
        let got = s.temperature_c[net.node(0, at(centre + steps))] - AMBIENT_C;
        assert!(
            (got / exact - 1.0).abs() < 0.01,
            "r = {r}: {got} vs {exact}"
        );
    }
    assert!(s.balance.relative_error().abs() < 1e-9, "{:?}", s.balance);
}

#[test]
fn radiation_only_plate_reaches_stefan_boltzmann_equilibrium() {
    let (t, k, eps, power) = (1.6e-3, 400.0, 0.9, 2.0);
    let (board, mesh) = plate(0.05, 0.05, &[(t, k)], 5e-3);
    let net = assemble::assemble(&board, &mesh, &materials(bases(&[(t, k)]))).expect("net");
    let area: f64 = mesh.cells.iter().map(|c| c.area_m2).sum();
    let mut source = vec![0.0; net.network.nodes];
    for cell in 0..net.cells {
        source[net.node(0, cell)] = power * mesh.cells[cell].area_m2 / area;
    }
    let radiating = FaceBoundary {
        convection: Convection::None,
        emissivity: eps,
    };
    let env = environment(radiating, radiating);
    let s = steady::solve_with(&net.network, &env, &source, (None, &mut None), &options())
        .expect("solve");
    let sink = AMBIENT_C + KELVIN_OFFSET;
    let surface = (sink.powi(4) + power / (2.0 * area * eps * SIGMA_W_PER_M2_K4)).powf(0.25);
    // The node sits half a row below each face.
    let inner = power / 2.0 / (2.0 * k * area / t);
    let expected = surface - KELVIN_OFFSET + inner;
    for v in &s.temperature_c {
        assert!((v - expected).abs() < 1e-6, "{v} vs {expected}");
    }
    assert!(s.balance.relative_error().abs() < 1e-9, "{:?}", s.balance);
}

#[test]
fn split_rows_keep_the_one_dimensional_series_exact() {
    let rows = [(0.4e-3, 0.3), (1.2e-3, 0.8)];
    let (h_top, h_bottom, q_w_per_m2) = (12.0, 7.0, 500.0);
    let (board, _) = plate(3e-3, 3e-3, &rows, 1e-3);
    let board = board.split_graded(0.1e-3, 1.5);
    let lattice = grid::descriptor(0.0, 0.0, 3e-3, 3e-3, 1e-3);
    let mesh = ThermalMesh::build(&board, lattice, Refinement::default()).expect("mesh");
    let first = board.rows.iter().filter(|r| r.key.ends_with("#0")).count();
    assert_eq!(first, 2, "both rows are split");
    let mut layer = 0;
    let split: Vec<(f64, f64)> = board
        .rows
        .iter()
        .enumerate()
        .map(|(i, r)| {
            layer += usize::from(i > 0 && r.key.ends_with("#0"));
            (r.thickness_m, rows[layer].1)
        })
        .collect();
    let net = assemble::assemble(&board, &mesh, &materials(bases(&split))).expect("net");
    let mut source = vec![0.0; net.network.nodes];
    for cell in 0..net.cells {
        source[net.node(0, cell)] = q_w_per_m2 * mesh.cells[cell].area_m2;
    }
    let env = environment(fixed(h_top), fixed(h_bottom));
    let s = steady::solve_with(&net.network, &env, &source, (None, &mut None), &options())
        .expect("solve");
    // Heat enters at the middle of the first sub-row.
    let ((t0, k0), (t1, k1)) = (rows[0], rows[1]);
    let depth = board.rows[0].thickness_m / 2.0;
    let up = depth / k0 + 1.0 / h_top;
    let down = (t0 - depth) / k0 + t1 / k1 + 1.0 / h_bottom;
    let rise = q_w_per_m2 * up * down / (up + down);
    for cell in 0..net.cells {
        let t = s.temperature_c[net.node(0, cell)];
        assert!(((t - AMBIENT_C) / rise - 1.0).abs() < 1e-9, "{t} vs {rise}");
    }
}

#[test]
fn thick_dielectrics_split_into_rows_that_grow_from_both_faces() {
    let rows = [(35e-6, 400.0), (1.51e-3, 0.3), (35e-6, 400.0)];
    let (board, _) = plate(3e-3, 3e-3, &rows, 1e-3);
    let split = board.split_graded(0.1e-3, 2.0);
    let core: Vec<f64> = split.rows[1..split.rows.len() - 1]
        .iter()
        .map(|r| r.thickness_m)
        .collect();
    // The plate's rows are all laminate: the 35 um rows stay whole.
    assert_eq!(core.len(), 8, "{core:?}");
    assert!((core.iter().sum::<f64>() - 1.51e-3).abs() < 1e-15);
    assert!(core[0] <= 0.1e-3);
    for k in 0..3 {
        assert!((core[k + 1] / core[k] - 2.0).abs() < 1e-12);
        assert!((core[k] - core[7 - k]).abs() < 1e-15);
    }
    // Rows already within the limit stay whole.
    assert_eq!(board.split_graded(2e-3, 2.0).rows.len(), 3);
}
