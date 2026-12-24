//! Electro-thermal coupling on the track-straight hand-calculation board:
//! with an isothermal board and fixed convection, the
//! coupled temperature is the fixed point `T = T_amb + P(T) / G`, where the
//! copper loss scales with `rho(T)` exactly (the load current is fixed).

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

mod support;

use board_thermal::assemble::{self, Base, Materials, Mixing};
use board_thermal::board::ThermalBoard;
use board_thermal::boundary::{Convection, FaceBoundary};
use board_thermal::electro::{self, CouplingOptions, Electric, ThermalSide};
use board_thermal::mesh::ThermalMesh;
use board_thermal::model;
use board_thermal::steady::{Environment, SteadyOptions};
use dc_grid::circuit::Solution;
use dc_grid::engine::Observer;
use dc_grid::refine::Refinement;
use dc_grid::settings::DEFAULT_CHORD_TOLERANCE_UM;
use prism_bundle::EngineBundle;
use sim_contracts::SimSetup;
use support::repo_root;

struct Quiet;

impl Observer for Quiet {
    fn stage(&mut self, _: &str) {}
    fn fraction(&mut self, _: f64, _: &str) {}
}

const AMBIENT_C: f64 = 25.0;
const H: f64 = 1.0;

/// Conductivities far above anything real (sheet conductance ~1e5 times
/// the convection): the board is isothermal to ~1e-6 of the rise, and the
/// system stays well conditioned.
fn stiff_materials(rows: usize) -> Materials {
    let stiff = Base {
        k_xy: 1e5,
        k_z: 1e5,
        rho_c: 2e6,
    };
    Materials {
        copper_k: 1e5,
        copper_rho_c: 3.45e6,
        copper: Vec::new(),
        base: vec![stiff; rows],
        plating_m: 25e-6,
        fill_k: None,
        mixing: Mixing::FaceCoverage,
    }
}

/// Fixed convection `H` on both faces, adiabatic edges.
fn convecting() -> Environment {
    let face = FaceBoundary {
        convection: Convection::Fixed { h_w_per_m2_k: H },
        emissivity: 0.0,
    };
    Environment {
        ambient_c: AMBIENT_C,
        surroundings_c: AMBIENT_C,
        top: face,
        bottom: face,
        edges: FaceBoundary::ADIABATIC,
    }
}

#[test]
fn self_heating_strip_reaches_the_closed_form_fixed_point() {
    let dir = repo_root().join("fixtures/handcalc/track-straight");
    let bytes = std::fs::read(dir.join("board.prism")).expect("bundle");
    let bundle = EngineBundle::open(&bytes).expect("open");
    let geometry = bundle.geometry().expect("geometry");
    let setup: SimSetup =
        serde_json::from_slice(&std::fs::read(dir.join("setup.json")).expect("setup"))
            .expect("json");
    let analysis = setup.analysis("dc").expect("dc");

    let board =
        ThermalBoard::from_geometry(&geometry, DEFAULT_CHORD_TOLERANCE_UM * 1e3).expect("board");
    let mesh = ThermalMesh::build(
        &board,
        model::lattice(&board).expect("lattice"),
        Refinement::default(),
    )
    .expect("mesh");
    let materials = stiff_materials(board.rows.len());
    let net = assemble::assemble(&board, &mesh, &materials).expect("net");
    let environment = convecting();
    let thermal = ThermalSide {
        board: &board,
        mesh: &mesh,
        net: &net,
        environment: &environment,
        steady: SteadyOptions {
            tolerance_k: 1e-9,
            ..SteadyOptions::default()
        },
    };
    let coupling = CouplingOptions {
        two_way: true,
        relaxation: 1.0,
        tolerance_k: 1e-7,
        voltage_tolerance: 1e-9,
        max_iterations: 100,
    };
    let electric = Electric::new(&setup, analysis, &geometry, &mut Quiet).expect("electric");
    let parts = |_: &Solution| net.network.source_w.clone();
    let coupled = electro::couple(electric, &thermal, (&parts, &[]), &coupling, &mut Quiet)
        .expect("coupled run");

    let conductor = &coupled.run.conductors[0];
    let (alpha, t0, t_run) = (
        conductor.temperature_coefficient_per_k,
        conductor.reference_temperature_c,
        conductor.board_temperature_c,
    );
    let first = coupled.passes[0];
    assert!(first.unmapped_w.abs() < 1e-12 * first.joule_w, "{first:?}");
    let g = 2.0 * H * mesh.board_area_m2;
    let c = first.joule_w / ((1.0 + alpha * (t_run - t0)) * g);
    let expected = (AMBIENT_C + c * (1.0 - alpha * t0)) / (1.0 - c * alpha);
    let last = coupled.passes.last().expect("pass");
    println!(
        "{} passes, P0 {:.6e} W, T {:.9} C, closed form {:.9} C",
        coupled.passes.len(),
        first.joule_w,
        last.max_temperature_c,
        expected
    );
    assert!(
        expected - AMBIENT_C > 5.0,
        "rise too small to test: {expected}"
    );
    let rise = expected - AMBIENT_C;
    assert!(
        ((last.max_temperature_c - AMBIENT_C) / rise - 1.0).abs() < 1e-5,
        "{} vs {expected}",
        last.max_temperature_c
    );
    // Copper loss at the fixed point is P0 rho(T)/rho(T_run).
    let k = (1.0 + alpha * (last.max_temperature_c - t0)) / (1.0 + alpha * (t_run - t0));
    assert!(
        (last.joule_w / (first.joule_w * k) - 1.0).abs() < 1e-5,
        "{last:?}"
    );
    let balance = coupled.thermal.balance.relative_error();
    // The summary's balance must close to 1e-6; this deliberately
    // stiff board (copper links ~1e7 times the cell boundary conductance)
    // sits near that, real boards near 1e-12.
    assert!(balance.abs() < 1e-6, "balance {balance:e}");
}
