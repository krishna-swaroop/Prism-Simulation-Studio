//! Adaptive refinement against the exact via-spreading drop, and the
//! bookkeeping of a refined mesh: fragment powers still add up to the loss.

#![allow(
    clippy::expect_used,
    reason = "integration test crate: helpers fail loudly by design"
)]

mod support;

use dc_grid::adapt::{self, Options};
use dc_grid::circuit::{self, Problem, Solution};
use dc_grid::error::EngineError;
use dc_grid::mesh::{Mesh, MeshOptions, PadAssociation, ViaContact};
use dc_grid::post;
use dc_grid::solve::FaerCholesky;
use support::cases::{self, Case};
use support::study;

fn options(budget: u64) -> MeshOptions {
    MeshOptions {
        budget,
        accuracy_level: 16,
        pads: PadAssociation::Touch,
        vias: ViaContact::Wall,
        contact: dc_grid::mesh::PadContact::Ideal,
    }
}

fn solver(case: &Case) -> impl Fn(&Mesh) -> Result<Solution, EngineError> + '_ {
    move |mesh: &Mesh| {
        circuit::solve(
            &Problem {
                model: &case.model,
                mesh,
                electrics: &case.electrics,
                plating: case.plating,
                supplies: &case.supplies,
                draws: &case.draws,
                couplings: &[],
                pin_resistance_ohm: cases::PIN_OHM,
                drop_floating_islands: true,
                scale: None,
            },
            &FaerCholesky,
        )
    }
}

fn adapted(case: &Case, max_unknowns: u64) -> adapt::Adapted {
    adapt::run(
        &case.model,
        &Options::new(options(500), max_unknowns, 60),
        &case.electrics.sheet_ohm_per_sq,
        &solver(case),
        &|_, _| Vec::new(),
        &mut |_, _, _| {},
    )
    .expect("adaptive run")
}

#[test]
fn adaptive_refinement_beats_the_uniform_grid_on_the_exact_via_drop() {
    let case = cases::via_spreading().expect("case");
    let exact = case.exact_drop_v.expect("exact");
    let run = adapted(&case, 20_000);
    let adaptive = study::measure(&run.mesh, &run.solution, &case.supplies, &case.draws);
    let uniform_mesh = dc_grid::mesh::build(&case.model, &options(32_000)).expect("mesh");
    let uniform_solution = solver(&case)(&uniform_mesh).expect("solve");
    let uniform = study::measure(
        &uniform_mesh,
        &uniform_solution,
        &case.supplies,
        &case.draws,
    );
    let error = |drop: f64| ((drop - exact) / exact).abs();
    println!(
        "adaptive {} unknowns error {:.2e}; uniform {} unknowns error {:.2e}",
        adaptive.unknowns,
        error(adaptive.max_drop_v),
        uniform.unknowns,
        error(uniform.max_drop_v)
    );
    assert!(run.mesh.refinement.max_level() >= 4);
    assert!(!run.mesh.hanging.is_empty());
    assert!(adaptive.unknowns <= uniform.unknowns + 4_000);
    assert!(error(adaptive.max_drop_v) < 2e-3, "adaptive error");
    assert!(error(uniform.max_drop_v) > 5.0 * error(adaptive.max_drop_v));
}

#[test]
fn fragment_powers_add_up_to_the_conductor_loss_on_a_refined_mesh() {
    let case = cases::diagonal_neck().expect("case");
    let run = adapted(&case, 4_000);
    assert!(!run.mesh.hanging.is_empty(), "no hanging faces to test");
    let voltages = adapt::fragment_voltages(&run.mesh, &run.solution);
    let fragments: f64 = post::joule_power(&run.mesh, &voltages, &case.electrics.sheet_ohm_per_sq)
        .iter()
        .sum();
    let loss = run.solution.copper_loss_w();
    assert!(
        ((fragments - loss) / loss).abs() < 1e-9,
        "fragments {fragments} loss {loss}"
    );
    // Kirchhoff holds at every unknown of the refined system.
    assert!(run.solution.max_kcl_error_a < 1e-9);
    // The per-net split accounts for every branch.
    let nets: f64 = dc_grid::report::net_results(&case.model, &run.mesh, &run.solution, &[])
        .iter()
        .map(|n| n.copper_loss_w)
        .sum();
    assert!(
        ((nets - loss) / loss).abs() < 1e-12,
        "nets {nets} loss {loss}"
    );
}

#[test]
fn hanging_corrections_take_at_most_their_share_of_each_unknown_in_total() {
    // A fragment on a corner, or a merged contact node, borders several
    // hanging faces. Capped face by face, their negative corrections added
    // up to nearly all of the unknown's own conductance on a real board and
    // the system went indefinite (a copper loss of 65 kW on a 1 W board).
    for case in cases::all().expect("cases") {
        let run = adapted(&case, 8_000);
        if run.mesh.hanging.is_empty() {
            continue;
        }
        let branches =
            dc_grid::network::conductor_branches(&run.mesh, &case.electrics.sheet_ohm_per_sq);
        let size = run.mesh.unknowns as usize;
        let (mut positive, mut negative) = (vec![0.0f64; size], vec![0.0f64; size]);
        for b in &branches {
            let slot = if b.conductance_s >= 0.0 {
                &mut positive
            } else {
                &mut negative
            };
            slot[b.a as usize] += b.conductance_s.abs();
            slot[b.b as usize] += b.conductance_s.abs();
        }
        for u in 0..size {
            assert!(
                negative[u]
                    <= dc_grid::network::HANGING_CORRECTION_SHARE * positive[u] * (1.0 + 1e-9),
                "{}: unknown {u} corrections {:.3e} S of {:.3e} S",
                case.name,
                negative[u],
                positive[u]
            );
        }
        let carried: f64 = run.solution.supply_current_a.iter().map(|i| i.abs()).sum();
        assert!(
            run.solution.max_kcl_error_a <= circuit::KCL_TOLERANCE * carried,
            "{}: KCL error {:.3e} A",
            case.name,
            run.solution.max_kcl_error_a
        );
    }
}

#[test]
fn the_loop_stops_once_the_drops_settle() {
    let case = cases::via_spreading().expect("case");
    let exact = case.exact_drop_v.expect("exact");
    let mut settings = Options::new(options(500), 200_000, 60);
    settings.convergence_tolerance = Some(0.01);
    let watch = |mesh: &Mesh, solution: &Solution| {
        vec![study::measure(mesh, solution, &case.supplies, &case.draws).max_drop_v]
    };
    let run = adapt::run(
        &case.model,
        &settings,
        &case.electrics.sheet_ohm_per_sq,
        &solver(&case),
        &watch,
        &mut |_, _, _| {},
    )
    .expect("adaptive run");
    assert_eq!(run.stop, adapt::Stop::Converged);
    let last = run.passes.last().expect("a pass");
    assert!(last.max_drop_change.expect("compared") <= 0.01);
    assert!(run.passes[0].max_drop_change.is_none());
    assert!(last.unknowns < 200_000, "stopped by the budget instead");
    let drop = study::measure(&run.mesh, &run.solution, &case.supplies, &case.draws).max_drop_v;
    assert!(
        ((drop - exact) / exact).abs() < 0.01,
        "drop {drop} exact {exact}"
    );
}

#[test]
fn budget_clipped_passes_do_not_report_false_convergence() {
    // Tight budget where the mesh cannot finish refining the via-spreading
    // singularity: must stop with UnknownBudget, never false Converged.
    let case = cases::via_spreading().expect("case");
    let mut settings = Options::new(options(500), 800, 20);
    settings.convergence_tolerance = Some(0.002);
    let watch = |mesh: &Mesh, solution: &Solution| {
        vec![study::measure(mesh, solution, &case.supplies, &case.draws).max_drop_v]
    };
    let run = adapt::run(
        &case.model,
        &settings,
        &case.electrics.sheet_ohm_per_sq,
        &solver(&case),
        &watch,
        &mut |_, _, _| {},
    )
    .expect("adaptive run");
    assert_eq!(run.stop, adapt::Stop::UnknownBudget);
}

#[test]
fn mark_runs_energy_bulk_before_contact_splits_and_flags_budget_clip() {
    let case = cases::via_spreading().expect("case");
    let mesh = dc_grid::mesh::build(&case.model, &options(500)).expect("mesh");
    let solution = solver(&case)(&mesh).expect("solve");
    let voltages = adapt::fragment_voltages(&mesh, &solution);
    let eta = adapt::indicator(&mesh, &voltages, &case.electrics.sheet_ohm_per_sq);
    let mut refinement = dc_grid::refine::Refinement::default();
    let marked = adapt::mark(&mesh, &eta, (0.5, 2, (true, true)), &mut refinement);
    assert!(
        marked.energy_split > 0,
        "energy splits must precede contacts"
    );
    assert!(
        marked.budget_clipped,
        "2-split cap must flag budget_clipped"
    );
    assert!(marked.split <= 2, "must honour max_splits cap");
}
