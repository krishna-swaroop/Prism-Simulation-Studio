//! The Joule field and terminal power balance, and the
//! `R_dc` port matrix on the operating point's factorization.

#![allow(
    clippy::expect_used,
    reason = "integration test crate: helpers fail loudly by design"
)]

mod support;

use dc_grid::adapt::{self, Options};
use dc_grid::circuit::{self, PadSet, Problem, Solution};
use dc_grid::mesh::{self, Mesh, MeshOptions, PadAssociation, ViaContact};
use dc_grid::network;
use dc_grid::ports::{self, DcPort};
use dc_grid::post;
use dc_grid::solve::FaerCholesky;
use dc_grid::sources;
use support::cases::{self, Case};
use support::{MM, pad, rect, region_of, single_plane};

fn problem<'a>(case: &'a Case, mesh: &'a Mesh) -> Problem<'a> {
    Problem {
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
    }
}

/// The via-spreading case refined adaptively: hanging faces and a barrel.
fn refined_via_case() -> (Case, Mesh, Solution) {
    let case = cases::via_spreading().expect("case");
    let start = MeshOptions {
        budget: 500,
        accuracy_level: 16,
        pads: PadAssociation::Touch,
        vias: ViaContact::Wall,
        contact: mesh::PadContact::Ideal,
    };
    let adapted = adapt::run(
        &case.model,
        &Options::new(start, 6_000, 20),
        &case.electrics.sheet_ohm_per_sq,
        &|m: &Mesh| circuit::solve(&problem(&case, m), &FaerCholesky),
        &|_, _| Vec::new(),
        &mut |_, _, _| {},
    )
    .expect("adaptive run");
    (case, adapted.mesh, adapted.solution)
}

fn port(id: &str, pads: &[&str], tie: bool) -> DcPort {
    DcPort {
        id: id.into(),
        positive: PadSet {
            id: id.into(),
            pads: pads.iter().map(|p| (*p).to_owned()).collect(),
        },
        reference: None,
        tie,
    }
}

fn r_dc(case: &Case, mesh: &Mesh, ports: &[DcPort]) -> (Solution, Vec<Vec<f64>>, f64) {
    let (excitations, plan) = ports::excitations(mesh, ports).expect("excitations");
    let (solution, responses) =
        circuit::solve_with_responses(&problem(case, mesh), &FaerCholesky, &excitations)
            .expect("solve");
    let (r, asymmetry) = ports::matrix(&plan, &responses).expect("matrix");
    (solution, r, asymmetry)
}

#[test]
fn the_joule_field_and_the_barrels_sum_to_the_copper_loss_on_a_refined_mesh() {
    let (case, mesh, solution) = refined_via_case();
    assert!(
        !mesh.hanging.is_empty(),
        "the refined mesh has hanging faces"
    );
    let fragments = post::branch_joule_by_fragment(
        &mesh,
        &solution.voltages,
        &network::fragment_sheets(&mesh, &case.electrics.sheet_ohm_per_sq, None),
        (&solution.branches, solution.barrels.len()),
    )
    .expect("branches line up with the mesh");
    let barrels: f64 = solution
        .barrels
        .iter()
        .map(|s| solution.segment_power_w(s))
        .sum();
    let total = fragments.iter().sum::<f64>() + barrels;
    let loss = solution.copper_loss_w();
    let error = (total - loss).abs() / loss;
    println!("joule field {total:.12e} W, copper loss {loss:.12e} W, relative {error:.2e}");
    assert!(error < 1e-9, "{error}");
    // W/m^2 times area gives the power back.
    let density = post::areal_density(&mesh, &fragments);
    for ((q, d), f) in fragments.iter().zip(&density).zip(&mesh.fragments) {
        assert!((d * f.area_m2 - q).abs() <= 1e-12 * q.abs().max(1e-30));
    }
}

#[test]
fn terminal_power_balances_the_copper_loss() {
    let (_, _, solution) = refined_via_case();
    let (delivered, drawn) = solution.terminal_power_w();
    let loss = solution.copper_loss_w();
    let error = (delivered - drawn - loss).abs() / loss;
    println!(
        "sources {delivered:.12e} W, loads {drawn:.12e} W, loss {loss:.12e} W, relative {error:.2e} of the loss, {:.2e} of the delivered power, max KCL error {:.2e} A over {} unknowns",
        (delivered - drawn - loss).abs() / delivered,
        solution.max_kcl_error_a,
        solution.solved_unknowns
    );
    // Tellegen: delivered - drawn - loss = sum_k V_k r_k over the KCL
    // residuals r_k, so the balance holds to the solve's own KCL accuracy.
    let bound = solution.max_kcl_error_a
        * solution
            .voltages
            .iter()
            .filter(|v| v.is_finite())
            .map(|v| v.abs())
            .sum::<f64>();
    assert!(
        (delivered - drawn - loss).abs() <= bound,
        "{} > {bound}",
        (delivered - drawn - loss).abs()
    );
}

#[test]
fn port_responses_do_not_change_the_operating_point() {
    let (case, mesh, solution) = refined_via_case();
    let ports = [port("s", &["SRC.1"], false), port("l", &["LOAD.1"], false)];
    let (with_ports, _, _) = r_dc(&case, &mesh, &ports);
    assert_eq!(
        solution
            .voltages
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        with_ports
            .voltages
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}

/// Smallest eigenvalue bound: Cholesky of `R + eps I` exists for every eps > 0
/// at the scale of R, checked through the 2x2 and 3x3 leading minors.
fn assert_positive_semidefinite(r: &[Vec<f64>]) {
    let scale = r.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    let tol = -1e-12 * scale;
    for i in 0..r.len() {
        assert!(r[i][i] >= tol);
        for j in 0..r.len() {
            assert!(r[i][i] * r[j][j] - r[i][j] * r[j][i] >= tol * scale);
        }
    }
    if r.len() == 3 {
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        assert!(det >= tol * scale * scale, "{det}");
    }
}

#[test]
fn r_dc_is_symmetric_definite_and_equals_a_direct_two_terminal_solve() {
    let (mut case, mesh, _) = refined_via_case();
    let ports = [port("s", &["SRC.1"], false), port("l", &["LOAD.1"], false)];
    let (_, r, asymmetry) = r_dc(&case, &mesh, &ports);
    // The direct solve: the case's 1 A load with the source EMF at zero, so
    // the pads' potentials carry no offset to round against.
    case.supplies[0].voltage_v = 0.0;
    let solution = circuit::solve(&problem(&case, &mesh), &FaerCholesky).expect("solve");
    println!("R_dc {r:?}, asymmetry {asymmetry:.2e}");
    assert!(asymmetry < 1e-10, "{asymmetry}");
    assert_positive_semidefinite(&r);
    // The case drives 1 A from SRC.1 to LOAD.1: the drop across the pads is
    // the two-terminal resistance r11 + r22 - 2 r12.
    let across = |p: &DcPort| {
        sources::across(&mesh, &p.positive, None, &solution.voltages).expect("on copper")
    };
    let direct = (across(&ports[0]) - across(&ports[1])) / cases::CURRENT_A;
    let two_terminal = r[0][0] + r[1][1] - 2.0 * r[0][1];
    let error = (two_terminal - direct).abs() / direct;
    println!(
        "two-terminal {two_terminal:.12e} ohm, direct {direct:.12e} ohm, relative {error:.2e}"
    );
    assert!(error < 1e-10, "{error}");
    // The source pad sees its pin resistance to the shorted source.
    assert!((r[0][0] - cases::PIN_OHM).abs() < 1e-9 * cases::PIN_OHM);
}

#[test]
fn r_dc_is_reciprocal_under_port_reordering() {
    let (case, mesh, _) = refined_via_case();
    let a = port("s", &["SRC.1"], false);
    let b = port("l", &["LOAD.1"], false);
    let c = port("both", &["SRC.1", "LOAD.1"], false);
    let (_, forward, _) = r_dc(&case, &mesh, &[a.clone(), b.clone(), c.clone()]);
    let (_, backward, _) = r_dc(&case, &mesh, &[c, a, b]);
    assert_positive_semidefinite(&forward);
    let order = [1, 2, 0]; // forward index -> backward index
    for i in 0..3 {
        for j in 0..3 {
            let (x, y) = (forward[i][j], backward[order[i]][order[j]]);
            assert!(
                (x - y).abs() <= 1e-12 * x.abs().max(y.abs()),
                "{i} {j}: {x} {y}"
            );
        }
    }
}

/// A 10 mm x 2 mm strip with 1 mm end pads, the left one held by the source.
fn strip_case() -> Case {
    let model = single_plane(
        region_of(&[rect(0.0, 0.0, 10.0 * MM, 2.0 * MM)]),
        vec![
            pad("VR.1", rect(0.0, 0.0, 1.0 * MM, 2.0 * MM)),
            pad("U1.1", rect(9.0 * MM, 0.0, 10.0 * MM, 2.0 * MM)),
            pad("U1.2", rect(4.0 * MM, 0.0, 5.0 * MM, 1.0 * MM)),
            pad("U1.3", rect(4.0 * MM, 1.0 * MM, 5.0 * MM, 2.0 * MM)),
        ],
    );
    let mut case = cases::radial_pads().expect("case");
    case.model = model;
    case.supplies[0].pads.pads = vec!["VR.1".into()];
    case.draws[0].pads.pads = vec!["U1.1".into()];
    case.electrics.sheet_ohm_per_sq.truncate(1);
    case
}

#[test]
fn a_two_port_strip_is_the_series_resistance() {
    let case = strip_case();
    let mesh = mesh::build(&case.model, &support::options(20)).expect("mesh");
    assert_eq!((mesh.grid.nx, mesh.grid.ny), (10, 2));
    let ports = [port("a", &["VR.1"], false), port("b", &["U1.1"], false)];
    let (_, r, asymmetry) = r_dc(&case, &mesh, &ports);
    // Pad unknowns sit on columns 0 and 9: nine 1 mm steps over a 2 mm
    // width, R = rho L / (w t) = Rs L / w with L = 9 mm.
    let exact = cases::SHEET_OHM_PER_SQ * 9.0 / 2.0;
    let two_terminal = r[0][0] + r[1][1] - 2.0 * r[0][1];
    assert!(
        (two_terminal - exact).abs() < 1e-12 * exact,
        "{two_terminal} {exact}"
    );
    assert!(asymmetry < 1e-10);
}

#[test]
fn tying_two_pads_lowers_the_port_resistance_and_one_pad_is_unchanged() {
    let case = strip_case();
    let mesh = mesh::build(&case.model, &support::options(80)).expect("mesh");
    // Two pads at different distances from the source: equal currents are
    // not the split an ideal tie lets the copper choose, so the tie is lower.
    let unequal = ["U1.1", "U1.2"];
    let (_, uniform, _) = r_dc(&case, &mesh, &[port("p", &unequal, false)]);
    let (_, tied, _) = r_dc(&case, &mesh, &[port("p", &unequal, true)]);
    println!(
        "uniform {:.6e} ohm, tied {:.6e} ohm",
        uniform[0][0], tied[0][0]
    );
    assert!(tied[0][0] < uniform[0][0] * (1.0 - 1e-3));
    let split = ["U1.2", "U1.3"];
    // A tie over one pad is the same port as uniform; with another tie port
    // present the per-pad path is taken and must agree with the per-port one.
    let one = [port("q", &["U1.1"], false), port("p", &split, false)];
    let (_, per_port, _) = r_dc(&case, &mesh, &one);
    let mixed = [port("q", &["U1.1"], true), port("p", &split, false)];
    let (_, per_pad, _) = r_dc(&case, &mesh, &mixed);
    for i in 0..2 {
        for j in 0..2 {
            let (x, y) = (per_port[i][j], per_pad[i][j]);
            assert!(
                (x - y).abs() <= 1e-9 * x.abs().max(y.abs()),
                "{i} {j}: {x} {y}"
            );
        }
    }
}
