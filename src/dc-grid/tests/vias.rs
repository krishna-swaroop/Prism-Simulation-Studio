//! The via contact against the exact drop of current spreading into a via,
//! down its barrel and out again (`cases::via_spreading`).

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test crate: helpers outside #[test] fns fail loudly by design"
)]

mod support;

use dc_grid::circuit::{self, Problem};
use dc_grid::mesh::{PadAssociation, ViaContact};
use dc_grid::solve::FaerLu;
use dc_grid::vias;
use std::collections::BTreeMap;
use support::cases;
use support::study::{self, Scheme};

fn errors(vias: ViaContact) -> Vec<f64> {
    let case = cases::via_spreading().expect("case");
    let exact = case.exact_drop_v.expect("exact");
    let solve = |mesh: &dc_grid::mesh::Mesh| {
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
            &FaerLu,
        )
    };
    let scheme = Scheme {
        pads: PadAssociation::Touch,
        vias,
    };
    study::run(
        &case.model,
        &[2_000, 8_000, 32_000],
        scheme,
        (&case.supplies, &case.draws),
        &solve,
    )
    .expect("study")
    .iter()
    .map(|level| ((level.max_drop_v - exact) / exact).abs())
    .collect()
}

#[test]
fn the_wall_contact_converges_to_the_exact_via_drop_and_the_land_contact_does_not() {
    let wall = errors(ViaContact::Wall);
    let land = errors(ViaContact::Land);
    println!("wall {wall:?}\nland {land:?}");
    assert!(
        wall[2] < wall[0],
        "wall contact error does not fall: {wall:?}"
    );
    assert!(wall[2] < 0.03, "wall contact error {}", wall[2]);
    // The land contact misses the spreading resistance inside the land.
    assert!(land[2] > 0.04, "land contact error {}", land[2]);
}

fn solve_case(case: &cases::Case, budget: u64) -> (circuit::Solution, f64) {
    let mesh = dc_grid::mesh::build(
        &case.model,
        &dc_grid::mesh::MeshOptions {
            budget,
            accuracy_level: 16,
            pads: PadAssociation::Touch,
            vias: ViaContact::Wall,
            contact: dc_grid::mesh::PadContact::Ideal,
        },
    )
    .expect("mesh");
    let solution = circuit::solve(
        &Problem {
            model: &case.model,
            mesh: &mesh,
            electrics: &case.electrics,
            plating: case.plating,
            supplies: &case.supplies,
            draws: &case.draws,
            couplings: &[],
            pin_resistance_ohm: cases::PIN_OHM,
            drop_floating_islands: true,
            scale: None,
        },
        &FaerLu,
    )
    .expect("solve");
    let level = study::measure(&mesh, &solution, &case.supplies, &case.draws);
    (solution, level.max_drop_v)
}

fn class(json: serde_json::Value) -> sim_contracts::DcViaClass {
    serde_json::from_value(json).expect("class")
}

#[test]
fn a_conductive_fill_is_in_parallel_with_the_plating() {
    let plain = cases::via_spreading().expect("case");
    let mut filled = cases::via_spreading().expect("case");
    filled.model.barrels[0].filled = true;
    let sigma = 2.0e6; // silver epoxy
    let used = vias::apply(
        &mut filled.model,
        &[class(serde_json::json!({
            "id": "epoxy",
            "match": {"filled": true},
            "fill": {"kind": "conductive", "conductivity_s_per_m": sigma}
        }))],
        &BTreeMap::new(),
        &filled.plating,
        1.0,
    )
    .expect("classes");
    assert_eq!(used.classes[0].barrels, 1);
    assert!(used.fill_unknown.is_empty());
    let (a, drop_plain) = solve_case(&plain, 8_000);
    let (b, drop_filled) = solve_case(&filled, 8_000);
    // One barrel carries the whole current in series, so on the same mesh
    // the drops differ by exactly the change in barrel resistance.
    let barrel = &plain.model.barrels[0];
    let length = a.barrels[0].length_m;
    let r_plain = circuit::barrel_resistance_ohm(barrel, &plain.plating, length);
    let rho_fill = 1.0 / sigma;
    let core = std::f64::consts::PI * barrel.radius_m * barrel.radius_m / (rho_fill * length);
    let r_filled = 1.0 / (1.0 / r_plain + core);
    let expected = (r_plain - r_filled) * cases::CURRENT_A;
    assert!(
        ((drop_plain - drop_filled) - expected).abs() < 1e-9 * expected.max(1e-12) + 1e-12,
        "drop change {} expected {expected}",
        drop_plain - drop_filled
    );
    // The barrel's heat is I^2 R of each segment.
    let heat: f64 = b.barrels.iter().map(|s| b.segment_power_w(s)).sum();
    assert!((heat - r_filled * cases::CURRENT_A.powi(2)).abs() < 1e-9 * heat);
}

#[test]
fn classes_take_holes_in_order_and_report_unknown_fills() {
    let mut case = cases::via_spreading().expect("case");
    case.model.barrels[0].filled = true;
    let used = vias::apply(
        &mut case.model,
        &[
            class(serde_json::json!({"id": "buried", "match": {"spans": ["buried"]}, "plating_um": 5})),
            class(serde_json::json!({"id": "through", "match": {"spans": ["through"], "max_drill_um": 400}, "plating_um": 18})),
            class(serde_json::json!({"id": "rest"})),
        ],
        &BTreeMap::new(),
        &case.plating,
        1.0,
    )
    .expect("classes");
    let counts: Vec<u64> = used.classes.iter().map(|c| c.barrels).collect();
    assert_eq!(counts, [0, 1, 0]);
    let electrics = case.model.barrels[0].electrics.as_ref().expect("class");
    assert_eq!(electrics.class, "through");
    assert_eq!(electrics.plating_m, Some(18e-6));
    // A filled hole whose class says nothing about fill is reported.
    assert_eq!(used.fill_unknown, [7]);
}

#[test]
fn bad_via_classes_are_unsupported() {
    let case = cases::via_spreading().expect("case");
    for bad in [
        serde_json::json!({"id": "a", "match": {"spans": ["stacked"]}}),
        serde_json::json!({"id": "b", "fill": {"kind": "conductive"}}),
        serde_json::json!({"id": "c", "fill": {"kind": "solder"}}),
    ] {
        let mut model = case.model.clone();
        assert!(
            vias::apply(
                &mut model,
                &[class(bad.clone())],
                &BTreeMap::new(),
                &case.plating,
                1.0
            )
            .is_err(),
            "{bad}"
        );
    }
}
