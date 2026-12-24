//! Multi-level mesh convergence on a board with a curved pour, a diagonal
//! neck and a drilled hole. Reports drop, source-current and loss changes
//! per level; asserts only what the numbers support.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test crate: helpers outside #[test] fns fail loudly by design"
)]

mod support;

use board_model::model::BoardModel;
use board_model::poly;
use dc_grid::circuit::{self, Draw, PadSet, PlaneElectrics, Plating, Problem, Supply};
use dc_grid::solve::FaerLu;
use support::*;

fn board() -> BoardModel {
    let disk: Vec<[f64; 2]> = (0..256)
        .map(|k| {
            let a = std::f64::consts::TAU * f64::from(k) / 256.0;
            [(7.0 + 2.0 * a.cos()) * MM, (7.0 + 2.0 * a.sin()) * MM]
        })
        .collect();
    let neck = vec![
        [2.9 * MM, 2.6 * MM],
        [3.0 * MM, 2.5 * MM],
        [6.0 * MM, 5.5 * MM],
        [5.9 * MM, 5.6 * MM],
    ];
    let copper = poly::union(&vec![
        vec![rect(0.0, 0.0, 3.0 * MM, 3.0 * MM).ring()],
        vec![disk],
        vec![neck],
    ])
    .expect("union");
    let hole: Vec<[f64; 2]> = (0..64)
        .map(|k| {
            let a = std::f64::consts::TAU * f64::from(k) / 64.0;
            [(7.5 + 0.3 * a.cos()) * MM, (6.5 + 0.3 * a.sin()) * MM]
        })
        .collect();
    let copper = poly::difference(&copper, &vec![vec![hole]]).expect("difference");
    single_plane(
        copper,
        vec![
            pad("VR.1", rect(0.2 * MM, 0.2 * MM, 1.2 * MM, 1.2 * MM)),
            pad("U1.1", rect(7.6 * MM, 7.6 * MM, 8.4 * MM, 8.4 * MM)),
        ],
    )
}

#[test]
fn drop_current_and_loss_settle_as_the_grid_refines() {
    let model = board();
    let supplies = vec![Supply {
        pads: PadSet {
            id: "vr".into(),
            pads: vec!["VR.1".into()],
        },
        voltage_v: 1.0,
        sense: None,
        reference: None,
    }];
    let draws = vec![Draw {
        pads: PadSet {
            id: "u1".into(),
            pads: vec!["U1.1".into()],
        },
        current_a: 1.0,
        reference: None,
    }];
    let electrics = PlaneElectrics {
        sheet_ohm_per_sq: vec![0.5e-3],
        resistivity_ohm_m: vec![0.5e-3 * 35e-6],
        thickness_m: vec![35e-6],
    };
    let solve = |mesh: &dc_grid::mesh::Mesh| {
        circuit::solve(
            &Problem {
                model: &model,
                mesh,
                electrics: &electrics,
                plating: Plating {
                    default_thickness_m: 25e-6,
                    override_thickness_m: None,
                    resistivity_ohm_m: 1.72e-8,
                },
                supplies: &supplies,
                draws: &draws,
                couplings: &[],
                pin_resistance_ohm: 1e-6,
                drop_floating_islands: true,
                scale: None,
            },
            &FaerLu,
        )
    };
    // Release builds run the full ladder; debug builds stop one level earlier.
    let budgets: &[u64] = if cfg!(debug_assertions) {
        &[500, 2_000, 8_000, 32_000, 128_000]
    } else {
        &[500, 2_000, 8_000, 32_000, 128_000, 512_000]
    };
    let scheme = study::Scheme {
        pads: dc_grid::mesh::PadAssociation::Touch,
        vias: dc_grid::mesh::ViaContact::Land,
    };
    let levels = study::run(&model, budgets, scheme, (&supplies, &draws), &solve).expect("study");
    println!("{levels:#?}");
    for level in &levels {
        assert!((level.source_current_a - 1.0).abs() < 1e-7);
        assert!(level.relative_residual < 1e-12);
    }
    // The change between the two finest levels is smaller than between the two coarsest.
    let change =
        |a: usize, b: usize| study::relative_change(levels[a].max_drop_v, levels[b].max_drop_v);
    let last = levels.len() - 1;
    assert!(
        change(last - 1, last) < change(0, 1),
        "drop does not settle"
    );
}
