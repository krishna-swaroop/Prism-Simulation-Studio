//! Rails coupled by a converter, with their returns through ground copper,
//! against the circuit solved by hand.

#![allow(clippy::expect_used, reason = "integration test crate")]

mod support;

use dc_grid::circuit::{
    self, Coupling, Draw, Law, PadSet, PlaneElectrics, Plating, Problem, Supply,
};
use dc_grid::mesh;
use dc_grid::solve::{Backend, Factorization, FaerCholesky, FaerLu, SolveError};
use dc_grid::sources;
use sim_contracts::Efficiency;
use std::cell::Cell;
use support::*;

const SHEET: f64 = 0.5e-3;
const PIN: f64 = 1e-6;
const EFFICIENCY: f64 = 0.9;
const LOAD: f64 = 2.0;

fn set(id: &str, pads: &[&str]) -> PadSet {
    PadSet {
        id: id.into(),
        pads: pads.iter().map(|p| (*p).to_owned()).collect(),
    }
}

/// Three 10 x 2 mm strips on a 1 mm grid: +3V3 at y 0..2, +1V2 at 4..6 and
/// ground at 8..10. Pads are whole 1 mm columns, so each is one node and a
/// column step is `SHEET / 2`.
fn board() -> board_model::model::BoardModel {
    let column = |x: f64, y: f64| rect(x * MM, y * MM, (x + 1.0) * MM, (y + 2.0) * MM);
    single_plane(
        region_of(&[
            rect(0.0, 0.0, 10.0 * MM, 2.0 * MM),
            rect(0.0, 4.0 * MM, 10.0 * MM, 6.0 * MM),
            rect(0.0, 8.0 * MM, 10.0 * MM, 10.0 * MM),
        ]),
        vec![
            pad("S.1", column(0.0, 0.0)),
            pad("C.1", column(9.0, 0.0)),
            pad("C.3", column(0.0, 4.0)),
            pad("L.1", column(9.0, 4.0)),
            pad("S.2", column(0.0, 8.0)),
            pad("L.2", column(4.0, 8.0)),
            pad("C.2", column(9.0, 8.0)),
        ],
    )
}

fn solve(
    model: &board_model::model::BoardModel,
    mesh: &dc_grid::mesh::Mesh,
    law: Law,
) -> circuit::Solution {
    solve_with(model, mesh, law, Some(set("main", &["S.2"])))
}

fn solve_with(
    model: &board_model::model::BoardModel,
    mesh: &dc_grid::mesh::Mesh,
    law: Law,
    main_return: Option<PadSet>,
) -> circuit::Solution {
    solve_on(model, mesh, law, main_return, &FaerLu)
}

fn solve_on(
    model: &board_model::model::BoardModel,
    mesh: &dc_grid::mesh::Mesh,
    law: Law,
    main_return: Option<PadSet>,
    backend: &dyn Backend,
) -> circuit::Solution {
    let supplies = [
        Supply {
            pads: set("main", &["S.1"]),
            voltage_v: 3.3,
            sense: None,
            reference: main_return,
        },
        Supply {
            pads: set("buck", &["C.3"]),
            voltage_v: 1.2,
            sense: None,
            reference: Some(set("buck", &["C.2"])),
        },
    ];
    let draws = [
        Draw {
            pads: set("load", &["L.1"]),
            current_a: LOAD,
            reference: Some(set("load", &["L.2"])),
        },
        Draw {
            pads: set("buck-in", &["C.1"]),
            current_a: 0.5,
            reference: Some(set("buck-in", &["C.2"])),
        },
    ];
    let couplings = [Coupling {
        id: "buck".into(),
        draw: 1,
        supply: 1,
        law,
    }];
    let electrics = PlaneElectrics {
        sheet_ohm_per_sq: vec![SHEET],
        resistivity_ohm_m: vec![SHEET * 35e-6],
        thickness_m: vec![35e-6],
    };
    let problem = Problem {
        model,
        mesh,
        electrics: &electrics,
        plating: Plating {
            default_thickness_m: 25e-6,
            override_thickness_m: None,
            resistivity_ohm_m: 1.72e-8,
        },
        supplies: &supplies,
        draws: &draws,
        couplings: &couplings,
        pin_resistance_ohm: PIN,
        drop_floating_islands: true,
        scale: None,
    };
    circuit::solve(&problem, backend).expect("solve")
}

#[test]
fn a_converter_draws_its_output_power_over_its_efficiency_through_shared_ground() {
    let model = board();
    let mesh = mesh::build(&model, &options(100)).expect("mesh");
    assert_eq!((mesh.grid.nx, mesh.grid.ny), (10, 10));
    let solution = solve(
        &model,
        &mesh,
        Law::Switching {
            efficiency: Efficiency::Fraction(EFFICIENCY),
        },
    );

    // By hand. Ground: the main source's return S.2 is 0 V; the load returns
    // 2 A at column 4, the converter takes its 2 A output return at column 9
    // and returns its input current there.
    let step = SHEET / 2.0;
    let v_out = 1.2 - LOAD * PIN;
    let mut i_in = 0.5;
    let (mut v_c1, mut v_c2, mut v_l2) = (0.0, 0.0, 0.0);
    for _ in 0..100 {
        v_l2 = i_in * 4.0 * step;
        v_c2 = v_l2 + (i_in - LOAD) * 5.0 * step;
        v_c1 = 3.3 - PIN * i_in - 9.0 * step * i_in;
        i_in = v_out * LOAD / (EFFICIENCY * (v_c1 - v_c2));
    }
    let v_l1 = v_c2 + v_out - 9.0 * step * LOAD;

    let at = |pad: &str| sources::level(&mesh, &set("p", &[pad]), &solution.voltages).expect("pad");
    let point = &solution.couplings[0];
    assert!(point.converged, "{point:?}");
    assert!(
        (point.input_current_a - i_in).abs() < 1e-9,
        "{} vs {i_in}",
        point.input_current_a
    );
    assert!((point.output_current_a - LOAD).abs() < 1e-9);
    assert!((point.output_voltage_v - v_out).abs() < 1e-12);
    assert!(at("S.2").abs() < 1e-12, "the anchor carries no current");
    for (pad, want) in [("C.1", v_c1), ("C.2", v_c2), ("L.2", v_l2), ("L.1", v_l1)] {
        assert!(
            (at(pad) - want).abs() < 1e-9,
            "{pad}: {} vs {want}",
            at(pad)
        );
    }
    // The main source delivers the converter's input, and nothing else.
    assert!((solution.supply_current_a[0] - i_in).abs() < 1e-9);
    assert!(solution.max_kcl_error_a < 1e-9);
}

#[test]
fn a_linear_regulator_passes_its_output_current_and_its_own() {
    let model = board();
    let mesh = mesh::build(&model, &options(100)).expect("mesh");
    let solution = solve(&model, &mesh, Law::Linear { quiescent_a: 1e-3 });
    let point = &solution.couplings[0];
    assert!(point.converged);
    assert!(
        (point.input_current_a - (LOAD + 1e-3)).abs() < 1e-9,
        "{point:?}"
    );
    assert!((solution.supply_current_a[0] - (LOAD + 1e-3)).abs() < 1e-9);
}

#[test]
fn a_link_drops_its_resistance_times_its_current() {
    let model = board();
    let mesh = mesh::build(&model, &options(100)).expect("mesh");
    const OHM: f64 = 0.05;
    let solution = solve(&model, &mesh, Law::Link { ohm: OHM });
    // one solve: the link is a branch of the matrix, not a coupled supply
    assert_eq!((solution.solves, solution.couplings.len()), (1, 1));
    let c = &solution.couplings[0];
    assert!((c.input_current_a - LOAD).abs() < 1e-9);
    assert!((c.output_current_a - LOAD).abs() < 1e-9);
    assert!((solution.supply_current_a[0] - LOAD).abs() < 1e-6);
    // the rail behind it follows the one before it, whatever its own voltage
    let v = |pad: &str| solution.voltages[mesh.pads[pad].unwrap() as usize];
    assert!((v("C.1") - v("C.3") - OHM * LOAD).abs() < 1e-3 * OHM * LOAD);
    assert!(v("C.1") < 3.3 && v("C.1") > 3.2);
    assert!(solution.max_kcl_error_a < 1e-9);
}

#[test]
fn a_main_source_without_return_pads_anchors_the_return_at_its_converter() {
    // The main source is held against the ideal return (no return pads);
    // only the converter output has them. Its return pads C.2 then anchor
    // ground, carrying the converter's input current back to the ideal
    // return, instead of ground and the output rail floating unsupplied.
    let model = board();
    let mesh = mesh::build(&model, &options(100)).expect("mesh");
    let solution = solve_with(&model, &mesh, Law::Linear { quiescent_a: 0.0 }, None);

    let step = SHEET / 2.0;
    let i_in = LOAD;
    let v_c2 = PIN * i_in;
    let v_l2 = v_c2 + LOAD * 5.0 * step;
    let v_c1 = 3.3 - PIN * i_in - 9.0 * step * i_in;
    let v_l1 = v_c2 + (1.2 - LOAD * PIN) - 9.0 * step * LOAD;

    let at = |pad: &str| sources::level(&mesh, &set("p", &[pad]), &solution.voltages).expect("pad");
    let anchor = &solution.sources.anchors;
    assert!(!anchor.is_empty() && anchor.iter().all(|a| a.source == 1));
    assert!(solution.couplings[0].converged);
    for (pad, want) in [("C.1", v_c1), ("C.2", v_c2), ("L.2", v_l2), ("L.1", v_l1)] {
        assert!(
            (at(pad) - want).abs() < 1e-9,
            "{pad}: {} vs {want}",
            at(pad)
        );
    }
    assert!((solution.supply_current_a[0] - i_in).abs() < 1e-9);
    assert!(solution.max_kcl_error_a < 1e-9);
}

/// Stands in for a system the refined mesh's negative hanging-face
/// corrections made indefinite: its first factorization solves to NaN
/// (singular), or, as a Cholesky backend, reports that it fell back to LU.
struct Indefinite {
    calls: Cell<usize>,
    nan: bool,
}

struct Wrapped {
    inner: Box<dyn Factorization>,
    nan: bool,
    method: &'static str,
}

impl Factorization for Wrapped {
    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        if self.nan {
            return vec![f64::NAN; rhs.len()];
        }
        self.inner.solve(rhs)
    }

    fn method(&self) -> &'static str {
        self.method
    }
}

impl Backend for Indefinite {
    fn id(&self) -> &'static str {
        dc_grid::solve::FAER_SPARSE_CHOLESKY
    }

    fn ordering(&self) -> &'static str {
        "test"
    }

    fn factor(
        &self,
        system: &dc_grid::network::System,
    ) -> Result<Box<dyn Factorization>, SolveError> {
        let first = self.calls.get() == 0;
        self.calls.set(self.calls.get() + 1);
        let inner = FaerCholesky.factor(system)?;
        let method = if first && !self.nan {
            dc_grid::solve::FAER_SPARSE_LU
        } else {
            inner.method()
        };
        Ok(Box::new(Wrapped {
            inner,
            nan: first && self.nan,
            method,
        }))
    }
}

#[test]
fn an_indefinite_first_factorization_is_retried_with_smaller_corrections() {
    // On a refined mesh the hanging-face corrections made a real board's
    // system singular: the converter read NaN as its input voltage and the
    // run failed with "has no input voltage"; without converters it failed
    // as singular. Either way the solve now backs the corrections off.
    let model = board();
    let mesh = mesh::build(&model, &options(100)).expect("mesh");
    let law = || Law::Switching {
        efficiency: Efficiency::Fraction(EFFICIENCY),
    };
    let reference = solve_on(
        &model,
        &mesh,
        law(),
        Some(set("main", &["S.2"])),
        &FaerCholesky,
    );
    assert_eq!(
        reference.hanging_share,
        dc_grid::network::HANGING_CORRECTION_SHARE
    );
    for nan in [true, false] {
        let backend = Indefinite {
            calls: Cell::new(0),
            nan,
        };
        let solution = solve_on(&model, &mesh, law(), Some(set("main", &["S.2"])), &backend);
        assert!(backend.calls.get() >= 2, "nan {nan}: not retried");
        assert!(
            solution.hanging_share < dc_grid::network::HANGING_CORRECTION_SHARE,
            "nan {nan}: share {}",
            solution.hanging_share
        );
        assert_eq!(solution.factorization, dc_grid::solve::FAER_SPARSE_CHOLESKY);
        // This board has no hanging faces, so the answer is unchanged.
        for (a, b) in solution.voltages.iter().zip(&reference.voltages) {
            assert!((a - b).abs() < 1e-12 || (a.is_nan() && b.is_nan()));
        }
        assert!(solution.couplings.iter().all(|c| c.converged));
    }
}
