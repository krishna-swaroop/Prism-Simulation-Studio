//! The nodal system and the solved circuit against analytic resistor
//! networks, conservation laws, and invariances.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test crate: helpers outside #[test] fns fail loudly by design"
)]

mod support;

use board_model::model::{Barrel, BoardModel, Contact, ContactKind};
use dc_grid::circuit::{self, Draw, PadSet, PlaneElectrics, Plating, Problem, Solution, Supply};
use dc_grid::error::EngineError;
use dc_grid::mesh::{self, Mesh};
use dc_grid::network::{self, Branch, Injection, Shunt};
use dc_grid::post;
use dc_grid::regulate::Sense;
use dc_grid::solve::FaerLu;
use support::*;

const SHEET: f64 = 0.5e-3; // ohm per square
const PIN: f64 = 1e-6;

fn electrics(model: &BoardModel) -> PlaneElectrics {
    let n = model.planes.len();
    PlaneElectrics {
        sheet_ohm_per_sq: vec![SHEET; n],
        resistivity_ohm_m: vec![SHEET * 35e-6; n],
        thickness_m: vec![35e-6; n],
    }
}

fn set(id: &str, pads: &[&str]) -> PadSet {
    PadSet {
        id: id.into(),
        pads: pads.iter().map(|p| (*p).to_owned()).collect(),
    }
}

fn plating() -> Plating {
    Plating {
        default_thickness_m: 25e-6,
        override_thickness_m: None,
        resistivity_ohm_m: 1.72e-8,
    }
}

fn run(
    model: &BoardModel,
    mesh: &Mesh,
    supplies: &[Supply],
    draws: &[Draw],
) -> Result<Solution, EngineError> {
    let electrics = electrics(model);
    let problem = Problem {
        model,
        mesh,
        electrics: &electrics,
        plating: plating(),
        supplies,
        draws,
        couplings: &[],
        pin_resistance_ohm: PIN,
        drop_floating_islands: true,
        scale: None,
    };
    circuit::solve(&problem, &FaerLu)
}

/// A 10 mm x 2 mm strip, source pad on the first column, load pad on the last.
fn strip(shift: [f64; 2]) -> BoardModel {
    let r = |x0: f64, y0: f64, x1: f64, y1: f64| {
        rect(x0 + shift[0], y0 + shift[1], x1 + shift[0], y1 + shift[1])
    };
    single_plane(
        region_of(&[r(0.0, 0.0, 10.0 * MM, 2.0 * MM)]),
        vec![
            pad("VR.1", r(0.0, 0.0, 1.0 * MM, 2.0 * MM)),
            pad("U1.1", r(9.0 * MM, 0.0, 10.0 * MM, 2.0 * MM)),
        ],
    )
}

fn strip_circuit() -> (Vec<Supply>, Vec<Draw>) {
    (
        vec![Supply {
            pads: set("vr", &["VR.1"]),
            voltage_v: 3.3,
            sense: None,
            reference: None,
        }],
        vec![Draw {
            pads: set("u1", &["U1.1"]),
            current_a: 2.0,
            reference: None,
        }],
    )
}

#[test]
fn strip_matches_the_series_resistor_formula() {
    let model = strip([0.0, 0.0]);
    let mesh = mesh::build(&model, &options(20)).expect("mesh");
    assert_eq!((mesh.grid.nx, mesh.grid.ny), (10, 2));
    let (supplies, draws) = strip_circuit();
    let solution = run(&model, &mesh, &supplies, &draws).expect("solve");
    // Columns 0 and 9 are pad unknowns; 9 column steps of Rs * dx / W each.
    let resistance = 9.0 * SHEET * 1e-3 / 2e-3;
    let source = solution.voltages[mesh.pads["VR.1"].unwrap() as usize];
    let load = solution.voltages[mesh.pads["U1.1"].unwrap() as usize];
    assert!((3.3 - source - 2.0 * PIN).abs() < 1e-12);
    assert!(
        ((source - load) - 2.0 * resistance).abs() < 1e-12,
        "{}",
        source - load
    );
    assert!((solution.supply_current_a[0] - 2.0).abs() < 1e-9);
    assert!(
        solution.relative_residual < 1e-12,
        "{}",
        solution.relative_residual
    );
    assert!(solution.max_kcl_error_a < 1e-9);
}

#[test]
fn power_balances_over_sources_loads_and_copper() {
    let model = strip([0.0, 0.0]);
    let mesh = mesh::build(&model, &options(80)).expect("mesh");
    let (supplies, draws) = strip_circuit();
    let solution = run(&model, &mesh, &supplies, &draws).expect("solve");
    let delivered: f64 = solution
        .sources
        .shunts
        .iter()
        .map(|s| {
            s.voltage_v * s.conductance_s * (s.voltage_v - solution.voltages[s.unknown as usize])
        })
        .sum();
    let pin_loss: f64 = solution
        .sources
        .shunts
        .iter()
        .map(|s| s.conductance_s * (s.voltage_v - solution.voltages[s.unknown as usize]).powi(2))
        .sum();
    let consumed: f64 = solution
        .injections
        .iter()
        .map(|i| i.current_a * solution.voltages[i.unknown as usize])
        .sum();
    let balance = delivered - pin_loss - consumed - solution.copper_loss_w();
    assert!(balance.abs() < 1e-9 * delivered, "{balance}");
    let joule: f64 = post::joule_power(&mesh, &fragment_voltages(&mesh, &solution), &[SHEET])
        .iter()
        .sum();
    // On a uniform grid the half-resistance split is exact, so the field sums to the loss.
    assert!((joule - solution.copper_loss_w()).abs() < 1e-9 * joule);
}

fn fragment_voltages(mesh: &Mesh, solution: &Solution) -> Vec<f64> {
    mesh.unknown_of
        .iter()
        .map(|&u| solution.voltages[u as usize])
        .collect()
}

#[test]
fn conductance_is_reciprocal_with_heterogeneous_material() {
    let (rho_t_a, rho_t_b) = (0.5e-3, 2.0e-3);
    let (alpha_ab, alpha_ba) = (0.3, 0.7);
    let g_ab = network::conductance(rho_t_a, alpha_ab, rho_t_b, alpha_ba);
    let g_ba = network::conductance(rho_t_b, alpha_ba, rho_t_a, alpha_ab);
    assert_eq!(g_ab, g_ba);
    assert!((1.0 / g_ab - (rho_t_a * alpha_ab + rho_t_b * alpha_ba)).abs() < 1e-18);
    // Different thickness at the same resistivity is a different sheet resistance.
    let rho = 1.72e-8;
    let g = network::conductance(rho / 35e-6, 0.5, rho / 70e-6, 0.5);
    assert!((1.0 / g - (rho / 35e-6 + rho / 70e-6) * 0.5).abs() < 1e-15);
}

#[test]
fn stamp_has_a_negative_diagonal_and_zero_row_sums() {
    let branches = [
        Branch {
            a: 0,
            b: 1,
            conductance_s: 2.0,
        },
        Branch {
            a: 1,
            b: 2,
            conductance_s: 3.0,
        },
        Branch {
            a: 0,
            b: 2,
            conductance_s: 5.0,
        },
    ];
    let shunt = Shunt {
        unknown: 0,
        conductance_s: 7.0,
        voltage_v: 1.5,
        source: 0,
    };
    let load = Injection {
        unknown: 2,
        current_a: 0.25,
        load: 0,
    };
    let system = network::assemble(3, &branches, &[shunt], &[load]);
    let mut rows = [0.0; 3];
    for &(row, column, value) in &system.entries {
        rows[row] += value;
        if row == column {
            assert!(value < 0.0);
        } else {
            assert!(value > 0.0);
        }
    }
    assert_eq!(rows, [-7.0, 0.0, 0.0]);
    let diagonal = |i: usize| {
        system
            .entries
            .iter()
            .find(|e| e.0 == i && e.1 == i)
            .map(|e| e.2)
    };
    assert_eq!(diagonal(0), Some(-(2.0 + 5.0 + 7.0)));
    assert_eq!(system.rhs, vec![-7.0 * 1.5, 0.0, 0.25]);
}

#[test]
fn joule_contributions_of_a_pair_sum_to_the_link_loss() {
    let model = single_plane(
        polygon_region(&[
            [0.0, 0.0],
            [6.0 * MM, 0.0],
            [6.0 * MM, 1.0 * MM],
            [0.0, 3.0 * MM],
        ]),
        vec![
            pad("VR.1", rect(0.0, 0.0, 0.5 * MM, 2.5 * MM)),
            pad("U1.1", rect(5.5 * MM, 0.0, 6.0 * MM, 1.0 * MM)),
        ],
    );
    let mesh = mesh::build(&model, &options(200)).expect("mesh");
    let (supplies, draws) = strip_circuit();
    let solution = run(&model, &mesh, &supplies, &draws).expect("solve");
    let v = fragment_voltages(&mesh, &solution);
    for (i, neighbours) in mesh.neighbours.iter().enumerate() {
        for n in neighbours {
            let j = n.other as usize;
            let back = mesh.neighbours[j]
                .iter()
                .find(|m| m.other as usize == i)
                .expect("reciprocal");
            let (ri, rj) = post::half_resistances(SHEET, SHEET, n);
            let (rj2, ri2) = post::half_resistances(SHEET, SHEET, back);
            assert_eq!((ri, rj), (ri2, rj2));
            let dv = v[j] - v[i];
            let q_i = dv * dv * ri / (ri + rj).powi(2);
            let q_j = dv * dv * rj / (ri + rj).powi(2);
            let current = dv / (ri + rj);
            assert!(
                (q_i + q_j - current * current * (ri + rj)).abs() <= 1e-12 * (q_i + q_j).max(1e-30)
            );
        }
    }
}

#[test]
fn unsupplied_loads_and_floating_islands_are_reported() {
    let copper = region_of(&[
        rect(0.0, 0.0, 2.0 * MM, 1.0 * MM),
        rect(3.0 * MM, 0.0, 5.0 * MM, 1.0 * MM),
        rect(6.0 * MM, 0.0, 7.0 * MM, 1.0 * MM),
    ]);
    let contacts = vec![
        pad("VR.1", rect(0.0, 0.0, 0.5 * MM, 1.0 * MM)),
        pad("U1.1", rect(1.5 * MM, 0.0, 2.0 * MM, 1.0 * MM)),
        pad("U2.1", rect(4.5 * MM, 0.0, 5.0 * MM, 1.0 * MM)),
    ];
    let model = single_plane(copper, contacts);
    let mesh = mesh::build(&model, &options(28)).expect("mesh");
    let supplies = vec![Supply {
        pads: set("vr", &["VR.1"]),
        voltage_v: 1.0,
        sense: None,
        reference: None,
    }];
    let stranded = vec![Draw {
        pads: set("u2", &["U2.1"]),
        current_a: 1.0,
        reference: None,
    }];
    match run(&model, &mesh, &supplies, &stranded) {
        Err(EngineError::Unsupplied { loads, .. }) => {
            assert_eq!(loads, vec!["u2 (supply pads)".to_owned()])
        }
        other => panic!("expected an unsupplied load, got {other:?}"),
    }
    let fed = vec![Draw {
        pads: set("u1", &["U1.1"]),
        current_a: 1.0,
        reference: None,
    }];
    let solution = run(&model, &mesh, &supplies, &fed).expect("islands dropped");
    assert_eq!(solution.dropped_islands, 2);
    assert!(solution.voltages.iter().filter(|v| v.is_nan()).count() > 0);
    let electrics = electrics(&model);
    let strict = Problem {
        model: &model,
        mesh: &mesh,
        electrics: &electrics,
        plating: plating(),
        supplies: &supplies,
        draws: &fed,
        couplings: &[],
        pin_resistance_ohm: PIN,
        drop_floating_islands: false,
        scale: None,
    };
    assert!(matches!(
        circuit::solve(&strict, &FaerLu),
        Err(EngineError::FloatingCopper { islands: 2 })
    ));
    let missing = vec![Draw {
        pads: set("u9", &["U9.1"]),
        current_a: 1.0,
        reference: None,
    }];
    assert!(matches!(
        run(&model, &mesh, &supplies, &missing),
        Err(EngineError::PadNotOnCopper { .. })
    ));
}

fn two_layers() -> BoardModel {
    let land = || Contact {
        kind: ContactKind::Via(7),
        region: region_of(&[rect(4.6 * MM, 0.6 * MM, 5.4 * MM, 1.4 * MM)]),
        bounds: rect(4.6 * MM, 0.6 * MM, 5.4 * MM, 1.4 * MM),
    };
    let top = plane(
        "copper.top",
        region_of(&[rect(0.0, 0.0, 6.0 * MM, 2.0 * MM)]),
        vec![pad("VR.1", rect(0.0, 0.0, 1.0 * MM, 2.0 * MM)), land()],
    );
    let bottom = plane(
        "copper.bottom",
        region_of(&[rect(4.0 * MM, 0.0, 10.0 * MM, 2.0 * MM)]),
        vec![
            pad("U1.1", rect(9.0 * MM, 0.0, 10.0 * MM, 2.0 * MM)),
            land(),
        ],
    );
    BoardModel {
        conductors: vec![
            conductor("copper.top", 35e-6, 17.5e-6),
            conductor("copper.bottom", 35e-6, 1.6e-3 - 17.5e-6),
        ],
        planes: vec![top, bottom],
        barrels: vec![Barrel {
            hole: 7,
            net_key: "n1".into(),
            slices: vec!["copper.top".into(), "copper.bottom".into()],
            radius_m: 0.15e-3,
            plating_m: Some(20e-6),
            wall: None,
            ..Barrel::default()
        }],
    }
}

#[test]
fn a_barrel_joins_two_layers_with_its_own_resistance() {
    let model = two_layers();
    let mesh = mesh::build(&model, &options(80)).expect("mesh");
    let (supplies, draws) = strip_circuit();
    let solution = run(&model, &mesh, &supplies, &draws).expect("solve");
    assert_eq!(solution.barrels.len(), 1);
    let segment = &solution.barrels[0];
    let area = std::f64::consts::TAU * 0.15e-3 * 20e-6 + std::f64::consts::PI * 400e-12;
    let expected = 1.72e-8 * (1.6e-3 - 35e-6) / area;
    assert!((1.0 / segment.branch.conductance_s - expected).abs() < 1e-15);
    assert!((solution.segment_current_a(segment).abs() - 2.0).abs() < 1e-9);
}

fn sense(pads: &[&str], reference: Option<&[&str]>) -> Option<Sense> {
    Some(Sense {
        pads: set("sense", pads),
        reference: reference.map(|r| set("sense", r)),
    })
}

#[test]
fn remote_sense_holds_the_sensed_pad_at_the_rail_voltage() {
    let model = strip([0.0, 0.0]);
    let mesh = mesh::build(&model, &options(20)).expect("mesh");
    let (mut supplies, mut draws) = strip_circuit();
    supplies[0].sense = sense(&["U1.1"], None);
    // a load that feeds the board back raises the sensed pad: the setting
    // comes down
    for current_a in [2.0, -2.0] {
        draws[0].current_a = current_a;
        let solution = run(&model, &mesh, &supplies, &draws).expect("solve");
        let load = solution.voltages[mesh.pads["U1.1"].unwrap() as usize];
        assert!((load - 3.3).abs() < 1e-12, "{load}");
        assert_eq!((solution.solves, solution.regulations.len()), (2, 1));
        let held = &solution.regulations[0];
        assert!((held.gain - 1.0) * current_a > 0.0 && (held.gain - 1.0).abs() < 0.1);
        assert!((held.unregulated_v - 3.3) * current_a < 0.0);
        assert!(solution.relative_residual < 1e-12);
    }
}

/// Two strips side by side with a return strip below: a supply and a load on
/// each, all returning through the lower one.
fn shared_return() -> (BoardModel, Vec<Supply>, Vec<Draw>) {
    let row = |y: f64| rect(0.0, y * MM, 10.0 * MM, (y + 2.0) * MM);
    let at = |x: f64, y: f64| rect(x * MM, y * MM, (x + 1.0) * MM, (y + 1.0) * MM);
    let model = single_plane(
        region_of(&[row(0.0), row(3.0), row(6.0)]),
        vec![
            pad("G1.1", at(0.0, 0.0)),
            pad("G2.1", at(9.0, 0.0)),
            pad("G3.1", at(5.0, 1.0)),
            pad("A.1", at(0.0, 3.0)),
            pad("UA.1", at(9.0, 3.0)),
            pad("B.1", at(0.0, 6.0)),
            pad("UB.1", at(9.0, 6.0)),
        ],
    );
    let supply = |id: &str, pad: &str, voltage_v: f64, at: &str| Supply {
        pads: set(id, &[pad]),
        voltage_v,
        sense: sense(&[at], Some(&["G2.1"])),
        reference: Some(set(id, &["G1.1"])),
    };
    let draw = |pad: &str, current_a: f64| Draw {
        pads: set(pad, &[pad]),
        current_a,
        reference: Some(set(pad, &["G2.1"])),
    };
    let supplies = vec![
        supply("a", "A.1", 1.2, "UA.1"),
        supply("b", "B.1", 0.9, "UB.1"),
    ];
    (model, supplies, vec![draw("UA.1", 3.0), draw("UB.1", 5.0)])
}

#[test]
fn every_supply_is_held_at_its_own_sense_pads() {
    let (model, supplies, draws) = shared_return();
    let mesh = mesh::build(&model, &options(200)).expect("mesh");
    let solution = run(&model, &mesh, &supplies, &draws).expect("solve");
    let v = |pad: &str| solution.voltages[mesh.pads[pad].unwrap() as usize];
    assert!((v("UA.1") - v("G2.1") - 1.2).abs() < 1e-9);
    assert!((v("UB.1") - v("G2.1") - 0.9).abs() < 1e-9);
    assert_eq!((solution.solves, solution.regulations.len()), (3, 2));
    assert!((solution.supply_current_a[0] - 3.0).abs() < 1e-6);
    assert!(solution.max_kcl_error_a < 1e-6);
}

#[test]
fn two_supplies_at_one_sense_point_move_together_and_one_that_does_not_feed_its_own_fails() {
    let (model, mut supplies, draws) = shared_return();
    let mesh = mesh::build(&model, &options(200)).expect("mesh");
    // a second supply of rail b, next to its load
    supplies.push(Supply {
        pads: set("b2", &["UB.1"]),
        ..supplies[1].clone()
    });
    let solution = run(&model, &mesh, &supplies, &draws).expect("solve");
    let gain = |i: usize| solution.regulations[i].gain;
    assert_eq!(solution.regulations.len(), 3);
    assert!((gain(1) - gain(2)).abs() < 1e-15);
    // a's sense pads on b's copper
    supplies.truncate(2);
    supplies[0].sense = sense(&["B.1"], Some(&["G2.1"]));
    let error = run(&model, &mesh, &supplies, &draws).expect_err("refused");
    assert!(error.to_string().contains("cannot hold the voltage"));
}

#[test]
fn results_do_not_depend_on_translation_or_polygon_order() {
    let (supplies, draws) = strip_circuit();
    let drop_of = |model: &BoardModel| {
        let mesh = mesh::build(model, &options(60)).expect("mesh");
        let s = run(model, &mesh, &supplies, &draws).expect("solve");
        s.voltages[mesh.pads["VR.1"].unwrap() as usize]
            - s.voltages[mesh.pads["U1.1"].unwrap() as usize]
    };
    let base = drop_of(&strip([0.0, 0.0]));
    let moved = drop_of(&strip([12_345_678.0, -98_765_432.0]));
    assert!((base - moved).abs() < 1e-9 * base, "{base} {moved}");
    let mut reordered = strip([0.0, 0.0]);
    reordered.planes[0].contacts.reverse();
    for polygon in &mut reordered.planes[0].copper {
        for ring in polygon.iter_mut() {
            ring.rotate_left(1);
        }
    }
    assert!((base - drop_of(&reordered)).abs() < 1e-12 * base);
}

/// Mean of each raster column over the rows that hold values.
fn column_means(raster: &dc_grid::raster::SliceRaster) -> Vec<f64> {
    let (nx, ny) = (raster.nx as usize, raster.ny as usize);
    (0..nx)
        .map(|i| {
            let column: Vec<f64> = (0..ny)
                .map(|j| f64::from(raster.values[j * nx + i]))
                .filter(|v| v.is_finite())
                .collect();
            column.iter().sum::<f64>() / column.len().max(1) as f64
        })
        .collect()
}

#[test]
fn coarse_cells_are_drawn_with_their_slope_not_flat() {
    use dc_grid::raster::{self, Slope};
    let model = strip([0.0, 0.0]);
    // One split cell makes the raster lattice half the background pitch.
    let mut refinement = dc_grid::refine::Refinement::default();
    refinement.split(0, 0, [4, 0]);
    refinement.balance(1);
    let mesh = mesh::build_refined(&model, &options(20), refinement).expect("mesh");
    let (supplies, draws) = strip_circuit();
    let solution = run(&model, &mesh, &supplies, &draws).expect("solve");
    let voltages = fragment_voltages(&mesh, &solution);
    let gradients = post::gradients(&mesh, &voltages);
    let level = raster::display_level(&mesh);
    assert_eq!(level, 1);
    let slope = Slope::new(&mesh, &voltages, &gradients);
    let smooth =
        column_means(&raster::rasters((&model, None), &mesh, &voltages, level, Some(&slope))[0]);
    let flat = column_means(&raster::rasters((&model, None), &mesh, &voltages, level, None)[0]);
    // Away from the pads the field is linear in x: equal steps per column.
    let steps = |c: &[f64]| -> Vec<f64> {
        let start = (c.len() / 2) - 6;
        (start..start + 10).map(|i| c[i] - c[i + 1]).collect()
    };
    let (s, f) = (steps(&smooth), steps(&flat));
    let ratio = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        / s.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(ratio < 1.2, "slope-drawn steps {s:?}");
    // Flat drawing repeats a coarse cell's value: some steps are zero.
    assert!(f.iter().any(|d| d.abs() < 1e-12), "flat steps {f:?}");
}

#[test]
fn a_coarse_cell_at_an_edge_is_drawn_only_where_its_copper_is() {
    use dc_grid::raster;
    // A right triangle: its long side, x / 10 + y / 7 = 1 mm, cuts the coarse cells.
    let ring = vec![[0.0, 0.0], [10.0 * MM, 0.0], [0.0, 7.0 * MM]];
    let model = single_plane(vec![vec![ring]], Vec::new());
    let mut refinement = dc_grid::refine::Refinement::default();
    refinement.split(0, 0, [2, 2]);
    refinement.balance(1);
    let mesh = mesh::build_refined(&model, &options(200), refinement).expect("mesh");
    let level = raster::display_level(&mesh);
    assert_eq!(level, 1);
    let ones = vec![1.0; mesh.fragments.len()];
    let drawn = &raster::rasters((&model, None), &mesh, &ones, level, None)[0];
    let lattice = mesh.grid.at(level);
    let side = lattice.dx_m;
    let mut edge_cells = 0;
    for (k, value) in drawn.values.iter().enumerate() {
        let k = k as i64;
        let [x, y] = lattice.cell_centre(drawn.ix0 + k % drawn.nx, drawn.iy0 + k / drawn.nx);
        if x < side || y < side {
            continue;
        }
        // How far a point is beyond the long side, from 0 on it.
        let beyond = |half: f64| (x + half * side) / 0.010 + (y + half * side) / 0.007 - 1.0;
        if beyond(-0.6) > 0.0 {
            assert!(value.is_nan(), "drawn at {x}, {y}, off the copper");
        } else if beyond(-0.5) < 0.0 {
            assert!(!value.is_nan(), "blank at {x}, {y}, where there is copper");
            edge_cells += usize::from(beyond(0.5) > 0.0);
        }
    }
    assert!(edge_cells > 5, "{edge_cells} cells at the edge");
}

#[test]
fn a_distributed_pad_takes_its_current_uniformly_over_its_copper() {
    let model = strip([0.0, 0.0]);
    let (supplies, draws) = strip_circuit();
    let solve = |contact| {
        let options = mesh::MeshOptions {
            contact,
            ..options(80)
        };
        let mesh = mesh::build(&model, &options).expect("mesh");
        assert_eq!((mesh.grid.nx, mesh.grid.ny), (20, 4));
        let solution = run(&model, &mesh, &supplies, &draws).expect("solve");
        assert!((solution.supply_current_a[0] - 2.0).abs() < 1e-9);
        assert!(solution.max_kcl_error_a < 1e-9);
        let pad = |key: &str| {
            mesh.pad_spread[key]
                .iter()
                .map(|&(u, w)| w * solution.voltages[u as usize])
                .sum::<f64>()
        };
        (mesh.pad_spread["U1.1"].len(), pad("VR.1") - pad("U1.1"))
    };
    let (ideal_parts, ideal) = solve(mesh::PadContact::Ideal);
    let (spread_parts, spread) = solve(mesh::PadContact::Distributed);
    assert_eq!((ideal_parts, spread_parts), (1, 8));
    // Half a millimetre cells. The load pad's two columns take I/2 each, so
    // its mean sits a quarter of one column step's drop below the
    // equipotential pad's. The source pad's columns meet the supply through
    // half the pin conductance each: the outer one carries i0 = I / (2 + G R)
    // across to the inner, which sits (i1 - i0) / 2G below their mean.
    let step = SHEET * 0.5e-3 / 2e-3;
    let g = 0.5 / PIN;
    let i0 = 2.0 / (2.0 + g * step);
    let source_side = (2.0 - 2.0 * i0) / (2.0 * g);
    assert!((ideal - 17.0 * step * 2.0).abs() < 1e-12, "{ideal}");
    assert!(
        ((spread - ideal) - step * 2.0 / 4.0 - source_side).abs() < 1e-12,
        "{}",
        spread - ideal
    );
}
