//! Required checks of the DC answers: uniform strip, parallel vias, neck
//! hotspot, limit verdicts, widening fix, determinism.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration tests fail loudly by design"
)]

use super::support::*;
use dc_grid::checks::budget::{Basis, budget};
use dc_grid::checks::fixes::{Change, FixOptions, fixes, worst_load};
use dc_grid::checks::hotspots::{HotspotOptions, TopPeaks, hotspots};
use dc_grid::checks::limits::Limits;
use dc_grid::checks::verdict::{DrawKind, Verdict, verdicts};
use dc_grid::checks::vias::{HoleCheck, ViaGroupOptions, hole_checks, parallel_groups};
use dc_grid::circuit::{Coupling, Law};

const LOAD: &str = "load";
const RAIL: &str = "rail";

fn no_limits() -> Limits {
    Limits::default()
}

fn density_limit(limit: f64) -> Limits {
    Limits {
        max_current_density_a_per_m2: Some(limit),
        ..Limits::default()
    }
}

/// Every fragment above a token density, so the whole strip is one group.
fn whole_copper() -> Limits {
    density_limit(1.0)
}

const VIA_GROUPS: ViaGroupOptions = ViaGroupOptions {
    max_distance_m: 0.1e-3,
    overload_multiple: 1.5,
};

const FIXES: FixOptions = FixOptions {
    widen_factor: 1.2,
    hotspot: HotspotOptions {
        top: None,
        skip_under_contacts: false,
    },
    via_groups: VIA_GROUPS,
};

fn close(value: f64, expected: f64, relative: f64) {
    assert!(
        (value - expected).abs() <= relative * expected.abs(),
        "{value} against {expected}"
    );
}

fn limits_with_voltage(load: &str, volts: f64) -> Limits {
    let mut limits = no_limits();
    limits.min_load_voltage.insert(load.into(), volts);
    limits
}

fn limits_with_drop(id: &str, volts: f64) -> Limits {
    let mut limits = no_limits();
    limits.max_drop.insert(id.into(), volts);
    limits
}

#[test]
fn uniform_strip_matches_sheet_formula_to_one_percent() {
    let run = solve_run(strip_case(2.0));
    let setup = setup(LOAD, RAIL);
    let limits = no_limits();
    let verdict = &verdicts(&run, &setup, &limits).expect("verdicts")[0];
    let width_m = 2.0e-3;
    let length_m = 9.5e-3; // pad-centre distance on the 0.5 mm grid
    let expected_drop = SHEET_OHM_PER_SQ * length_m / width_m * CURRENT_A;
    let expected_density = CURRENT_A / (width_m * THICKNESS_M);
    assert!(
        ((verdict.drop_v - expected_drop) / expected_drop).abs() < 0.01,
        "verdict drop {} expected {expected_drop}",
        verdict.drop_v
    );
    let budget = budget(&run, &setup, LOAD).expect("budget");
    let side = &budget.supply;
    assert_eq!(side.basis, Basis::LoadDrop);
    assert!(budget.return_side.is_none());
    close(side.mean_drop_v, verdict.drop_v, 1e-9);
    close(side.copper[0].volts_v, expected_drop, 0.01);
    close(side.volts_sum(), side.mean_drop_v, 1e-6);
    close(side.volts_sum(), verdict.drop_v, 1e-6);
    let shares = side.copper[0].share + side.series[0].share;
    close(shares, 1.0, 1e-12);
    let mut densities = run.fields.current_density_a_per_m2.clone();
    densities.sort_by(f64::total_cmp);
    let median = densities[densities.len() / 2];
    assert!(
        ((median - expected_density) / expected_density).abs() < 0.01,
        "median density {median} expected {expected_density}"
    );
}

#[test]
fn limits_give_pass_fail_and_unjudged() {
    let run = solve_run(strip_case(2.0));
    let setup = setup(LOAD, RAIL);
    let empty = verdicts(&run, &setup, &no_limits()).expect("unjudged");
    assert_eq!(empty.len(), 1);
    assert_eq!(empty[0].verdict, Verdict::Unjudged);
    assert!(empty[0].voltage.limit.is_none());
    assert!(empty[0].drop.limit.is_none());

    let pass = verdicts(&run, &setup, &limits_with_voltage(LOAD, 0.99)).expect("pass");
    assert_eq!(pass[0].verdict, Verdict::Pass);
    assert!(pass[0].voltage.margin.expect("margin") > 0.0);
    assert!(pass[0].voltage.margin_pct.expect("percent") > 0.0);

    let fail = verdicts(&run, &setup, &limits_with_voltage(LOAD, 0.999)).expect("fail");
    assert_eq!(fail[0].verdict, Verdict::Fail);
    assert!(fail[0].voltage.margin.expect("margin") < 0.0);

    let drop_pass = verdicts(&run, &setup, &limits_with_drop(RAIL, 0.01)).expect("drop pass");
    assert_eq!(drop_pass[0].verdict, Verdict::Pass);
    let drop_fail = verdicts(&run, &setup, &limits_with_drop(LOAD, 0.001)).expect("drop fail");
    assert_eq!(drop_fail[0].verdict, Verdict::Fail);
    let load_overrides_rail = limits_with_drop(LOAD, 0.001);
    let mut both = load_overrides_rail;
    both.max_drop.insert(RAIL.into(), 0.01);
    let verdict = verdicts(&run, &setup, &both).expect("override");
    assert_eq!(verdict[0].verdict, Verdict::Fail);
}

fn amps(hole: &HoleCheck) -> f64 {
    hole.current_a.expect("solved hole")
}

/// Hole currents of `n` equal vias, each checked to be an equal share.
fn equal_shares(n: u32) -> Vec<HoleCheck> {
    let checks = hole_checks(&solve_run(via_case(n)), &no_limits()).expect("hole checks");
    assert_eq!(checks.len(), n as usize);
    let total: f64 = checks.iter().map(amps).sum();
    assert!((total - CURRENT_A).abs() < 1e-6, "total {total}");
    let share = 1.0 / f64::from(n);
    assert!(
        checks
            .iter()
            .all(|h| (amps(h) / total - share).abs() < 1e-3)
    );
    checks
}

#[test]
fn parallel_vias_share_equally_and_removing_one_raises_the_rest() {
    let (four, three) = (equal_shares(4), equal_shares(3));
    for (old, new) in four.iter().zip(&three) {
        assert_eq!(old.hole, new.hole);
        assert!(amps(new) > 1.1 * amps(old), "{new:?} against {old:?}");
    }
    assert!(four.iter().all(|h| h.density_a_per_m2 > Some(0.0)));
}

#[test]
fn equal_vias_split_the_budget_and_the_group_equally() {
    let run = solve_run(via_case(4));
    let side = budget(&run, &setup(LOAD, RAIL), LOAD)
        .expect("budget")
        .supply;
    assert_eq!(side.vias.len(), 4);
    for via in &side.vias {
        close(via.volts_v, side.vias[0].volts_v, 1e-3);
    }
    close(side.volts_sum(), side.mean_drop_v, 1e-6);
    let groups = parallel_groups(&run, &VIA_GROUPS).expect("groups");
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].holes.len(), 4);
    for hole in &groups[0].holes {
        assert!((hole.share - 0.25).abs() < 1e-3 && !hole.overloaded);
    }
}

#[test]
fn hole_currents_are_judged_on_both_sides_of_a_limit() {
    let run = solve_run(via_case(4));
    for (limit, expected) in [
        (None, Verdict::Unjudged),
        (Some(CURRENT_A), Verdict::Pass),
        (Some(CURRENT_A / 8.0), Verdict::Fail),
    ] {
        let limits = Limits {
            max_via_current_a_default: limit,
            ..Limits::default()
        };
        let checks = hole_checks(&run, &limits).expect("hole checks");
        assert!(checks.iter().all(|h| h.current.verdict == expected));
    }
}

#[test]
fn a_neck_is_one_hotspot_at_the_neck_with_its_width() {
    let run = solve_run(neck_case(4_000));
    let spots = hotspots(&run, &density_limit(25e6), &HotspotOptions::default()).expect("hotspots");
    assert_eq!(spots.len(), 1, "spots {spots:#?}");
    let spot = &spots[0];
    assert_eq!(spot.net, "n1");
    assert_eq!(spot.layer, "copper.top");
    assert!(
        spot.centroid_m[0] > 9.0e-3 && spot.centroid_m[0] < 11.0e-3,
        "centroid x {} outside neck",
        spot.centroid_m[0]
    );
    assert!(
        spot.centroid_m[1] > 0.75e-3 && spot.centroid_m[1] < 1.25e-3,
        "centroid y {} outside neck",
        spot.centroid_m[1]
    );
    assert_eq!(spot.verdict, Verdict::Fail);
    close(spot.current_a, CURRENT_A, 0.02);
    let expected_width = 0.5e-3;
    assert!(
        (spot.width_estimate_m - expected_width).abs() <= 0.15 * expected_width,
        "width estimate {} against {expected_width} (current {}, peak {})",
        spot.width_estimate_m,
        spot.current_a,
        spot.peak_density_a_per_m2
    );
}

#[test]
fn widening_fix_matches_a_widened_strip_resolve() {
    let run = solve_run(strip_case(2.0));
    let setup = setup(LOAD, RAIL);
    let proposals = fixes(&run, &setup, &whole_copper(), &FIXES).expect("fixes");
    assert_eq!(proposals.load, LOAD);
    let widen = &proposals.fixes[0];
    assert!(matches!(widen.change, Change::Widen { .. }));
    assert_eq!(widen.basis, Basis::LoadDrop);
    let drop = |run: &_| verdicts(run, &setup, &no_limits()).expect("verdicts")[0].drop_v;
    let actual = drop(&solve_run(strip_case(2.4))) - drop(&run);
    assert!(actual < 0.0 && widen.predicted_change_v < 0.0);
    close(widen.predicted_change_v, actual, 0.2);
}

#[test]
fn adding_a_via_is_predicted_from_the_group_share() {
    let run = solve_run(via_case(3));
    let setup = setup(LOAD, RAIL);
    let proposals = fixes(&run, &setup, &density_limit(1e12), &FIXES).expect("fixes");
    assert_eq!(proposals.fixes.len(), 1);
    let add = &proposals.fixes[0];
    assert_eq!(
        add.change,
        Change::AddVia {
            holes: vec![7, 8, 9]
        }
    );
    let drop = |run: &_| verdicts(run, &setup, &no_limits()).expect("verdicts")[0].drop_v;
    let actual = drop(&solve_run(via_case(4))) - drop(&run);
    close(add.predicted_change_v, actual, 0.01);
}

/// A supply strip and, 4 mm away, its return; load return at x 4.
fn loop_case(volts: f64) -> Case {
    let mut source = supply("src", "SRC.1");
    source.voltage_v = volts;
    source.reference = Some(pads("src", &["SRC.2"]));
    let mut load = draw(LOAD, "LOAD.1", 2.0);
    load.reference = Some(pads(LOAD, &["LOAD.2"]));
    strips_case(
        &[
            Strip {
                y_mm: 0.0,
                length_mm: 10.0,
                columns: &[("SRC.1", 0.0), ("LOAD.1", 9.0)],
            },
            Strip {
                y_mm: 4.0,
                length_mm: 10.0,
                columns: &[("SRC.2", 0.0), ("LOAD.2", 4.0)],
            },
        ],
        vec![source],
        vec![load],
    )
}

#[test]
fn return_copper_is_budgeted_and_judged_with_the_supply() {
    let run = solve_run(loop_case(1.0));
    let setup = setup(LOAD, RAIL);
    let load = &verdicts(&run, &setup, &no_limits()).expect("verdicts")[0];
    let step = 0.5 * SHEET_OHM_PER_SQ;
    close(load.supply_drop_v, 2.0 * 9.0 * step, 1e-2);
    close(load.return_drop_v, 2.0 * 4.0 * step, 1e-2);
    close(load.supply_drop_v + load.return_drop_v, load.drop_v, 1e-9);
    let budget = budget(&run, &setup, LOAD).expect("budget");
    let back = budget.return_side.as_ref().expect("return");
    assert_eq!(back.basis, Basis::LoadDrop);
    close(budget.supply.volts_sum(), load.supply_drop_v, 1e-6);
    close(back.volts_sum(), load.return_drop_v, 1e-6);
}

/// A bead's load has no ground pad: its current comes back where the return
/// is held, at the source, and must not read as the source running backwards.
#[test]
fn a_load_without_return_pads_does_not_stop_the_others() {
    let mut case = loop_case(1.0);
    case.draws.push(draw("bead", "LOAD.1", 5.0));
    let run = solve_run(case);
    let setup = setup(LOAD, RAIL);
    let budget = budget(&run, &setup, LOAD).expect("budget");
    let back = budget.return_side.as_ref().expect("return");
    let step = 0.5 * SHEET_OHM_PER_SQ;
    // the bead's 5 A enters and leaves at the source's return pad
    close(back.current_a, 7.0, 1e-6);
    close(back.power_w, 2.0 * 2.0 * 4.0 * step, 1e-2);
    close(back.volts_sum(), back.mean_drop_v, 1e-6);
}

#[test]
fn a_negative_rail_is_judged_by_magnitude() {
    let mut case = loop_case(-1.0);
    // Two supply pins; the far one sees the least voltage.
    case.draws[0].pads = pads(LOAD, &["SRC.1", "LOAD.1"]);
    let run = solve_run(case);
    let setup = setup(LOAD, RAIL);
    let load = &verdicts(&run, &setup, &limits_with_voltage(LOAD, 0.9)).expect("verdicts")[0];
    assert!(load.load_voltage_v < 0.0 && load.drop_v > 0.0);
    assert_eq!(load.worst_pin, "LOAD.1");
    close(load.pins[1].current_a, 1.0, 1e-12);
    assert_eq!(load.verdict, Verdict::Pass);
    let failed = verdicts(&run, &setup, &limits_with_voltage(LOAD, 0.9999)).expect("verdicts");
    assert_eq!(failed[0].verdict, Verdict::Fail);
    let budget = budget(&run, &setup, LOAD).expect("budget");
    close(budget.supply.volts_sum(), load.supply_drop_v, 1e-6);
}

#[test]
fn a_shared_rail_says_so_and_sums_to_the_mean_drop() {
    let case = strips_case(
        &[Strip {
            y_mm: 0.0,
            length_mm: 10.0,
            columns: &[("SRC.1", 0.0), ("A.1", 4.0), ("B.1", 9.0)],
        }],
        vec![supply("src", "SRC.1")],
        vec![draw("a", "A.1", 3.0), draw("b", "B.1", 1.0)],
    );
    let run = solve_run(case);
    let setup = setup_of(&[("a", RAIL), ("b", RAIL)], &[]);
    let loads = verdicts(&run, &setup, &no_limits()).expect("verdicts");
    let side = budget(&run, &setup, "b").expect("budget").supply;
    assert_eq!(
        side.basis,
        Basis::RailPower {
            loads: vec!["a".into(), "b".into()]
        }
    );
    close(side.current_a, 4.0, 1e-12);
    let mean = 0.75 * loads[0].drop_v + 0.25 * loads[1].drop_v;
    close(side.volts_sum(), mean, 1e-6);
    // Without limits the farther load is the worst; a limit on the nearer
    // one makes that the only one with a margin.
    assert_eq!(worst_load(&loads).expect("worst").load, "b");
    let judged = verdicts(&run, &setup, &limits_with_drop("a", 0.001)).expect("verdicts");
    assert_eq!(worst_load(&judged).expect("worst").load, "a");
}

#[test]
fn a_converter_input_counts_as_a_load_of_its_rail() {
    let mut output = supply("out", "C.2");
    output.voltage_v = 0.5;
    let mut case = strips_case(
        &[
            Strip {
                y_mm: 0.0,
                length_mm: 10.0,
                columns: &[("SRC.1", 0.0), ("A.1", 4.0), ("C.1", 9.0)],
            },
            Strip {
                y_mm: 4.0,
                length_mm: 10.0,
                columns: &[("C.2", 0.0), ("B.1", 9.0)],
            },
        ],
        vec![supply("src", "SRC.1"), output],
        vec![
            draw("a", "A.1", 1.0),
            draw("b", "B.1", 2.0),
            draw("buck", "C.1", 0.0),
        ],
    );
    case.couplings = vec![Coupling {
        id: "buck".into(),
        draw: 2,
        supply: 1,
        law: Law::Switching {
            efficiency: sim_contracts::Efficiency::Fraction(0.9),
        },
    }];
    let run = solve_run(case);
    let setup = setup_of(&[("a", "in"), ("b", "core")], &[("buck", "in")]);
    let loads = verdicts(&run, &setup, &no_limits()).expect("verdicts");
    assert_eq!(loads[2].kind, DrawKind::ConverterInput);
    // About 0.5 V * 2 A / (0.9 * 1 V).
    close(loads[2].current_a, 1.111, 0.01);
    let shared = budget(&run, &setup, "a").expect("budget").supply;
    assert_eq!(
        shared.basis,
        Basis::RailPower {
            loads: vec!["a".into(), "buck".into()]
        }
    );
    close(shared.volts_sum(), shared.mean_drop_v, 1e-6);
    let own = budget(&run, &setup, "b").expect("budget").supply;
    assert_eq!(own.basis, Basis::LoadDrop);
    close(own.volts_sum(), loads[1].drop_v, 1e-6);
}

#[test]
fn a_back_fed_source_is_refused_not_budgeted() {
    let mut low = supply("low", "LOW.1");
    low.voltage_v = 0.9;
    let case = strips_case(
        &[Strip {
            y_mm: 0.0,
            length_mm: 10.0,
            columns: &[("SRC.1", 0.0), ("LOAD.1", 4.0), ("LOW.1", 9.0)],
        }],
        vec![supply("src", "SRC.1"), low],
        vec![draw(LOAD, "LOAD.1", 1.0)],
    );
    let error = budget(&solve_run(case), &setup(LOAD, RAIL), LOAD).expect_err("back-fed");
    assert!(error.contains("source low"), "{error}");
}

#[test]
fn the_top_peaks_are_separate_necks() {
    let run = solve_run(two_neck_case());
    let options = HotspotOptions {
        top: Some(TopPeaks {
            count: 2,
            floor: 0.5,
        }),
        skip_under_contacts: false,
    };
    let spots = hotspots(&run, &no_limits(), &options).expect("hotspots");
    assert_eq!(spots.len(), 2);
    assert!((9.0e-3..11.0e-3).contains(&spots[0].centroid_m[0]));
    assert!((19.0e-3..21.0e-3).contains(&spots[1].centroid_m[0]));
    for spot in &spots {
        assert_eq!(spot.verdict, Verdict::Unjudged);
        close(spot.current_a, CURRENT_A, 0.02);
    }
    let neither = hotspots(&run, &no_limits(), &HotspotOptions::default());
    assert!(neither.is_err());
}

#[test]
fn a_group_around_a_via_carries_the_barrel_current() {
    let run = solve_run(via_case(1));
    let spots = hotspots(&run, &whole_copper(), &HotspotOptions::default()).expect("hotspots");
    // The whole of each layer: in at a pad, out through the barrel.
    assert_eq!(spots.len(), 2);
    for spot in &spots {
        close(spot.current_a, CURRENT_A, 1e-6);
    }
}

#[test]
fn a_hole_the_solve_short_circuits_is_never_passed() {
    let mut case = via_case(2);
    // One pad on both layers over the holes: an ideal contact makes them,
    // and both layers, one node.
    let area = rect(4.8 * MM, 0.8 * MM, 5.2 * MM, 1.2 * MM);
    for plane in &mut case.model.planes {
        plane.contacts.push(pad("J.1", area));
    }
    let run = solve_run(case);
    let limits = Limits {
        max_via_current_a_default: Some(100.0),
        ..Limits::default()
    };
    for hole in hole_checks(&run, &limits).expect("holes") {
        assert_eq!(hole.current_a, None);
        assert_eq!(hole.current.verdict, Verdict::Unjudged);
    }
    assert!(
        parallel_groups(&run, &VIA_GROUPS)
            .expect("groups")
            .is_empty()
    );
}

#[test]
fn limit_ids_are_checked() {
    let run = solve_run(neck_case(4_000));
    let mut limits = no_limits();
    let setup = setup(LOAD, RAIL);
    let typo = verdicts(&run, &setup, &limits_with_voltage("laod", 0.9)).expect_err("typo");
    assert!(typo.contains("laod"), "{typo}");
    limits.max_via_current_a.insert("nope".into(), 1.0);
    assert!(hole_checks(&run, &limits).is_err());
}

#[test]
fn repeated_solves_give_the_same_answers() {
    let answers = || {
        let setup = setup(LOAD, RAIL);
        let necks = solve_run(two_neck_case());
        let top = HotspotOptions {
            top: Some(TopPeaks {
                count: 5,
                floor: 0.7,
            }),
            skip_under_contacts: false,
        };
        let vias = solve_run(via_case(4));
        (
            hotspots(&necks, &no_limits(), &top).expect("hotspots"),
            verdicts(&vias, &setup, &no_limits()).expect("verdicts"),
            budget(&vias, &setup, LOAD).expect("budget"),
            hole_checks(&vias, &no_limits()).expect("holes"),
            parallel_groups(&vias, &VIA_GROUPS).expect("groups"),
            fixes(&vias, &setup, &whole_copper(), &FIXES).expect("fixes"),
        )
    };
    assert_eq!(answers(), answers());
}
