//! Temperature in time on networks with a known answer: a lumped capacity
//! against the exponential, second order at fixed steps, a power step where
//! two phases meet, radiation against its closed form, copper whose loss
//! follows its temperature, and the long-time limit.

#![allow(clippy::expect_used, clippy::panic, reason = "integration test crate")]

use board_thermal::boundary::{Convection, FaceBoundary};
use board_thermal::network::{Face, Network, Surface};
use board_thermal::steady::{self, Environment, SteadyOptions};
use board_thermal::transient::{self, Copper, Counts, Moment, Phase, Problem, Watch};

const AMBIENT_C: f64 = 25.0;

/// Every step's time and first node's temperature, and the phase ends.
#[derive(Default)]
struct Log {
    points: Vec<(f64, f64)>,
    ends_s: Vec<f64>,
}

impl Watch for Log {
    fn at(&mut self, now: &Moment<'_>) {
        self.points.push((now.t_s, now.temperature_c[0]));
        if now.ends_phase {
            self.ends_s.push(now.t_s);
        }
    }
}

fn faces(top: FaceBoundary) -> Environment {
    Environment {
        ambient_c: AMBIENT_C,
        surroundings_c: AMBIENT_C,
        top,
        bottom: FaceBoundary::ADIABATIC,
        edges: FaceBoundary::ADIABATIC,
    }
}

/// One node of capacity `c` tied to ambient through `g`.
fn lumped(c: f64, g: f64) -> Network {
    let mut net = Network::new(1);
    net.capacity_j_per_k[0] = c;
    net.tie(0, g, AMBIENT_C);
    net
}

/// `heat_w` for `duration_s`, the ties at ambient, faces that lose nothing.
fn phase(net: &Network, duration_s: f64, heat_w: &[f64]) -> Phase {
    Phase {
        duration_s,
        heat_w: heat_w.to_vec(),
        copper_w: Vec::new(),
        environment: faces(FaceBoundary::ADIABATIC),
        held_c: vec![AMBIENT_C; net.ties.len()],
    }
}

fn solve(problem: &Problem<'_>) -> (Log, Vec<f64>, Counts) {
    let mut log = Log::default();
    let (end, counts) = transient::solve(problem, &mut log).expect("transient");
    (log, end, counts)
}

fn run(
    net: &Network,
    phases: &[Phase],
    (start_c, tolerance_k): (&[f64], f64),
) -> (Log, Vec<f64>, Counts) {
    let copper = Copper::default();
    solve(&Problem {
        net,
        phases,
        repeat: 1,
        copper: &copper,
        start_c,
        tolerance_k,
        fixed: None,
    })
}

#[test]
fn a_lumped_capacity_cools_by_the_exponential() {
    let (c, g, start) = (2.0, 0.1, 125.0);
    let net = lumped(c, g);
    let (log, _, counts) = run(&net, &[phase(&net, 60.0, &[0.0])], (&[start], 1e-6));
    let mut worst = 0.0f64;
    for (t, v) in &log.points {
        let exact = AMBIENT_C + (start - AMBIENT_C) * (-t * g / c).exp();
        worst = worst.max((v - exact).abs());
    }
    println!("{counts:?}, worst {worst:.2e} K");
    assert!(worst < 1e-4, "worst {worst:e}");
    assert_eq!(log.ends_s, [60.0]);
    assert_eq!(log.points[0], (0.0, start));
    // Steps are powers of two of the phase: few sizes, few factorisations.
    assert!(counts.factorizations < 20, "{counts:?}");
}

#[test]
fn fixed_steps_converge_at_second_order() {
    let (c, g, start, end_s) = (2.0, 0.1, 125.0, 20.0);
    let net = lumped(c, g);
    let exact = AMBIENT_C + (start - AMBIENT_C) * (-end_s * g / c).exp();
    let error = |halvings: u32| {
        let phases = [phase(&net, end_s, &[0.0])];
        let (_, t, counts) = solve(&Problem {
            net: &net,
            phases: &phases,
            repeat: 1,
            copper: &Copper::default(),
            start_c: &[start],
            tolerance_k: 1.0,
            fixed: Some(halvings),
        });
        assert_eq!(counts.accepted, 1 << halvings);
        assert_eq!(counts.factorizations, 1);
        (t[0] - exact).abs()
    };
    let (r1, r2) = (error(2) / error(3), error(3) / error(4));
    assert!(
        (3.6..4.4).contains(&r1) && (3.8..4.2).contains(&r2),
        "{r1} {r2}"
    );
}

#[test]
fn a_power_step_where_phases_meet_is_not_smeared() {
    let (c, g, p, on) = (2.0, 0.1, 1.5, 10.0);
    let net = lumped(c, g);
    let phases = [phase(&net, on, &[0.0]), phase(&net, 70.0, &[p])];
    let (log, _, _) = run(&net, &phases, (&[AMBIENT_C], 1e-6));
    assert_eq!(log.ends_s, [on, 80.0]);
    for (t, v) in &log.points {
        let since = (t - on).max(0.0);
        let exact = AMBIENT_C + p / g * (1.0 - (-since * g / c).exp());
        assert!((v - exact).abs() < 1e-4, "t {t}: {v} vs {exact}");
    }
}

#[test]
fn a_plate_that_only_radiates_cools_by_its_closed_form() {
    // C dT/dt = -e s A (T^4 - 0): 1/T^3 = 1/T0^3 + 3 e s A t / C, against
    // surroundings at absolute zero.
    let (c, area, emissivity) = (10.0, 0.01, 0.8);
    let mut net = Network::new(1);
    net.capacity_j_per_k[0] = c;
    net.surfaces.push(Surface {
        node: 0,
        face: Face::Top,
        area_m2: area,
        emissivity: None,
        own: None,
        inner_w_per_k: f64::INFINITY,
    });
    let mut space = phase(&net, 2_000.0, &[0.0]);
    space.environment = faces(FaceBoundary {
        convection: Convection::None,
        emissivity,
    });
    space.environment.surroundings_c = -273.15;
    let start = 400.0;
    let (log, _, counts) = run(&net, &[space], (&[start - 273.15], 1e-3));
    for (t, v) in &log.points {
        let rate = 3.0 * emissivity * 5.670_374e-8 * area * t / c;
        let exact = (1.0 / (1.0 / f64::powi(start, 3) + rate)).cbrt() - 273.15;
        assert!((v - exact).abs() < 0.02, "t {t}: {v} vs {exact}");
    }
    println!("{counts:?}");
    assert!(counts.accepted < 200, "{counts:?}");
}

#[test]
fn copper_that_heats_up_loses_more() {
    // C dT/dt = P (1 + a (T - T0)) - G (T - T0): an exponential with G - a P.
    let (c, g, p, a) = (2.0, 0.1, 5.0, 3.93e-3);
    let net = lumped(c, g);
    let mut on = phase(&net, 100.0, &[0.0]);
    on.copper_w = vec![p];
    let copper = Copper {
        at_c: vec![AMBIENT_C],
        coefficient_per_k: a,
        reference_c: AMBIENT_C,
    };
    let (log, _, _) = solve(&Problem {
        net: &net,
        phases: &[on],
        repeat: 1,
        copper: &copper,
        start_c: &[AMBIENT_C],
        tolerance_k: 1e-5,
        fixed: None,
    });
    let net_g = g - a * p;
    for (t, v) in &log.points {
        let exact = AMBIENT_C + p / net_g * (1.0 - (-t * net_g / c).exp());
        assert!((v - exact).abs() < 5e-3, "t {t}: {v} vs {exact}");
    }
}

/// A chain of four nodes with different capacities, heated at one end, tied
/// at the other, with a node of no capacity (a junction) inside, and a face
/// that convects through the row under it.
fn chain() -> (Network, Vec<f64>, Environment) {
    let mut net = Network::new(4);
    net.capacity_j_per_k = vec![0.5, 0.0, 3.0, 1.0];
    net.link(0, 1, 0.2);
    net.link(1, 2, 0.05);
    net.link(2, 3, 0.4);
    net.tie(3, 0.1, AMBIENT_C);
    net.surfaces.push(Surface {
        node: 2,
        face: Face::Top,
        area_m2: 1e-3,
        emissivity: None,
        own: None,
        inner_w_per_k: 0.05,
    });
    let top = FaceBoundary {
        convection: Convection::Fixed { h_w_per_m2_k: 10.0 },
        emissivity: 0.9,
    };
    (net, vec![0.3, 0.05, 0.1, 0.0], faces(top))
}

#[test]
fn long_after_a_change_the_steady_state_is_reached_and_kept() {
    let (net, heat_w, environment) = chain();
    let options = SteadyOptions {
        tolerance_k: 1e-9,
        ..SteadyOptions::default()
    };
    let steady = steady::solve_with(&net, &environment, &heat_w, (None, &mut None), &options)
        .expect("steady")
        .temperature_c;
    let mut on = phase(&net, 5_000.0, &heat_w);
    on.environment = environment;
    let phases = [on];
    let (log, end, _) = run(&net, &phases, (&[AMBIENT_C; 4], 1e-4));
    for (a, b) in end.iter().zip(&steady) {
        assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }
    // Warming up, never past where it settles.
    assert!(log.points.windows(2).all(|w| w[1].1 > w[0].1 - 1e-3));
    let (_, held, counts) = run(&net, &phases, (&steady, 1e-4));
    for (a, b) in held.iter().zip(&steady) {
        assert!((a - b).abs() < 1e-5, "a steady start drifted: {a} vs {b}");
    }
    assert!(counts.accepted < 20, "{counts:?}");
}

#[test]
fn a_cycle_that_repeats_gives_the_same_cycle() {
    // On and off for long enough to forget the start.
    let (c, g, p, half) = (2.0, 0.5, 4.0, 3.0);
    let net = lumped(c, g);
    let cycle = [phase(&net, half, &[p]), phase(&net, half, &[0.0])];
    let (log, end, _) = solve(&Problem {
        net: &net,
        phases: &cycle,
        repeat: 8,
        copper: &Copper::default(),
        start_c: &[AMBIENT_C],
        tolerance_k: 1e-6,
        fixed: None,
    });
    assert_eq!(log.ends_s.len(), 16);
    // The trough of the periodic answer.
    let x = (-half * g / c).exp();
    let trough = AMBIENT_C + p / g * (1.0 - x) * x / (1.0 - x * x);
    assert!((end[0] - trough).abs() < 1e-3, "{} vs {trough}", end[0]);
}

#[test]
fn a_case_without_capacity_jumps_with_its_heat() {
    // A case that weighs nothing over a board that does: it radiates and
    // convects at once, 200 K up in the first instant.
    let mut net = Network::new(2);
    net.capacity_j_per_k = vec![20.0, 0.0];
    net.link(0, 1, 0.005);
    net.tie(0, 0.1, AMBIENT_C);
    net.surfaces.push(Surface {
        node: 1,
        face: Face::Top,
        area_m2: 4e-4,
        emissivity: Some(0.9),
        own: None,
        inner_w_per_k: f64::INFINITY,
    });
    let mut on = phase(&net, 600.0, &[0.0, 2.0]);
    on.environment = faces(FaceBoundary {
        convection: Convection::Fixed { h_w_per_m2_k: 10.0 },
        emissivity: 0.9,
    });
    let environment = on.environment;
    let copper = Copper::default();
    let mut log = Cases::default();
    let problem = Problem {
        net: &net,
        phases: &[on],
        repeat: 1,
        copper: &copper,
        start_c: &[AMBIENT_C; 2],
        tolerance_k: 0.01,
        fixed: None,
    };
    let (_, counts) = transient::solve(&problem, &mut log).expect("transient");
    println!("{counts:?}");
    assert!(counts.accepted < 100, "{counts:?}");
    // At every step but the start the case gives off all of its heat.
    for [board, case] in &log.0[1..] {
        let kelvin = |t: f64| (t + 273.15).powi(4);
        let surface = 4e-4
            * (10.0 * (case - environment.ambient_c)
                + 0.9 * 5.670_374e-8 * (kelvin(*case) - kelvin(environment.surroundings_c)));
        let out = surface + 0.005 * (case - board);
        assert!((out - 2.0).abs() < 2e-3, "{out} W at {case} C");
    }
}

/// Both nodes' temperatures at every step.
#[derive(Default)]
struct Cases(Vec<[f64; 2]>);

impl Watch for Cases {
    fn at(&mut self, now: &Moment<'_>) {
        self.0.push([now.temperature_c[0], now.temperature_c[1]]);
    }
}
