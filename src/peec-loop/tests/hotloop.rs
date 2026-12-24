//! The hot-loop finder on synthetic boards.

#![allow(clippy::unwrap_used, clippy::panic, reason = "tests")]

use peec_loop::hotloop::{
    Cell, Converter, NotFound, Part, PartClass, Parts, Topology, find, switch_nets,
};

fn parts(list: &[(&str, &[(&str, &str)])]) -> Parts {
    let one = |&(name, pads): &(&str, &[(&str, &str)])| {
        let pads = pads.iter().map(|&(p, n)| (p.into(), n.into())).collect();
        let class = PartClass::of_refdes(name);
        (name.to_owned(), Part { class, pads })
    };
    list.iter().map(one).collect()
}

const STAGE: Converter<'static> = Converter {
    part: "U1",
    input_net: "VIN",
    output_net: "VOUT",
    return_net: "GND",
};

#[test]
fn an_integrated_buck_loops_from_its_input_pads_to_its_ground_pads() {
    let board = parts(&[
        (
            "U1",
            &[("1", "VIN"), ("2", "SW"), ("3", "GND"), ("4", "FB")],
        ),
        ("L1", &[("1", "SW"), ("2", "VOUT")]),
        ("C1", &[("1", "VIN"), ("2", "GND")]),
        ("C2", &[("1", "VOUT"), ("2", "GND")]),
        ("C3", &[("1", "SW"), ("2", "BST")]),
        ("R1", &[("1", "VOUT"), ("2", "FB")]),
    ]);
    let found = find(&board, STAGE).unwrap();
    assert_eq!(found.len(), 1);
    let l = &found[0];
    assert_eq!(l.topology, Topology::Buck);
    assert_eq!((l.hot_net.as_str(), l.switch_net.as_str()), ("VIN", "SW"));
    assert_eq!(l.capacitors, ["C1"]);
    let Cell::Integrated(s) = &l.cell else {
        panic!("one package holds both switches");
    };
    assert_eq!((s.upper[0].as_str(), s.lower[0].as_str()), ("1", "3"));
}

#[test]
fn a_neighbour_that_shares_an_enable_is_not_its_switch() {
    let board = parts(&[
        (
            "U1",
            &[("1", "VIN"), ("2", "SW"), ("3", "GND"), ("4", "PG")],
        ),
        ("L1", &[("1", "SW"), ("2", "VOUT")]),
        ("C1", &[("1", "VIN"), ("2", "GND")]),
        (
            "U2",
            &[
                ("1", "VMID"),
                ("2", "SW2"),
                ("3", "GND"),
                ("4", "PG"),
                ("5", "VO2"),
            ],
        ),
        ("L2", &[("1", "SW2"), ("2", "VO2")]),
        ("C2", &[("1", "VO2"), ("2", "GND")]),
    ]);
    let found = find(&board, STAGE).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].switch_net, "SW");
}

#[test]
fn a_controller_with_transistors_loops_through_them() {
    let board = parts(&[
        (
            "U1",
            &[
                ("1", "VIN"),
                ("2", "GH"),
                ("3", "GL"),
                ("4", "SW"),
                ("5", "GND"),
            ],
        ),
        ("Q1", &[("D", "VIN"), ("G", "GH"), ("S", "SW")]),
        ("Q2", &[("D", "SW"), ("G", "GL"), ("S", "GND")]),
        ("Q3", &[("D", "SW"), ("G", "GL"), ("S", "GND")]),
        ("L1", &[("1", "SW"), ("2", "VO1")]),
        ("R9", &[("1", "VO1"), ("2", "VOUT")]),
        ("C1", &[("1", "VIN"), ("2", "GND")]),
    ]);
    let l = find(&board, STAGE).unwrap().remove(0);
    let Cell::Discrete { high, low } = &l.cell else {
        panic!("separate transistors");
    };
    assert_eq!(high.len(), 1);
    assert_eq!(
        (high[0].upper[0].as_str(), high[0].part.as_str()),
        ("D", "Q1")
    );
    let names: Vec<&str> = low.iter().map(|s| s.part.as_str()).collect();
    assert_eq!(names, ["Q2", "Q3"]);
}

#[test]
fn an_asynchronous_buck_uses_its_diode() {
    let board = parts(&[
        ("U1", &[("1", "VIN"), ("2", "SW"), ("3", "GND")]),
        ("D1", &[("K", "SW"), ("A", "GND")]),
        ("L1", &[("1", "SW"), ("2", "VOUT")]),
    ]);
    let l = find(&board, STAGE).unwrap().remove(0);
    let Cell::Discrete { high, low } = &l.cell else {
        panic!("the diode is outside the part");
    };
    assert_eq!((high[0].part.as_str(), low[0].part.as_str()), ("U1", "D1"));
    assert!(l.capacitors.is_empty());
}

#[test]
fn a_boost_has_its_hot_loop_on_the_output() {
    let board = parts(&[
        ("U1", &[("1", "VIN"), ("2", "SW"), ("3", "GND")]),
        ("D1", &[("A", "SW"), ("K", "VOUT")]),
        ("L1", &[("1", "VIN"), ("2", "SW")]),
        ("C1", &[("1", "VIN"), ("2", "GND")]),
        ("C2", &[("1", "VOUT"), ("2", "GND")]),
    ]);
    let l = find(&board, STAGE).unwrap().remove(0);
    assert_eq!((l.topology, l.hot_net.as_str()), (Topology::Boost, "VOUT"));
    assert_eq!(l.capacitors, ["C2"]);
    let Cell::Discrete { high, low } = &l.cell else {
        panic!("the diode is outside the part");
    };
    assert_eq!((high[0].part.as_str(), low[0].part.as_str()), ("D1", "U1"));
}

#[test]
fn an_input_behind_a_bead_is_the_hot_net() {
    let board = parts(&[
        ("FB1", &[("1", "VIN"), ("2", "PVIN")]),
        ("U1", &[("1", "PVIN"), ("2", "SW"), ("3", "GND")]),
        ("L1", &[("1", "SW"), ("2", "VOUT")]),
        ("C1", &[("1", "VIN"), ("2", "GND")]),
        ("C2", &[("1", "PVIN"), ("2", "GND")]),
    ]);
    let l = find(&board, STAGE).unwrap().remove(0);
    assert_eq!(l.hot_net, "PVIN");
    assert_eq!(l.capacitors, ["C2"]);
}

#[test]
fn every_phase_is_a_loop_and_other_outputs_are_not() {
    let board = parts(&[
        (
            "U1",
            &[
                ("1", "VIN"),
                ("2", "SW1"),
                ("3", "SW2"),
                ("4", "SWX"),
                ("5", "GND"),
            ],
        ),
        ("L1", &[("1", "SW1"), ("2", "VOUT")]),
        ("L2", &[("1", "SW2"), ("2", "VOUT")]),
        ("L3", &[("1", "SWX"), ("2", "OTHER")]),
    ]);
    let nets: Vec<String> = find(&board, STAGE)
        .unwrap()
        .into_iter()
        .map(|l| l.switch_net)
        .collect();
    assert_eq!(nets, ["SW1", "SW2"]);
    assert_eq!(switch_nets(&board, "U1", &["VIN", "GND"]).len(), 3);
}

#[test]
fn what_is_missing_is_named() {
    let no_coil = parts(&[("U1", &[("1", "VIN"), ("2", "SW"), ("3", "GND")])]);
    let error = find(&no_coil, STAGE).unwrap_err();
    assert!(error.to_string().contains("no switch node"), "{error}");
    let no_low = parts(&[
        ("U1", &[("1", "VIN"), ("2", "SW")]),
        ("L1", &[("1", "SW"), ("2", "VOUT")]),
    ]);
    let error = find(&no_low, STAGE).unwrap_err();
    assert!(matches!(error, NotFound::LowSide { .. }), "{error}");
    let four = parts(&[
        (
            "U1",
            &[
                ("1", "VIN"),
                ("2", "A"),
                ("3", "B"),
                ("4", "VOUT"),
                ("5", "GND"),
            ],
        ),
        ("L1", &[("1", "A"), ("2", "B")]),
    ]);
    let error = find(&four, STAGE).unwrap_err();
    assert!(matches!(error, NotFound::BuckBoost { .. }), "{error}");
}
