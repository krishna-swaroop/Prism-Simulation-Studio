//! The older crate's regulator tests with the same values and tolerances;
//! models come from the setup's types and files from memory.

use super::*;
use sim_contracts::{MeasuredRegulatorPoint, RegulatorPhase};
use std::collections::HashMap;

const TAU: f64 = std::f64::consts::TAU;

fn geomspace(f0: f64, f1: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| f0 * (f1 / f0).powf(k as f64 / (n - 1).max(1) as f64))
        .collect()
}

fn phase(percent: f64, r0_mohm: f64, l_out_nh: f64) -> RegulatorPhase {
    RegulatorPhase {
        percent,
        r0_ohm: r0_mohm * 1e-3,
        l_out_h: l_out_nh * 1e-9,
        r_flat_ohm: 1e-3,
        l_skew_h: 8e-9,
    }
}

fn net(phases: Vec<RegulatorPhase>) -> Result<Vrm, String> {
    network(&NetworkRegulatorModel { phases })
}

fn s1p(p: &VrmPhase, freqs: &[f64]) -> Vec<u8> {
    let mut text = String::from("# Hz Z RI R 1\n");
    for &f in freqs {
        let z = p.impedance(TAU * f);
        text.push_str(&format!("{f:e} {:e} {:e}\n", z.re, z.im));
    }
    text.into_bytes()
}

fn files(map: HashMap<String, Vec<u8>>) -> impl Fn(&str) -> Result<Vec<u8>, String> {
    move |name: &str| {
        map.get(name)
            .cloned()
            .ok_or_else(|| format!("{name}: missing"))
    }
}

const A: VrmPhase = VrmPhase {
    share: 1.0,
    r0_ohm: 0.5e-3,
    l_out_h: 40e-9,
    r_flat_ohm: 1e-3,
    l_skew_h: 8e-9,
};

#[test]
fn network_by_hand_at_dc_corner_and_above() {
    let m = net(vec![phase(100.0, 0.5, 40.0)]).unwrap();
    let z = |f: f64| m.impedance(TAU * f);
    assert!((z(1e-3) - Complex64::new(0.5e-3, 0.0)).norm() < 1e-9);
    // corner: ωL_skew = R_flat, so R_flat ∥ jωL_skew = R_flat (1 + j) / 2
    let fc = 1e-3 / (TAU * 8e-9);
    let exact = Complex64::new(0.5e-3 + 0.5e-3, TAU * fc * 40e-9 + 0.5e-3);
    assert!((z(fc) - exact).norm() < 1e-15, "{}", z(fc));
    // far above: R0 + R_flat + jωL_out
    let f = 1e9;
    let far = Complex64::new(1.5e-3, TAU * f * 40e-9);
    assert!((z(f) - far).norm() < 1e-6 * far.norm());
}

#[test]
fn asymmetric_phases_combine_in_parallel_and_equal_ones_halve() {
    let two = net(vec![phase(70.0, 0.5, 40.0), phase(30.0, 2.0, 80.0)]).unwrap();
    let a = VrmPhase { share: 0.7, ..A };
    let b = VrmPhase {
        share: 0.3,
        r0_ohm: 2e-3,
        l_out_h: 80e-9,
        ..a
    };
    for f in [1e3, 1e5, 1e7] {
        let w = TAU * f;
        let exact = 1.0 / (1.0 / a.impedance(w) + 1.0 / b.impedance(w));
        assert!((two.impedance(w) - exact).norm() < 1e-15 * exact.norm().max(1.0));
    }
    let half = net(vec![phase(50.0, 0.5, 40.0), phase(50.0, 0.5, 40.0)]).unwrap();
    let w = TAU * 1e6;
    assert!((half.impedance(w) - a.impedance(w) / 2.0).norm() < 1e-15);
    assert!(net(vec![phase(60.0, 1.0, 1.0)]).is_err());
    assert!(net(vec![phase(100.0, -1.0, 1.0)]).is_err());
}

#[test]
fn an_rl_regulator_is_the_one_phase_network_exactly() {
    let m = net(vec![RegulatorPhase {
        percent: 100.0,
        r0_ohm: 2e-3,
        l_out_h: 3e-9,
        r_flat_ohm: 0.0,
        l_skew_h: 0.0,
    }])
    .unwrap();
    for f in [1.0, 1e6, 1e9] {
        let w = TAU * f;
        assert_eq!(m.impedance(w), Complex64::new(2e-3, w * 3e-9));
    }
}

#[test]
fn avp_is_ideal_negative_then_inductive_and_ordered() {
    let mut p = AvpRegulatorModel {
        f_loop_lo_hz: 1e3,
        f_loop_hi_hz: 1e5,
        r_droop_ohm: 1e-3,
        l_out_h: 1e-9,
        l_skew_h: 2e-9,
    };
    let m = avp(&p).unwrap();
    assert_eq!(m.impedance(TAU * 10.0), Complex64::new(0.0, 0.0));
    assert!(m.impedance(TAU * 1e4).re < 0.0);
    let hi = m.impedance(TAU * 1e6);
    assert!(hi.re == 0.0 && (hi.im - TAU * 1e6 * 3e-9).abs() < 1e-15);
    p.f_loop_hi_hz = 1e2;
    assert!(avp(&p).is_err());
}

#[test]
fn measured_file_of_a_network_reproduces_it() {
    let freqs = geomspace(1e3, 1e9, 601);
    let f = files(HashMap::from([("vrm_10A.s1p".to_owned(), s1p(&A, &freqs))]));
    let m = measured(
        &MeasuredRegulatorModel {
            points: vec![MeasuredRegulatorPoint {
                file: "vrm_10A.s1p".into(),
                load_current_a: Some(10.0),
            }],
            load_current_a: None,
            reference_impedance_ohm: None,
        },
        &f,
    )
    .unwrap();
    for &fr in &freqs {
        let (a, b) = (m.impedance(TAU * fr), A.impedance(TAU * fr));
        assert!((a - b).norm() < 1e-9 * b.norm(), "{fr}");
    }
    // between samples: log-f interpolation of a smooth curve
    let fr = (freqs[300] * freqs[301]).sqrt();
    let (a, b) = (m.impedance(TAU * fr), A.impedance(TAU * fr));
    assert!((a - b).norm() < 1e-3 * b.norm());
    assert!(matches!(m, Vrm::Measured(m) if m.fitted.is_none()));
}

#[test]
fn two_operating_points_are_fitted_and_interpolated() {
    let b = VrmPhase {
        r0_ohm: 0.9e-3,
        r_flat_ohm: 2e-3,
        l_skew_h: 12e-9,
        ..A
    };
    let freqs = geomspace(1e3, 1e9, 301);
    let f = files(HashMap::from([
        ("v5.s1p".to_owned(), s1p(&A, &freqs)),
        ("v15.s1p".to_owned(), s1p(&b, &freqs)),
    ]));
    let point = |file: &str, i: f64| MeasuredRegulatorPoint {
        file: file.into(),
        load_current_a: Some(i),
    };
    let mut model = MeasuredRegulatorModel {
        points: vec![point("v15.s1p", 15.0), point("v5.s1p", 5.0)],
        load_current_a: Some(10.0),
        reference_impedance_ohm: None,
    };
    let m = measured(&model, &f).unwrap();
    assert!(matches!(&m, Vrm::Measured(m) if m.fitted.is_some()));
    for &fr in &freqs {
        let w = TAU * fr;
        let mid = (A.impedance(w) + b.impedance(w)) / 2.0;
        assert!((m.impedance(w) - mid).norm() < 5e-3 * mid.norm(), "{fr}");
    }
    model.load_current_a = None;
    assert!(measured(&model, &f).is_err());
}
