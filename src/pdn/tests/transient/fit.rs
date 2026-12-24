//! What the fit accepts, repairs, assumes and refuses.
use super::common::*;
use pdn::transient::Complex64;
use pdn::transient::model::{DcSource, FitOptions, Model};
use sim_numerics::vfit::{self, Pole, Rational, Samples};
use std::f64::consts::TAU;

const LOOSE: FitOptions = FitOptions {
    tolerance: 1e-3,
    max_order: 40,
    dc_tolerance: 1e-3,
};

/// Resistance `d` dips below zero near 40 MHz by `depth` ohm.
fn dipping(depth: f64) -> Samples {
    let r = Rational {
        poles: vec![Pole::Real(-TAU * 1e6), Pole::Pair(-TAU * 4e6, TAU * 4e7)],
        c: vec![TAU * 1e4, -(5e-3 + depth) * TAU * 4e6, 0.0],
        d: 5e-3,
        e: 0.0,
    };
    geomspace(1e4, 1e9, 200)
        .iter()
        .map(|&f| (f, r.at(TAU * f)))
        .collect()
}

#[test]
fn a_small_violation_is_repaired_and_a_large_one_refused() {
    let small = dipping(1e-4);
    let (m, rep) = Model::fit(&[self_port("U1")], &[small], &[None], &LOOSE).unwrap();
    let p = rep.passivity[0].unwrap();
    println!("{p:?} rms {:.1e}", rep.rms[0]);
    assert!(p.enforced && p.violations_before > 0 && p.violations_after == 0);
    let left = vfit::violations(&m.entries[0], (TAU * 1e4, TAU * 1e9));
    assert!(left.is_empty(), "{left:?}");
    assert!(rep.rms[0] < 1e-2);

    let e = Model::fit(&[self_port("U1")], &[dipping(5e-3)], &[None], &LOOSE).unwrap_err();
    assert!(e.contains("U1") && e.contains("negative resistance"), "{e}");
    // the same data is fine as a transfer
    assert!(Model::fit(&[transfer("U1<-U2")], &[dipping(5e-3)], &[None], &LOOSE).is_ok());
}

#[test]
fn the_low_frequency_assumption_is_stated() {
    let s = real_board(1);
    let data = s.samples(&geomspace(3e4, 2e9, 160), 0, 0);
    let ids = [self_port("U1")];
    let (_, given) = Model::fit(&ids, std::slice::from_ref(&data), &[Some(2e-3)], &LOOSE).unwrap();
    assert_eq!(given.low_frequency[0].source, DcSource::Given);
    assert!(given.dc_error[0].unwrap() < 1e-9);
    let (_, open) = Model::fit(&ids, &[data], &[None], &LOOSE).unwrap();
    let low = &open.low_frequency[0];
    println!("{low:?}");
    assert_eq!(low.source, DcSource::Extrapolated);
    assert!(low.note.contains("assumed"));
    // the first sample is on the regulator's R-L, so the guess is close
    assert!((low.dc_ohm / 2e-3 - 1.0).abs() < 0.1, "{low:?}");
}

#[test]
fn a_capacitive_first_sample_needs_a_dc_value() {
    // 10 mohm of regulator across 300 uF: capacitive from 53 Hz on
    let data: Samples = geomspace(3e5, 2e9, 160)
        .iter()
        .map(|&f| {
            (
                f,
                1.0 / Complex64::new(1.0 / 10e-3, TAU * f * 300e-6) + 1e-5,
            )
        })
        .collect();
    let ids = [self_port("U1")];
    let e = Model::fit(&ids, std::slice::from_ref(&data), &[None], &LOOSE).unwrap_err();
    assert!(e.contains("capacitive") && e.contains("U1"), "{e}");
    let (_, rep) = Model::fit(&ids, &[data], &[Some(10.01e-3)], &LOOSE).unwrap();
    assert!(rep.low_frequency[0].hidden_resonance);
    assert!(rep.low_frequency[0].note.contains("not modelled"));
}

#[test]
fn a_tolerance_out_of_reach_reports_the_best() {
    let s = real_board(1);
    let data = s.samples(&geomspace(3e4, 2e9, 160), 0, 0);
    let opt = FitOptions {
        tolerance: 1e-4,
        max_order: 6,
        dc_tolerance: 1e-3,
    };
    let e = Model::fit(&[self_port("U1")], &[data], &[None], &opt).unwrap_err();
    println!("{e}");
    assert!(e.contains("U1") && e.contains("order 6"), "{e}");
}

#[test]
fn bad_samples_are_refused_by_name() {
    let good = dipping(-1e-3);
    let ids = [self_port("U7")];
    let bad = |f: &dyn Fn(&mut Samples)| {
        let mut s = good.clone();
        f(&mut s);
        let e = Model::fit(&ids, &[s], &[None], &LOOSE).unwrap_err();
        assert!(e.contains("U7"), "{e}");
    };
    bad(&|s| s.clear());
    bad(&|s| s.reverse());
    bad(&|s| s[3].1.re = f64::NAN);
    bad(&|s| s[3].1 = Complex64::new(0.0, 0.0));
    assert!(Model::fit(&ids, std::slice::from_ref(&good), &[Some(-1.0)], &LOOSE).is_err());
    assert!(Model::fit(&ids, std::slice::from_ref(&good), &[], &LOOSE).is_err());
    assert!(Model::fit(&ids, &[good[..3].to_vec()], &[None], &LOOSE).is_err());
}

#[test]
fn a_dc_value_from_another_solver_is_met_too() {
    // up to 10 % off what the samples suggest
    let s = real_board(1);
    let ids = [self_port("U1")];
    let data = s.samples(&geomspace(3e4, 2e9, 160), 0, 0);
    for dc in [1.8e-3, 2.04e-3, 2.2e-3] {
        let (_, rep) = Model::fit(&ids, std::slice::from_ref(&data), &[Some(dc)], &LOOSE).unwrap();
        println!("DC {dc}: order {}, RMS {:.1e}", rep.order, rep.rms[0]);
        assert!(rep.rms[0] < 1e-3 && (rep.low_frequency[0].dc_ohm / dc - 1.0).abs() < 1e-9);
    }
    // from 1 MHz on, the regulator's resonance with the bulk is not sampled
    let data = s.samples(&geomspace(1e6, 2e9, 160), 0, 0);
    let e = Model::fit(&ids, &[data], &[Some(2e-3)], &LOOSE).unwrap_err();
    assert!(e.contains("sample lower"), "{e}");
}

#[test]
fn a_rail_of_lossy_capacitors_fits_from_1_khz() {
    use pdn::parts::derate::Derating;
    use pdn::parts::model::{Conditions, Part};
    use sim_contracts::{AcDeviceModel, RlcAcModel};
    let at = Conditions {
        bias_v: 0.0,
        temp_c: 25.0,
        derate: false,
    };
    let caps: Vec<Part> = [
        (10e-6, 4e-3, 0.8e-9),
        (1e-6, 8e-3, 0.5e-9),
        (1e-7, 0.02, 0.4e-9),
    ]
    .into_iter()
    .map(|(capacitance_f, esr_ohm, esl_h)| {
        let m = AcDeviceModel::Rlc(RlcAcModel {
            capacitance_f,
            esr_ohm,
            esl_h,
            dissipation_factor: None,
            dielectric: Some("x7r".into()),
        });
        Part::build(&m, Derating::default(), &|n: &str| Err(n.to_owned())).unwrap()
    })
    .collect();
    let data: Samples = geomspace(1e3, 5e6, 120)
        .into_iter()
        .map(|f| {
            let w = TAU * f;
            let regulator = 1.0 / Complex64::new(5e-3, w * 20e-9);
            let y: Complex64 = caps.iter().map(|p| 1.0 / p.impedance(w, &at)).sum();
            (f, 1.0 / (regulator + y))
        })
        .collect();
    let (_, rep) = Model::fit(&[self_port("U1")], &[data], &[None], &LOOSE).unwrap();
    println!("order {}, RMS {:.1e}", rep.order, rep.rms[0]);
    assert!(rep.order <= 14, "{}", rep.order);
    let dc = rep.low_frequency[0].dc_ohm;
    assert!((dc / 5e-3 - 1.0).abs() < 0.01, "{dc}");
}
