use super::*;
use crate::parts::derate::Curve;
use sim_contracts::{SpiceAcModel, TouchstoneAcModel};
use std::collections::HashMap;

const TAU: f64 = std::f64::consts::TAU;

fn files(map: HashMap<&'static str, &'static str>) -> impl Fn(&str) -> Result<Vec<u8>, String> {
    move |n: &str| {
        map.get(n)
            .map(|s| s.as_bytes().to_vec())
            .ok_or_else(|| format!("{n}: missing"))
    }
}

fn none() -> impl Fn(&str) -> Result<Vec<u8>, String> {
    files(HashMap::new())
}

fn cap(c: f64) -> AcDeviceModel {
    AcDeviceModel::Rlc(RlcAcModel {
        capacitance_f: c,
        esr_ohm: 5e-3,
        esl_h: 0.4e-9,
        dissipation_factor: None,
        dielectric: Some("none".into()),
    })
}

const AT: Conditions = Conditions {
    bias_v: 1.8,
    temp_c: 25.0,
    derate: true,
};

fn bias_curve() -> Derating {
    Derating {
        dc_bias: Some(Curve::new(vec![[0.0, 1.0], [1.8, 0.6]]).unwrap()),
        temperature: None,
    }
}

#[test]
fn rlc_matches_the_closed_form_and_a_zero_c_is_a_short() {
    let p = Part::build(&cap(100e-9), Derating::default(), &none()).unwrap();
    let s = Part::build(&cap(0.0), Derating::default(), &none()).unwrap();
    for f in [1e3, 1e6, 1e9] {
        let w = TAU * f;
        let exact = Complex64::new(5e-3, w * 0.4e-9 - 1.0 / (w * 100e-9));
        assert!(
            (p.impedance(w, &AT) - exact).norm() <= 1e-12 * exact.norm(),
            "{f}"
        );
        assert_eq!(s.impedance(w, &AT), Complex64::new(5e-3, w * 0.4e-9));
    }
    assert!(Part::build(&cap(-1.0), Derating::default(), &none()).is_err());
}

#[test]
fn dissipation_factor_adds_esr_of_df_over_wc() {
    let m = AcDeviceModel::Rlc(RlcAcModel {
        capacitance_f: 1e-6,
        esr_ohm: 0.0,
        esl_h: 0.0,
        dissipation_factor: Some(0.02),
        dielectric: None,
    });
    let p = Part::build(&m, Derating::default(), &none()).unwrap();
    let w = TAU * 1e3;
    let exact = 1.0 / (Complex64::new(0.0, w * 1e-6) * Complex64::new(1.0, -0.02));
    assert!((p.impedance(w, &AT) - exact).norm() < 1e-12 * exact.norm());
    assert!(p.impedance(w, &AT).re > 0.0);
}

#[test]
fn the_loss_is_the_same_at_every_frequency_and_the_capacitance_falls() {
    let m = AcDeviceModel::Rlc(RlcAcModel {
        capacitance_f: 1e-6,
        esr_ohm: 0.0,
        esl_h: 0.0,
        dissipation_factor: None,
        dielectric: Some("x7r".into()),
    });
    let p = Part::build(&m, Derating::default(), &none()).unwrap();
    let at = |f: f64| {
        let y = 1.0 / p.impedance(TAU * f, &AT);
        (y.im / (TAU * f), y.re / y.im)
    };
    let mut before = f64::INFINITY;
    for f in [1e2, 1e3, 1e4, 1e6, 1e8] {
        let (c, loss) = at(f);
        assert!((loss - 0.025).abs() < 1e-12, "{f}: {loss}");
        assert!(c < before, "{f}: {c}");
        before = c;
    }
    let decade = 1.0 - at(1e6).0 / at(1e5).0;
    assert!((decade - 0.036).abs() < 1e-3, "{decade}");
}

#[test]
fn derating_scales_c_only_when_asked() {
    let p = Part::build(&cap(100e-9), bias_curve(), &none()).unwrap();
    let w = TAU * 1e5;
    let derated = Complex64::new(5e-3, w * 0.4e-9 - 1.0 / (w * 60e-9));
    assert!((p.impedance(w, &AT) - derated).norm() < 1e-12 * derated.norm());
    let off = Conditions {
        derate: false,
        ..AT
    };
    let plain = Complex64::new(5e-3, w * 0.4e-9 - 1.0 / (w * 100e-9));
    assert!((p.impedance(w, &off) - plain).norm() < 1e-12 * plain.norm());
    assert!(p.derates());
    let bare = Part::build(&cap(100e-9), Derating::default(), &none()).unwrap();
    assert!(!bare.derates());
    assert_ne!(p.id, bare.id);
}

#[test]
fn ids_follow_values_and_file_bytes() {
    let a = Part::build(&cap(100e-9), Derating::default(), &none()).unwrap();
    let b = Part::build(&cap(100e-9), Derating::default(), &none()).unwrap();
    let c = Part::build(&cap(47e-9), Derating::default(), &none()).unwrap();
    assert_eq!(a.id, b.id);
    assert_ne!(a.id, c.id);
    let t = AcDeviceModel::Touchstone(TouchstoneAcModel {
        file: "c.s1p".into(),
        mount: None,
    });
    let one = files(HashMap::from([("c.s1p", "# Hz Z RI R 1\n1e6 0.01 -1\n")]));
    let two = files(HashMap::from([("c.s1p", "# Hz Z RI R 1\n1e6 0.02 -1\n")]));
    let x = Part::build(&t, Derating::default(), &one).unwrap();
    let y = Part::build(&t, Derating::default(), &two).unwrap();
    assert_ne!(x.id, y.id);
    assert!(matches!(x.model, Model::Table(_)));
}

#[test]
fn spice_and_touchstone_are_built_through_files() {
    let f = files(HashMap::from([(
        "cap.lib",
        ".subckt CAP 1 2\nR1 1 a 5m\nL1 a b 0.4n\nC1 b 2 100n\n.ends\n",
    )]));
    let m = AcDeviceModel::Spice(SpiceAcModel {
        file: "cap.lib".into(),
        subcircuit: Some("CAP".into()),
    });
    let p = Part::build(&m, bias_curve(), &f).unwrap();
    let w = TAU * 1e7;
    let exact = Complex64::new(5e-3, w * 0.4e-9 - 1.0 / (w * 100e-9));
    // a vendor model is used as given: no derating of a netlist
    assert!((p.impedance(w, &AT) - exact).norm() < 1e-12 * exact.norm());
    assert!(!p.derates());
    let missing = AcDeviceModel::Touchstone(TouchstoneAcModel {
        file: "no.s1p".into(),
        mount: None,
    });
    assert!(Part::build(&missing, Derating::default(), &f).is_err());
}

#[test]
fn bad_derating_tables_are_refused() {
    let d = Derating {
        dc_bias: Some(Curve {
            points: vec![[1.0, 1.0], [1.0, 0.5]],
        }),
        temperature: None,
    };
    assert!(Part::build(&cap(1e-6), d, &none()).is_err());
}

#[test]
fn a_missing_dissipation_factor_takes_the_class_value() {
    let m = |d: Option<&str>| {
        AcDeviceModel::Rlc(RlcAcModel {
            capacitance_f: 1e-6,
            esr_ohm: 0.0,
            esl_h: 0.0,
            dissipation_factor: None,
            dielectric: d.map(String::from),
        })
    };
    let w = TAU * 1e3;
    for (d, df) in [
        (Some("C0G"), 0.001),
        (Some("x7r"), 0.025),
        (None, 0.025),
        (Some("none"), 0.0),
    ] {
        let p = Part::build(&m(d), Derating::default(), &none()).unwrap();
        let exact = 1.0 / (Complex64::new(0.0, w * 1e-6) * Complex64::new(1.0, -df));
        assert!(
            (p.impedance(w, &AT) - exact).norm() < 1e-12 * exact.norm(),
            "{d:?}"
        );
    }
}

#[test]
fn contract_derating_tables_convert() {
    use sim_contracts::{BiasPoint, CapacitorDerating};
    let d = Derating::from_contract(&CapacitorDerating {
        dc_bias: Some(vec![
            BiasPoint {
                v: 0.0,
                c_ratio: 1.0,
            },
            BiasPoint {
                v: 1.8,
                c_ratio: 0.6,
            },
        ]),
        temperature: None,
    })
    .unwrap();
    assert_eq!(d, bias_curve());
}

#[test]
fn a_series_part_is_its_resistance_and_inductance() {
    let of = |resistance_ohm, inductance_h| {
        let m = AcDeviceModel::Series(SeriesAcModel {
            resistance_ohm,
            inductance_h,
        });
        Part::build(&m, Derating::default(), &none())
    };
    let w = TAU * 1e6;
    let shunt = of(0.01, 5e-10).unwrap();
    assert_eq!(shunt.impedance(w, &AT), Complex64::new(0.01, w * 5e-10));
    // a net tie still has a finite admittance
    assert!(of(0.0, 0.0).unwrap().impedance(w, &AT).norm() > 0.0);
    assert!(of(-1.0, 0.0).is_err() && of(0.01, f64::NAN).is_err());
}
