use super::*;
use sim_contracts::{AcDeviceModel, NetworkRegulatorModel, RegulatorPhase, RlcAcModel};

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn range(low_pct: f64, high_pct: f64) -> Option<ToleranceRange> {
    Some(ToleranceRange { low_pct, high_pct })
}

fn cap(c_f: f64, esr: f64, esl: f64) -> Part {
    let m = AcDeviceModel::Rlc(RlcAcModel {
        capacitance_f: c_f,
        esr_ohm: esr,
        esl_h: esl,
        dissipation_factor: Some(0.0),
        dielectric: None,
    });
    Part::build(&m, Default::default(), &|_| Err("no files".into())).unwrap()
}

fn vrm(r0: f64, l_out: f64) -> Part {
    let m = AcDeviceModel::Vrm(NetworkRegulatorModel {
        phases: vec![RegulatorPhase {
            percent: 100.0,
            r0_ohm: r0,
            l_out_h: l_out,
            r_flat_ohm: 0.0,
            l_skew_h: 0.0,
        }],
    });
    Part::build(&m, Default::default(), &|_| Err("no files".into())).unwrap()
}

fn bus(freqs: &[f64], l_mount: &[f64], c_plane: f64) -> Extraction {
    let p = l_mount.len();
    let z = freqs
        .iter()
        .map(|&f| {
            let w = TAU * f;
            let zp = 1.0 / c(0.0, w * c_plane);
            (0..p * p)
                .map(|n| {
                    let (i, j) = (n / p, n % p);
                    zp + if i == j {
                        c(1e-4, w * l_mount[i])
                    } else {
                        c(0.0, 0.0)
                    }
                })
                .collect()
        })
        .collect();
    Extraction {
        names: (0..p).map(|i| format!("P{i}")).collect(),
        freqs: freqs.to_vec(),
        z,
    }
}

fn site<'a>(port: usize, part: &'a Part, name: &str) -> SiteModel<'a> {
    SiteModel {
        at: port.into(),
        part,
        conditions: Conditions {
            bias_v: 3.3,
            temp_c: 25.0,
            derate: false,
        },
        name: name.into(),
    }
}

/// Closed-form check: VRM (R0 + jwL) in parallel with one capacitor (C, ESR, ESL).
/// Anti-resonance peak impedance is `(L / C) / (R0 + ESR)`, maximized at
/// L_high, C_low, R0_low, ESR_low (NOT all-low and NOT all-high).
#[test]
fn closed_form_vrm_cap_antiresonance_beats_all_low_and_all_high() {
    let freqs: Vec<f64> = (0..200)
        .map(|k| 1e3 * 10f64.powf(k as f64 / 50.0))
        .collect();
    let x = bus(&freqs, &[0.0, 0.0, 0.0], 1e-12).finer(0.005);
    let freqs = x.freqs.clone();
    let (p_vrm, p_cap) = (vrm(5e-3, 100e-9), cap(10e-6, 5e-3, 0.5e-9));
    let sites = vec![site(1, &p_vrm, "U1"), site(2, &p_cap, "C1")];
    let vrm_tol = PartTolerance {
        resistance: range(-30.0, 30.0),
        inductance: range(-20.0, 20.0),
        ..Default::default()
    };
    let cap_tol = PartTolerance {
        capacitance: range(-20.0, 20.0),
        esr: range(-30.0, 30.0),
        ..Default::default()
    };
    let mut params = extract_params(0, "U1", &p_vrm, Some(&vrm_tol), None).unwrap();
    params.extend(extract_params(1, "C1", &p_cap, Some(&cap_tol), None).unwrap());
    let nom_sites: Vec<Site> = sites
        .iter()
        .map(|s| s.site_at(&freqs, &PartScale::default()))
        .collect();
    let nom = evaluate(&x, &[0], &nom_sites).unwrap();
    let spec = SearchSpec {
        extraction: &x,
        observed: &[0],
        sites: &sites,
        params: &params,
        nominal: &nom,
    };
    let target = Target::Flat {
        z_ohm: 0.5,
        f_max_hz: 1e7,
    };
    let got = search_load(&spec, 0, Some(&target), [1e3, 1e7]).unwrap();
    let exh = exhaustive_load(&spec, 0, Some(&target), [1e3, 1e7]).unwrap();
    assert!((got.worst.margin_db.unwrap() - exh.worst.margin_db.unwrap()).abs() < 1e-6);
    let analytic_z = (120e-9 / 8e-6) / (0.0035 + 0.0035 + 0.0002);
    assert!((got.worst.z_ohm / analytic_z - 1.0).abs() < 0.01);
    assert_eq!(
        got.corner,
        vec![
            Some(End::Low),
            Some(End::High),
            Some(End::Low),
            Some(End::Low)
        ]
    );
    let mut evals = 0;
    let all_low = eval_corner(&spec, &[Some(End::Low); 4], &mut evals).unwrap();
    let all_high = eval_corner(&spec, &[Some(End::High); 4], &mut evals).unwrap();
    let judged = Judged::new(&freqs, 0, Some(&target), [1e3, 1e7]);
    assert!(got.worst.score > judged.score_eval(&all_low).score + 1.0);
    assert!(got.worst.score > judged.score_eval(&all_high).score + 1.0);
}

/// Two identical parallel capacitors: splitting them (one C low, one C high)
/// creates an anti-resonance peak that neither all-low nor all-high produces.
#[test]
fn identical_cap_pair_splitting_matches_exhaustive() {
    let freqs: Vec<f64> = (0..400)
        .map(|k| 1e5 * 10f64.powf(k as f64 / 100.0))
        .collect();
    let x = bus(&freqs, &[0.0, 0.2e-9, 0.2e-9, 0.2e-9], 5e-11);
    let (p_vrm, p_c1, p_c2) = (
        vrm(0.01, 500e-9),
        cap(100e-9, 2e-3, 1.0e-9),
        cap(100e-9, 2e-3, 1.0e-9),
    );
    let sites = vec![
        site(1, &p_vrm, "U1"),
        site(2, &p_c1, "C1"),
        site(3, &p_c2, "C2"),
    ];
    let cap_tol = PartTolerance {
        capacitance: range(-20.0, 20.0),
        esr: range(-30.0, 30.0),
        esl: range(-15.0, 15.0),
        ..Default::default()
    };
    let mut params = extract_params(1, "C1", &p_c1, Some(&cap_tol), None).unwrap();
    params.extend(extract_params(2, "C2", &p_c2, Some(&cap_tol), None).unwrap());
    let nom_sites: Vec<Site> = sites
        .iter()
        .map(|s| s.site_at(&freqs, &PartScale::default()))
        .collect();
    let nom = evaluate(&x, &[0], &nom_sites).unwrap();
    let spec = SearchSpec {
        extraction: &x,
        observed: &[0],
        sites: &sites,
        params: &params,
        nominal: &nom,
    };
    let target = Target::Flat {
        z_ohm: 0.05,
        f_max_hz: 1e8,
    };
    let got = search_load(&spec, 0, Some(&target), [5e6, 5e7]).unwrap();
    let exh = exhaustive_load(&spec, 0, Some(&target), [5e6, 5e7]).unwrap();
    assert!((got.worst.margin_db.unwrap() - exh.worst.margin_db.unwrap()).abs() < 1e-4);
    assert_ne!(got.corner[0], got.corner[3], "caps must split");
}

/// 3-capacitor + VRM multi-decade network (9 binary params = 512 corners):
/// heuristic search matches exhaustive 2^9 search with far fewer evaluations.
#[test]
fn nine_param_multi_decade_network_matches_exhaustive() {
    let freqs: Vec<f64> = (0..320)
        .map(|k| 1e3 * 10f64.powf(k as f64 / 64.0))
        .collect();
    let x = bus(&freqs, &[0.0, 0.0, 0.5e-9, 0.4e-9, 0.3e-9], 1e-9);
    let parts = (
        vrm(5e-3, 150e-9),
        cap(47e-6, 15e-3, 2e-9),
        cap(1e-6, 10e-3, 0.6e-9),
        cap(100e-9, 15e-3, 0.4e-9),
    );
    let sites = vec![
        site(1, &parts.0, "U1"),
        site(2, &parts.1, "C1"),
        site(3, &parts.2, "C2"),
        site(4, &parts.3, "C3"),
    ];
    let tol_rl = PartTolerance {
        resistance: range(-20.0, 20.0),
        inductance: range(-20.0, 20.0),
        ..Default::default()
    };
    let tol_cap = PartTolerance {
        capacitance: range(-20.0, 20.0),
        esr: range(-25.0, 50.0),
        ..Default::default()
    };
    let tol_hf = PartTolerance {
        capacitance: range(-10.0, 10.0),
        esr: range(-20.0, 20.0),
        esl: range(-15.0, 15.0),
        ..Default::default()
    };
    let mut params = extract_params(0, "U1", &parts.0, Some(&tol_rl), None).unwrap();
    params.extend(extract_params(1, "C1", &parts.1, Some(&tol_cap), None).unwrap());
    params.extend(extract_params(2, "C2", &parts.2, Some(&tol_cap), None).unwrap());
    params.extend(extract_params(3, "C3", &parts.3, Some(&tol_hf), None).unwrap());
    assert_eq!(params.len(), 9);
    let nom_sites: Vec<Site> = sites
        .iter()
        .map(|s| s.site_at(&freqs, &PartScale::default()))
        .collect();
    let nom = evaluate(&x, &[0], &nom_sites).unwrap();
    let spec = SearchSpec {
        extraction: &x,
        observed: &[0],
        sites: &sites,
        params: &params,
        nominal: &nom,
    };
    let target = Target::Flat {
        z_ohm: 0.1,
        f_max_hz: 1e8,
    };
    let got = search_load(&spec, 0, Some(&target), [1e3, 1e8]).unwrap();
    let exh = exhaustive_load(&spec, 0, Some(&target), [1e3, 1e8]).unwrap();
    assert!((got.worst.margin_db.unwrap() - exh.worst.margin_db.unwrap()).abs() < 1e-4);
    assert!(got.evaluations < exh.evaluations);
    assert!(!got.drivers.is_empty() && got.drivers[0].impact > 0.0);
}

#[test]
fn invalid_and_inapplicable_tolerances_are_refused() {
    let p_cap = cap(1e-6, 0.01, 0.5e-9);
    let bad_range = PartTolerance {
        capacitance: range(-100.0, 10.0),
        ..Default::default()
    };
    assert!(extract_params(0, "C1", &p_cap, Some(&bad_range), None).is_err());
    let wrong_field = PartTolerance {
        resistance: range(-10.0, 10.0),
        ..Default::default()
    };
    assert!(extract_params(0, "C1", &p_cap, Some(&wrong_field), None).is_err());
}
