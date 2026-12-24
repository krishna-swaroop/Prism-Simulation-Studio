//! T-11: findings on a lumped board with a known anti-resonance, a
//! redundant part and an over-target band.

use pdn::impedance::Complex64;
use pdn::impedance::evaluate::{Site, evaluate};
use pdn::impedance::extraction::Extraction;
use pdn::impedance::findings::{Check, Load, Severity, impedance};
use pdn::impedance::target::Target;

const TAU: f64 = std::f64::consts::TAU;

/// Ports U1, U2, C1, C2, C3 on one plane node (20 nF, 5 mΩ loss), each
/// through its own spreading `R + jωL`.
fn board(freqs: &[f64]) -> Extraction {
    let spread = [
        (1e-3, 0.3e-9),
        (1e-3, 0.3e-9),
        (2e-3, 0.4e-9),
        (2e-3, 0.3e-9),
        (2e-3, 0.3e-9),
    ];
    let z = freqs
        .iter()
        .map(|&f| {
            let w = TAU * f;
            let zp = Complex64::new(5e-3, 0.0) + 1.0 / Complex64::new(0.0, w * 20e-9);
            (0..25)
                .map(|n| {
                    let (i, j) = (n / 5, n % 5);
                    zp + if i == j {
                        Complex64::new(spread[i].0, w * spread[i].1)
                    } else {
                        Complex64::new(0.0, 0.0)
                    }
                })
                .collect()
        })
        .collect();
    Extraction {
        names: ["U1", "U2", "C1", "C2", "C3"].map(String::from).to_vec(),
        freqs: freqs.to_vec(),
        z,
    }
}

fn cap(freqs: &[f64], c: f64, esr: f64, esl: f64) -> Vec<Complex64> {
    freqs
        .iter()
        .map(|&f| {
            let w = TAU * f;
            Complex64::new(esr, w * esl - 1.0 / (w * c))
        })
        .collect()
}

#[test]
fn findings_on_a_lumped_board() {
    let freqs: Vec<f64> = (0..241)
        .map(|k| 1e4 * 10f64.powf(k as f64 / 40.0))
        .collect();
    let x = board(&freqs);
    let sites = vec![
        Site {
            at: (2).into(),
            z: cap(&freqs, 10e-6, 5e-3, 1e-9),
        },
        Site {
            at: (3).into(),
            z: cap(&freqs, 100e-9, 10e-3, 0.5e-9),
        },
        Site {
            at: (4).into(),
            z: cap(&freqs, 1e-9, 50e-3, 0.4e-9),
        },
    ];
    let e = evaluate(&x, &[0, 1], &sites).unwrap();
    let loads = vec![
        Load {
            name: "U1".into(),
            port: 0,
            target: Target::Mask {
                points: vec![[1e5, 1.0], [2e7, 1.0]],
            },
        },
        Load {
            name: "U2".into(),
            port: 1,
            target: Target::Flat {
                z_ohm: 0.02,
                f_max_hz: 1e9,
            },
        },
    ];
    let names = ["C1", "C2", "C3"].map(String::from).to_vec();
    let check = Check {
        loads: &loads,
        sites: &names,
        vrm_site: None,
        loaded: &e,
        band: [1e4, 2e9],
        validity_hz: 1e9,
        unheld_hz: 0.0,
        unmodelled: &[],
        peak_db: 3.0,
        redundant_db: 0.5,
    };
    let f = impedance(&check);
    let kinds = |load: &str, kind: &str| {
        f.iter()
            .filter(|x| x.load.as_deref() == Some(load) && x.kind == kind)
            .count()
    };
    assert!(kinds("U2", "over_target") >= 1, "{f:#?}");
    assert_eq!(kinds("U1", "over_target"), 0, "{f:#?}");
    assert!(
        f.iter()
            .filter(|x| x.kind == "over_target")
            .all(|x| x.severity == Severity::Fail && x.margin_db.is_some_and(|m| m < 0.0))
    );
    // without a model of the regulator, what is missed only where it decides
    // is a warning; a miss that reaches above that still fails
    let miss = |unheld_hz| {
        let over = impedance(&Check { unheld_hz, ..check });
        let mut over = over.into_iter().filter(|x| x.kind == "over_target");
        over.next().map(|x| (x.severity, x.band_hz.unwrap()))
    };
    let (_, [low, high]) = miss(0.0).unwrap();
    assert_eq!(miss(low * 1.5).unwrap().0, Severity::Fail);
    assert_eq!(miss(high * 1.5).unwrap().0, Severity::Warn);
    // the bulk / 100 nF anti-resonance names both
    let ar = f
        .iter()
        .find(|x| {
            x.kind == "anti_resonance"
                && x.objects.contains(&"C1".to_string())
                && x.objects.contains(&"C2".to_string())
        })
        .unwrap_or_else(|| panic!("{f:#?}"));
    let at = ar.at_hz.unwrap();
    assert!(at > 1.6e6 && at < 22.5e6, "{at}");
    // the 1 nF part changes nothing that matters at U1
    assert!(
        f.iter().any(|x| x.kind == "redundant_part"
            && x.load.as_deref() == Some("U1")
            && x.objects == ["C3"]),
        "{f:#?}"
    );
    assert!(
        !f.iter()
            .any(|x| x.kind == "redundant_part" && x.objects == ["C1"])
    );
    assert_eq!(
        kinds("U1", "redundant_part") + kinds("U2", "redundant_part"),
        f.iter().filter(|x| x.kind == "redundant_part").count()
    );
    assert!(f.iter().any(|x| x.kind == "above_validity"));
}
