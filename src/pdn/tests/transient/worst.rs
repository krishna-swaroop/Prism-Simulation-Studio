//! The worst case against closed forms, brute force and the response.
use super::common::*;
use pdn::transient::edge::Edge;
use pdn::transient::model::Model;
use pdn::transient::response::{Pwl, ResponseOptions, Stimulus};
use pdn::transient::worst::LoadBounds;
use sim_numerics::vfit::{Pole, Rational};
use std::f64::consts::{PI, TAU};

const DECAY: f64 = 1e-12;

fn load(entry: usize, i_max: f64) -> LoadBounds {
    LoadBounds {
        entry,
        i_min: 0.0,
        i_max,
    }
}

/// Regulator, bulk, die-side resonance and a small plateau.
fn rail(e: f64) -> Model {
    let poles = vec![
        Pole::Real(-3e5),
        Pole::Pair(-2e5, TAU * 1.5e5),
        Pole::Pair(-3e6, TAU * 1.2e7),
        Pole::Pair(-2e7, TAU * 3e8),
    ];
    let a = Rational {
        poles: poles.clone(),
        c: vec![200.0, 900.0, 150.0, 6e4, -8e3, 5e5, 1e5],
        d: 0.5e-3,
        e,
    };
    let b = Rational {
        c: vec![150.0, 700.0, -100.0, -2e4, 9e3, 1e5, -2e5],
        d: -0.1e-3,
        e: 0.0,
        poles,
    };
    model_of(vec![a, b], (3e4, 2e9))
}

#[test]
fn one_pair_integral_matches_the_closed_form() {
    for q in [0.7, 5.0, 200.0] {
        let w = TAU * 1e7;
        let a = w / (2.0 * q);
        // r e^{-at} sin wt has the residue -j r / 2 on the upper pole
        let r = 3e6;
        let z = Rational {
            poles: vec![Pole::Pair(-a, w)],
            c: vec![0.0, -r / 2.0],
            d: 0.0,
            e: 0.0,
        };
        let out = model_of(vec![z], (1e6, 1e8))
            .worst(
                &[LoadBounds {
                    entry: 0,
                    i_min: -1.0,
                    i_max: 1.0,
                }],
                DECAY,
            )
            .unwrap();
        let want = r * w / (a * a + w * w) / (PI * a / (2.0 * w)).tanh();
        assert!(
            (out.droop_v / want - 1.0).abs() < 1e-9,
            "Q {q}: {} {want}",
            out.droop_v
        );
        assert!((out.rise_v / want - 1.0).abs() < 1e-9);
        let c = &out.contributions[0];
        assert!((c.abs_integral_ohm / want - 1.0).abs() < 1e-9, "{c:?}");
        assert!((c.part_v / want - 1.0).abs() < 1e-9 && (c.share - 1.0).abs() < 1e-12);
        assert!((c.frequency_hz / 1e7 - 1.0).abs() < 1e-12);
    }
}

/// Feeds the worst currents back and returns the drop extremes.
#[allow(clippy::unwrap_used, reason = "a helper that only tests call")]
fn replay(m: &Model, loads: &[LoadBounds], currents: &[&Pwl]) -> (f64, f64) {
    let opt = ResponseOptions {
        v_nominal: 0.0,
        max_points: 100,
        t_stop: None,
    };
    let (mut max, mut min) = (0.0, 0.0);
    for (l, c) in loads.iter().zip(currents) {
        let i: Vec<f64> = c.0.iter().map(|p| p.1).collect();
        assert!(i.iter().all(|&i| i >= l.i_min && i <= l.i_max));
        let r = response(m, l.entry, &Stimulus::Pwl((*c).clone()), &opt).unwrap();
        max += r.max_drop;
        min += r.min_drop;
    }
    (max, min)
}

#[test]
fn the_worst_current_reproduces_its_own_extreme() {
    let high = LoadBounds {
        i_min: 0.5,
        ..load(0, 4.0)
    };
    let loads = [high, load(1, 2.0)];
    let edges = [Edge::new(2e-9).ok(), Edge::new(400e-9).ok()];
    for m in [rail(0.0), rail(5e-12).behind_edges(&edges)] {
        let w = m.worst(&loads, DECAY).unwrap();
        let droop: Vec<&Pwl> = w.loads.iter().map(|l| &l.droop_current).collect();
        let rise: Vec<&Pwl> = w.loads.iter().map(|l| &l.rise_current).collect();
        let (max, _) = replay(&m, &loads, &droop);
        let (_, min) = replay(&m, &loads, &rise);
        println!(
            "droop {} replayed {max}; rise {} replayed {}",
            w.droop_v, w.rise_v, -min
        );
        assert!((max / w.droop_v - 1.0).abs() < 1e-5);
        assert!((-min / w.rise_v - 1.0).abs() < 1e-5);
    }
}

/// The slower the edge, the less a load can do, down to what the DC
/// resistance alone gives.
#[test]
fn slower_edges_do_less_harm() {
    let m = rail(0.0);
    let droop = |m: &Model| m.worst(&[load(0, 1.0)], DECAY).unwrap().droop_v;
    let mut last = droop(&m);
    for rise in [1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4] {
        let now = droop(&m.behind_edges(&[Edge::new(rise).ok()]));
        println!("{rise:.0e} s: {now:.6} V");
        // an edge overshoots by 0.8 %
        assert!(now < 1.01 * last, "{now} {last}");
        last = now;
    }
    let dc = m.entries[0].at(0.0).re;
    assert!(last > dc && last < 1.1 * dc, "{last} {dc}");
}

#[test]
fn blame_follows_the_edge() {
    let m = rail(0.0);
    let fast = m.worst(&[load(0, 1.0)], DECAY).unwrap();
    let edged = m.behind_edges(&[Edge::new(1e-6).ok()]);
    let slow = edged.worst(&[load(0, 1.0)], DECAY).unwrap();
    let part = |w: &pdn::transient::worst::Worst, f: f64| {
        w.contributions
            .iter()
            .find(|c| (c.frequency_hz / f - 1.0).abs() < 1e-9)
            .unwrap()
            .part_v
    };
    // a 1 us edge cannot excite 12 MHz, but |h| alone would still blame it
    assert!(part(&slow, 1.2e7).abs() < 1e-3 * part(&fast, 1.2e7).abs());
    for w in [&fast, &slow] {
        // the edge's own poles are not a cause
        assert_eq!(w.contributions.len(), m.poles.len());
        let sum: f64 = w.contributions.iter().map(|c| c.share).sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }
}

#[test]
fn inputs_that_cannot_be_answered_are_refused() {
    let e = rail(5e-12).worst(&[load(0, 1.0)], DECAY).unwrap_err();
    assert!(e.contains("slew limit"), "{e}");
    assert!(rail(0.0).worst(&[], DECAY).is_err());
    assert!(rail(0.0).worst(&[load(0, -1.0)], DECAY).is_err());
    assert!(rail(0.0).worst(&[load(0, 1.0)], 0.0).is_err());
}

fn bus_extraction(freqs: &[f64], l_mount: &[f64]) -> pdn::impedance::extraction::Extraction {
    use pdn::impedance::Complex64;
    let p = l_mount.len();
    let z = freqs
        .iter()
        .map(|&f| {
            let w = std::f64::consts::TAU * f;
            let zp = 1.0 / Complex64::new(0.0, w * 1e-9);
            (0..p * p)
                .map(|n| {
                    let (i, j) = (n / p, n % p);
                    zp + if i == j {
                        Complex64::new(1e-4, w * l_mount[i])
                    } else {
                        Complex64::new(0.0, 0.0)
                    }
                })
                .collect()
        })
        .collect();
    pdn::impedance::extraction::Extraction {
        names: vec!["U0".into(), "VRM".into(), "C1".into(), "C2".into()],
        freqs: freqs.to_vec(),
        z,
    }
}

fn droop_test_parts() -> Result<(pdn::parts::Part, pdn::parts::Part, pdn::parts::Part), String> {
    use sim_contracts::{AcDeviceModel, NetworkRegulatorModel, RegulatorPhase, RlcAcModel};
    let build = |m: AcDeviceModel| {
        pdn::parts::Part::build(&m, Default::default(), &|_| Err("no files".into()))
    };
    let p_vrm = build(AcDeviceModel::Vrm(NetworkRegulatorModel {
        phases: vec![RegulatorPhase {
            percent: 100.0,
            r0_ohm: 5e-3,
            l_out_h: 100e-9,
            r_flat_ohm: 0.0,
            l_skew_h: 0.0,
        }],
    }))?;
    let rlc = |c_f, esr_ohm, esl_h| {
        build(AcDeviceModel::Rlc(RlcAcModel {
            capacitance_f: c_f,
            esr_ohm,
            esl_h,
            dissipation_factor: Some(0.0),
            dielectric: None,
        }))
    };
    Ok((p_vrm, rlc(22e-6, 10e-3, 1e-9)?, rlc(1e-6, 8e-3, 0.5e-9)?))
}

fn fit_worst_droop(
    x: &pdn::impedance::extraction::Extraction,
    sites: &[pdn::impedance::tolerance::SiteModel<'_>],
    params: &[pdn::impedance::tolerance::Param],
    corner: &[Option<pdn::impedance::tolerance::End>],
    (top_hz, edge): (f64, Edge),
) -> Result<f64, String> {
    use pdn::impedance::evaluate::{Site, evaluate};
    use pdn::impedance::tolerance::scales_for;
    use pdn::transient::model::{EntryId, EntryKind, FitOptions};
    let sc = scales_for(sites.len(), params, corner);
    let st: Vec<Site> = sites
        .iter()
        .zip(&sc)
        .map(|(s, s_c)| s.site_at(&x.freqs, s_c))
        .collect();
    let e = evaluate(x, &[0], &st)?;
    let mut curve = e.curve(0, 0);
    curve.retain(|pt| pt.0 <= top_hz);
    let ids = [EntryId {
        name: "u0".into(),
        kind: EntryKind::SelfPort,
    }];
    let opt = FitOptions {
        tolerance: 1e-2,
        max_order: 24,
        dc_tolerance: 1e-6,
    };
    let (m, _) = Model::fit(&ids, &[curve], &[None], &opt)?;
    let edged = m.without_ringing_above_band().behind_edges(&[Some(edge)]);
    Ok(edged.worst(&[load(0, 2.0)], 1e-2)?.droop_v)
}

/// Droop tolerance candidates combined with `Model::worst` match an exhaustive
/// 2^N transient corner search on a VRM + two-capacitor PDN network.
#[test]
fn droop_tolerance_candidates_with_worst_pattern_match_exhaustive() {
    use pdn::impedance::evaluate::{Site, evaluate};
    use pdn::impedance::tolerance::{
        Corner, End, SearchSpec, SiteModel, droop_candidates, extract_params,
    };
    use pdn::parts::{Conditions, PartScale};
    use sim_contracts::{PartTolerance, ToleranceRange};

    let freqs: Vec<f64> = (0..180)
        .map(|k| 1e3 * 10f64.powf(k as f64 / 36.0))
        .collect();
    let x = bus_extraction(&freqs, &[0.0, 0.0, 0.5e-9, 0.3e-9]);
    let (p_vrm, p_c1, p_c2) = droop_test_parts().unwrap();
    let cond = Conditions {
        bias_v: 1.8,
        temp_c: 25.0,
        derate: false,
    };
    let sites = vec![
        SiteModel {
            at: 1.into(),
            part: &p_vrm,
            conditions: cond,
            name: "VRM".into(),
        },
        SiteModel {
            at: 2.into(),
            part: &p_c1,
            conditions: cond,
            name: "C1".into(),
        },
        SiteModel {
            at: 3.into(),
            part: &p_c2,
            conditions: cond,
            name: "C2".into(),
        },
    ];
    let rng = |a, b| {
        Some(ToleranceRange {
            low_pct: a,
            high_pct: b,
        })
    };
    let tol_vrm = PartTolerance {
        inductance: rng(-20.0, 20.0),
        ..Default::default()
    };
    let tol_cap = PartTolerance {
        capacitance: rng(-20.0, 20.0),
        esr: rng(-30.0, 30.0),
        ..Default::default()
    };
    let mut params = extract_params(0, "VRM", &p_vrm, Some(&tol_vrm), None).unwrap();
    params.extend(extract_params(1, "C1", &p_c1, Some(&tol_cap), None).unwrap());
    params.extend(extract_params(2, "C2", &p_c2, Some(&tol_cap), None).unwrap());
    let nom_sites: Vec<Site> = sites
        .iter()
        .map(|s| s.site_at(&freqs, &PartScale::default()))
        .collect();
    let nom = evaluate(&x, &[0], &nom_sites).unwrap();
    let (edge, top_hz) = (Edge::new(20e-9).unwrap(), 1e8);
    let spec = SearchSpec {
        extraction: &x,
        observed: &[0],
        sites: &sites,
        params: &params,
        nominal: &nom,
    };
    let (cands, _) = droop_candidates(&spec, 0, [1e3, top_hz], |f| edge.gain_at(f)).unwrap();
    let best_cand = cands
        .iter()
        .map(|c| fit_worst_droop(&x, &sites, &params, c, (top_hz, edge)).unwrap())
        .fold(0.0f64, f64::max);
    let mut best_exh = 0.0f64;
    for mask in 0usize..(1usize << params.len()) {
        let corner: Corner = (0..params.len())
            .map(|b| {
                Some(if (mask >> b) & 1 == 1 {
                    End::High
                } else {
                    End::Low
                })
            })
            .collect();
        best_exh =
            best_exh.max(fit_worst_droop(&x, &sites, &params, &corner, (top_hz, edge)).unwrap());
    }
    let nom_droop = fit_worst_droop(
        &x,
        &sites,
        &params,
        &vec![None; params.len()],
        (top_hz, edge),
    )
    .unwrap();
    assert!(best_cand > nom_droop * 1.15);
    assert!((best_cand / best_exh - 1.0).abs() < 0.02);
}
