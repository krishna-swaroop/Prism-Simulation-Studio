//! The `plane-pair` hand-calculation board (100 × 80 mm,
//! 100 µm, two pad-pair ports) against the analytic lossy cavity with thick
//! plates and a constant permittivity.
//! Reported per term as the 95th-percentile and largest |Z| error in dB,
//! and the first resonances found.

use crate::board::copper::conductor;
use crate::board::pieces::{self, Piece, Role};
use crate::board::shape::Conductor;
use crate::material::{Dielectric, Stack};
use crate::solve::{Circuit, Post};
use board_model::classify::GeometryClass;
use board_model::curve::{CurvedPolygon, Loop};
use prism_bundle::EngineBundle;
use sim_numerics::Complex64;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn oracle() -> Vec<(f64, [Complex64; 3])> {
    let path = root().join("fixtures/oracles/ac-pdn/rect-circular-ports-surface-impedance.csv");
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .skip(1)
        .filter_map(|l| {
            let v: Vec<f64> = l.split(',').filter_map(|x| x.parse().ok()).collect();
            (v.len() == 7).then(|| {
                (
                    v[0],
                    [
                        Complex64::new(v[1], v[2]),
                        Complex64::new(v[3], v[4]),
                        Complex64::new(v[5], v[6]),
                    ],
                )
            })
        })
        .collect()
}

fn minima(z: &[f64]) -> Vec<usize> {
    (1..z.len() - 1)
        .filter(|&i| z[i] < z[i - 1] && z[i] <= z[i + 1])
        .collect()
}

/// The board's two planes, `(slice, net)`, top first.
const PLANES: [(&str, &str); 2] = [("copper.front", "VDD"), ("copper.back", "GND")];
/// Its two ports, a pad of each plane one above the other: centre (nm).
const PORTS: [[f64; 2]; 2] = [[122e6, 117e6], [171e6, 158e6]];
/// The ports' pad radius (nm).
const PAD_NM: f64 = 0.25e6;

/// The dielectric between the planes: 100 µm of er 4.3, tan δ 0.02.
fn stack() -> Stack {
    Stack {
        h: 1e-4,
        er: 4.3,
        tand: 0.02,
        sigma: crate::policy::COPPER_SIGMA,
        thickness: [None, None],
        dielectric: Dielectric::Constant,
        layers: Vec::new(),
    }
}

/// The two planes' copper from the bundle, a post of the pad's radius cut
/// from both at every port (the cavity model's port).
fn planes() -> Result<Vec<Conductor>, String> {
    let bytes = std::fs::read(root().join("fixtures/handcalc/plane-pair/board.prism"))
        .map_err(|e| e.to_string())?;
    let bundle = EngineBundle::open(&bytes).map_err(|e| e.to_string())?;
    let geometry = bundle.geometry().map_err(|e| e.to_string())?;
    let (mut input, _) = pieces::read(&geometry, &BTreeSet::new())?;
    for (slice, _) in PLANES {
        input.pieces.extend(PORTS.map(|c| Piece {
            slice: slice.into(),
            net: None,
            class: GeometryClass::Drill,
            role: Role::Cut,
            operation: None,
            shape: CurvedPolygon {
                outer: Loop::circle(c, PAD_NM),
                holes: Vec::new(),
            },
        }));
    }
    Ok(PLANES.map(|(s, n)| conductor(&input, s, n)).into())
}

/// The board's cells and circuit, solved at the oracle's frequencies.
fn solve(reference: &[(f64, [Complex64; 3])]) -> Result<Vec<Vec<Complex64>>, String> {
    let names = PLANES.map(|(s, n)| (s.to_string(), n.to_string()));
    let conductors = planes()?;
    let layers = crate::copper::layers(&names, &conductors, &[], &[], (2, 1 << 30))
        .map_err(|e| format!("{e:?}"))?;
    let mut cells = crate::cells::build(&layers, 2, None).map_err(|e| format!("{e:?}"))?;
    crate::cells::conductances(&mut cells, 2).map_err(|e| format!("{e:?}"))?;
    let s = crate::structure::build(&cells, &layers, &[], 2).map_err(|e| format!("{e:?}"))?;
    let shunt: f64 = s.shunts.iter().map(|x| x.area).sum();
    let cu = |l: usize| -> f64 {
        layers[l]
            .copper
            .iter()
            .map(board_model::poly::polygon_area)
            .sum::<f64>()
            * 1e-12
    };
    let both = board_model::poly::intersect(&layers[0].copper, &layers[1].copper)
        .map_err(|e| format!("{e:?}"))?;
    let ov: f64 = both
        .iter()
        .map(board_model::poly::polygon_area)
        .sum::<f64>()
        * 1e-12;
    eprintln!(
        "areas mm²: shunts {:.3}, layer0 {:.3}, layer1 {:.3}, overlap {:.3}; h {:.3e} er {}",
        shunt * 1e6,
        cu(0),
        cu(1),
        ov,
        stack().h,
        stack().er
    );
    let ports: Vec<Post> = PORTS
        .iter()
        .map(|c| Post {
            centre: [c[0] * 1e-9, c[1] * 1e-9],
            r: PAD_NM * 1e-9,
            layers: [0, 1],
            wall: None,
            span: [0.0, 0.0],
            planes: None,
        })
        .collect();
    let st = |i: usize, j: usize| (i != j).then(stack);
    let chains = (0..ports.len()).map(|k| (vec![k], 1.0)).collect();
    let c = Circuit::new(&cells, &s, (&ports, &[]), (chains, &[]), &st, None)
        .map_err(|e| format!("{e:?}"))?;
    let t = Instant::now();
    let z: Vec<Vec<Complex64>> = reference
        .iter()
        .map(|(f, _)| c.z(*f).map_err(|e| format!("{e:?}")))
        .collect::<Result<_, _>>()?;
    eprintln!(
        "cells {}, unknowns {}, 160 frequencies in {:.2} s",
        cells.leaves.len(),
        c.unknowns(),
        t.elapsed().as_secs_f64()
    );
    Ok(z)
}

#[test]
fn plane_pair_against_the_cavity_oracle() {
    let reference = oracle();
    assert_eq!(reference.len(), 160);
    let z = solve(&reference).unwrap_or_else(|e| panic!("{e}"));
    for (k, (name, idx)) in [("z11", 0), ("z21", 2), ("z22", 3)].into_iter().enumerate() {
        let mut err: Vec<f64> = z
            .iter()
            .zip(&reference)
            .map(|(z, (_, o))| (20.0 * (z[idx].norm() / o[k].norm()).log10()).abs())
            .collect();
        err.sort_by(f64::total_cmp);
        let p95 = err[(0.95 * 159.0) as usize];
        eprintln!("{name}: p95 {p95:.3} dB, max {:.3} dB", err[159]);
        // the cell model's port, a post on its cell's section network with
        // no near-field term of its own, sits about 1 dB (p95) from the
        // analytic port near the series resonance
        assert!(p95 < 1.2, "{name}: p95 {p95} dB");
    }
    for k in [0, 20, 40, 60, 80, 100, 120, 140, 159] {
        let (fr, o) = &reference[k];
        eprintln!(
            "f {:8.2} MHz  z11 {:9.4} vs {:9.4}  ({:+.3} dB)",
            fr / 1e6,
            z[k][0].norm(),
            o[0].norm(),
            20.0 * (z[k][0].norm() / o[0].norm()).log10()
        );
    }
    let f: Vec<f64> = reference.iter().map(|r| r.0 / 1e6).collect();
    let ours: Vec<f64> = z.iter().map(|z| z[0].norm()).collect();
    let theirs: Vec<f64> = reference.iter().map(|r| r.1[0].norm()).collect();
    let show = |v: &[f64]| {
        minima(v)
            .iter()
            .take(6)
            .map(|&i| format!("{:.0}", f[i]))
            .collect::<Vec<_>>()
            .join(" ")
    };
    eprintln!(
        "z11 minima MHz: cells {} | oracle {}",
        show(&ours),
        show(&theirs)
    );
}
