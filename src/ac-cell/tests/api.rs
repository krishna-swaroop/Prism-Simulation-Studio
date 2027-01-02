//! The library entry: setups are checked, progress is heard, runs stop when
//! the host cancels them.

use ac_cell::api::{self, Options, Setup, Stage};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Two runs of one setup agree this closely, not bit for bit: parallel kernels
/// sum in any order, and a sweep may reach a point by a direct factorisation or
/// by the Schur complement, whose error bound this is (1e-5 is 0.0001 dB).
const REPEAT_TOL: f64 = 1e-5;

fn bundle() -> Vec<u8> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/compare/cmp-vip-a/board.prism");
    std::fs::read(path).unwrap_or_default()
}

fn setup(extra: &str) -> Result<Setup, serde_json::Error> {
    serde_json::from_str(&format!(
        r#"{{"rails": ["VDD"], "reference": "GND", "ports": [{{"part": "U1", "rail": "VDD"}}],
            "components": [{{"part": "R1", "c": 0, "r": 0, "l": 0}}], "freqs": [1e6, 1e7, 1e8]{extra}}}"#
    ))
}

#[test]
fn an_unknown_setup_key_is_refused() {
    assert!(setup("").is_ok());
    let err = setup(r#", "port_at": "pad""#).unwrap_err();
    assert!(err.to_string().contains("port_at"), "{err}");
}

#[derive(Default)]
struct Watch {
    stages: std::sync::Mutex<Vec<Stage>>,
    points: AtomicUsize,
    stop_at: Option<Stage>,
    stopped: AtomicBool,
}

impl api::Observer for Watch {
    fn stage(&self, stage: Stage) {
        self.stages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(stage);
        if self.stop_at == Some(stage) {
            self.stopped.store(true, Ordering::Relaxed);
        }
    }
    fn point(&self, _f_hz: f64) {
        self.points.fetch_add(1, Ordering::Relaxed);
    }
    fn cancelled(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn a_run_reports_its_stages_and_every_frequency() {
    let w = Watch::default();
    let o = api::run(&bundle(), &setup("").unwrap(), &Options::default(), &w).unwrap();
    assert_eq!(o.freqs.len(), 3);
    assert_eq!(o.names, ["U1"]);
    assert_eq!(w.points.load(Ordering::Relaxed), 3);
    let stages = w.stages.lock().unwrap().clone();
    assert_eq!(
        stages,
        [
            Stage::Board,
            Stage::Layout,
            Stage::Cells,
            Stage::Ports,
            Stage::Circuit,
            Stage::Sweep
        ]
    );
    assert!(o.validity_hz.is_finite() && o.validity_hz > 1e9);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn descending_frequencies_across_short_states_keep_every_point() {
    let mut asc = setup("").unwrap();
    asc.freqs = vec![1e3, 1e9];
    asc.resolve = false;
    let mut desc = asc.clone();
    desc.freqs = vec![1e9, 1e3];
    let oa = api::run(&bundle(), &asc, &Options::default(), &()).unwrap();
    let od = api::run(&bundle(), &desc, &Options::default(), &()).unwrap();
    assert_eq!(od.freqs, [1e9, 1e3]);
    assert_eq!(od.z.len(), 2);
    for (d, a) in [(0, 1), (1, 0)] {
        let (d, a) = (od.z[d][0], oa.z[a][0]);
        assert!((d - a).norm() < REPEAT_TOL * a.norm(), "{d} {a}");
    }
}

/// The rail's own impedance on `points` from 100 MHz to 10 GHz: the
/// frequencies and `|Z|`.
fn bare(points: u32, resolve: bool) -> Result<(Vec<f64>, Vec<f64>), String> {
    let mut s = setup("").map_err(|e| e.to_string())?;
    s.components.clear();
    let step = f64::from(points - 1);
    let at = |k: u32| 1e8 * 100f64.powf(f64::from(k) / step);
    (s.freqs, s.resolve) = ((0..points).map(at).collect(), resolve);
    let o = api::run(&bundle(), &s, &Options::default(), &()).map_err(|e| e.to_string())?;
    Ok((o.freqs, o.z.iter().map(|z| z[0].norm()).collect()))
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn a_resolved_sweep_keeps_its_points_and_reaches_the_peaks_of_a_dense_one() {
    let [coarse, resolved, dense] =
        [(40, false), (40, true), (1500, false)].map(|(n, r)| bare(n, r).unwrap());
    assert!(resolved.0.len() > 40 && resolved.0.len() < 120);
    assert!(resolved.0.windows(2).all(|f| f[0] < f[1]));
    for (f, z) in coarse.0.iter().zip(&coarse.1) {
        let k = resolved.0.iter().position(|x| x == f).unwrap();
        let r = resolved.1[k];
        assert!((r - z).abs() < REPEAT_TOL * z.abs(), "{f:e}: {r} {z}");
    }
    let z = &dense.1;
    let peaks = (1..z.len() - 1).filter(|&k| z[k] > z[k - 1] && z[k] >= z[k + 1]);
    let peaks: Vec<usize> = peaks.collect();
    assert!(!peaks.is_empty());
    for k in peaks {
        let near = |f: &f64| (f / dense.0[k] - 1.0).abs() < 0.01;
        let of = resolved.0.iter().zip(&resolved.1).filter(|(f, _)| near(f));
        let found = of.map(|(_, z)| *z).fold(0.0, f64::max);
        assert!(
            (found / z[k] - 1.0).abs() < 0.02,
            "{:e} {found} {}",
            dense.0[k],
            z[k]
        );
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn a_cancelled_run_stops_at_its_stage() {
    let w = Watch {
        stop_at: Some(Stage::Cells),
        ..Watch::default()
    };
    let err = api::run(&bundle(), &setup("").unwrap(), &Options::default(), &w).unwrap_err();
    assert!(err.cancelled);
    assert_eq!(err.stage, Stage::Cells);
    assert_eq!(w.points.load(Ordering::Relaxed), 0);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn a_field_run_agrees_with_the_sweep_and_reads_back_its_ports() {
    use ac_cell::field::FieldSpec;
    use sim_numerics::Complex64;
    let f = 1e7;
    let parts: Setup = serde_json::from_str(
        r#"{"rails": ["VDD"], "reference": "GND", "ports": [{"part": "U1", "rail": "VDD"}],
            "components": [{"part": "R1", "c": 0, "r": 1e-3, "l": 0}], "freqs": [1e7]}"#,
    )
    .unwrap();
    let swept = api::run(&bundle(), &parts, &Options::default(), &()).unwrap();
    let open: Setup = serde_json::from_str(
        r#"{"rails": ["VDD"], "reference": "GND", "ports": [{"part": "U1", "rail": "VDD"}, "R1"]}"#,
    )
    .unwrap();
    let spec = FieldSpec {
        f_hz: f,
        drive: "U1".into(),
        terminations: vec![ac_cell::field::End {
            port: "R1".into(),
            z: Complex64::new(1e-3, 0.0),
            sense: None,
        }],
    };
    let o = api::field(&bundle(), &open, &spec, &Options::default(), &()).unwrap();
    let u1 = o.ports.iter().position(|p| p.0 == "U1").unwrap();
    let z = swept.z[0][0];
    assert!(
        (o.ports[u1].1 - z).norm() < REPEAT_TOL * z.norm(),
        "{} {z}",
        o.ports[u1].1
    );
    for (a, b) in o.from_field.iter().zip(&o.nodal) {
        assert!((a - b).norm() <= 1e-6 * b.norm(), "{a} {b}");
    }
    assert!(!o.packs.is_empty());
    // parts are terminations in a field run, never the setup's own
    assert!(api::field(&bundle(), &parts, &spec, &Options::default(), &()).is_err());
}

/// Reads `[v_abs, v_phase_deg, v_bound_abs]` for the rail layer from a
/// compressed mesh pack.
fn pack_voltages(bytes: &[u8]) -> Result<[Vec<f32>; 3], String> {
    mesh_pack::check(bytes)?;
    let raw = mesh_pack::inflate(bytes)?;
    let len = u32::from_le_bytes(raw[8..12].try_into().map_err(|_| "hdr len")?) as usize;
    let h: serde_json::Value =
        serde_json::from_slice(&raw[12..12 + len]).map_err(|e| e.to_string())?;
    let data = &raw[(12 + len).next_multiple_of(8)..];
    let count = h["quads"]["count"].as_u64().ok_or("quads.count")? as usize;
    let read_f32 = |off: usize| -> Vec<f32> {
        (0..count)
            .map(|i| {
                let s = off + 4 * i;
                f32::from_le_bytes([data[s], data[s + 1], data[s + 2], data[s + 3]])
            })
            .collect()
    };
    let layer = h["layers"]
        .as_array()
        .and_then(|ls| ls.iter().find(|l| l["net_key"] == "VDD"))
        .ok_or("no VDD layer")?;
    let field = |name: &str| -> Result<Vec<f32>, String> {
        let off = layer["element_fields"]
            .as_array()
            .and_then(|fs| fs.iter().find(|f| f["name"] == name))
            .and_then(|f| f["offset"].as_u64())
            .ok_or_else(|| format!("missing field {name}"))?;
        Ok(read_f32(off as usize))
    };
    Ok([
        field("v_abs")?,
        field("v_phase_deg")?,
        field("v_bound_abs")?,
    ])
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the engine is too slow unoptimised: use --release"
)]
fn multi_drive_field_maps_obey_superposition_and_phase_bounds() {
    use ac_cell::field::{Drive, FieldPointSpec};
    use sim_numerics::Complex64;

    let open: Setup = serde_json::from_str(
        r#"{"rails": ["VDD"], "reference": "GND", "ports": [{"part": "U1", "rail": "VDD"}, "R1"]}"#,
    )
    .unwrap();
    let freqs = [1e7, 1e8];
    let i_a = Complex64::from_polar(2.0, 0.0);
    let i_b = Complex64::from_polar(1.5, std::f64::consts::FRAC_PI_2);
    let spec_of = |drives: Vec<Drive>| -> Vec<FieldPointSpec> {
        freqs
            .iter()
            .map(|&f_hz| FieldPointSpec {
                f_hz,
                drives: drives.clone(),
                terminations: Vec::new(),
            })
            .collect()
    };
    let run_one =
        |drives| api::field_maps(&bundle(), &open, &spec_of(drives), &Options::default(), &());
    let alone_a = run_one(vec![Drive {
        port: "U1".into(),
        current: i_a,
    }])
    .unwrap();
    let alone_b = run_one(vec![Drive {
        port: "R1".into(),
        current: i_b,
    }])
    .unwrap();
    let both = run_one(vec![
        Drive {
            port: "U1".into(),
            current: i_a,
        },
        Drive {
            port: "R1".into(),
            current: i_b,
        },
    ])
    .unwrap();
    assert_eq!(both.len(), 2);
    for idx in 0..2 {
        for p in 0..both[idx].ports.len() {
            let (v_ab, v_a, v_b) = (
                both[idx].ports[p].1,
                alone_a[idx].ports[p].1,
                alone_b[idx].ports[p].1,
            );
            assert!((v_ab - (v_a + v_b)).norm() < 1e-6 * v_ab.norm().max(1e-12));
            let want_bound = v_a.norm() + v_b.norm();
            assert!((both[idx].port_bounds[p] - want_bound).abs() < 1e-6 * want_bound.max(1e-12));
        }
        for (a, b) in both[idx].from_field.iter().zip(&both[idx].nodal) {
            assert!((a - b).norm() <= 1e-6 * b.norm().max(1e-12), "{a} {b}");
        }
        assert!(both[idx].max_v_bound_abs + 1e-12 >= both[idx].max_v_abs);
        // Cell-level meshpack superposition: V(A+B) = V(A) + V(B), v_bound_abs = |V(A)| + |V(B)|
        for ((_, pa), ((_, pb), (_, pab))) in alone_a[idx]
            .packs
            .iter()
            .zip(alone_b[idx].packs.iter().zip(&both[idx].packs))
        {
            let Ok([ma, pha, _]) = pack_voltages(pa) else {
                continue;
            };
            let [mb, phb, _] = pack_voltages(pb).unwrap();
            let [mab, phab, bnd] = pack_voltages(pab).unwrap();
            for k in 0..mab.len() {
                if !mab[k].is_finite() {
                    continue;
                }
                let va = Complex64::from_polar(f64::from(ma[k]), f64::from(pha[k]).to_radians());
                let vb = Complex64::from_polar(f64::from(mb[k]), f64::from(phb[k]).to_radians());
                let vab = Complex64::from_polar(f64::from(mab[k]), f64::from(phab[k]).to_radians());
                let scale = (va.norm() + vb.norm()).max(1e-9);
                assert!((vab - (va + vb)).norm() < 1e-4 * scale);
                assert!((f64::from(bnd[k]) - (va.norm() + vb.norm())).abs() < 1e-4 * scale);
            }
        }
    }
}
