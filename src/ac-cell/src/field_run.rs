//! The field run after the model stages ([`crate::pipeline::field_maps`]):
//! the circuit prepared per short-key state, each frequency factored once,
//! every drive solved on that factor, and the coherent + unknown-phase bound
//! node voltages written as mesh packs ([`crate::field`]).

use crate::api::{Setup, Stage};
use crate::field::{Ended, FieldMapOutcome, FieldPointSpec, Model};
use crate::pipeline::{Built, Ctl};
use serde_json::json;
use sim_numerics::Complex64;

/// Solves every frequency point in `specs` on the single built board `b`.
///
/// # Errors
/// A port that is not in the setup, a singular system, or a cancel.
pub(crate) fn finish_maps(
    setup: &Setup,
    bytes: &[u8],
    b: Built,
    (specs, ctl): (&[FieldPointSpec], &Ctl<'_>),
) -> Result<Vec<FieldMapOutcome>, String> {
    if specs.is_empty() {
        return Err("field: at least one frequency is required".into());
    }
    let Built {
        layers,
        stacks,
        ports,
        barrels,
        cells,
        s,
        ..
    } = b;
    let lookup = |i: usize, j: usize| stacks.get(&(i.min(j), i.max(j))).cloned();
    let plates = crate::prep::plates(&s);
    let base_short = crate::prep::short_key(&plates, &lookup, 1.0);
    let resolved = resolve_specs(&ports.names, specs)?;
    let bundle_sha = prism_bundle::manifest::sha256_hex(bytes);
    let mut outcomes = Vec::with_capacity(specs.len());
    let mut cur_key: Option<Vec<bool>> = None;
    let mut circuit: Option<crate::solve::Circuit<'_>> = None;
    for (spec, (drives, ends)) in specs.iter().zip(resolved) {
        let key = crate::prep::short_key(&plates, &lookup, spec.f_hz);
        if cur_key.as_deref() != Some(key.as_slice()) {
            ctl.begin(Stage::Circuit)?;
            let short_at = (key != base_short).then_some(spec.f_hz);
            circuit = Some(sim_numerics::sparse::with_pool(ctl.threads, || {
                crate::stages::circuit(
                    (&cells, &s),
                    (&ports.posts, &barrels),
                    ports.chains.clone(),
                    &lookup,
                    (short_at, &[]),
                )
            })?);
            cur_key = Some(key);
        }
        let Some(c) = circuit.as_ref() else {
            return Err("field: circuit unavailable".into());
        };
        ctl.begin(Stage::Sweep)?;
        let out = solve_point(
            (setup, &bundle_sha, c),
            (&cells, &layers, &s, &ports.names),
            (spec, &drives, &ends),
            ctl,
        )?;
        outcomes.push(out);
    }
    Ok(outcomes)
}

type ResolvedSpec = (Vec<(usize, Complex64)>, Vec<Ended>);

fn resolve_specs(
    port_names: &[String],
    specs: &[FieldPointSpec],
) -> Result<Vec<ResolvedSpec>, String> {
    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        if !(spec.f_hz.is_finite() && spec.f_hz > 0.0) {
            return Err(format!("field: frequency {}", spec.f_hz));
        }
        let drives = spec
            .drives
            .iter()
            .map(|d| {
                let idx = crate::field::port(port_names, &d.port)?;
                if !(d.current.re.is_finite() && d.current.im.is_finite() && d.current.norm() > 0.0)
                {
                    return Err(format!("field: invalid drive current at {}", d.port));
                }
                Ok((idx, d.current))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let ends = spec
            .terminations
            .iter()
            .map(|e| {
                let port = crate::field::port(port_names, &e.port)?;
                let sense = e
                    .sense
                    .as_deref()
                    .map(|n| crate::field::port(port_names, n))
                    .transpose()?
                    .unwrap_or(port);
                Ok(Ended {
                    port,
                    sense,
                    z: e.z,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        out.push((drives, ends));
    }
    Ok(out)
}

#[allow(clippy::type_complexity, reason = "grouped board references")]
fn solve_point(
    (setup, bundle_sha, c): (&Setup, &str, &crate::solve::Circuit<'_>),
    (cells, layers, s, port_names): (
        &crate::cells::Cells,
        &[crate::copper::Layer],
        &crate::structure::Structure,
        &[String],
    ),
    (spec, drives, ends): (&FieldPointSpec, &[(usize, Complex64)], &[Ended]),
    ctl: &Ctl<'_>,
) -> Result<FieldMapOutcome, String> {
    let f = spec.f_hz;
    let p = port_names.len();
    let (z, i_each, x_each) = sim_numerics::sparse::with_pool(ctl.threads, || {
        let (z, a, fac) = c.z_and_factor(f).map_err(|e| e.to_string())?;
        let i_each = crate::field::drive_currents(&z, p, drives, ends)?;
        let x_each = i_each
            .iter()
            .map(|i| c.node_voltages_with(&a, &fac, i).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, String>>()?;
        Ok::<_, String>((z, i_each, x_each))
    })?;
    let mut i_total = vec![Complex64::new(0.0, 0.0); p];
    let mut v_each = Vec::with_capacity(i_each.len());
    for i_m in &i_each {
        for (sum, &val) in i_total.iter_mut().zip(i_m) {
            *sum += val;
        }
        v_each.push(crate::field::times(&z, i_m));
    }
    let v_total = crate::field::times(&z, &i_total);
    let port_bounds: Vec<f64> = (0..p)
        .map(|k| v_each.iter().map(|vm| vm[k].norm()).sum())
        .collect();
    let n_nodes = x_each.first().map_or(0, Vec::len);
    let mut x_total = vec![Complex64::new(0.0, 0.0); n_nodes];
    for xm in &x_each {
        for (sum, &val) in x_total.iter_mut().zip(xm) {
            *sum += val;
        }
    }
    let nodal = (0..p)
        .map(|k| v_total[k] - c.series(k, f) * i_total[k])
        .collect();
    ctl.obs.point(f);
    ctl.begin(Stage::Output)?;
    let model = Model {
        cells,
        layers,
        s,
        c,
        x: &x_total,
        x_each: &x_each,
        reference: &setup.reference,
    };
    let (max_v_abs, max_v_bound_abs) = model.peaks();
    let drives_meta: Vec<_> = spec
        .drives
        .iter()
        .map(|d| {
            json!({
                "port": d.port,
                "amplitude_a": d.current.norm(),
                "phase_deg": d.current.arg().to_degrees()
            })
        })
        .collect();
    let meta = json!({
        "bundle_sha256": bundle_sha,
        "producer": {"engine": "ac-cell", "revision": env!("CARGO_PKG_VERSION")},
        "group": "ac-cell-field",
        "f_hz": f,
        "drive": spec.drives.first().map_or("", |d| d.port.as_str()),
        "drives": drives_meta,
        "frames": {
            "v_abs": "coherent (phased) plane voltage magnitude, V",
            "v_phase_deg": "coherent (phased) plane voltage phase, degrees",
            "v_bound_abs": "unknown-phase upper bound (sum of single-drive magnitudes), V"
        }
    });
    Ok(FieldMapOutcome {
        f_hz: f,
        from_field: model.read_back(p),
        nodal,
        max_v_abs,
        max_v_bound_abs,
        packs: model.packs(&meta),
        port_bounds,
        ports: port_names
            .iter()
            .cloned()
            .zip(v_total.into_iter().zip(i_total))
            .map(|(name, (v, i))| (name, v, i))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Observer, Setup, Stage};
    use crate::board::source::Board;
    use crate::field::Drive;
    use prism_bundle::EngineBundle;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountCircuit(AtomicUsize);

    impl Observer for CountCircuit {
        fn stage(&self, stage: Stage) {
            if stage == Stage::Circuit {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "the engine is too slow unoptimised: use --release"
    )]
    fn two_copper_thicknesses_rebuild_circuit_per_short_key() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/compare/cmp-vip-a/board.prism");
        let bytes = std::fs::read(path).unwrap();
        let setup: Setup = serde_json::from_str(
            r#"{"rails": ["VDD"], "reference": "GND", "ports": [{"part": "U1", "rail": "VDD"}, "R1"]}"#,
        )
        .unwrap();
        let build_two_thicknesses = |obs: &dyn Observer| {
            let ctl = Ctl::for_test(obs);
            let bundle = EngineBundle::open(&bytes).unwrap();
            let board = Board::of(&bundle).unwrap();
            let mut built = crate::pipeline::build(&setup, &board, &ctl).unwrap();
            // Assign two distinct copper thicknesses across layers so thick
            // layers short by 100 MHz (~16 MHz) and thin layers only above 2 GHz.
            for (&(i, j), stack) in &mut built.stacks {
                let thick = |l: usize| Some(if l.is_multiple_of(2) { 200e-6 } else { 18e-6 });
                stack.thickness = [thick(i), thick(j)];
            }
            built
        };
        let obs = CountCircuit(AtomicUsize::new(0));
        let built = build_two_thicknesses(&obs);
        let lookup = |i: usize, j: usize| built.stacks.get(&(i.min(j), i.max(j))).cloned();
        let plates = crate::prep::plates(&built.s);
        let k_low = crate::prep::short_key(&plates, &lookup, 1e6);
        let k_mid = crate::prep::short_key(&plates, &lookup, 1e8);
        let k_high = crate::prep::short_key(&plates, &lookup, 5e9);
        assert_ne!(k_low, k_mid, "thick copper must short by 100 MHz");
        assert_ne!(k_mid, k_high, "thin copper must short only above 100 MHz");
        assert_ne!(k_low, k_high);

        let make_spec = |f_hz: f64| FieldPointSpec {
            f_hz,
            drives: vec![Drive {
                port: "U1".into(),
                current: Complex64::new(1.0, 0.0),
            }],
            terminations: Vec::new(),
        };
        let specs = [make_spec(1e6), make_spec(1e8), make_spec(5e9)];
        let ctl = Ctl::for_test(&obs);
        let multi = finish_maps(&setup, &bytes, built, (&specs, &ctl)).unwrap();
        assert_eq!(obs.0.load(Ordering::Relaxed), 3);

        // Each point in the multi-frequency run must match solving that frequency alone.
        for (idx, spec) in specs.iter().enumerate() {
            let solo_obs = CountCircuit(AtomicUsize::new(0));
            let solo_built = build_two_thicknesses(&solo_obs);
            let solo_ctl = Ctl::for_test(&solo_obs);
            let solo = finish_maps(
                &setup,
                &bytes,
                solo_built,
                (std::slice::from_ref(spec), &solo_ctl),
            )
            .unwrap();
            for (a, b) in multi[idx].ports.iter().zip(&solo[0].ports) {
                assert_eq!(a.0, b.0);
                assert!(
                    (a.1 - b.1).norm() < 1e-6 * b.1.norm().max(1e-12),
                    "f={} Hz port {}: {} vs {}",
                    spec.f_hz,
                    a.0,
                    a.1,
                    b.1
                );
            }
        }
    }
}
