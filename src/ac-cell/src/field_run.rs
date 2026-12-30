//! The field run after the model stages ([`crate::pipeline::field`]): the
//! circuit prepared for the one frequency, the ports solved and the node
//! voltages written as mesh packs ([`crate::field`]).

use crate::api::{Setup, Stage};
use crate::field::{Ended, FieldOutcome, FieldSpec, Model};
use crate::pipeline::{Built, Ctl};
use serde_json::json;

/// # Errors
/// A port that is not in the setup, a singular system, or a cancel.
pub(crate) fn finish(
    setup: &Setup,
    bytes: &[u8],
    b: Built,
    (spec, ctl): (&FieldSpec, &Ctl<'_>),
) -> Result<FieldOutcome, String> {
    let Built {
        layers,
        stacks,
        ports,
        barrels,
        cells,
        s,
        ..
    } = b;
    let f = spec.f_hz;
    if !(f.is_finite() && f > 0.0) {
        return Err(format!("field: frequency {f}"));
    }
    let lookup = |i: usize, j: usize| stacks.get(&(i.min(j), i.max(j))).cloned();
    ctl.begin(Stage::Circuit)?;
    let plates = crate::prep::plates(&s);
    let shorted = crate::prep::short_key(&plates, &lookup, f)
        != crate::prep::short_key(&plates, &lookup, 1.0);
    let drive = crate::field::port(&ports.names, &spec.drive)?;
    let ends = spec
        .terminations
        .iter()
        .map(|e| {
            let port = crate::field::port(&ports.names, &e.port)?;
            let sense = e.sense.as_deref();
            let sense = sense.map(|n| crate::field::port(&ports.names, n));
            Ok(Ended {
                port,
                sense: sense.transpose()?.unwrap_or(port),
                z: e.z,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let (c, z, x) = sim_numerics::sparse::with_pool(ctl.threads, || -> Result<_, String> {
        let c = crate::stages::circuit(
            (&cells, &s),
            (&ports.posts, &barrels),
            ports.chains,
            &lookup,
            (shorted.then_some(f), &[]),
        )?;
        ctl.begin(Stage::Sweep)?;
        let (z, a, fac) = c.z_and_factor(f).map_err(|e| e.to_string())?;
        let p = ports.names.len();
        let i = crate::field::currents(&z, p, (drive, &ends))?;
        let x = c
            .node_voltages_with(&a, &fac, &i)
            .map_err(|e| e.to_string())?;
        Ok((c, (z, i), x))
    })?;
    let (z, i) = z;
    let p = ports.names.len();
    let v = crate::field::times(&z, &i);
    // the port voltages less the ports' series terms: what the node
    // solution's winding voltages must equal
    let nodal = (0..p).map(|k| v[k] - c.series(k, f) * i[k]).collect();
    ctl.obs.point(f);
    ctl.begin(Stage::Output)?;
    let model = Model {
        cells: &cells,
        layers: &layers,
        s: &s,
        c: &c,
        x: &x,
        reference: &setup.reference,
    };
    let meta = json!({"bundle_sha256": prism_bundle::manifest::sha256_hex(bytes),
        "producer": {"engine": "ac-cell", "revision": env!("CARGO_PKG_VERSION")},
        "group": "ac-cell-field", "f_hz": f, "drive": spec.drive,
        "frames": {"v_abs": "V per A at the drive", "v_phase_deg": "degrees"}});
    Ok(FieldOutcome {
        from_field: model.read_back(p),
        nodal,
        packs: model.packs(&meta),
        ports: ports
            .names
            .into_iter()
            .zip(v.into_iter().zip(i))
            .map(|(name, (v, i))| (name, v, i))
            .collect(),
    })
}
