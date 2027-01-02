//! A pi-ac field job: the plane voltage at one frequency, the drive a load
//! or a part, every modelled part ended in its impedance there.

use crate::Produced;
use crate::output::Failure;
use crate::pi_engine::{Plan, artifact, extraction_summary, rail_v};
use crate::pi_extract::Extracted;
use crate::progress::Progress;
use crate::staging::Staged;
use pdn::parts::Part;
use sim_contracts::{
    AnalysisSummary, FieldRequest, FrequencyBand, PiAcSummary, PiField, PiFieldPort,
};

/// Runs the field job `req`.
///
/// # Errors
/// An unknown drive, or the engine's failure.
pub fn run(
    staged: &Staged,
    (pl, ex, models): (&Plan, &Extracted, &[Option<Part>]),
    req: &FieldRequest,
    progress: &mut Progress,
) -> Result<Produced, Failure> {
    let load = pl.a.loads.iter().find(|l| l.id == req.drive);
    let port = match load {
        Some(l) => pl.load_port(l),
        None => pl.ports.iter().find(|p| p.part == req.drive),
    };
    let unknown = || Failure::new("field-drive", format!("no port {}", req.drive));
    let several = pl.rails.len() > 1;
    let drive = port.ok_or_else(unknown)?.name(several);
    let w = std::f64::consts::TAU * req.f_hz;
    let terminations = pl
        .ports
        .iter()
        .zip(models)
        .zip(&pl.senses.at)
        .filter_map(|((p, m), sense)| {
            let c = pl.conditions(rail_v(staged, &p.rail));
            Some(ac_cell::field::End {
                port: p.name(several),
                z: m.as_ref()?.impedance(w, &c),
                sense: sense.map(|s| pl.ports[s].name(several)),
            })
        })
        .chain(pl.links.impedance(w).map(|(part, z)| ac_cell::field::End {
            port: part.to_owned(),
            z,
            sense: None,
        }))
        .collect();
    let setup = pl.engine_setup(&pl.ports, &[]);
    let spec = ac_cell::field::FieldSpec {
        f_hz: req.f_hz,
        drive,
        terminations,
    };
    progress.stage("field");
    let o = ac_cell::api::field(
        &staged.bundle_bytes,
        &setup,
        &spec,
        &ac_cell::api::Options::default(),
        &(),
    )
    .map_err(|e| Failure::new("field-failed", e))?;
    let artifacts = o
        .packs
        .iter()
        .map(|(slice, bytes)| {
            artifact(
                &staged.root,
                &format!("field/{}.meshpack", slice.replace('.', "-")),
                bytes,
                "mesh-pack",
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let ports = o
        .ports
        .iter()
        .map(|(n, v, i)| PiFieldPort {
            port: n.clone(),
            v_re: v.re,
            v_im: v.im,
            i_re: i.re,
            i_im: i.im,
        })
        .collect();
    let summary = PiAcSummary {
        kind: "pi-ac".into(),
        band: FrequencyBand {
            f_min_hz: req.f_hz,
            f_max_hz: req.f_hz,
        },
        validity_limit_hz: ex.validity_hz,
        extraction: extraction_summary(ex),
        loads: Vec::new(),
        parts: Vec::new(),
        modes: Vec::new(),
        couplings: Vec::new(),
        findings: Vec::new(),
        field: Some(PiField {
            f_hz: req.f_hz,
            drive: req.drive.clone(),
            ports,
        }),
        network: None,
        tolerances: None,
    };
    Ok(Produced {
        summary: AnalysisSummary::PiAc(summary),
        realization: Some(pl.realization(ex)),
        warnings: Vec::new(),
        artifacts,
        fields: Vec::new(),
    })
}
