//! A `pi-ac` field job: plane noise maps across the rail layers for one or
//! more simultaneous drives (each with amplitude and phase) at one or more
//! frequencies. When frequencies are omitted, defaults are chosen from the
//! check's cavity modes and loaded impedance peaks.

use crate::Produced;
use crate::output::Failure;
use crate::pi_engine::{Plan, artifact, evaluated, extraction_summary, observed, rail_v, remote};
use crate::pi_extract::{Extracted, PortSpec};
use crate::progress::Progress;
use crate::staging::Staged;
use ac_cell::field::{Drive, End, FieldPointSpec};
use pdn::impedance::modes::{default_field_frequencies, modes};
use pdn::parts::Part;
use sim_contracts::{
    AnalysisRealization, AnalysisSummary, FieldDrive, FieldRequest, FrequencyBand, PiAcSummary,
    PiField, PiFieldDrive, PiFieldMap, PiFieldPort,
};
use sim_numerics::Complex64;

/// Maximum frequencies chosen automatically when the request omits them.
const DEFAULT_FREQ_LIMIT: usize = 5;

struct ResolvedDrive {
    input_name: String,
    port_name: String,
    obs_index: Option<usize>,
    amplitude_a: f64,
    phase_deg: f64,
    current: Complex64,
}

fn raw_drives(req: &FieldRequest) -> Result<Vec<FieldDrive>, Failure> {
    if req.drive.is_some() && req.drives.is_some() {
        return Err(Failure::new(
            "field-drive",
            "give either drive or drives, not both",
        ));
    }
    if let Some(list) = &req.drives {
        if list.is_empty() {
            return Err(Failure::new("field-drive", "drives must not be empty"));
        }
        return Ok(list.clone());
    }
    let one = req
        .drive
        .as_ref()
        .ok_or_else(|| Failure::new("field-drive", "field request needs drive or drives"))?;
    Ok(vec![FieldDrive {
        drive: one.clone(),
        amplitude_a: Some(1.0),
        phase_deg: Some(0.0),
    }])
}

/// Resolves `req`'s drives into port names and complex current phasors,
/// recording any default amplitudes or phases in `defaults`.
fn resolve_drives(
    pl: &Plan,
    obs: &[(String, usize)],
    req: &FieldRequest,
    defaults: &mut sim_contracts::Defaults,
) -> Result<Vec<ResolvedDrive>, Failure> {
    let raw = raw_drives(req)?;
    let several = pl.rails.len() > 1;
    let mut out = Vec::with_capacity(raw.len());
    for (idx, mut d) in raw.into_iter().enumerate() {
        let port = find_drive_port(pl, &d.drive)?;
        let amp = defaults.fill(
            &format!("/field/drives/{idx}/amplitude_a"),
            &mut d.amplitude_a,
            1.0,
        );
        let phase = defaults.fill(
            &format!("/field/drives/{idx}/phase_deg"),
            &mut d.phase_deg,
            0.0,
        );
        if !(amp.is_finite() && amp > 0.0 && phase.is_finite()) {
            return Err(Failure::new(
                "field-drive",
                format!("{}: amplitude must be > 0 and phase finite", d.drive),
            ));
        }
        let obs_index = obs
            .iter()
            .position(|(name, _)| *name == d.drive || *name == port.part);
        out.push(ResolvedDrive {
            input_name: d.drive,
            port_name: port.name(several),
            obs_index,
            amplitude_a: amp,
            phase_deg: phase,
            current: Complex64::from_polar(amp, phase.to_radians()),
        });
    }
    Ok(out)
}

fn find_drive_port<'a>(pl: &'a Plan, name: &str) -> Result<&'a PortSpec, Failure> {
    let load = pl.a.loads.iter().find(|l| l.id == name);
    let port = match load {
        Some(l) => pl.load_port(l),
        None => pl.ports.iter().find(|p| p.part == name),
    };
    port.ok_or_else(|| Failure::new("field-drive", format!("no port {name}")))
}

/// Resolves requested frequencies or chooses defaults from the check's modes
/// and loaded impedance peaks.
fn resolve_frequencies(
    staged: &Staged,
    (pl, ex, bare_ex, models): (&Plan, &Extracted, &Extracted, &[Option<Part>]),
    (req, drives): (&FieldRequest, &[ResolvedDrive]),
    defaults: &mut sim_contracts::Defaults,
) -> Result<Vec<(f64, &'static str)>, Failure> {
    if req.f_hz.is_some() && req.frequencies_hz.is_some() {
        return Err(Failure::new(
            "field-frequency",
            "give either f_hz or frequencies_hz, not both",
        ));
    }
    if let Some(list) = &req.frequencies_hz {
        if list.is_empty() || list.iter().any(|&f| !valid_freq(f)) {
            return Err(Failure::new(
                "field-frequency",
                "frequencies_hz must be non-empty and > 0",
            ));
        }
        return Ok(list.iter().map(|&f| (f, "requested")).collect());
    }
    if let Some(f) = req.f_hz {
        if !valid_freq(f) {
            return Err(Failure::new("field-frequency", format!("invalid f_hz {f}")));
        }
        return Ok(vec![(f, "requested")]);
    }
    default_frequencies(staged, (pl, ex, bare_ex, models), drives, defaults)
}

fn valid_freq(f: f64) -> bool {
    f.is_finite() && f > 0.0
}

fn default_frequencies(
    staged: &Staged,
    (pl, ex, bare_ex, models): (&Plan, &Extracted, &Extracted, &[Option<Part>]),
    drives: &[ResolvedDrive],
    defaults: &mut sim_contracts::Defaults,
) -> Result<Vec<(f64, &'static str)>, Failure> {
    let sites = remote(staged, pl, models, &ex.x);
    let obs = observed(pl, &ex.x)?;
    let idx: Vec<usize> = obs.iter().map(|o| o.1).collect();
    let loaded = evaluated(&ex.x, &idx, &sites)?;
    let bare_obs = observed(pl, &bare_ex.x)?;
    let bare_idx: Vec<usize> = bare_obs.iter().map(|o| o.1).collect();
    let bare = evaluated(&bare_ex.x, &bare_idx, &[])?;
    let bare_modes = modes(&bare, pl.s.peak_prominence_db);
    let driven_obs: Vec<usize> = drives.iter().filter_map(|d| d.obs_index).collect();
    let band = [pl.s.f_min_hz, pl.s.f_max_hz.min(ex.validity_hz)];
    let picked = default_field_frequencies(
        &loaded,
        &bare_modes,
        &driven_obs,
        (band, pl.s.peak_prominence_db, DEFAULT_FREQ_LIMIT),
    );
    if picked.is_empty() {
        return Err(Failure::new(
            "field-frequency",
            "no sweep frequencies available to select default field maps",
        ));
    }
    let mut chosen: Option<Vec<f64>> = None;
    let freqs_vec: Vec<f64> = picked.iter().map(|(f, _)| *f).collect();
    defaults.fill("/field/frequencies_hz", &mut chosen, freqs_vec);
    Ok(picked.into_iter().map(|(f, s)| (f, s.as_str())).collect())
}

fn terminations_at(
    staged: &Staged,
    pl: &Plan,
    models: &[Option<Part>],
    driven_ports: &[&str],
    f_hz: f64,
) -> Vec<End> {
    let several = pl.rails.len() > 1;
    let w = std::f64::consts::TAU * f_hz;
    pl.ports
        .iter()
        .zip(models)
        .zip(&pl.senses.at)
        .filter_map(|((p, m), sense)| {
            let port = p.name(several);
            if driven_ports.contains(&port.as_str()) {
                return None;
            }
            let c = pl.conditions(rail_v(staged, &p.rail));
            Some(End {
                port,
                z: m.as_ref()?.impedance(w, &c),
                sense: sense.map(|s| pl.ports[s].name(several)),
            })
        })
        .chain(pl.links.impedance(w).map(|(part, z)| End {
            port: part.to_owned(),
            z,
            sense: None,
        }))
        .collect()
}

/// Runs the field job `req`.
///
/// # Errors
/// An unknown drive, bad frequency/amplitude, or the engine's failure.
pub fn run(
    staged: &Staged,
    (pl, ex, bare_ex, models): (&Plan, &Extracted, &Extracted, &[Option<Part>]),
    req: &FieldRequest,
    progress: &mut Progress,
) -> Result<Produced, Failure> {
    let mut defaults = pl.defaults.clone();
    let obs = observed(pl, &ex.x)?;
    let drives = resolve_drives(pl, &obs, req, &mut defaults)?;
    let freqs = resolve_frequencies(
        staged,
        (pl, ex, bare_ex, models),
        (req, &drives),
        &mut defaults,
    )?;
    let driven_ports: Vec<&str> = drives.iter().map(|d| d.port_name.as_str()).collect();
    let specs: Vec<FieldPointSpec> = freqs
        .iter()
        .map(|&(f_hz, _)| FieldPointSpec {
            f_hz,
            drives: drives
                .iter()
                .map(|d| Drive {
                    port: d.port_name.clone(),
                    current: d.current,
                })
                .collect(),
            terminations: terminations_at(staged, pl, models, &driven_ports, f_hz),
        })
        .collect();
    let setup = pl.engine_setup(&pl.ports, &[]);
    progress.stage("field");
    let outcomes = ac_cell::api::field_maps(
        &staged.bundle_bytes,
        &setup,
        &specs,
        &ac_cell::api::Options::default(),
        &(),
    )
    .map_err(|e| Failure::new("field-failed", e))?;
    let (maps, all_artifacts) = pack_maps(staged, &outcomes, &freqs)?;
    let f_min = freqs.iter().map(|x| x.0).fold(f64::INFINITY, f64::min);
    let f_max = freqs.iter().map(|x| x.0).fold(0.0, f64::max);
    let summary = field_summary(ex, (f_min, f_max), &drives, maps);
    let settings = pl.a.settings.clone().unwrap_or_default();
    Ok(Produced {
        summary: AnalysisSummary::PiAc(summary),
        realization: Some(AnalysisRealization::PiAc(
            ex.realization("pi-ac", settings, defaults),
        )),
        warnings: Vec::new(),
        artifacts: all_artifacts,
        fields: Vec::new(),
    })
}

fn pack_maps(
    staged: &Staged,
    outcomes: &[ac_cell::field::FieldMapOutcome],
    freqs: &[(f64, &'static str)],
) -> Result<(Vec<PiFieldMap>, Vec<sim_contracts::ResultArtifact>), Failure> {
    let multi_freq = outcomes.len() > 1;
    let mut all_artifacts = Vec::new();
    let mut maps = Vec::with_capacity(outcomes.len());
    for (idx, (o, &(_, source))) in outcomes.iter().zip(freqs).enumerate() {
        let mut map_paths = Vec::with_capacity(o.packs.len());
        for (slice, bytes) in &o.packs {
            let slug = slice.replace('.', "-");
            let rel = if multi_freq {
                format!("field/f{idx}-{slug}.meshpack")
            } else {
                format!("field/{slug}.meshpack")
            };
            let art = artifact(&staged.root, &rel, bytes, "mesh-pack")?;
            map_paths.push(art.path.clone());
            all_artifacts.push(art);
        }
        let ports: Vec<PiFieldPort> = o
            .ports
            .iter()
            .zip(&o.port_bounds)
            .map(|((n, v, i), &bound)| PiFieldPort {
                port: n.clone(),
                v_re: v.re,
                v_im: v.im,
                i_re: i.re,
                i_im: i.im,
                v_bound_abs: Some(bound),
            })
            .collect();
        maps.push(PiFieldMap {
            f_hz: o.f_hz,
            source: source.into(),
            max_v_abs: o.max_v_abs,
            max_v_bound_abs: o.max_v_bound_abs,
            artifacts: map_paths,
            ports,
        });
    }
    Ok((maps, all_artifacts))
}

fn field_summary(
    ex: &Extracted,
    (f_min, f_max): (f64, f64),
    drives: &[ResolvedDrive],
    maps: Vec<PiFieldMap>,
) -> PiAcSummary {
    let first_map = maps.first();
    let first_drive = drives.first();
    let resolved_drives: Vec<PiFieldDrive> = drives
        .iter()
        .map(|d| PiFieldDrive {
            drive: d.input_name.clone(),
            port: d.port_name.clone(),
            amplitude_a: d.amplitude_a,
            phase_deg: d.phase_deg,
        })
        .collect();
    PiAcSummary {
        kind: "pi-ac".into(),
        band: FrequencyBand {
            f_min_hz: f_min,
            f_max_hz: f_max,
        },
        validity_limit_hz: ex.validity_hz,
        extraction: extraction_summary(ex),
        loads: Vec::new(),
        parts: Vec::new(),
        modes: Vec::new(),
        couplings: Vec::new(),
        findings: Vec::new(),
        field: Some(PiField {
            f_hz: first_map.map_or(f_min, |m| m.f_hz),
            drive: first_drive.map_or_else(String::new, |d| d.input_name.clone()),
            ports: first_map.map_or_else(Vec::new, |m| m.ports.clone()),
            drives: Some(resolved_drives),
            maps: Some(maps),
        }),
        network: None,
        tolerances: None,
    }
}
